"""Two-source, one-CTA-per-row ConvRot producer for Kitchen's INT8 GEMM."""
import logging

import torch

try:
    import triton
    import triton.language as tl
except (ImportError, OSError):
    triton = None


if triton is not None:
    @triton.jit
    def _bf16_value(x):
        # IEEE round-to-nearest-even at bit 16. Triton 3.6's CPU interpreter
        # truncates native FP32->BF16 casts. Use identical bits on both targets.
        bits = x.to(tl.uint32, bitcast=True)
        rounded = (bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000
        return tl.where(x == x, rounded, 0x7fc00000).to(tl.float32, bitcast=True)

    @triton.jit
    def _regular_stage(x, TILE: tl.constexpr, STRIDE: tl.constexpr):
        # Move the radix-4 digit to the end and unpack it. Preserve Kitchen's
        # FP32 addition order and its 1/2 normalization at each stage.
        digits = x.reshape(TILE // (4 * STRIDE), 4, STRIDE).permute(0, 2, 1)
        low, high = tl.split(digits.reshape(TILE // 4, 2, 2))
        a, c = tl.split(low)
        b, d = tl.split(high)
        ab = a + b
        p = (ab + c - d) * 0.5
        q = (ab - c + d) * 0.5
        r = (a - b + c + d) * 0.5
        s = (b - a + c + d) * 0.5
        digits = tl.join(tl.join(p, r), tl.join(q, s))
        return digits.reshape(TILE // (4 * STRIDE), STRIDE, 4).permute(0, 2, 1).reshape(TILE)

    @triton.jit
    def _swiglu_row(G, U, Q, Scales, K: tl.constexpr, TILE: tl.constexpr):
        row = tl.program_id(0)
        col = tl.arange(0, TILE)
        offset = row.to(tl.int64) * K + col
        g_bits = tl.load(G + offset, col < K, 0).to(tl.uint16, bitcast=True)
        u_bits = tl.load(U + offset, col < K, 0).to(tl.uint16, bitcast=True)
        gate = (g_bits.to(tl.uint32) << 16).to(tl.float32, bitcast=True)
        up = (u_bits.to(tl.uint32) << 16).to(tl.float32, bitcast=True)
        silu = _bf16_value(gate / (1.0 + tl.exp(-gate)))
        y = _bf16_value(silu * up)
        for stage in tl.static_range(4):
            y = _regular_stage(y, TILE, 4 ** stage)
        # fmaxf ignores NaNs. The scale uses unrounded rotated values.
        peak = tl.max(tl.where(y == y, tl.abs(y), 0.0), 0)
        scale = tl.maximum(tl.minimum(peak, 3.38953139e38) * (1.0 / 127.0), 1.e-30)
        tl.store(Scales + row, scale)
        denom = _bf16_value(scale)
        scaled = _bf16_value(_bf16_value(y) / denom)
        bounded = tl.minimum(127., tl.maximum(-128., tl.where(scaled == scaled, scaled, -128.)))
        # The integer part is exact in this range. Resolve ties to even.
        lower = tl.floor(bounded)
        frac = bounded - lower
        odd = (lower.to(tl.int32) & 1) != 0
        rounded = lower + ((frac > 0.5) | ((frac == 0.5) & odd)).to(tl.float32)
        tl.store(Q + offset, rounded.to(tl.int8), col < K)

    @triton.jit(do_not_specialize=["M", "R"], do_not_specialize_on_alignment=["M", "R"])
    def _swiglu_rank(G, U, D, Low, M, R, K: tl.constexpr,
                     BM: tl.constexpr, BR: tl.constexpr, BK: tl.constexpr):
        # A CTA owns its whole output tile. No split-K workspace or atomics.
        r = tl.program_id(0) * BR + tl.arange(0, BR)
        m = tl.program_id(1) * BM + tl.arange(0, BM)
        k = tl.arange(0, BK)
        gptr = m.to(tl.int64)[:, None] * K + k[None, :]
        dptr = r.to(tl.int64)[:, None] * K + k[None, :]
        acc = tl.full((BM, BR), 0, tl.float32)
        for tile in range(tl.cdiv(K, BK)):
            g = tl.load(G + gptr + tile * BK, m[:, None] < M, 0).to(tl.float32)
            u = tl.load(U + gptr + tile * BK, m[:, None] < M, 0).to(tl.float32)
            d = tl.load(D + dptr + tile * BK, r[:, None] < R, 0)
            s = _bf16_value(g / (1.0 + tl.exp(-g)))
            h = _bf16_value(s * u).to(tl.bfloat16)
            acc = tl.dot(h, tl.trans(d), acc)
        dst = m.to(tl.int64)[:, None] * R + r[None, :]
        tl.store(Low + dst, _bf16_value(acc).to(tl.bfloat16), (m[:, None] < M) & (r[None, :] < R))


def launch_options(tile):
    return dict(num_warps=min(32, max(4, tile // 512)), enable_fp_fusion=False)


_refused = set()
_rank_refused = set()


def rank_tile(rank):
    # A full rank tile reads G/U once for ranks 1..128; larger ranks tile R.
    # 8 warps and BK=32 keep even generic 128-wide loads spill-free.
    br = min(128, max(16, triton.next_power_of_2(rank)))
    return br, dict(num_warps=8 if br >= 64 else 4, num_stages=1, enable_fp_fusion=False)


def swiglu_rank(gate, up, down):
    """Independent streaming rank projection alongside the original INT8 producer."""
    if (not compatible(gate, up) or down.ndim != 2 or down.shape[1] != gate.shape[-1]
            or down.device != gate.device or down.dtype != gate.dtype):
        return None
    width, rank = gate.shape[-1], down.shape[0]
    rows = gate.numel() // width
    if rank == 0:
        return None
    down = down.resolve_neg().contiguous()
    key = (_specialization(gate, up), down.data_ptr() % 16, rank)
    if key in _rank_refused:
        return None
    low = torch.empty((rows, rank), device=gate.device, dtype=gate.dtype)
    br, options = rank_tile(rank)
    try:
        with torch.cuda.device(gate.device):
            # CUDA's grid.y limit is 65535 CTAs. A larger prompt spans launches
            # into the same rank buffer; ordinary Krea shapes use one launch.
            rows_per_launch = 16 * 65535
            g, u = gate.view(rows, width), up.view(rows, width)
            for start in range(0, rows, rows_per_launch):
                end = min(start + rows_per_launch, rows)
                grid = (triton.cdiv(rank, br), triton.cdiv(end - start, 16))
                _swiglu_rank[grid](g[start:end], u[start:end], down, low[start:end],
                                   end - start, rank, width, 16, br, 32, **options)
    except Exception as exc:
        if device_fault(exc):
            raise
        if _compile_refusal(exc):
            _rank_refused.add(key)
        logging.getLogger(__name__).warning("SwiGLU rank projection %s declined: %s", key, exc)
        return None
    return low


def device_fault(exc):
    message = str(exc).lower()
    return (isinstance(exc, (MemoryError, torch.OutOfMemoryError))
            or ("captur" in message and "invalidat" in message)
            or any(term in message for term in ("device-side assert", "out of memory", "illegal memory access",
                                                "misaligned address", "launch failure", "illegal instruction",
                                                "device has been lost", "previous error during capture")))


def _compile_refusal(exc):
    from triton.compiler.errors import CompilationError
    from triton.runtime.errors import OutOfResources
    return isinstance(exc, (CompilationError, OutOfResources)) or any(
        term in str(exc).lower() for term in ("no kernel image", "invalid device function",
                                              "unsupported gpu architecture"))


def _specialization(gate, up):
    aligned = (gate.data_ptr() % 16 == 0, up.data_ptr() % 16 == 0)
    return (torch.cuda.get_device_capability(gate.device), aligned, gate.shape[-1])


def compatible(gate, up):
    return (triton is not None and type(gate) is torch.Tensor
            and type(up) is torch.Tensor and gate.ndim >= 2 and gate.numel() > 0
            and gate.shape[-1] % 256 == 0 and gate.shape == up.shape
            and gate.dtype == up.dtype == torch.bfloat16 and gate.device == up.device
            and not gate.is_neg() and not up.is_neg()
            and gate.is_cuda and gate.is_contiguous() and up.is_contiguous()
            and not torch.is_grad_enabled() and not torch.is_autocast_enabled("cuda")
            and torch.cuda.get_device_capability(gate.device) in ((8, 6), (8, 9))
            and (not _refused or _specialization(gate, up) not in _refused))


def fused_swiglu_quant(gate, up):
    """Return call-local (INT8[M,K], FP32[M,1]), or None for native dispatch."""
    if not compatible(gate, up):
        return None
    width = gate.shape[-1]
    rows = gate.numel() // width
    q = torch.empty((rows, width), dtype=torch.int8, device=gate.device)
    scales = torch.empty((rows, 1), dtype=torch.float32, device=gate.device)
    tile = triton.next_power_of_2(width)
    try:
        with torch.cuda.device(gate.device):
            _swiglu_row[(rows,)](gate, up, q, scales, width, tile, **launch_options(tile))
    except Exception as exc:
        # Compilation, assembler discovery and driver initialization can fail
        # on optional Triton installations. Never retry a device fault or OOM.
        if device_fault(exc):
            raise
        specialization = _specialization(gate, up)
        if _compile_refusal(exc):
            _refused.add(specialization)
        logging.getLogger(__name__).warning("SwiGLU Triton specialization %s declined: %s", specialization, exc)
        return None
    return q, scales
