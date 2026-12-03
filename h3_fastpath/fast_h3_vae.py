"""Decode-scoped hooks for ComfyUI's two MiniMax H3 video decoders."""
from contextlib import nullcontext
from contextvars import ContextVar
from functools import lru_cache, wraps
import inspect
import logging
import math
import os

import torch
from comfy import model_management as mm, ops
from comfy.ldm.minimax import vae

LOG = logging.getLogger(__name__)
ACTIVE = ContextVar("h3_decode", default=None)
GIB = 1 << 30


class RebudgetTiles(Exception):
    """The fused kernel declined this shape. Re-size the group for the stock backend."""


class Decode:
    def __init__(self):
        self.backend = os.getenv("H3_FAST_VAE_ATTN", "auto").lower()
        self.tiling = os.getenv("H3_FAST_VAE_TILING", "auto").lower()
        if self.backend not in {"auto", "flash", "sage", "kitchen", "pytorch"}:
            raise ValueError(f"Unknown H3_FAST_VAE_ATTN={self.backend}")
        if self.tiling not in {"auto", "off", "512", "256"}:
            raise ValueError(f"Unknown H3_FAST_VAE_TILING={self.tiling}")
        self.cudnn = os.getenv("H3_FAST_VAE_SDPA") == "cudnn"
        self.compile = os.getenv("H3_FAST_VAE_COMPILE", "0") == "1"
        self.compile_failed = set()
        self.geometry = None
        self.rope = {}
        self.failed = set()
        self.used = set()
        self.batches = set()
        self.group_size = 1
        self.rope_hits = 0
        self.geometry_hits = 0


def accelerated_attention(original, layer, query, key, value):
    q, k, v = query, key, value
    run = ACTIVE.get()
    if run is None or isinstance(layer.to_qkv.weight, ops.QuantizedTensor):
        return original(layer, q, k, v)
    mode = "flash" if run.backend == "auto" else run.backend
    capability = (mode, q.device, q.dtype, q.shape[-1], q.shape[-2], k.shape[-2])
    supported = mode == "pytorch" or (q.is_cuda and q.dtype in (torch.float16, torch.bfloat16))
    if supported and capability not in run.failed:
        try:
            if mode == "flash":
                from flash_attn import flash_attn_func
                out = flash_attn_func(*(t.transpose(1, 2) for t in (q, k, v)), dropout_p=0.0, causal=False)
            else:
                if mode == "kitchen":
                    if not vae.COMFY_KITCHEN_INT8_ATTENTION_IS_AVAILABLE:
                        raise RuntimeError("Kitchen INT8 attention is unavailable")
                    out = vae.comfy.quant_ops.ck.int8_attention(q, k, v)
                elif mode == "sage":
                    from sageattention import sageattn
                    out = sageattn(q, k, v, tensor_layout="HND", is_causal=False)
                else:
                    from torch.nn.attention import SDPBackend, sdpa_kernel
                    context = sdpa_kernel(SDPBackend.CUDNN_ATTENTION) if run.cudnn else nullcontext()
                    with context:
                        out = torch.nn.functional.scaled_dot_product_attention(q, k, v, dropout_p=0.)
                out = out.transpose(1, 2)
            run.used.add("cudnn" if mode == "pytorch" and run.cudnn else mode)
            return out.reshape(q.shape[0], q.shape[2], -1).nan_to_num_()
        except torch.OutOfMemoryError:
            raise
        except (ImportError, OSError, RuntimeError, ValueError, AttributeError, AssertionError, TypeError) as exc:
            LOG.warning("H3FastPath %s unavailable for %s (%s); using Comfy attention", mode, capability, exc)
            run.failed.add(capability)
            if run.group_size > 1:
                raise RebudgetTiles from exc
    run.used.add("stock")
    if q.is_cuda and run.tiling in {"off", "512"}:
        score_bytes = 8 * q.shape[0] * q.shape[1] * q.shape[2] * k.shape[2]
        if score_bytes > tile_budget(q):
            raise MemoryError("Experimental tile has insufficient headroom for the stock attention fallback")
    return original(layer, q, k, v)


@lru_cache(maxsize=1)
def compiled_forward(forward, backend, cudnn, device, dtype):
    # Cache code for the active execution policy. The receiver is a call argument,
    # so this wrapper cannot retain a block and its weights after partial offload.
    return torch.compile(forward, dynamic=True)


def run_block(block, hidden, rope, run):
    forward = getattr(block.forward, "__func__", None)
    if run.compile and hidden.is_cuda and forward is not None and block not in run.compile_failed:
        try:
            compiled = compiled_forward(forward, run.backend, run.cudnn, hidden.device, hidden.dtype)
            return compiled(block, hidden, rope)
        except (torch.OutOfMemoryError, RebudgetTiles):
            raise
        except Exception as exc:
            LOG.warning("H3FastPath block compile failed, using eager: %s", exc)
            run.compile_failed.add(block)
    return block(hidden, rope)


def causal_forward(original, decoder, x):
    run = ACTIVE.get()
    if run is None or type(decoder) is not vae.ViT3DDecoder:
        return original(decoder, x)
    batch, _, t, h, w = x.shape
    hidden = decoder.x_embedder(x.flatten(2).transpose(1, 2))
    registers = ops.cast_to_input(decoder.register_tokens, hidden).expand(batch, -1, -1)
    hidden = torch.cat((hidden, registers, torch.zeros_like(hidden[:, :1])), dim=1)
    key = (t, h, w, x.device, x.dtype)
    if key not in run.rope:
        ids = decoder._token_ids(t, h, w, x.device, x.dtype)
        suffix = ids.new_zeros(1, 1 + decoder.num_register_tokens, decoder.pos_embed.n_dim)
        run.rope[key] = decoder.pos_embed(torch.cat((ids, suffix), dim=1))
    else:
        run.rope_hits += 1
    rope = run.rope[key].expand(batch, *run.rope[key].shape[1:])
    for block in decoder.transformer_blocks:
        hidden = run_block(block, hidden, rope, run)
    output = decoder.proj_out(decoder.norm_out(hidden))[:, :t*h*w]
    return vae.unpatchify(output, batch, t, h, w, decoder.out_channels, decoder.patch_size_t, decoder.patch_size)


def tile_work_bytes(model, z, h, w):
    dec = model.decoder
    b, _, t, _, _ = z.shape
    tokens = t * h * w + dec.num_register_tokens + 1
    width = dec.x_embedder.out_features
    # FFN gate pair (8D), live residuals, projections, output and contiguous unpatchify.
    linear = 16 * tokens * width * z.element_size()
    pixels = 2 * dec.out_channels * dec.patch_size_t * t * h * w * dec.patch_size**2 * z.element_size()
    heads = dec.transformer_blocks[0].attn.heads if dec.transformer_blocks else 1
    run = ACTIVE.get()
    fused = (z.is_cuda and z.dtype in (torch.float16, torch.bfloat16) and run is not None
             and not run.failed and (run.backend != "pytorch" or run.cudnn)
             and len(dec.transformer_blocks) > 0
             and not isinstance(dec.transformer_blocks[0].attn.to_qkv.weight, ops.QuantizedTensor))
    # A fused backend has linear workspace. If it declines the tensors we
    # re-plan before stock SDPA can materialize its fp32 score matrices.
    attention = 6 * tokens * width * z.element_size() + (0 if fused else 8 * heads * tokens**2)
    return b * (max(linear, attention) + pixels)


def tile_budget(z):
    free = mm.get_free_memory(z.device)
    if z.is_cuda:
        driver_free, total = torch.cuda.mem_get_info(z.device)
        # Use only existing headroom. Never ask Comfy to unload another model.
        reusable = torch.cuda.memory_reserved(z.device) - torch.cuda.memory_allocated(z.device)
        ceiling = total
        configured = os.getenv("H3_FAST_VAE_MAX_VRAM_GIB")
        if configured is not None:
            gib = float(configured)
            if not math.isfinite(gib) or gib <= 0:
                raise ValueError("H3_FAST_VAE_MAX_VRAM_GIB must be finite and positive")
            ceiling = min(total, int(gib * GIB))
        free = min(free, ceiling - (total - driver_free) + reusable)
        free -= mm.minimum_inference_memory()
    return max(0, int(free))


class TilePlan:
    """Feed row-major batches into the stock stitcher; its blend/strip logic stays upstream."""
    split_tiles = vae.MiniMaxH3VideoVAE.split_tiles

    def __init__(self, model, z, size):
        self.model = model
        self.tile_size = size
        self.vae_ratio = ratio = model.vae_ratio
        self.tile_overlap_min = model.tile_overlap_min
        self.canvas_area = z.shape[-2] * z.shape[-1] * ratio**2
        self.blend = model.blend
        ys, heights, _ = self.split_tiles(z.shape[-2] * ratio)
        xs, widths, _ = self.split_tiles(z.shape[-1] * ratio)
        tiles = [z[..., y//ratio:(y+h)//ratio, x//ratio:(x+w)//ratio]
                 for y, h in zip(ys, heights) for x, w in zip(xs, widths)]
        self.tiles = self.decode_groups(tiles)

    def _decode_tile_row(self, z_row, x_idx, x_len):
        return self.tiles

    def decode_groups(self, tiles):
        z = tiles[0]
        # The stock stitcher keeps a full chunk canvas and seam strips alive.
        canvas = (z.shape[0] * self.model.decoder.out_channels * z.shape[2] * self.model.vae_ratio_t
                  * self.canvas_area * z.element_size())
        override = os.getenv("H3_FAST_VAE_TILE_BATCH")
        limit = int(override) if override is not None else len(tiles)
        if limit < 1:
            raise ValueError("H3_FAST_VAE_TILE_BATCH must be positive")
        offset = 0
        while offset < len(tiles):
            cost = tile_work_bytes(self.model, z, *z.shape[-2:])
            headroom = tile_budget(z) - 2 * canvas
            if z.is_cuda and ACTIVE.get().tiling == "512" and headroom < cost:
                raise MemoryError("512px H3 tile exceeds available headroom with the current resident models")
            count = int(min(len(tiles) - offset, limit, max(1, headroom // cost)))
            ACTIVE.get().group_size = count
            try:
                decoded = self.model._decode_pixels(torch.cat(tiles[offset:offset+count]))
            except RebudgetTiles:
                continue
            except torch.OutOfMemoryError:
                if count == 1:
                    raise
                limit = count // 2
                LOG.warning("H3FastPath tile batch %s exhausted memory; retrying at %s", count, limit)
                continue
            finally:
                ACTIVE.get().group_size = 1
            ACTIVE.get().batches.add(count)
            yield from decoded.chunk(count)
            del decoded
            offset += count


def adaptive_decode(original, model, z, frames=slice(None)):
    run = ACTIVE.get()
    if run is None or type(model.decoder) is not vae.ViT3DDecoder:
        return original(model, z, frames)
    if run.tiling == "off" or (run.tiling == "auto" and not model.tiling):
        if run.tiling == "off" and z.is_cuda and tile_work_bytes(model, z, *z.shape[-2:]) > tile_budget(z):
            raise MemoryError("Untiled H3 decode exceeds available headroom with the current resident models")
        return model._decode_pixels(z)[:, :, frames]
    size = model.tile_size if run.tiling == "auto" else int(run.tiling)
    plan = TilePlan(model, z, size)
    try:
        return vae.MiniMaxH3VideoVAE.tiled_decode(plan, z, frames)
    finally:
        plan.tiles.close()


class GeometryCache(torch.nn.Module):
    """Device tables live in the decode context. CPU-only tables can stay warm on the decoder."""
    def __init__(self):
        super().__init__()
        self.key = self.tables = None

    def _apply(self, fn, recurse=True):
        self.key = self.tables = None
        return super()._apply(fn, recurse)

    def get(self, decoder, z):
        t, h, w = z.shape[-3:]
        key = (t, h, w, z.device, z.dtype, decoder.window, decoder.block, decoder.time_shift,
               decoder.max_windows, decoder.num_global, decoder.ring)
        if self.key == key:
            ACTIVE.get().geometry_hits += 1
            return self.tables
        self.key = self.tables = None
        geo = decoder._build_geometry(t, h, w)
        for name in ("tok", "glob", "gslot"):
            geo[name] = geo[name].to(z.device)
        for shift in geo["shifts"]:
            ids = shift.pop("ids").to(device=z.device, dtype=z.dtype)
            shift["rope"] = decoder.pos_embed(ids[None])
            shift["windows_at"] = [[(q.to(z.device), k.to(z.device)) for q, k in windows]
                                   for windows in shift["windows_at"]]
        self.key, self.tables = key, geo
        return geo


def geometry_for(run, decoder, device):
    if device.type == "cpu":
        if not hasattr(decoder, "_h3_geometry"):
            decoder._h3_geometry = GeometryCache()
        return decoder._h3_geometry
    if run.geometry is None:
        run.geometry = GeometryCache()
    return run.geometry


def noncausal_iter(original, decoder, z):
    run = ACTIVE.get()
    if run is None:
        yield from original(decoder, z)
        return
    geo = geometry_for(run, decoder, z.device).get(decoder, z)
    rows, stride = geo["rows"], geo["slot_rows"]
    _, channels, _, height, width = z.shape
    dim, heads, dh = decoder.dim, decoder.heads, decoder.dim_head
    x = z.new_empty(rows[-1][1], dim)
    x[geo["tok"]] = decoder.x_embedder(z[0].permute(1, 2, 3, 0).reshape(-1, channels))
    registers = torch.cat([ops.cast_to_input(decoder.register_tokens[0], x), x.new_zeros(1, dim)])
    x[geo["glob"]] = registers.repeat(len(rows), 1)
    q, k, v = (z.new_empty(decoder.ring * stride, heads, dh) for _ in range(3))
    result = z.new_empty(decoder.ring * stride, dim)
    for layer, block in enumerate(decoder.blocks):
        attn = block.attn
        shift = geo["shifts"][layer % 2]
        for b, (r0, r1) in enumerate(rows):
            s0 = (b % decoder.ring) * stride
            slot = slice(s0, s0 + r1 - r0)
            qkv = ops.linear_input_act(attn.to_qkv, x[r0:r1], "rms_norm", act_weight=block.norm1)
            qq, kk, vv = qkv.view(1, r1-r0, heads, 3*dh).chunk(3, -1)
            qq, kk = attn.rms_rope(qq, kk, shift["rope"][:, r0:r1])
            q[slot], k[slot], v[slot] = qq[0], kk[0], vv[0]
            for qi, ki in shift["windows_at"][b]:
                result[qi] = attn.attention(*(a.transpose(1, 2) for a in (q[qi], k[ki], v[ki])))
            gs = geo["gslot"][b]
            result[gs] = vae.optimized_attention(*(a[None].transpose(1, 2) for a in (q[gs], k[slot], v[slot])),
                                                 heads, skip_reshape=True)[0]
            for c in shift["blocks_at"][b]:
                c0, c1 = rows[c]
                cs = (c % decoder.ring) * stride
                x[c0:c1] = block.post_attention(result[cs:cs+c1-c0], x[c0:c1])
    del q, k, v, result
    frame = 0
    for start, end in rows:
        tokens = x[start:end-decoder.num_global]
        pixels = vae.unpatchify(decoder.proj_out(decoder.norm_out(tokens))[None], 1,
                                len(tokens)//(height*width), height, width, decoder.out_channels,
                                decoder.patch_size_t, decoder.patch_size)
        pixels = pixels[:, :, decoder.frames_to_trim:]
        yield frame, pixels
        frame += pixels.shape[2]


def decode(original, model, z, output_buffer=None):
    if type(model) is not vae.MiniMaxH3VideoVAE or torch.is_grad_enabled():
        return original(model, z, output_buffer)
    run = Decode()
    if not run.compile:
        compiled_forward.cache_clear()
    token = ACTIVE.set(run)
    try:
        return original(model, z, output_buffer)
    finally:
        ACTIVE.reset(token)
        run.geometry = None
        run.compile_failed.clear()
        LOG.info("H3FastPath attention=%s tile_batches=%s rope_hits=%d geometry_hits=%d",
                 ",".join(sorted(run.used)), sorted(run.batches), run.rope_hits, run.geometry_hits)


def hook(cls, method, handler, params):
    original = getattr(cls, method)
    signature = inspect.signature(original)
    if tuple(signature.parameters)[1:] != params:
        raise TypeError(f"Incompatible {cls.__name__}.{method}{signature}")
    signature.bind(None, **dict.fromkeys(params))
    if getattr(original, "_h3_fastpath", False):
        return []

    @wraps(original)
    def wrapped(*args, **kwargs):
        return handler(original, *args, **kwargs)

    wrapped._h3_fastpath = True
    return [(cls, method, original, wrapped)]


def install(extra_hooks=()):
    changes = list(extra_hooks)
    if os.getenv("H3_FAST_VAE", "1") != "0":
        changes.extend(hook(vae.Attention, "attention", accelerated_attention, ("query", "key", "value")))
        changes.extend(hook(vae.ViT3DDecoder, "forward", causal_forward, ("x",)))
        changes.extend(hook(vae.NonCausalViT3DDecoder, "iter_decode", noncausal_iter, ("z",)))
        changes.extend(hook(vae.MiniMaxH3VideoVAE, "_adaptive_decode", adaptive_decode, ("z", "frames")))
        changes.extend(hook(vae.MiniMaxH3VideoVAE, "decode", decode, ("z", "output_buffer")))
    applied = []
    try:
        for cls, name, original, replacement in changes:
            setattr(cls, name, replacement)
            applied.append((cls, name, original))
    except BaseException:
        for cls, name, original in reversed(applied):
            setattr(cls, name, original)
        raise
