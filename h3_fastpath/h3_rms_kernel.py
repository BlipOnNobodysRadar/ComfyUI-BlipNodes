"""One program per packed row. Imported lazily on supported Triton installations."""
import torch
import triton
import triton.language as tl


@triton.jit
def _rounded(x, DTYPE: tl.constexpr):
    if DTYPE == tl.float32:
        return x
    return x.to(DTYPE, fp_downcast_rounding="rtne").to(tl.float32)


@triton.jit
def _rms_mod(X, W, SHIFT, SCALE, Y, WIDTH: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BLOCK)
    valid = col < WIDTH
    offset = row * WIDTH + col
    x = tl.load(X + offset, valid, other=0).to(tl.float32)
    w = tl.load(W + col, valid, other=0).to(tl.float32)
    dtype = X.dtype.element_ty
    inv = tl.rsqrt(tl.sum(x * x, axis=0) / WIDTH + EPS)
    # Match the three observable dtype boundaries in H3's weighted norm,
    # (1 + scale), and mul_ followed by add_. Disable FMA at launch.
    h = _rounded((x * inv) * w, dtype)
    scale = _rounded(tl.load(SCALE + col, valid, other=0).to(tl.float32), dtype)
    shift = _rounded(tl.load(SHIFT + col, valid, other=0).to(tl.float32), dtype)
    factor = _rounded(1.0 + scale, dtype)
    out = _rounded(h * factor, dtype) + shift
    tl.store(Y + offset, _rounded(out, dtype), valid)


def rms_segments(x, weight, shift, scale, segments, eps):
    out = torch.empty_like(x)
    width = x.shape[1]
    for start, stop, row in segments:
        if start != stop:
            _rms_mod[(stop - start,)](x[start:stop], weight, shift[row], scale[row], out[start:stop],
                                      width, eps, triton.next_power_of_2(width), enable_fp_fusion=False)
    return out

