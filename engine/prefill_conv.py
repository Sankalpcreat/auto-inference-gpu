"""Four-tap Inkling prefill convolution with a separate history update."""

import triton
import triton.language as tl


@triton.jit
def _conv(X, W, DYNAMIC, OUT, rows, width: tl.constexpr, weight_outer: tl.constexpr,
          weight_inner: tl.constexpr, groups: tl.constexpr, scale: tl.constexpr, block: tl.constexpr):
    item = tl.program_id(0) * block + tl.arange(0, block)
    token, channel = item // width, item % width
    valid = token < rows
    result = tl.full((block,), 0, tl.float32)
    for tap in tl.static_range(4):
        if groups:
            w = tl.load(W + tap * weight_outer + channel * weight_inner).to(tl.float32)
            group = channel // (width // groups)
            d = tl.load(DYNAMIC + (token * groups + group) * 4 + tap, valid, other=0)
            w += d.to(tl.float32)
            row = token + 3 - tap
        else:
            w = tl.load(W + channel * weight_outer + tap * weight_inner).to(tl.float32)
            row = token + tap
        x = tl.load(X + row * width + channel, valid, other=0).to(tl.float32)
        result += w * x
    residual = tl.load(X + (token + 3) * width + channel, valid, other=0).to(tl.float32)
    tl.store(OUT + item, (result + residual) * scale, valid)


def prefill_conv(full, weights, dynamic=None):
    """Apply the reference accumulation order to inputs that include three history rows."""
    rows, width = full.shape[0] - 3, full.shape[1]
    groups = 0 if dynamic is None else dynamic.shape[1]
    out = full.new_empty((rows, width))
    _conv[(triton.cdiv(rows * width, 256),)](
        full.contiguous(), weights, full if dynamic is None else dynamic.contiguous(), out,
        rows, width, weights.stride(0), weights.stride(1), groups,
        (9 if groups else 5) ** -0.5, 256, num_warps=4, enable_fp_fusion=False,
    )
    return out
