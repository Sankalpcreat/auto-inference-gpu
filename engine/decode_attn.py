"""Split-key global attention for speculative verification."""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["capacity"])
def _partial_attention(
    Q, K, V, REL, POSITION, OUT, MAXIMUM, NORMALIZER, capacity,
    rows: tl.constexpr, heads: tl.constexpr, kv_heads: tl.constexpr,
    dim: tl.constexpr, extent: tl.constexpr, tile: tl.constexpr, span: tl.constexpr,
    block_q: tl.constexpr,
):
    head = tl.program_id(0)
    split = tl.program_id(1)
    kv_head = head // (heads // kv_heads)
    position = tl.load(POSITION)
    row = tl.arange(0, block_q)
    feature = tl.arange(0, dim)
    q = tl.load(Q + (row[:, None] * heads + head) * dim + feature[None, :],
                row[:, None] < rows, other=0)
    maximum = tl.full((block_q,), float("-inf"), tl.float32)
    normalizer = tl.full((block_q,), 0, tl.float32)
    output = tl.full((block_q, dim), 0, tl.float32)
    end = tl.minimum((split + 1) * span, position + rows)

    for start in range(split * span, end, tile):
        key = start + tl.arange(0, tile)
        offset = (kv_head * capacity + key[:, None]) * dim + feature[None, :]
        k = tl.load(K + offset, key[:, None] < end, other=0)
        v = tl.load(V + offset, key[:, None] < end, other=0)
        distance = position + row[:, None] - key[None, :]
        bias = tl.load(REL + (row[:, None] * heads + head) * extent + distance,
                       (row[:, None] < rows) & (distance >= 0) & (distance < extent), other=0)
        scores = tl.dot(q, tl.trans(k)) * (dim ** -0.5) + bias
        scores = tl.where((distance >= 0) & (key[None, :] < end), scores, float("-inf"))
        updated = tl.maximum(maximum, tl.max(scores, 1))
        safe_maximum = tl.where(updated == float("-inf"), 0.0, updated)
        weight = tl.exp(scores - safe_maximum[:, None])
        rescale = tl.exp(maximum - safe_maximum)
        normalizer = normalizer * rescale + tl.sum(weight, 1)
        output *= rescale[:, None]
        hi = weight.to(tl.bfloat16)
        lo = (weight - hi.to(tl.float32)).to(tl.bfloat16)
        output = tl.dot(hi, v, output)
        output = tl.dot(lo, v, output)
        maximum = updated

    index = (split * rows + row) * heads + head
    tl.store(OUT + index[:, None] * dim + feature[None, :], output, row[:, None] < rows)
    tl.store(MAXIMUM + index, maximum, row < rows)
    tl.store(NORMALIZER + index, normalizer, row < rows)


@triton.jit(do_not_specialize=["splits"])
def _merge_attention(
    PART, MAXIMUM, NORMALIZER, OUT, LSE, splits,
    rows_heads: tl.constexpr, dim: tl.constexpr, count: tl.constexpr,
):
    row_head = tl.program_id(0)
    split = tl.arange(0, count)
    feature = tl.arange(0, dim)
    index = split * rows_heads + row_head
    maximum = tl.load(MAXIMUM + index, split < splits, other=float("-inf"))
    normalizer = tl.load(NORMALIZER + index, split < splits, other=0)
    largest = tl.max(maximum, 0)
    weight = tl.exp(maximum - largest)
    z = tl.sum(normalizer * weight, 0)
    part = tl.load(PART + index[:, None] * dim + feature[None, :], split[:, None] < splits, other=0)
    out = tl.sum(part * weight[:, None], 0) / z
    tl.store(OUT + row_head * dim + feature, out)
    tl.store(LSE + row_head, largest + tl.log(z))


def global_attention(q, key_cache, value_cache, relative_bias, position, bucket):
    rows, heads, dim = q.shape
    kv_heads, capacity, _ = key_cache.shape
    span = 512
    splits = triton.cdiv(bucket, span)
    partial = torch.empty((splits, rows, heads, dim), dtype=torch.float32, device=q.device)
    maxima = torch.empty((splits, rows, heads), dtype=torch.float32, device=q.device)
    norms = torch.empty_like(maxima)
    out = torch.empty(q.shape, dtype=torch.float32, device=q.device)
    lse = torch.empty((rows, heads), dtype=torch.float32, device=q.device)
    _partial_attention[(heads, splits)](
        q.contiguous(), key_cache, value_cache, relative_bias.contiguous(), position,
        partial, maxima, norms, capacity, rows, heads, kv_heads, dim, relative_bias.shape[-1],
        64, span, max(16, triton.next_power_of_2(rows)), num_warps=4,
    )
    _merge_attention[(rows * heads,)](
        partial, maxima, norms, out, lse, splits, rows * heads, dim,
        triton.next_power_of_2(splits), num_warps=4,
    )
    return out, lse
