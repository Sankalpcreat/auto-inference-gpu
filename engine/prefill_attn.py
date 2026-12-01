"""Tiled prefill attention with Inkling's relative bias and sliding window."""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["tokens", "key_tokens", "query_offset"])
def _attention(
    Q, K, V, REL, OUT, LSE,
    tokens, key_tokens, query_offset,
    heads: tl.constexpr, kv_heads: tl.constexpr,
    dim: tl.constexpr, extent: tl.constexpr, window: tl.constexpr,
    kt: tl.constexpr, kh: tl.constexpr, vt: tl.constexpr, vh: tl.constexpr,
    block_q: tl.constexpr, block_k: tl.constexpr,
):
    query_start = tl.program_id(0) * block_q
    head = tl.program_id(1)
    kv_head = head // (heads // kv_heads)
    query = query_start + tl.arange(0, block_q)
    feature = tl.arange(0, dim)
    q = tl.load(Q + (query[:, None] * heads + head) * dim + feature[None, :],
                query[:, None] < tokens, other=0)

    first_key = 0
    if window:
        first_key = tl.maximum(query_offset + query_start - window + 1, 0) // block_k * block_k
    last_key = tl.minimum(query_offset + query_start + block_q, key_tokens)
    maximum = tl.full((block_q,), float("-inf"), tl.float32)
    normalizer = tl.full((block_q,), 0, tl.float32)
    output = tl.full((block_q, dim), 0, tl.float32)

    for start in range(first_key, last_key, block_k):
        key = start + tl.arange(0, block_k)
        k = tl.load(K + key[:, None] * kt + kv_head * kh + feature[None, :],
                    key[:, None] < key_tokens, other=0)
        v = tl.load(V + key[:, None] * vt + kv_head * vh + feature[None, :],
                    key[:, None] < key_tokens, other=0)
        distance = query_offset + query[:, None] - key[None, :]
        bias = tl.load(REL + (query[:, None] * heads + head) * extent + distance,
                       (query[:, None] < tokens) & (distance >= 0) & (distance < extent), other=0)
        valid = (distance >= 0) & (key[None, :] < key_tokens)
        if window:
            valid &= distance < window
        scores = tl.dot(q, tl.trans(k)) * (dim ** -0.5) + bias
        scores = tl.where(valid, scores, float("-inf"))
        new_maximum = tl.maximum(maximum, tl.max(scores, 1))
        # A tile outside the sliding window can be empty for some rows.
        safe_maximum = tl.where(new_maximum == float("-inf"), 0.0, new_maximum)
        weight = tl.exp(scores - safe_maximum[:, None])
        rescale = tl.exp(maximum - safe_maximum)
        normalizer = normalizer * rescale + tl.sum(weight, 1)
        output *= rescale[:, None]
        # Two BF16 products retain the low bits of the FP32 softmax weights.
        hi = weight.to(tl.bfloat16)
        lo = (weight - hi.to(tl.float32)).to(tl.bfloat16)
        output = tl.dot(hi, v, output)
        output = tl.dot(lo, v, output)
        maximum = new_maximum

    tl.store(OUT + (query[:, None] * heads + head) * dim + feature[None, :],
             output / normalizer[:, None], query[:, None] < tokens)
    tl.store(LSE + query * heads + head, maximum + tl.log(normalizer), query < tokens)


def prefill_attention(q, k, v, relative_bias, window, query_offset=0):
    tokens, heads, dim = q.shape
    key_tokens, kv_heads, _ = k.shape
    extent = relative_bias.shape[-1]
    out = torch.empty(q.shape, dtype=torch.float32, device=q.device)
    lse = torch.empty((tokens, heads), dtype=torch.float32, device=q.device)
    _attention[(triton.cdiv(tokens, 32), heads)](
        q.contiguous(), k, v, relative_bias.contiguous(),
        out, lse, tokens, key_tokens, query_offset, heads, kv_heads, dim, extent, window,
        k.stride(0), k.stride(1), v.stride(0), v.stride(1), 32, 64,
        num_warps=4,
    )
    return out, lse
