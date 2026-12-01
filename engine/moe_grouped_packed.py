"""Grouped BF16 Tensor Core projections directly from packed checkpoint weights."""

import torch
import triton
import triton.language as tl

from .moe_packed import _e2m1


@triton.jit
def _project(X, W, S, OUTER, ROW_ENDS, TILE_ENDS, OUT,
             outputs: tl.constexpr, inputs: tl.constexpr, experts: tl.constexpr, expert_block: tl.constexpr,
             w_expert: tl.constexpr, w_channel: tl.constexpr, s_expert: tl.constexpr, s_channel: tl.constexpr,
             nvfp4: tl.constexpr, bm: tl.constexpr, bn: tl.constexpr, bk: tl.constexpr):
    tile = tl.program_id(0)
    channel = tl.program_id(1) * bn + tl.arange(0, bn)
    candidate = tl.arange(0, expert_block)
    ends = tl.load(TILE_ENDS + candidate, candidate < experts, other=2147483647)
    expert = tl.sum((tile >= ends).to(tl.int32), 0)
    if expert < experts:
        first = tl.load(ROW_ENDS + expert - 1, expert > 0, other=0)
        last = tl.load(ROW_ENDS + expert)
        first_tile = tl.load(TILE_ENDS + expert - 1, expert > 0, other=0)
        rows = first + (tile - first_tile) * bm + tl.arange(0, bm)
        w_base = W + expert.to(tl.int64) * w_expert + channel[:, None] * w_channel
        s_base = S + expert.to(tl.int64) * s_expert + channel[:, None] * s_channel
        accumulator = tl.full((bm, bn), 0, tl.float32)
        if nvfp4:
            outer = tl.load(OUTER + expert)
        for start in range(0, inputs, bk):
            inner = start + tl.arange(0, bk)
            activation = tl.load(X + rows[:, None] * inputs + inner[None, :],
                                 (rows[:, None] < last) & (inner[None, :] < inputs), other=0)
            valid = (channel[:, None] < outputs) & (inner[None, :] < inputs)
            if nvfp4:
                packed = tl.load(w_base + inner[None, :] // 2, valid, other=0).to(tl.int32)
                bits = (packed >> ((inner[None, :] & 1) * 4)) & 15
                scale_bits = tl.load(s_base + inner[None, :] // 16, valid, other=0)
                scale = scale_bits.to(tl.float8e4nv, bitcast=True).to(tl.float32)
                weight = ((_e2m1(bits) * 16384.0) * scale) * outer
            else:
                weight_bits = tl.load(w_base + inner[None, :], valid, other=0)
                raw = weight_bits.to(tl.float8e4nv, bitcast=True).to(tl.float32)
                scale = tl.load(s_base + inner[None, :] // 32, valid, other=0)
                weight = raw * tl.exp2(scale.to(tl.float32) - 127.0)
            accumulator = tl.dot(activation, tl.trans(weight.to(tl.bfloat16)), accumulator)
        tl.store(OUT + rows[:, None] * outputs + channel[None, :], accumulator,
                 (rows[:, None] < last) & (channel[None, :] < outputs))


def packed_grouped_mm(x, packed, ends):
    w, scale = packed["w"], packed["s"]
    nvfp4 = packed["kind"] == "nvfp4"
    experts, outputs, columns = w.shape
    inputs = columns * (2 if nvfp4 else 1)
    bm, bn, bk = 16, 64, 64
    start = torch.cat([ends.new_zeros(1), ends[:-1]])
    counts = torch.cumsum((ends - start + bm - 1) // bm, dim=0, dtype=torch.int32)
    tiles = triton.cdiv(x.shape[0], bm) + experts - 1
    result = x.new_empty((x.shape[0], outputs))
    _project[(tiles, triton.cdiv(outputs, bn))](
        x.contiguous(), w.view(torch.uint8), scale.view(torch.uint8), packed.get("outer", scale), ends, counts, result,
        outputs, inputs, experts, triton.next_power_of_2(experts),
        w.stride(0), w.stride(1), scale.stride(0), scale.stride(1),
        nvfp4, bm, bn, bk, num_warps=4,
    )
    return result
