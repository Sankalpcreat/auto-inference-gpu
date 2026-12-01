"""Grouped BF16 expert projections for multi-token prefill."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from .model_v0 import GATE_CAP, ROUTE_SCALE, TOPK, UP_CAP
from .moe_grouped_packed import packed_grouped_mm


grouped_mm = getattr(F, "grouped_mm", None) or getattr(torch, "_grouped_mm", None)


@triton.jit
def _combine_experts(Y, INVERSE, SLOTS, OUT, width: tl.constexpr, experts: tl.constexpr, block: tl.constexpr):
    token = tl.program_id(0)
    channel = tl.program_id(1) * block + tl.arange(0, block)
    slot = tl.load(SLOTS + token * experts)
    row = tl.load(INVERSE + token * experts + slot)
    acc = tl.load(Y + row * width + channel, channel < width, other=0).to(tl.float32)
    for i in tl.static_range(1, experts):
        slot = tl.load(SLOTS + token * experts + i)
        row = tl.load(INVERSE + token * experts + slot)
        acc += tl.load(Y + row * width + channel, channel < width, other=0).to(tl.float32)
    tl.store(OUT + token * width + channel, acc, channel < width)


def combine_experts(output, order, ids):
    tokens, experts = ids.shape
    width = output.shape[-1]
    inverse = torch.empty_like(order)
    inverse.scatter_(0, order, torch.arange(order.numel(), device=order.device, dtype=order.dtype))
    slots = ids.argsort(dim=1)
    combined = output.new_empty((tokens, width))
    _combine_experts[(tokens, triton.cdiv(width, 256))](
        output.contiguous(), inverse, slots, combined, width, experts, 256, num_warps=4,
    )
    return combined


def moe_prefill(layer, x, *, fused_reduce=False, packed=None):
    logits = x.float() @ layer["mlp.gate.weight"].float().T
    _, ids = torch.topk(logits.sigmoid() + layer["mlp.gate.bias"].float(), TOPK, sorted=True)
    weights = F.logsigmoid(logits.gather(1, ids)).softmax(-1) * ROUTE_SCALE

    experts = ids.flatten()
    order = experts.argsort(stable=True)
    rows = order // TOPK
    expert_count = layer["w13"].shape[0] if packed is None else packed["w13"]["w"].shape[0]
    limits = torch.arange(1, expert_count + 1, device=x.device, dtype=experts.dtype)
    ends = torch.searchsorted(experts[order], limits).to(torch.int32)
    routed = x[rows]
    if packed is None:
        projections = grouped_mm(routed, layer["w13"].transpose(1, 2), offs=ends)
    else:
        projections = packed_grouped_mm(routed, packed["w13"], ends)
    projections = projections.float()
    gate, up = projections[:, 0::2], projections[:, 1::2]
    activations = GATE_CAP * torch.tanh(gate / GATE_CAP) * torch.sigmoid(gate) * UP_CAP * torch.tanh(up / UP_CAP)
    activations = (activations * weights.flatten()[order, None]).to(torch.bfloat16)
    if packed is None:
        output = grouped_mm(activations, layer["w2"].transpose(1, 2), offs=ends)
    else:
        output = packed_grouped_mm(activations, packed["w2"], ends)

    # The reference accumulates each token's expert contributions in ascending
    # expert order. Preserve that order and the FP32 accumulation.
    if fused_reduce:
        return combine_experts(output, order, ids)
    unrouted = torch.empty_like(output)
    unrouted.index_copy_(0, order, output)
    per_token = unrouted.view(x.shape[0], TOPK, x.shape[1])
    slots = ids.argsort(dim=1)
    token = torch.arange(x.shape[0], device=x.device)
    accumulated = per_token[token, slots[:, 0]].float()
    for slot in range(1, TOPK):
        accumulated.add_(per_token[token, slots[:, slot]].float())
    return accumulated.to(torch.bfloat16)
