"""Check fused expert reduction and packed grouped projections on CUDA."""

import torch

from engine.moe_grouped_packed import packed_grouped_mm
from engine.moe_prefill import combine_experts
from engine.prefill_conv import prefill_conv
from engine.weights import dequant_mxfp8, dequant_nvfp4


def test_combine():
    routes = torch.stack([torch.randperm(17, device="cuda")[:8] for _ in range(23)])
    order = routes.flatten().argsort(stable=True)
    y = torch.randn((order.numel(), 137), device="cuda", dtype=torch.bfloat16)
    unrouted = torch.empty_like(y)
    unrouted.index_copy_(0, order, y)
    per_token = unrouted.reshape(23, 8, 137)
    slot = routes.argsort(dim=1)
    token = torch.arange(23, device="cuda")
    expected = per_token[token, slot[:, 0]].float()
    for index in range(1, 8):
        expected.add_(per_token[token, slot[:, index]].float())
    torch.testing.assert_close(combine_experts(y, order, routes), expected.bfloat16(), rtol=0, atol=0)
    print("Fused expert reduction is exact", flush=True)


def test_projection(kind):
    device = "cuda"
    experts, outputs, inputs = 7, 96, 192
    if kind == "nvfp4":
        weights = torch.randint(0, 256, (experts, outputs, inputs // 2), dtype=torch.uint8, device=device)
        scales = torch.rand((experts, outputs, inputs // 16), device=device).to(torch.float8_e4m3fn)
        outer = torch.linspace(0.4, 0.9, experts, device=device)
        packed = dict(kind=kind, w=weights, s=scales, outer=outer)
        reference = dequant_nvfp4(weights, scales, outer, torch.ones_like(outer))
    else:
        weights = torch.randn((experts, outputs, inputs), device=device).to(torch.float8_e4m3fn)
        scales = torch.randint(124, 129, (experts, outputs, inputs // 32), dtype=torch.uint8, device=device)
        packed = dict(kind=kind, w=weights, s=scales)
        reference = dequant_mxfp8(weights, scales)
    offsets = [0, 1, 20, 20, 37, 38, 69]
    ends = torch.tensor(offsets, device=device, dtype=torch.int32)
    activation = torch.randn((offsets[-1], inputs), device=device, dtype=torch.bfloat16)
    expected = torch.cat([activation[begin:end] @ reference[e].T
                          for e, (begin, end) in enumerate(zip([0] + offsets[:-1], offsets))])
    actual = packed_grouped_mm(activation, packed, ends)
    torch.testing.assert_close(actual, expected, atol=0.002, rtol=0.008)
    print(kind, "packed grouped projection matched BF16 reference", flush=True)


def test_convolution():
    rows, width, heads = 29, 160, 8
    x = torch.randn((rows + 3, width), device="cuda", dtype=torch.bfloat16)
    w = torch.randn((width, 4), device="cuda", dtype=torch.bfloat16)
    xp = x.float()
    before = sum(w[:, tap].float() * xp[tap:tap + rows] for tap in range(4))
    expected = ((before + xp[3:]) * 5 ** -0.5).bfloat16()
    torch.testing.assert_close(prefill_conv(x, w), expected, rtol=0, atol=0)
    taps = w.T.contiguous()
    dynamic = torch.randn((rows, heads, 4), device="cuda", dtype=torch.bfloat16)
    total = torch.zeros_like(xp[3:])
    for tap in range(4):
        weight = taps[tap].float() + dynamic[:, :, tap].float().repeat_interleave(width // heads, dim=1)
        total += weight * xp[3 - tap:3 - tap + rows]
    expected = ((total + xp[3:]) * 9 ** -0.5).bfloat16()
    torch.testing.assert_close(prefill_conv(x, taps, dynamic), expected, rtol=0, atol=0)
    print("Static and dynamic prefill convolutions are exact", flush=True)


if __name__ == "__main__":
    torch.manual_seed(310)
    test_convolution()
    test_combine()
    for kind in ("nvfp4", "mxfp8"):
        test_projection(kind)
