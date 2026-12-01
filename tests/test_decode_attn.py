"""Compare split-key speculative attention with an FP32 CUDA reference."""

import math

import torch

from engine.decode_attn import global_attention
from engine.model_v0 import EXT, H, HD, HKV


def main():
    torch.manual_seed(617)
    rows, capacity = 4, 65536
    options = dict(device="cuda", dtype=torch.bfloat16)
    q = torch.randn((rows, H, HD), **options)
    k = torch.randn((HKV, capacity, HD), **options)
    v = torch.randn_like(k)
    rel = torch.randn((rows, H, EXT), device="cuda", dtype=torch.float32)
    pos = torch.empty((1,), device="cuda", dtype=torch.long)
    heads_per_kv = H // HKV

    for prefix in (0, 509, 1023, 8191, 32767, 63999):
        pos.fill_(prefix)
        count = prefix + rows
        bucket = 1024 * math.ceil(count / 1024)
        distance = prefix + torch.arange(rows, device="cuda")[:, None] - torch.arange(count, device="cuda")
        relative = rel.gather(2, distance.clamp(0, EXT - 1)[:, None, :].expand(rows, H, count))
        relative = relative.masked_fill((distance >= EXT)[:, None, :], 0)
        keys = k[:, :count].float().repeat_interleave(heads_per_kv, 0)
        values = v[:, :count].float().repeat_interleave(heads_per_kv, 0)
        scores = torch.einsum("rhd,hkd->rhk", q.float(), keys) * HD ** -0.5 + relative
        scores.masked_fill_((distance < 0)[:, None, :], float("-inf"))
        expected = torch.einsum("rhk,hkd->rhd", scores.softmax(-1), values)
        output, lse = global_attention(q, k, v, rel, pos, bucket)
        torch.testing.assert_close(output, expected, atol=4e-5, rtol=2e-4)
        torch.testing.assert_close(lse, scores.logsumexp(-1), atol=2e-5, rtol=2e-6)
        print(f"{prefix} prefix tokens, max output error {(output - expected).abs().max().item():.3g}", flush=True)


if __name__ == "__main__":
    main()
