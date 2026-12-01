"""Measure native engine latency for synthetic tool follow-ups with a growing prefix."""

import argparse
import json
import math
import statistics
import time
from pathlib import Path

from tokenizers import Tokenizer

from bench_rtx import chat_envelope


def measure(state, prompt, output_tokens):
    import torch
    from engine import infer

    first = None

    def on_tokens(tokens):
        nonlocal first
        if first is None:
            first = time.perf_counter()

    torch.cuda.synchronize()
    start = time.perf_counter()
    output, reused = infer.generate_turn(state, prompt, output_tokens, on_tokens=on_tokens)
    torch.cuda.synchronize()
    finish = time.perf_counter()
    return output, {"reused_tokens": reused, "first_token_ms": (first - start) * 1000,
                    "turn_ms": (finish - start) * 1000}


def summarize(rows):
    summary = {}
    for key in ("first_token_ms", "turn_ms"):
        values = sorted(row[key] for row in rows)
        summary[f"{key}_median"] = statistics.median(values)
        if len(values) >= 20:
            summary[f"{key}_p95"] = values[math.ceil(0.95 * len(values)) - 1]
    return summary


def main():
    from engine import infer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contexts", nargs="+", type=int, default=[8000, 32000, 64000])
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--output-tokens", type=int, default=16)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.contexts) < 512 or args.pairs < 1 or args.output_tokens < 1:
        parser.error("Contexts must be at least 512 tokens and sample counts must be positive.")
    model_dir = Path("/tmp/inkling")
    tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    start, end = chat_envelope(model_dir / "chat_template.jinja")
    article = encode(Path("data/article.txt").read_text())
    state = infer.load()
    results = []

    for context in args.contexts:
        warm_rows, cold_rows, equal, retrieval = [], [], [], []
        for sample in range(args.pairs):
            identifier = f"RAVEN-{8000 + sample}"
            beginning = encode(start + "Repository inspection notes follow.\n")
            note = encode(f"\nThe release verification identifier is {identifier}.\n")
            available = context - len(beginning) - len(note)
            filler = (article * math.ceil(available / len(article)))[:available]
            center = len(filler) // 2
            prefix = beginning + filler[:center] + note + filler[center:]
            suffix = encode("\nTool result: repository validation passed. "
                            "Return only the release verification identifier." + end)

            pair = {}
            order = ("warm", "cold") if sample % 2 == 0 else ("cold", "warm")
            for mode in order:
                infer.reset_session(state)
                if mode == "warm":
                    infer.generate_turn(state, prefix, 1)
                pair[mode] = measure(state, prefix + suffix, args.output_tokens)
            warm, warm_stats = pair["warm"]
            cold, cold_stats = pair["cold"]
            assert warm_stats["reused_tokens"] == len(prefix) and cold_stats["reused_tokens"] == 0
            warm_rows.append(warm_stats)
            cold_rows.append(cold_stats)
            equal.append(cold == warm)
            retrieval.append({name: identifier in tokenizer.decode(ids) for name, ids in
                              (("warm", warm), ("cold", cold))})
            print(f"Completed {sample + 1}/{args.pairs} pairs at {context} prefix tokens.", flush=True)
        results.append({"prefix_tokens": context, "warm": summarize(warm_rows), "cold": summarize(cold_rows),
                        "warm_samples": warm_rows, "cold_samples": cold_rows, "same_output_ids": equal,
                        "retrieval": retrieval})
        args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
