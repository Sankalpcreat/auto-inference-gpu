"""Measure where native cached first-token time goes on the GPU timeline."""

import argparse
import json
import math
import statistics
import time
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch
from tokenizers import Tokenizer

from engine import infer, model_v1


def profile(state, prompt):
    spans = {}

    def measure(method, name):
        def instrument(*args, **kwargs):
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
            result = method(*args, **kwargs)
            end.record()
            spans.setdefault(name, []).append((begin, end))
            return result
        return instrument

    model = state["m"]
    with ExitStack() as stack:
        for owner, method, group in (
            (model, "attention_c", "attention_including_kv_convolution_ms"),
            (model, "moe", "experts_ms"),
            (model_v1, "conv_c", "all_convolutions_ms"),
            (model_v1, "dyn_conv_c", "all_convolutions_ms"),
        ):
            stack.enter_context(patch.object(owner, method, measure(getattr(owner, method), group)))
        start = time.perf_counter()
        _, reused = infer.generate_turn(state, prompt, 1)
        elapsed = (time.perf_counter() - start) * 1000
    return {"first_token_ms": elapsed, "reused_tokens": reused, **{
        group: sum(begin.elapsed_time(end) for begin, end in events)
        for group, events in spans.items()
    }}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contexts", nargs="+", type=int, default=[8000, 64000])
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(*args.contexts, args.samples) < 1:
        parser.error("Contexts and sample counts must be positive.")
    tokenizer = Tokenizer.from_file("/tmp/inkling/tokenizer.json")
    body = tokenizer.encode(Path("data/article.txt").read_text(), add_special_tokens=False).ids
    suffix = tokenizer.encode("\nThe tests have finished. Summarize the validation result and identify the "
                              "next concrete action for the release checklist.", add_special_tokens=False).ids
    state = infer.load()
    results = []
    for context in args.contexts:
        prefix = (body * math.ceil(context / len(body)))[:context]
        infer.reset_session(state)
        infer.generate_turn(state, prefix, 1)
        infer.generate_turn(state, prefix + suffix, 1)
        rows = []
        for _ in range(args.samples):
            infer.reset_session(state)
            infer.generate_turn(state, prefix, 1)
            row = profile(state, prefix + suffix)
            assert row["reused_tokens"] == context
            rows.append(row)
        summary = {key: statistics.median(row[key] for row in rows) for key in rows[0]}
        results.append({"prefix_tokens": context, "suffix_tokens": len(suffix), "summary": summary, "rows": rows})
        args.output.write_text(json.dumps(results, indent=2) + "\n")
        print(context, summary, flush=True)


if __name__ == "__main__":
    main()
