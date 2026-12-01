"""Batch-one performance and regression suite for the Inkling engine."""

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import re
from statistics import median
import time


ROOT = Path(__file__).resolve().parent
SCHEMA = 2


@dataclass(frozen=True)
class Workload:
    name: str
    prompt: list[int]
    output_tokens: int
    expected: str | None = None


def chat_envelope(path, mode="direct"):
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    # Transformers uses generation blocks to track assistant spans. This
    # benchmark only renders a single user message and needs no span metadata.
    source = re.sub(r"\{%-?\s*(?:end)?generation\s*-?%\}", "", path.read_text())
    template = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True).from_string(source)
    marker = "__INKLING_BENCH_PROMPT__"
    rendered = template.render(messages=[{"role": "user", "content": marker}], tools=None,
                               reasoning_effort="none" if mode == "direct" else "high", add_generation_prompt=True)
    prefix, suffix = rendered.split(marker)
    if mode == "direct":
        suffix += "<|message_model|><|content_text|>"
    return prefix, suffix


def make_workloads(encode, article, seed, envelope=("", ""), overrides=None):
    rng = random.Random(seed)
    filler = encode(article + "\n" + "\n".join(
        f"Record {i}: turbine {rng.randrange(100, 990)} operated normally during a routine inspection."
        for i in range(380)
    ))

    def context(name, length, output, positions):
        prefix = encode(envelope[0] + "Use the records to answer the final question.\n\n")
        code = f"LANTERN-{rng.randrange(10000, 99999)}"
        old = encode("\n[Superseded] Project Meridian clearance code is CIRRUS-35832.\n")
        current = encode(f"\n[Current] Project Meridian clearance code is {code}.\n")
        suffix = encode("\nQuestion: What is the current Project Meridian clearance code? Return only the code.\nAnswer:" + envelope[1])
        first, second = (int(length * fraction) for fraction in positions)
        ids = prefix + filler[:first - len(prefix)] + old
        middle_length = second - len(ids)
        ids += filler[first:first + middle_length] + current
        tail_length = length - len(ids) - len(suffix)
        ids += filler[second:second + tail_length] + suffix
        assert len(ids) == length
        return Workload(name, ids, output, code)

    def chat(name, text):
        body = (overrides or {}).get(name, text)
        return encode(envelope[0] + body + envelope[1])

    return [
        Workload("chat", chat("chat", "Give a practical checklist for getting an interrupted workday back on track."), 128),
        Workload("code", chat("code", "Write a Python log parser that streams records, validates timestamps, and reports malformed lines. Include explanatory comments.\n```python\n"), 256),
        Workload("reasoning", chat("reasoning", "A delivery van makes three stops. The second stop adds 18 minutes and the third is twice as long. It left at 07:48 and drove for 73 minutes in total. Explain how to find the return time."), 192),
        Workload("structured", chat("structured", "List 10 realistic synthetic bug reports as JSON objects with id, severity, and a short reproduction summary. Return a JSON array."), 192),
        context("ring_boundary", 1008, 128, (0.22, 0.57)),
        context("retrieval_2k_early", 2048, 128, (0.16, 0.34)),
        context("retrieval_4k_late", 4096, 160, (0.23, 0.84)),
    ]


def eval_cases(seed):
    rng = random.Random(seed ^ 0xC0DE)
    cases = []
    for i in range(8):
        a, b, c = (rng.randrange(11, 40) for _ in range(3))
        cases.append((f"math_{i}", f"There are {a} stacks of {b} cartons. {c} cartons are removed. What remains? Give only the integer.\nAnswer:",
                      "int", a * b - c))
    for i, name in enumerate(("Ibis", "Orca", "Puma", "Lynx", "Gecko", "Tern", "Mink", "Wren")):
        code = f"{name.upper()}-{rng.randrange(10000, 99999)}"
        cases.append((f"lookup_{i}", f"Archive A gives {name} the retired identifier OLD-52786. Archive B is authoritative and assigns {name} the active identifier {code}. Return only the active identifier.\nAnswer:",
                      "word", code))
    for i, name in enumerate(("alpha", "beta", "gamma", "delta")):
        count = rng.randrange(3, 29)
        active = i % 2 == 0
        cases.append((f"json_{i}", f"Convert to JSON with exactly these keys: name (string), passes (integer), active (boolean).\nname={name}; passes={count}; active={str(active).lower()}\nJSON:",
                      "json", {"name": name, "passes": count, "active": active}))
    cases.extend([
        ("unit_conversion", "How many seconds are in 12 minutes? Give only the integer.\nAnswer:", "int", 720),
        ("list_index", "In Python, find the value of [9, 7, 5, 3][-2]. Give only the integer.\nAnswer:", "int", 5),
        ("average", "Find the mean of 12, 18, 24, 30. Give only the integer.\nAnswer:", "int", 21),
        ("date", "A service starts on Tuesday and ends five days later. Answer with only the day name.\nAnswer:", "word", "Sunday"),
    ])
    return cases


def solved(text, kind, expected):
    if kind == "int":
        answer = re.match(r"\s*(-?\d[\d,]*)\b", text)
        return bool(answer and int(answer[1].replace(",", "")) == expected)
    if kind == "word":
        return bool(re.match(r'\s*[`"\']?' + re.escape(expected) + r"\b", text, re.I))
    match = re.search(r"\{[^{}]*\}", text)
    try:
        answer = json.loads(match[0]) if match else None
        return (
            isinstance(answer, dict)
            and answer == expected
            and all(type(answer[key]) is type(expected[key]) for key in expected)
        )
    except (ValueError, TypeError):
        return False


def interval(passed, total):
    rate = passed / total
    z = 1.959964
    denominator = 1 + z * z / total
    center = (rate + z * z / (2 * total)) / denominator
    radius = z * math.sqrt((rate * (1 - rate) + z * z / (4 * total)) / total) / denominator
    return [max(0.0, center - radius), min(1.0, center + radius)]


def summarize(cases):
    passed = sum(cases.values())
    return dict(passed=passed, total=len(cases), wilson95=interval(passed, len(cases)), cases=cases)


def run_regression(cases, encode, generate, synchronize, decode):
    passed = {}
    transcripts = {}
    for index, (prompt, count, grader) in enumerate(cases):
        name = f"legacy_{index + 1:02d}"
        _, output = timed(generate, synchronize, encode(prompt), count)
        text = decode(output)
        passed[name] = bool(grader(text))
        transcripts[name] = dict(prompt=prompt, output=text, passed=passed[name])
    return summarize(passed), transcripts


def quality_texts(article):
    return {
        "english": "A package arrived after the front office had closed. The driver left a note with instructions for pickup the following morning. The recipient read it before calling the office.",
        "science": "A wave's frequency describes how often its motion repeats. For a fixed velocity, a higher frequency corresponds to a shorter wavelength. The units of frequency are hertz.",
        "technical": article[:5200],
        "code": "def median(values):\n    ordered = sorted(values)\n    n = len(ordered)\n    if n % 2:\n        return ordered[n // 2]\n    return (ordered[n // 2 - 1] + ordered[n // 2]) / 2\n",
        "structured": '[{"item":"pump","quantity":8,"status":"ready"},{"item":"valve","quantity":3,"status":null}]',
        "reasoning": "A trip of 180 kilometers took three hours. Dividing distance by elapsed time gives an average speed of 60 kilometers per hour. A second trip at the same speed would take two hours for 120 kilometers.",
    }


def timed(generate, synchronize, prompt, tokens):
    synchronize()
    start = time.perf_counter()
    output = list(generate(prompt, tokens))
    synchronize()
    elapsed = time.perf_counter() - start
    if len(output) != tokens or any(not isinstance(token, int) or token < 0 for token in output):
        raise ValueError(f"Invalid generated output for {tokens} requested tokens")
    return elapsed, output


def run_workloads(workloads, generate, synchronize, decode, repeats, seed, reasoning=False):
    rng = random.Random(seed)
    data = {workload.name: {"ttft_ms": [], "e2e_ms": [], "decode_tps": [], "consistent": True} for workload in workloads}
    warmups = {}
    expected_outputs = {}
    for task in sorted(workloads, key=lambda item: len(item.prompt), reverse=True):
        elapsed, expected_outputs[task.name] = timed(generate, synchronize, task.prompt, task.output_tokens)
        warmups[task.name] = round(elapsed, 4)
        print(f"Warmed {task.name} in {elapsed:.1f}s", flush=True)

    order = list(workloads)
    for sample in range(repeats):
        rng.shuffle(order)
        for task in order:
            steps = (1, task.output_tokens) if sample % 2 == 0 else (task.output_tokens, 1)
            measured = {count: timed(generate, synchronize, task.prompt, count) for count in steps}
            first, first_ids = measured[1]
            full, full_ids = measured[task.output_tokens]
            if full <= first:
                raise ValueError(f"Invalid paired decode timing for {task.name}")
            result = data[task.name]
            result["ttft_ms"].append(first * 1000)
            result["e2e_ms"].append(full * 1000)
            result["decode_tps"].append((task.output_tokens - 1) / (full - first))
            result["consistent"] &= first_ids == full_ids[:1] and full_ids == expected_outputs[task.name]
        print(f"Timing pairs complete: {sample + 1}/{repeats}", flush=True)

    retrieval = {}
    for task in workloads:
        result = data[task.name]
        speed = median(result["decode_tps"])
        samples = {key: [round(x, 4) for x in result.pop(key)] for key in ("ttft_ms", "e2e_ms", "decode_tps")}
        result.update(
            prompt_tokens=len(task.prompt), output_tokens=task.output_tokens, warmup_s=warmups[task.name],
            ttft_ms=median(samples["ttft_ms"]), e2e_ms=median(samples["e2e_ms"]), decode_tps=speed,
            noise=median(abs(value - speed) for value in samples["decode_tps"]) / speed,
            samples=samples, output_sha256=hashlib.sha256(json.dumps(expected_outputs[task.name]).encode()).hexdigest(),
        )
        if task.expected:
            ids = expected_outputs[task.name] if reasoning else expected_outputs[task.name][:32]
            answer = decode(ids)
            retrieval[task.name] = solved(answer, "word", task.expected)
    return data, retrieval


def prefill_result(workloads):
    long_requests = [item for item in workloads.values() if item["prompt_tokens"] >= 1000]
    rates = [1000 * item["prompt_tokens"] / item["ttft_ms"] for item in long_requests]
    noise = [median(abs(value - item["ttft_ms"]) for value in item["samples"]["ttft_ms"]) / item["ttft_ms"]
             for item in long_requests]
    return math.exp(math.fsum(math.log(rate) for rate in rates) / len(rates)), median(noise)


def compare(candidate, control, objective="decode"):
    cross_engine = candidate.get("backend", "native") != control.get("backend", "native")
    identity = ("schema", "suite_digest", "repeats", "device", "device_bytes", "checkpoint_revision")
    if not cross_engine:
        identity += ("torch_version", "cuda_version")
    for key in identity:
        if candidate[key] != control[key]:
            raise ValueError(f"Control and candidate differ in {key}")
    if not all(item["consistent"] for item in control["workloads"].values()):
        raise ValueError("Control failed the deterministic output requirement")
    lost = [key for key, passed in control["capability"]["cases"].items()
            if passed and not candidate["capability"]["cases"][key]]
    nll_ratios = {key: candidate["nll"][key] / value for key, value in control["nll"].items()}
    changes = {}
    for key, before in control["workloads"].items():
        after = candidate["workloads"][key]
        changes[key] = {metric: after[metric] / before[metric] - 1 for metric in ("decode_tps", "ttft_ms", "e2e_ms")}
        changes[key]["same_output_ids"] = after["output_sha256"] == before["output_sha256"]
    gain = candidate["score_tps"] / control["score_tps"] - 1
    prefill_after, prefill_noise = prefill_result(candidate["workloads"])
    prefill_before, prior_prefill_noise = prefill_result(control["workloads"])
    prefill_gain = prefill_after / prefill_before - 1
    objective_gain = prefill_gain if objective == "prefill" else gain
    noise = max(prefill_noise, prior_prefill_noise) if objective == "prefill" else max(control["noise"], candidate["noise"])
    margin = max(0.015, 2 * noise)
    gates = {
        "determinism": all(item["consistent"] for item in candidate["workloads"].values()),
        "control_must_pass": all(control["regression"]["cases"].values()),
        "candidate_must_pass": all(candidate["regression"]["cases"].values()),
        "nll_mean_within_1pct": sum(nll_ratios.values()) / len(nll_ratios) <= 1.01,
        "nll_every_domain_within_3pct": max(nll_ratios.values()) <= 1.03,
        "no_workload_decode_regression_over_10pct": all(change["decode_tps"] >= -0.10 for change in changes.values()),
        "no_workload_ttft_regression_over_10pct": all(change["ttft_ms"] <= 0.10 for change in changes.values()),
        "no_workload_e2e_regression_over_10pct": all(change["e2e_ms"] <= 0.10 for change in changes.values()),
    }
    if candidate["peak_allocated_gb"] is not None:
        gates["peak_allocated_below_95pct_vram"] = candidate["peak_allocated_gb"] * 1e9 <= 0.95 * candidate["device_bytes"]
    return dict(gates=gates, lost_capability_cases=lost, nll_ratios=nll_ratios, workloads=changes, cross_engine=cross_engine,
                decode_gain=gain, prefill_gain=prefill_gain, objective=objective,
                minimum_gain=margin, keep=all(gates.values()) and objective_gain > margin)


def final_answer(raw):
    if raw.startswith("<|message_model|>") or raw.startswith("<|content_thinking|>"):
        parts = raw.split("<|content_text|>", 1)
        return parts[1].split("<|end_message|>", 1)[0] if len(parts) == 2 else ""
    return raw.split("<|end_message|>", 1)[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--control", type=Path)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--tokenizer", default="/tmp/inkling/tokenizer.json")
    parser.add_argument("--engine-commit")
    parser.add_argument("--checkpoint-revision")
    parser.add_argument("--backend", choices=("native", "vllm"), default="native")
    parser.add_argument("--model-dir", default="/tmp/inkling")
    parser.add_argument("--draft-tokens", type=int, choices=(0, 7), default=0,
                        help="vLLM run only. 0 disables speculation and 7 enables DSpark")
    parser.add_argument("--chat-template", type=Path, help="Official Inkling chat template. Omit for raw prompts.")
    parser.add_argument("--chat-mode", choices=("direct", "reasoning"), default="direct")
    parser.add_argument("--objective", choices=("decode", "prefill"), default="decode")
    parser.add_argument("--holdout", type=Path, help="Evaluator-only fixture with seed, four replacement prompts and capability cases")
    parser.add_argument("--transcripts", type=Path, help="Optional evaluator-only trace file")
    args = parser.parse_args()
    if args.repeats < 3:
        parser.error("--repeats must be at least 3")

    from tokenizers import Tokenizer
    import torch
    from prepare_gpu import EVAL as REGRESSION_CASES
    if args.backend == "vllm":
        import bench_vllm as infer
    else:
        from engine import infer

    article = (ROOT / "data/article.txt").read_text()
    tokenizer = Tokenizer.from_file(args.tokenizer)
    encode = lambda text: tokenizer.encode(text, add_special_tokens=False).ids
    envelope = chat_envelope(args.chat_template, args.chat_mode) if args.chat_template else ("", "")
    reasoning = args.chat_template is not None and args.chat_mode == "reasoning"
    answer = lambda ids: final_answer(tokenizer.decode(ids, skip_special_tokens=False)) if args.chat_template else tokenizer.decode(ids)
    holdout = json.loads(args.holdout.read_text()) if args.holdout else None
    seed = int(holdout["seed"]) if holdout else args.seed
    if holdout and set(holdout["prompts"]) != {"chat", "code", "reasoning", "structured"}:
        parser.error("Holdout requires independent chat, code, reasoning and structured prompts")
    workloads = make_workloads(encode, article, seed, envelope, holdout["prompts"] if holdout else None)
    cases = holdout["cases"] if holdout else eval_cases(seed)
    if not cases or any(case[2] not in {"int", "word", "json"} for case in cases):
        parser.error("Capability cases require an int, word or json grader")
    case_names = [workload.name for workload in workloads if workload.expected] + [case[0] for case in cases]
    if len(case_names) != len(set(case_names)):
        parser.error("Duplicate capability case names")
    texts = quality_texts(article)
    regression_inputs = [(prompt, count) for prompt, count, _ in REGRESSION_CASES]
    regression_referee = hashlib.sha256((ROOT / "prepare_gpu.py").read_bytes()).hexdigest()
    fixture_data = [[asdict(workload) for workload in workloads], cases, texts, envelope, regression_inputs, regression_referee]
    fixture = json.dumps(fixture_data, sort_keys=True)
    device = torch.cuda.get_device_properties(0)
    result = dict(schema=SCHEMA, suite_digest=hashlib.sha256(fixture.encode()).hexdigest(),
                  split="holdout" if holdout else "development", repeats=args.repeats,
                  prompt_mode=args.chat_mode if args.chat_template else "raw",
                  device=device.name, device_bytes=device.total_memory,
                  torch_version=torch.__version__, cuda_version=torch.version.cuda,
                  engine_commit=args.engine_commit, checkpoint_revision=args.checkpoint_revision,
                  backend=args.backend, draft_tokens=args.draft_tokens if args.backend == "vllm" else None)

    torch.cuda.synchronize()
    start = time.perf_counter()
    state = infer.load(args.model_dir, args.draft_tokens) if args.backend == "vllm" else infer.load()
    torch.cuda.synchronize()
    result["load_s"] = time.perf_counter() - start
    generate = lambda ids, n: infer.generate(state, ids, n)
    print(f"Loaded on {device.name} in {result['load_s']:.1f}s", flush=True)
    result["workloads"], capability = run_workloads(
        workloads, generate, torch.cuda.synchronize, answer, args.repeats, seed, reasoning,
    )
    capability_transcripts = {}
    for name, prompt, kind, expected in cases:
        ids = encode(envelope[0] + prompt + envelope[1])
        budget = 256 if reasoning else (32 if kind == "json" else 16)
        _, output = timed(generate, torch.cuda.synchronize, ids, budget)
        text = answer(output)
        capability[name] = solved(text, kind, expected)
        capability_transcripts[name] = dict(prompt=prompt, expected=expected, output=text,
                                            output_with_markers=tokenizer.decode(output, skip_special_tokens=False),
                                            passed=capability[name])
    result["capability"] = summarize(capability)
    result["regression"], regression_transcripts = run_regression(
        REGRESSION_CASES, encode, generate, torch.cuda.synchronize, tokenizer.decode,
    )
    if args.transcripts:
        args.transcripts.write_text(json.dumps(dict(capability=capability_transcripts, regression=regression_transcripts), indent=2) + "\n")
    result["nll"] = {name: infer.nll(state, encode(text)) for name, text in texts.items()}
    if any(not math.isfinite(nll) or nll <= 0 for nll in result["nll"].values()):
        raise ValueError("Invalid next-token losses")
    result["score_tps"] = math.exp(sum(math.log(item["decode_tps"]) for item in result["workloads"].values()) / len(workloads))
    result["noise"] = median(item["noise"] for item in result["workloads"].values())
    result["effective_prefill_tps"], result["prefill_noise"] = prefill_result(result["workloads"])
    result["peak_allocated_gb"] = torch.cuda.max_memory_allocated() / 1e9 if args.backend == "native" else None
    result["peak_reserved_gb"] = torch.cuda.max_memory_reserved() / 1e9 if args.backend == "native" else None
    free, total = torch.cuda.mem_get_info()
    result["resident_device_gb"] = (total - free) / 1e9
    if args.control:
        result["comparison"] = compare(result, json.loads(args.control.read_text()), args.objective)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for name, data in result["workloads"].items():
        print(f"{name:20} {data['prompt_tokens']:4d} -> {data['output_tokens']:3d} | TTFT {data['ttft_ms']:8.1f} ms | decode {data['decode_tps']:7.2f} tok/s")
    regressions, frontier = result["regression"], result["capability"]
    print(f"Decode {result['score_tps']:.2f} tok/s | regression {regressions['passed']}/{regressions['total']} "
          f"| capability {frontier['passed']}/{frontier['total']} | resident {result['resident_device_gb']:.1f} GB", flush=True)


if __name__ == "__main__":
    main()
