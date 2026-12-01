"""Compare streaming tool-follow-up latency with prefix caching enabled."""

import argparse
import asyncio
import json
import math
import time
from pathlib import Path
from uuid import uuid4

from tokenizers import Tokenizer

from bench_agentic import summarize
from bench_rtx import chat_envelope


class Native:
    def __init__(self, args, max_context):
        from engine.session_pool import SessionPool

        self.pool = SessionPool(max_sessions=args.concurrency, max_context_tokens=max_context)

    async def turn(self, handle, prompt, count, *, stop_token_id=None):
        def run():
            began = time.perf_counter()
            first = None

            def received(_):
                nonlocal first
                if first is None:
                    first = time.perf_counter()

            ids, cached = self.pool.generate_turn(handle, prompt, count, on_tokens=received,
                                                  stop_token_id=stop_token_id)
            return ids, cached, first - began, time.perf_counter() - began

        return await asyncio.to_thread(run)

    def open(self):
        return self.pool.open_session()

    def close(self, handle):
        self.pool.close_session(handle)

    async def shutdown(self):
        pass


class VLLM:
    def __init__(self, args, max_context):
        from vllm import AsyncEngineArgs, SamplingParams
        from vllm.sampling_params import RequestOutputKind
        from vllm.v1.engine.async_llm import AsyncLLM

        self.sampling = SamplingParams
        self.delta = RequestOutputKind.DELTA
        self.engine = AsyncLLM.from_engine_args(AsyncEngineArgs(
            model="/tmp/inkling", max_model_len=max_context, max_num_seqs=args.concurrency,
            gpu_memory_utilization=args.gpu_memory_utilization, enable_prefix_caching=True,
            limit_mm_per_prompt={"image": 0},
            speculative_config={"method": "dspark", "num_speculative_tokens": 7},
        ))

    async def turn(self, handle, prompt, count, *, stop_token_id=None):
        stops = [] if stop_token_id is None else [stop_token_id]
        sampling = self.sampling(temperature=0.0, ignore_eos=True, max_tokens=count,
                                 detokenize=False, output_kind=self.delta, stop_token_ids=stops)
        began = time.perf_counter()
        first = None
        ids = []
        cached = None
        async for event in self.engine.generate({"prompt_token_ids": prompt}, sampling, uuid4().hex):
            output = event.outputs[0] if event.outputs else None
            step = output.token_ids if output is not None else ()
            if step and first is None:
                first = time.perf_counter()
            ids.extend(step)
            if (output is not None and stop_token_id is not None and output.stop_reason == stop_token_id
                    and (not ids or ids[-1] != stop_token_id)):
                ids.append(stop_token_id)
                if first is None:
                    first = time.perf_counter()
            if event.num_cached_tokens is not None:
                cached = event.num_cached_tokens
        if first is None:
            raise ValueError("vLLM returned no output tokens")
        return ids, cached, first - began, time.perf_counter() - began

    def open(self):
        return None

    def close(self, handle):
        pass

    async def shutdown(self):
        self.engine.shutdown()


def make_backend(args, max_context):
    if args.backend == "native-http":
        from engine.agentic_http import NativeHTTP
        return NativeHTTP(args, max_context)
    if args.backend == "vllm-http":
        from engine.agentic_http import VLLMHTTP
        return VLLMHTTP(args, max_context)
    return (Native if args.backend == "native" else VLLM)(args, max_context)


async def run(args):
    base = Path("/tmp/inkling")
    tokenizer = Tokenizer.from_file(str(base / "tokenizer.json"))
    start, end = chat_envelope(base / "chat_template.jinja")

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    article = encode(Path("data/article.txt").read_text())
    max_context = max(args.contexts) + 128 + args.output_tokens
    backend = make_backend(args, max_context)
    samples = []
    result = {"backend": args.backend, "concurrency": args.concurrency, "rows": samples}

    def make_case(context, wave, lane):
        identifier = f"RAVEN-{8000 + wave * args.concurrency + lane}"
        beginning = encode(start + f"Repository inspection {identifier.lower()} notes follow.\n")
        evidence = encode(f"\nThe release verification identifier is {identifier}.\n")
        space = context - len(beginning) - len(evidence)
        filler = (article * math.ceil(space / len(article)))[:space]
        midpoint = space // 2
        prefix = beginning + filler[:midpoint] + evidence + filler[midpoint:]
        next_turn = encode("\nTool result: repository validation passed. "
                           "Return only the release verification identifier." + end)
        return prefix, next_turn, identifier

    async def followup(lane, handle, case):
        prefix, next_turn, identifier = case
        ids, cached, first, elapsed = await backend.turn(handle, prefix + next_turn, args.output_tokens)
        if len(ids) != args.output_tokens:
            raise ValueError(f"{args.backend} returned {len(ids)} tokens, expected {args.output_tokens}")
        return {"lane": lane, "cached_tokens": cached, "wire_input_tokens": getattr(handle, "sent_tokens", None),
                "first_token_ms": first * 1000,
                "turn_ms": elapsed * 1000, "retrieval_ok": identifier in tokenizer.decode(ids)}

    handles = []
    try:
        for _ in range(args.concurrency):
            handles.append(backend.open())
        for context in args.contexts:
            waves = []
            for wave in range(args.waves + 1):
                cases = [make_case(context, wave, lane) for lane in range(len(handles))]
                priming = await asyncio.gather(
                    *(backend.turn(handle, case[0], 1) for handle, case in zip(handles, cases)),
                    return_exceptions=True,
                )
                for row in priming:
                    if isinstance(row, BaseException):
                        raise row
                runs = [followup(lane, handle, case) for lane, (handle, case) in enumerate(zip(handles, cases))]
                measured = await asyncio.gather(*runs, return_exceptions=True)
                for row in measured:
                    if isinstance(row, BaseException):
                        raise row
                waves.append(measured)
                print(f"{args.backend} {context} tokens, wave {wave}: {json.dumps(measured)}", flush=True)
            steady = [row for wave in waves[1:] for row in wave]
            samples.append({"prefix_tokens": context, "first_wave": waves[0], "steady": steady,
                            "summary": summarize(steady)})
            args.output.write_text(json.dumps(result, indent=2) + "\n")
    finally:
        for handle in handles:
            backend.close(handle)
        await backend.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("native", "native-http", "vllm", "vllm-http"), required=True)
    parser.add_argument("--service-url", default="http://127.0.0.1:8000")
    parser.add_argument("--served-model", default="inkling-2-mini")
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--contexts", nargs="+", type=int, default=[8000])
    parser.add_argument("--waves", type=int, default=5)
    parser.add_argument("--output-tokens", type=int, default=12)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.contexts) < 512 or min(args.concurrency, args.waves, args.output_tokens) < 1:
        parser.error("Contexts must be at least 512 tokens and run counts must be positive.")
    asyncio.run(run(args))
