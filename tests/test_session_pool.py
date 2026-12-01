"""RTX integration check for interleaved conversation state and residency."""

import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import torch
from tokenizers import Tokenizer

from bench_rtx import chat_envelope
from engine.session_pool import SessionBusyError, SessionLimitError, SessionPool


def main():
    tokenizer = Tokenizer.from_file("/tmp/inkling/tokenizer.json")
    start, end = chat_envelope(Path("/tmp/inkling/chat_template.jinja"))

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    pool = SessionPool(max_sessions=3, max_context_tokens=8192, max_graphs_per_session=2)
    handles = [pool.open_session() for _ in range(3)]
    try:
        pool.open_session()
    except SessionLimitError:
        pass
    else:
        raise AssertionError("A fourth session bypassed the residency limit")

    filler = encode((Path("data/article.txt").read_text() + "\n") * 30)
    requests = []
    torch.cuda.synchronize()
    base_gib = torch.cuda.memory_allocated() / 2**30
    for i, handle in enumerate(handles):
        identifier = f"RAVEN-{8000 + i}"
        beginning = encode(start + "Repository inspection notes follow.\n")
        note = encode(f"\nThe release verification identifier is {identifier}.\n")
        prefix = beginning + filler[:4000] + note
        prefix += filler[4000:4000 + 8000 - len(prefix)]
        assert len(prefix) == 8000
        _, reused = pool.generate_turn(handle, prefix, 1)
        assert reused == 0
        suffix = encode("\nTool result: repository validation passed. "
                        "Return only the release verification identifier." + end)
        requests.append((handle, prefix + suffix, identifier))

    barrier = Barrier(len(requests))
    first_tokens = Barrier(len(requests))

    def run(request):
        handle, prompt, identifier = request
        batches = []
        barrier.wait(timeout=30)
        began = time.perf_counter()

        def received(tokens):
            batches.append((time.perf_counter(), tokens))
            if len(batches) == 1:
                try:
                    pool.close_session(handle)
                except SessionBusyError:
                    pass
                else:
                    raise AssertionError("Closed a session while it was generating")
                # All clients must receive their first token before any one
                # client allows decoding to continue.
                first_tokens.wait(timeout=60)

        result, reused = pool.generate_turn(handle, prompt, 12, on_tokens=received)
        elapsed = time.perf_counter() - began
        assert reused == 8000
        assert result == [token for _, group in batches for token in group]
        answer = tokenizer.decode(result)
        assert identifier in answer, (identifier, answer)
        return {"identifier": identifier, "reused": reused,
                "first_token_ms": round((batches[0][0] - began) * 1000, 2),
                "turn_ms": round(elapsed * 1000, 2)}

    with ThreadPoolExecutor(max_workers=3) as executor:
        stats = list(executor.map(run, requests))
    for stats_for_session in stats:
        print(json.dumps(stats_for_session), flush=True)

    session_specs = [pool._sessions[handle] for handle in handles]
    assert len({spec.m.embed.data_ptr() for spec in session_specs}) == 1
    assert len({spec.d.feat.data_ptr() for spec in session_specs}) == len(handles)
    assert len({spec.m.cache["visits"][-1]["K"].data_ptr() for spec in session_specs}) == len(handles)
    del session_specs
    loaded_gib = torch.cuda.memory_allocated() / 2**30

    pool.close_session(handles[0])
    new_handle = pool.open_session()
    _, reused = pool.generate_turn(new_handle, requests[0][1], 1)
    assert reused == 0

    class Cancelled(Exception):
        pass

    def cancel(_):
        raise Cancelled

    extended = requests[0][1] + encode("\nValidation continued.")
    try:
        pool.generate_turn(new_handle, extended, 2, on_tokens=cancel)
    except Cancelled:
        pass
    else:
        raise AssertionError("Cancellation was swallowed")
    _, reused = pool.generate_turn(new_handle, extended, 1)
    assert reused == 0
    try:
        pool.generate_turn(handles[0], requests[0][1], 1)
    except KeyError:
        pass
    else:
        raise AssertionError("Closed session was still reachable")
    try:
        pool.generate_turn(new_handle, [0] * 8192, 1)
    except ValueError:
        pass
    else:
        raise AssertionError("Oversized turn bypassed the context limit")
    for handle in [*handles[1:], new_handle]:
        pool.close_session(handle)
    print(json.dumps({"base_gib": round(base_gib, 2), "three_sessions_gib": round(loaded_gib, 2),
                      "after_close_gib": round(torch.cuda.memory_allocated() / 2**30, 2)}))
    print("Session pool integration checks passed", flush=True)


if __name__ == "__main__":
    main()
