"""Exercise an actual loopback Inkling server with three resident GPU sessions."""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import httpx
from tokenizers import Tokenizer

from bench_rtx import chat_envelope


def events(response):
    response.raise_for_status()
    for line in response.iter_lines():
        if line.startswith("event: "):
            kind = line.removeprefix("event: ")
        elif line.startswith("data: "):
            yield kind, json.loads(line.removeprefix("data: "))


def generate(client, handle, prompt, budget, *, stop=None):
    first = None
    tokens = []
    terminal = None
    start = time.perf_counter()
    with client.stream("POST", f"/v1/sessions/{handle}/turns", json={
        "prompt_token_ids": prompt, "max_tokens": budget, "stop_token_id": stop,
    }) as response:
        for kind, event in events(response):
            if kind == "error":
                raise AssertionError(event)
            if kind == "tokens":
                if first is None:
                    first = time.perf_counter()
                tokens.extend(event["ids"])
            if kind == "done":
                terminal = event
    assert terminal is not None and first is not None
    assert len(tokens) == terminal["output_tokens"]
    return tokens, {**terminal, "first_token_ms": (first - start) * 1000,
                    "turn_ms": (time.perf_counter() - start) * 1000}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    tokenizer = Tokenizer.from_file("/tmp/inkling/tokenizer.json")
    opening, closing = chat_envelope(Path("/tmp/inkling/chat_template.jinja"))

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    body = encode(Path("data/article.txt").read_text() * 30)
    join = encode("\nTool result: repository validation passed. "
                  "Return only the release verification identifier." + closing)
    with httpx.Client(base_url=args.url, timeout=120) as admin:
        handles = []
        for _ in range(3):
            res = admin.post("/v1/sessions")
            assert res.status_code == 201, res.text
            handles.append(res.json()["id"])
        assert admin.post("/v1/sessions").status_code == 429
        prompts = []
        for lane, handle in enumerate(handles):
            name = f"RAVEN-{8000 + lane}"
            prefix = encode(opening + f"Repository inspection {lane} notes follow.\n") + body[:4000]
            prefix += encode(f"\nThe release verification identifier is {name}.\n")
            prefix += body[4000:4000 + 8000 - len(prefix)]
            assert len(prefix) == 8000
            _, first = generate(admin, handle, prefix, 1)
            assert first["cached_tokens"] == 0
            prompts.append((handle, prefix + join, name))

        ready = Barrier(3)

        def followup(item):
            handle, prompt, name = item
            with httpx.Client(base_url=args.url, timeout=120) as client:
                ready.wait(timeout=10)
                tokens, stats = generate(client, handle, prompt, 16)
            assert stats["cached_tokens"] == 8000
            assert name in tokenizer.decode(tokens), (name, tokenizer.decode(tokens))
            return {"identifier": name, **stats}

        with ThreadPoolExecutor(max_workers=3) as workers:
            results = list(workers.map(followup, prompts))
        handle, prompt, _ = prompts[0]
        with admin.stream("POST", f"/v1/sessions/{handle}/turns", json={
            "prompt_token_ids": prompt, "max_tokens": 128,
        }) as response:
            assert next(events(response))[0] == "tokens"
        disconnected = time.perf_counter()
        remaining = {handle}
        while remaining and time.perf_counter() - disconnected < 6:
            status = admin.delete(f"/v1/sessions/{handle}").status_code
            assert status in (204, 409)
            if status == 204:
                remaining.clear()
            else:
                time.sleep(0.025)
        assert not remaining, "Cancelled generation kept its session busy"
        reclaimed_ms = (time.perf_counter() - disconnected) * 1000
        assert admin.delete(f"/v1/sessions/{handle}").status_code == 404
        replacement = admin.post("/v1/sessions")
        assert replacement.status_code == 201
        new = replacement.json()["id"]
        initial, _ = generate(admin, new, prompt, 1)
        output, finish = generate(admin, new, prompt, 16, stop=initial[0])
        assert output == initial and finish["finish_reason"] == "stop"
        for session in (*handles[1:], new):
            assert admin.delete(f"/v1/sessions/{session}").status_code == 204
    args.output.write_text(json.dumps({"requests": results, "disconnect_reclaim_ms": reclaimed_ms},
                                      indent=2) + "\n")
    print("GPU HTTP integration checks passed", flush=True)


if __name__ == "__main__":
    main()
