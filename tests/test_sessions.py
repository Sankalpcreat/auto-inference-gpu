"""GPU integration check. Run from the repo with PYTHONPATH=. python tests/test_sessions.py."""

import json
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer

from engine import infer


def timed_turn(state, prompt, count):
    streamed = []
    torch.cuda.synchronize()
    start = time.perf_counter()
    output, reused = infer.generate_turn(state, prompt, count, on_tokens=streamed.extend)
    torch.cuda.synchronize()
    assert streamed == output
    return output, reused, round(1000 * (time.perf_counter() - start), 2)


def main():
    tokenizer = Tokenizer.from_file("/tmp/inkling/tokenizer.json")
    body = (Path("data/article.txt").read_text() + "\n") * 12
    source = tokenizer.encode(body, add_special_tokens=False).ids
    state = infer.load()

    prompt = source[:1000]
    response, reused, _ = timed_turn(state, prompt, 9)
    assert reused == 0 and len(response) == 9
    for target, count in ((1501, 1), (4203, 7), (4293, 9)):
        previous = prompt + response
        prompt = previous + source[:target - len(previous)]
        response, reused, elapsed = timed_turn(state, prompt, count)
        assert reused == len(previous) - 1 and len(response) == count
        print(json.dumps(dict(tokens=len(prompt), reused=reused, turn_ms=elapsed)), flush=True)

    # Changing a token in the committed prefix must force a clean replay.
    edited = prompt.copy()
    edited[0] = source[1] if source[1] != edited[0] else source[2]
    assert edited[0] != prompt[0]
    edited_output, reused, _ = timed_turn(state, edited, 2)
    assert reused == 0
    infer.reset_session(state)
    clean_output, reused, _ = timed_turn(state, edited, 2)
    assert reused == 0 and clean_output == edited_output
    print("Session integration checks passed", flush=True)


if __name__ == "__main__":
    main()
