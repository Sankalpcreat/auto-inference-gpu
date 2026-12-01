"""Token-stream client for the native session service."""

import json
import time
from dataclasses import dataclass

import httpx


@dataclass
class ClientSession:
    handle: str
    revision: int = 0
    tokens: tuple[int, ...] = ()
    sent_tokens: int = 0


class NativeHTTP:
    def __init__(self, args, max_context):
        self.admin = httpx.Client(base_url=args.service_url, timeout=120)
        try:
            health = self.admin.get("/health")
            health.raise_for_status()
            if health.json()["max_context_tokens"] < max_context:
                raise ValueError(f"The native HTTP server needs at least {max_context} context tokens")
        except BaseException:
            self.admin.close()
            raise
        self.client = httpx.AsyncClient(base_url=args.service_url, timeout=120)

    def open(self):
        response = self.admin.post("/v1/sessions")
        response.raise_for_status()
        data = response.json()
        return ClientSession(data["id"], data["revision"])

    def close(self, session):
        self.admin.delete(f"/v1/sessions/{session.handle}").raise_for_status()

    async def shutdown(self):
        try:
            await self.client.aclose()
        finally:
            self.admin.close()

    async def turn(self, session, prompt, count, *, stop_token_id=None):
        prompt = tuple(prompt)
        if session.tokens and len(prompt) > len(session.tokens) and prompt[:len(session.tokens)] == session.tokens:
            key, payload = "append_token_ids", prompt[len(session.tokens):]
        else:
            key, payload = "prompt_token_ids", prompt
        session.sent_tokens = len(payload)
        request = {key: payload, "expected_revision": session.revision,
                   "max_tokens": count, "stop_token_id": stop_token_id}
        start = time.perf_counter()
        first = None
        ids = []
        terminal = None
        kind = None
        async with self.client.stream("POST", f"/v1/sessions/{session.handle}/turns", json=request) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if line.startswith("event: "):
                    kind = line.removeprefix("event: ")
                elif line.startswith("data: "):
                    value = json.loads(line.removeprefix("data: "))
                    if kind == "tokens":
                        if first is None:
                            first = time.perf_counter()
                        ids.extend(value["ids"])
                    elif kind == "error":
                        raise RuntimeError(value["message"])
                    elif kind == "done":
                        terminal = value
        if (first is None or terminal is None or terminal.get("output_tokens") != len(ids)
                or terminal["revision"] != session.revision + 1):
            raise RuntimeError("The HTTP turn did not finish with a committed response")
        session.revision = terminal["revision"]
        session.tokens = prompt + tuple(ids)
        return ids, terminal["cached_tokens"], first - start, time.perf_counter() - start
