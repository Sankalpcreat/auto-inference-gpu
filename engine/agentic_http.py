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


@dataclass
class VLLMRequest:
    sent_tokens: int = 0


class VLLMHTTP:
    """Stream token IDs from the vLLM completions endpoint."""

    def __init__(self, args, max_context):
        self.model = args.served_model
        with httpx.Client(base_url=args.service_url, timeout=120) as admin:
            response = admin.get("/v1/models")
            response.raise_for_status()
            model = next((item for item in response.json()["data"] if item["id"] == self.model), None)
            if model is None:
                raise ValueError(f"vLLM is not serving {self.model}")
            limit = model.get("max_model_len")
            if limit is not None and limit < max_context:
                raise ValueError(f"The vLLM HTTP server needs at least {max_context} context tokens")
        self.client = httpx.AsyncClient(base_url=args.service_url, timeout=120)

    def open(self):
        return VLLMRequest()

    def close(self, _session):
        pass

    async def shutdown(self):
        await self.client.aclose()

    async def turn(self, session, prompt, count, *, stop_token_id=None):
        session.sent_tokens = len(prompt)
        request = {"model": self.model, "prompt": list(prompt), "max_tokens": count,
                   "stream": True, "stream_options": {"include_usage": True},
                   "temperature": 0, "ignore_eos": True, "return_token_ids": True,
                   "add_special_tokens": False}
        if stop_token_id is not None:
            request["stop_token_ids"] = [stop_token_id]
        start = time.perf_counter()
        first = None
        cached = None
        ids = []
        finish_reason = None
        done = False
        async with self.client.stream("POST", "/v1/completions", json=request) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line.startswith("data: "):
                    continue
                payload = line.removeprefix("data: ")
                if payload == "[DONE]":
                    done = True
                    break
                event = json.loads(payload)
                if event.get("error"):
                    raise RuntimeError(str(event["error"]))
                for choice in event["choices"]:
                    ids.extend(choice.get("token_ids") or ())
                    finish_reason = choice.get("finish_reason") or finish_reason
                    if (stop_token_id is not None and choice.get("stop_reason") == stop_token_id
                            and (not ids or ids[-1] != stop_token_id)):
                        ids.append(stop_token_id)
                    if ids and first is None:
                        first = time.perf_counter()
                usage = event.get("usage") or {}
                details = usage.get("prompt_tokens_details") or {}
                if details.get("cached_tokens") is not None:
                    cached = details["cached_tokens"]
        if first is None or not done or finish_reason is None:
            raise RuntimeError("vLLM HTTP did not finish with generated token IDs")
        return ids, cached, first - start, time.perf_counter() - start
