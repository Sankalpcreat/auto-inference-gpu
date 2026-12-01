"""Test the loopback service protocol with a deterministic engine double."""

import asyncio
import json
import socket
import time
from concurrent.futures import CancelledError, ThreadPoolExecutor
from threading import Event, Thread
from types import SimpleNamespace

import httpx
import uvicorn
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient

from engine.agentic_http import NativeHTTP, VLLMHTTP
from engine.session_errors import SessionLimitError
from serve_agentic import TurnStream, make_app


class FakePool:
    max_context_tokens = 64

    def __init__(self):
        self.live = False
        self.pause = False
        self.entered = Event()
        self.prompts = []

    def open_session(self):
        if self.live:
            raise SessionLimitError("All resident session slots are in use")
        self.live = True
        return "opaque"

    def close_session(self, handle):
        if handle != "opaque" or not self.live:
            raise KeyError(handle)
        self.live = False

    def generate_turn(self, handle, prompt, count, *, on_tokens, stop_token_id, is_cancelled):
        if handle != "opaque" or not self.live:
            raise KeyError(handle)
        assert not is_cancelled()
        assert count == 4 and stop_token_id == 99
        self.prompts.append(tuple(prompt))
        on_tokens((57,))
        if self.pause:
            self.entered.set()
            deadline = time.monotonic() + 5
            while not is_cancelled():
                assert time.monotonic() < deadline, "Cancellation signal did not reach the producer"
                time.sleep(0.005)
            raise CancelledError()
        on_tokens((58, 99))
        return [57, 58, 99], 2


def read_events(response):
    assert response.headers["content-type"].startswith("text/event-stream")
    data = []
    for block in response.text.strip().split("\n\n"):
        event, body = block.splitlines()
        data.append((event.removeprefix("event: "), json.loads(body.removeprefix("data: "))))
    return data


async def check_idle_disconnect():
    disconnected = Event()
    transport = asyncio.Event()
    cleaned_up = asyncio.Event()

    async def idle():
        try:
            yield "event: tokens\ndata: {}\n\n"
            await asyncio.Event().wait()
        finally:
            cleaned_up.set()

    async def send(message):
        if message["type"] == "http.response.body":
            transport.set()

    async def receive():
        await transport.wait()
        return {"type": "http.disconnect"}

    response = TurnStream(idle(), disconnected)
    scope = {"type": "http", "asgi": {"spec_version": "2.4"}}
    await asyncio.wait_for(response(scope, receive, send), timeout=1)
    assert disconnected.is_set() and cleaned_up.is_set()


def check_loopback():
    pool = FakePool()
    app = make_app(pool)

    @app.get("/v1/models")
    async def models():
        return {"data": [{"id": "inkling-2-mini", "max_model_len": 64}]}

    @app.post("/v1/completions")
    async def completions(body: dict):
        assert body["model"] == "inkling-2-mini" and body["prompt"] == [1, 2, 3]
        assert body["return_token_ids"] and body["stop_token_ids"] == [99]
        assert body["stream_options"]["include_usage"]
        data = [
            {"choices": [{"token_ids": [57]}]},
            {"choices": [{"token_ids": [58], "finish_reason": "stop", "stop_reason": 99}]},
            {"choices": [], "usage": {"prompt_tokens_details": {"cached_tokens": 2}}},
        ]
        return StreamingResponse(iter([*(f"data: {json.dumps(item)}\n\n" for item in data),
                                       "data: [DONE]\n\n"]), media_type="text/event-stream")

    server = uvicorn.Server(uvicorn.Config(app, log_level="error"))
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        address = f"http://127.0.0.1:{listener.getsockname()[1]}"
        thread = Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 5
            while not server.started:
                assert thread.is_alive() and time.monotonic() < deadline
                time.sleep(0.01)

            async def check_client():
                adapter = NativeHTTP(SimpleNamespace(service_url=address), 64)
                handle = adapter.open()
                try:
                    ids, _, first, elapsed = await adapter.turn(handle, [1, 2, 3], 4, stop_token_id=99)
                    assert ids == [57, 58, 99] and 0 < first <= elapsed
                    assert handle.revision == 1 and handle.sent_tokens == 3
                    prompt = [1, 2, 3] + ids + [201, 202]
                    await adapter.turn(handle, prompt, 4, stop_token_id=99)
                    assert handle.revision == 2 and handle.sent_tokens == 2
                    assert pool.prompts[-1] == tuple(prompt)
                finally:
                    adapter.close(handle)
                    await adapter.shutdown()

                vllm = VLLMHTTP(SimpleNamespace(service_url=address, served_model="inkling-2-mini"), 64)
                try:
                    request = vllm.open()
                    ids, cached, first, elapsed = await vllm.turn(request, [1, 2, 3], 4, stop_token_id=99)
                    assert ids == [57, 58, 99] and cached == 2 and request.sent_tokens == 3
                    assert 0 < first <= elapsed
                finally:
                    await vllm.shutdown()

            asyncio.run(check_client())

            with httpx.Client(base_url=address, timeout=5) as client:
                url = "/v1/sessions/" + client.post("/v1/sessions").json()["id"]
                initial = {"prompt_token_ids": [1, 2, 3], "max_tokens": 4, "stop_token_id": 99}
                pool.pause = True
                with client.stream("POST", url + "/turns", json=initial) as response:
                    assert next(response.iter_lines()) == "event: tokens"
                deadline = time.monotonic() + 5
                state = client.get(url).json()
                while state["busy"] and time.monotonic() < deadline:
                    time.sleep(0.01)
                    state = client.get(url).json()
                assert state == {"revision": 0, "tokens": 0, "busy": False}
                assert client.delete(url).status_code == 204
        finally:
            server.should_exit = True
            thread.join(timeout=6)
            assert not thread.is_alive()


def main():
    pool = FakePool()
    with TestClient(make_app(pool)) as client:
        assert client.get("/health").json()["max_context_tokens"] == 64
        created = client.post("/v1/sessions")
        assert created.status_code == 201
        assert client.post("/v1/sessions").status_code == 429
        url = f"/v1/sessions/{created.json()['id']}"
        request = {"prompt_token_ids": [1, 2, 3], "max_tokens": 4, "stop_token_id": 99}
        assert read_events(client.post(url + "/turns", json=request)) == [
            ("tokens", {"ids": [57]}),
            ("tokens", {"ids": [58, 99]}),
            ("done", {"output_tokens": 3, "cached_tokens": 2, "finish_reason": "stop", "revision": 1}),
        ]
        assert client.get(url).json() == {"revision": 1, "tokens": 6, "busy": False}
        delta = {"append_token_ids": [201, 202], "max_tokens": 4, "stop_token_id": 99}
        assert client.post(url + "/turns", json=delta).status_code == 422
        assert client.post(url + "/turns", json=dict(delta, expected_revision=0)).status_code == 409
        delta["expected_revision"] = 1
        pool.pause = True
        with ThreadPoolExecutor(max_workers=1) as workers:
            pending = workers.submit(client.post, url + "/turns", json=delta)
            assert pool.entered.wait(timeout=5)
            assert client.get(url).json()["busy"]
            assert client.post(url + "/turns", json=delta).status_code == 409
            assert client.delete(url).status_code == 409
            assert client.post(url + "/cancel").status_code == 202
            assert read_events(pending.result(timeout=5))[-1] == (
                "done", {"finish_reason": "cancelled", "revision": 1},
            )
        assert client.get(url).json() == {"revision": 1, "tokens": 6, "busy": False}
        pool.pause = False
        assert read_events(client.post(url + "/turns", json=delta))[-1][1]["revision"] == 2
        assert pool.prompts == [(1, 2, 3), (1, 2, 3, 57, 58, 99, 201, 202), (1, 2, 3, 57, 58, 99, 201, 202)]
        assert client.post(url + "/turns", json=delta).status_code == 409
        assert client.post(url + "/turns", json=dict(request, max_tokens=63)).status_code == 422
        assert client.delete(url).status_code == 204
        assert client.delete(url).status_code == 404
        assert client.post(url + "/turns", json=request).status_code == 404
    asyncio.run(check_idle_disconnect())
    check_loopback()
    print("Session HTTP protocol checks passed")


if __name__ == "__main__":
    main()
