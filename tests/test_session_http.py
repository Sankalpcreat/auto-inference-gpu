"""Test the loopback service protocol with a deterministic engine double."""

import asyncio
import json
from threading import Event

from fastapi.testclient import TestClient

from engine.session_errors import SessionLimitError
from serve_agentic import TurnStream, make_app


class FakePool:
    max_context_tokens = 64

    def __init__(self):
        self.live = False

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
        assert prompt == [1, 2, 3] and count == 4 and stop_token_id == 99
        on_tokens((57,))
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


def main():
    with TestClient(make_app(FakePool())) as client:
        assert client.get("/health").json()["max_context_tokens"] == 64
        created = client.post("/v1/sessions")
        assert created.status_code == 201
        assert client.post("/v1/sessions").status_code == 429
        url = f"/v1/sessions/{created.json()['id']}"
        request = {"prompt_token_ids": [1, 2, 3], "max_tokens": 4, "stop_token_id": 99}
        assert read_events(client.post(url + "/turns", json=request)) == [
            ("tokens", {"ids": [57]}),
            ("tokens", {"ids": [58, 99]}),
            ("done", {"output_tokens": 3, "cached_tokens": 2, "finish_reason": "stop"}),
        ]
        assert client.post(url + "/turns", json=dict(request, max_tokens=63)).status_code == 422
        assert client.delete(url).status_code == 204
        assert client.delete(url).status_code == 404
        assert read_events(client.post(url + "/turns", json=request))[0][0] == "error"
    asyncio.run(check_idle_disconnect())
    print("Session HTTP protocol checks passed")


if __name__ == "__main__":
    main()
