"""Local streaming HTTP service for tokenized Inkling tool conversations."""

import argparse
import asyncio
import json
import logging
from concurrent.futures import CancelledError, TimeoutError
from dataclasses import dataclass, field
from threading import Event

import anyio
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, Field, StrictInt, model_validator

from engine.session_errors import SessionBusyError, SessionLimitError

logger = logging.getLogger(__name__)


class Turn(BaseModel):
    prompt_token_ids: list[StrictInt] | None = Field(default=None, min_length=1)
    append_token_ids: list[StrictInt] | None = Field(default=None, min_length=1)
    expected_revision: StrictInt | None = Field(default=None, ge=0)
    max_tokens: StrictInt = Field(gt=0)
    stop_token_id: StrictInt | None = None

    @model_validator(mode="after")
    def validate_input(self):
        if (self.prompt_token_ids is None) == (self.append_token_ids is None):
            raise ValueError("Supply either prompt_token_ids or append_token_ids")
        if self.append_token_ids is not None and self.expected_revision is None:
            raise ValueError("Append requests require expected_revision")
        return self


@dataclass
class TurnLease:
    disconnected: Event = field(default_factory=Event)
    cancelled: Event = field(default_factory=Event)
    producer: asyncio.Task | None = None
    stream_closed: bool = False
    terminal: bool = False

    def should_stop(self):
        return self.disconnected.is_set() or self.cancelled.is_set()


@dataclass
class Session:
    tokens: tuple[int, ...] = ()
    revision: int = 0
    lease: TurnLease | None = None
    closing: bool = False


class TurnStream(StreamingResponse):
    """Observe disconnects even while the producer waits for its next GPU step."""

    def __init__(self, content, disconnected, on_close=None):
        super().__init__(content, media_type="text/event-stream",
                         headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
        self.disconnected = disconnected
        self.on_close = on_close

    async def __call__(self, scope, receive, send):
        try:
            async with anyio.create_task_group() as tasks:
                async def emit():
                    try:
                        await self.stream_response(send)
                    except OSError:
                        self.disconnected.set()
                    finally:
                        tasks.cancel_scope.cancel()

                async def watch():
                    await self.listen_for_disconnect(receive)
                    self.disconnected.set()
                    tasks.cancel_scope.cancel()

                tasks.start_soon(emit)
                tasks.start_soon(watch)
        finally:
            self.disconnected.set()
            if self.on_close is not None:
                self.on_close()


def make_app(pool):
    app = FastAPI(title="Native Inkling session server")
    sessions = {}

    def get_session(session_id):
        session = sessions.get(session_id)
        if session is None:
            raise HTTPException(404, "Unknown session")
        if session.closing:
            raise HTTPException(409, "Session is closing")
        return session

    @app.get("/health")
    async def health():
        return {"status": "ready", "max_context_tokens": pool.max_context_tokens}

    @app.post("/v1/sessions", status_code=201)
    async def open_session():
        try:
            handle = await asyncio.to_thread(pool.open_session)
        except SessionLimitError as exc:
            raise HTTPException(429, str(exc)) from exc
        sessions[handle] = Session()
        return {"id": handle, "revision": 0}

    @app.get("/v1/sessions/{session_id}")
    async def session_state(session_id: str):
        session = get_session(session_id)
        return {"revision": session.revision, "tokens": len(session.tokens),
                "busy": session.lease is not None}

    @app.post("/v1/sessions/{session_id}/cancel", status_code=202)
    async def cancel_turn(session_id: str):
        session = get_session(session_id)
        if session.lease is None or session.lease.terminal:
            raise HTTPException(409, "No active turn")
        session.lease.cancelled.set()
        return {"revision": session.revision}

    @app.delete("/v1/sessions/{session_id}", status_code=204, response_class=Response)
    async def close_session(session_id: str):
        session = get_session(session_id)
        if session.lease is not None:
            raise HTTPException(409, "Session has an active turn")
        session.closing = True
        try:
            await asyncio.to_thread(pool.close_session, session_id)
        except KeyError as exc:
            del sessions[session_id]
            raise HTTPException(404, "Unknown session") from exc
        except SessionBusyError as exc:
            session.closing = False
            raise HTTPException(409, str(exc)) from exc
        except BaseException:
            session.closing = False
            raise
        del sessions[session_id]
        return Response(status_code=204)

    @app.post("/v1/sessions/{session_id}/turns")
    async def stream_turn(session_id: str, request: Turn):
        session = get_session(session_id)
        if session.lease is not None:
            raise HTTPException(409, "Session has an active turn")
        if request.expected_revision is not None and request.expected_revision != session.revision:
            raise HTTPException(409, {"message": "Stale session revision", "revision": session.revision})
        if request.append_token_ids is not None:
            prompt = session.tokens + tuple(request.append_token_ids)
        else:
            prompt = tuple(request.prompt_token_ids)
        if len(prompt) + request.max_tokens > pool.max_context_tokens:
            raise HTTPException(422, "Prompt and output must fit within the session context limit")
        lease = TurnLease()
        session.lease = lease

        def release():
            if (session.lease is lease and lease.stream_closed
                    and (lease.producer is None or lease.producer.done())):
                session.lease = None

        def close_stream():
            lease.stream_closed = True
            release()

        async def stream():
            loop = asyncio.get_running_loop()
            events = asyncio.Queue(maxsize=8)

            def send(kind, body):
                if lease.disconnected.is_set():
                    raise CancelledError
                pending = asyncio.run_coroutine_threadsafe(events.put((kind, body)), loop)
                while not lease.disconnected.is_set():
                    try:
                        pending.result(timeout=0.1)
                        return
                    except TimeoutError:
                        continue
                pending.cancel()
                raise CancelledError

            def send_tokens(tokens):
                if lease.should_stop():
                    raise CancelledError
                send("tokens", {"ids": tokens})

            def produce():
                try:
                    try:
                        ids, cached = pool.generate_turn(
                            session_id, prompt, request.max_tokens,
                            stop_token_id=request.stop_token_id, is_cancelled=lease.should_stop,
                            on_tokens=send_tokens,
                        )
                    except KeyError:
                        send("error", {"status": 404, "message": "Unknown session"})
                    except SessionBusyError as exc:
                        send("error", {"status": 409, "message": str(exc)})
                    except ValueError as exc:
                        send("error", {"status": 422, "message": str(exc)})
                    except CancelledError:
                        raise
                    except Exception:
                        logger.exception("Generation failed")
                        send("error", {"status": 500, "message": "Generation failed"})
                    else:
                        reason = "stop" if ids[-1] == request.stop_token_id else "length"
                        send("complete", (ids, cached, reason))
                except CancelledError:
                    if not lease.disconnected.is_set():
                        send("cancelled", None)

            lease.producer = asyncio.create_task(asyncio.to_thread(produce))
            lease.producer.add_done_callback(lambda _: release())
            while True:
                kind, body = await events.get()
                if kind in {"complete", "cancelled", "error"}:
                    await asyncio.shield(lease.producer)
                if kind in {"complete", "cancelled"}:
                    if kind == "cancelled" or lease.should_stop():
                        body = {"finish_reason": "cancelled", "revision": session.revision}
                    else:
                        ids, cached, reason = body
                        session.tokens = prompt + tuple(ids)
                        session.revision += 1
                        body = {"output_tokens": len(ids), "cached_tokens": cached,
                                "finish_reason": reason, "revision": session.revision}
                    kind = "done"
                if kind in {"done", "error"}:
                    lease.terminal = True
                yield f"event: {kind}\ndata: {json.dumps(body)}\n\n"
                if kind in {"done", "error"}:
                    break

        return TurnStream(stream(), lease.disconnected, close_stream)

    return app


if __name__ == "__main__":
    import uvicorn
    from engine.session_pool import SessionPool

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-sessions", type=int, default=3)
    parser.add_argument("--max-context-tokens", type=int, default=8192)
    args = parser.parse_args()
    service = make_app(SessionPool(max_sessions=args.max_sessions, max_context_tokens=args.max_context_tokens))
    uvicorn.run(service, host="127.0.0.1", port=args.port)
