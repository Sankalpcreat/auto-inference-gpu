"""Local streaming HTTP service for tokenized Inkling tool conversations."""

import argparse
import asyncio
import json
import logging
from concurrent.futures import CancelledError, TimeoutError
from threading import Event

import anyio
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, Field, StrictInt

from engine.session_errors import SessionBusyError, SessionLimitError

logger = logging.getLogger(__name__)


class Turn(BaseModel):
    prompt_token_ids: list[StrictInt] = Field(min_length=1)
    max_tokens: StrictInt = Field(gt=0)
    stop_token_id: StrictInt | None = None


class TurnStream(StreamingResponse):
    """Observe disconnects even while the producer waits for its next GPU step."""

    def __init__(self, content, disconnected):
        super().__init__(content, media_type="text/event-stream",
                         headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
        self.disconnected = disconnected

    async def __call__(self, scope, receive, send):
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


def make_app(pool):
    app = FastAPI(title="Native Inkling session server")
    producers = set()

    @app.get("/health")
    async def health():
        return {"status": "ready", "max_context_tokens": pool.max_context_tokens}

    @app.post("/v1/sessions", status_code=201)
    def open_session():
        try:
            return {"id": pool.open_session()}
        except SessionLimitError as exc:
            raise HTTPException(429, str(exc)) from exc

    @app.delete("/v1/sessions/{session_id}", status_code=204, response_class=Response)
    def close_session(session_id: str):
        try:
            pool.close_session(session_id)
        except KeyError as exc:
            raise HTTPException(404, "Unknown session") from exc
        except SessionBusyError as exc:
            raise HTTPException(409, str(exc)) from exc
        return Response(status_code=204)

    @app.post("/v1/sessions/{session_id}/turns")
    async def stream_turn(session_id: str, request: Turn):
        if len(request.prompt_token_ids) + request.max_tokens > pool.max_context_tokens:
            raise HTTPException(422, "Prompt and output must fit within the session context limit")
        disconnected = Event()

        async def stream():
            loop = asyncio.get_running_loop()
            events = asyncio.Queue(maxsize=8)

            def send(kind, body):
                if disconnected.is_set():
                    raise CancelledError
                pending = asyncio.run_coroutine_threadsafe(events.put((kind, body)), loop)
                while not disconnected.is_set():
                    try:
                        pending.result(timeout=0.1)
                        return
                    except TimeoutError:
                        continue
                pending.cancel()
                raise CancelledError

            def produce():
                try:
                    try:
                        ids, cached = pool.generate_turn(
                            session_id, request.prompt_token_ids, request.max_tokens,
                            stop_token_id=request.stop_token_id, is_cancelled=disconnected.is_set,
                            on_tokens=lambda tokens: send("tokens", {"ids": tokens}),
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
                        send("done", {"output_tokens": len(ids), "cached_tokens": cached, "finish_reason": reason})
                except CancelledError:
                    pass

            task = asyncio.create_task(asyncio.to_thread(produce))
            producers.add(task)
            task.add_done_callback(producers.discard)
            try:
                while True:
                    kind, body = await events.get()
                    yield f"event: {kind}\ndata: {json.dumps(body)}\n\n"
                    if kind in {"done", "error"}:
                        break
            finally:
                disconnected.set()

        return TurnStream(stream(), disconnected)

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
