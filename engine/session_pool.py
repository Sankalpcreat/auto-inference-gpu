"""Serve isolated conversations on one loaded model with bounded residency."""

from collections import deque
from concurrent.futures import CancelledError
from threading import Condition
from uuid import uuid4

import torch

from engine import infer
from engine.model_v0 import VOCAB
from engine.session_errors import SessionBusyError, SessionLimitError
from engine.spec import Spec


class SessionPool:
    """Alternate chunks and decode steps across isolated GPU conversations."""

    def __init__(self, *, max_sessions, max_context_tokens, max_graphs_per_session=4):
        if min(max_sessions, max_context_tokens, max_graphs_per_session) < 1:
            raise ValueError("Session, context and graph limits must all be positive")
        self.max_sessions = max_sessions
        self.max_context_tokens = max_context_tokens
        self.max_graphs_per_session = max_graphs_per_session
        self._ready = Condition()
        self._sessions = {}
        self._active = set()
        self._turn_order = deque()
        self._base = infer.load()["s"]
        self._stream = torch.cuda.Stream(device=self._base.m.dev)
        self._stream.wait_stream(torch.cuda.current_stream(device=self._base.m.dev))

    def open_session(self):
        """Allocate a resident slot and return its opaque handle."""
        with self._ready, torch.cuda.stream(self._stream):
            if len(self._sessions) >= self.max_sessions:
                raise SessionLimitError("All resident session slots are in use")
            model = self._base.m.fork_session()
            drafter = self._base.d.fork_session(model)
            spec = Spec(model, drafter, max_graphs=self.max_graphs_per_session)
            handle = uuid4().hex
            self._sessions[handle] = spec
            return handle

    def close_session(self, handle):
        """Release the conversation's KV caches, convolution histories and graphs."""
        with self._ready:
            if handle in self._active:
                raise SessionBusyError("That conversation has a turn in flight")
            del self._sessions[handle]

    def generate_turn(self, handle, prompt_ids, max_tokens, *, on_tokens=None, stop_token_id=None,
                      is_cancelled=None):
        """Generate a bounded turn. The callback runs outside the scheduler lock."""
        if type(max_tokens) is not int or max_tokens < 1:
            raise ValueError("max_tokens must be a positive integer")
        prompt = tuple(prompt_ids)
        if not 0 < len(prompt) <= self.max_context_tokens - max_tokens:
            raise ValueError("Prompt and output must fit within the session context limit")
        if any(type(token) is not int or not 0 <= token < VOCAB for token in prompt):
            raise ValueError("Prompt contains an invalid token ID")
        if stop_token_id is not None and (type(stop_token_id) is not int or not 0 <= stop_token_id < VOCAB):
            raise ValueError("Invalid stop token ID")
        with self._ready:
            spec = self._sessions[handle]
            if handle in self._active:
                raise SessionBusyError("That conversation has a turn in flight")
            steps = spec.turn_steps(prompt, max_tokens, infer.K, stop_token_id=stop_token_id)
            self._active.add(handle)
            self._turn_order.append(handle)
        try:
            while True:
                with self._ready:
                    self._ready.wait_for(lambda: self._turn_order[0] == handle)
                    if is_cancelled is not None and is_cancelled():
                        raise CancelledError("Turn cancelled")
                    with torch.cuda.stream(self._stream):
                        try:
                            emitted = next(steps)
                        except StopIteration as done:
                            return done.value
                    self._turn_order.popleft()
                    deliver = bool(emitted) and on_tokens is not None
                    if not deliver:
                        self._turn_order.append(handle)
                    self._ready.notify_all()
                if deliver:
                    on_tokens(emitted)
                    with self._ready:
                        self._turn_order.append(handle)
                        self._ready.notify_all()
        finally:
            with self._ready:
                steps.close()
                if handle in self._turn_order:
                    self._turn_order.remove(handle)
                self._active.remove(handle)
                self._ready.notify_all()
