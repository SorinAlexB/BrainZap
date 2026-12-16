"""Server-side pieces of a full-stack AI app: Server-Sent Events encoding and parsing,
a cancellable token stream, and a per-user token-bucket rate limiter.

The format follows the HTML Living Standard's definition of `text/event-stream`.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Callable, Iterable, Iterator


# ---------------------------------------------------------------- SSE wire format
def sse_encode(data: str, event: str | None = None, event_id: str | None = None) -> str:
    """One Server-Sent Event. Each line of `data` gets its own `data:` field, and a
    blank line ends the event."""
    lines = []
    if event_id is not None:
        lines.append(f"id: {event_id}")
    if event is not None:
        lines.append(f"event: {event}")
    lines += [f"data: {line}" for line in data.split("\n")]
    return "\n".join(lines) + "\n\n"


@dataclass
class SSEParser:
    """Incremental parser: feed it network chunks of any size, get whole events back.

    A chunk can end in the middle of a line or of an event, so text is buffered until
    a blank line completes the event.
    """
    buffer: str = ""
    last_event_id: str | None = None

    def feed(self, chunk: str) -> list[dict]:
        self.buffer += chunk.replace("\r\n", "\n")
        events = []
        while "\n\n" in self.buffer:
            raw, self.buffer = self.buffer.split("\n\n", 1)
            ev: dict = {"event": "message", "data": []}
            for line in raw.split("\n"):
                if not line or line.startswith(":"):      # comments keep the connection alive
                    continue
                name, _, value = line.partition(":")
                value = value[1:] if value.startswith(" ") else value
                if name == "data":
                    ev["data"].append(value)
                elif name == "event":
                    ev["event"] = value
                elif name == "id":
                    ev["id"] = self.last_event_id = value
            if ev["data"]:
                ev["data"] = "\n".join(ev["data"])
                events.append(ev)
        return events


# ---------------------------------------------------------------- streaming an answer
def fake_llm_tokens(text: str) -> Iterator[str]:
    """A deterministic stand-in for a streaming model: yields the answer word by word."""
    words = text.split(" ")
    for i, w in enumerate(words):
        yield w if i == 0 else " " + w


@dataclass
class StreamResult:
    events: list[str] = field(default_factory=list)
    tokens_generated: int = 0
    cancelled: bool = False


def stream_answer(tokens: Iterable[str], is_disconnected: Callable[[], bool]) -> StreamResult:
    """Relay model tokens as SSE events and stop generating as soon as the client is
    gone, so an abandoned request stops costing tokens. Ends with a `done` event that
    carries usage, which the UI uses to show cost and to re-enable the input box."""
    res = StreamResult()
    for i, tok in enumerate(tokens):
        if is_disconnected():
            res.cancelled = True
            break
        res.tokens_generated += 1
        res.events.append(sse_encode(json.dumps({"delta": tok}), event="token", event_id=str(i)))
    if not res.cancelled:
        res.events.append(sse_encode(json.dumps({"output_tokens": res.tokens_generated}), event="done"))
    return res


# ---------------------------------------------------------------- abuse and cost control
@dataclass
class TokenBucket:
    """Per-user rate limit: each user's bucket holds up to `capacity` requests and
    refills at `rate` requests per second."""
    capacity: float
    rate: float
    state: dict[str, tuple[float, float]] = field(default_factory=dict)   # user -> (tokens, last time)

    def allow(self, user: str, now: float, cost: float = 1.0) -> bool:
        tokens, last = self.state.get(user, (self.capacity, now))
        tokens = min(self.capacity, tokens + (now - last) * self.rate)
        if tokens >= cost:
            self.state[user] = (tokens - cost, now)
            return True
        self.state[user] = (tokens, now)
        return False
