"""Solutions to the exercises of chapter 13.22."""
from __future__ import annotations

import json
from dataclasses import dataclass, field

from ai_streaming import sse_encode


def keepalive() -> str:
    """A comment line: ignored by parsers, but keeps proxies from closing an idle stream."""
    return ": keep-alive\n\n"


def resume_events(answer_tokens: list[str], last_event_id: str | None) -> list[str]:
    """Events to send to a client that reconnected with a Last-Event-ID header:
    everything after that id (or everything, if it sent none), then `done`."""
    start = 0 if last_event_id is None else int(last_event_id) + 1
    if not 0 <= start <= len(answer_tokens):
        raise ValueError("unknown Last-Event-ID")
    events = [sse_encode(json.dumps({"delta": t}), event="token", event_id=str(i))
              for i, t in enumerate(answer_tokens) if i >= start]
    return events + [sse_encode(json.dumps({"output_tokens": len(answer_tokens)}), event="done")]


@dataclass
class DailyBudget:
    """A per-user cap on model tokens per calendar day. Check before calling the model
    with an estimate, record the real usage after."""
    limit: int
    used: dict[tuple[str, str], int] = field(default_factory=dict)

    def can_spend(self, user: str, day: str, estimate: int) -> bool:
        return self.used.get((user, day), 0) + estimate <= self.limit

    def record(self, user: str, day: str, tokens: int) -> None:
        self.used[(user, day)] = self.used.get((user, day), 0) + tokens


def coalesce(arrivals: list[tuple[float, str]], frame_ms: float = 50) -> list[str]:
    """Group tokens that arrive within the same `frame_ms` window into one UI update,
    so a fast stream does not trigger a re-render per token. `arrivals` are
    (time in ms, token) pairs in time order."""
    frames: list[str] = []
    current_window = None
    for t, tok in arrivals:
        window = int(t // frame_ms)
        if window != current_window:
            frames.append(tok)
            current_window = window
        else:
            frames[-1] += tok
    return frames
