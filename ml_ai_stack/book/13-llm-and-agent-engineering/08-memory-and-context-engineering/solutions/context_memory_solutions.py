"""Reference solutions for the chapter 13.8 exercises.

Exercise 1 (written part). 12 tools of 150 tokens are 1,800 tokens, so with a 200-token system prompt the
fixed part is 2,000 and 4,096 - 500 - 2,000 = 1,596 tokens remain for the conversation: less than 40% of
the window. The biggest saving is to send only the tools relevant to the current step (for example choose
a few tools by retrieval over their descriptions) and to shorten descriptions; both cut a cost paid on
every call.

Exercise 2 (written part). If the pinned turns alone exceed the budget there is no valid answer: either
raise an error (a configuration problem) or pin fewer turns. Silently returning an over-budget context is
the one wrong choice, because the provider would reject the request or truncate it somewhere unplanned.

Exercise 3 (written part). The two sentences have the same slot only by the pattern, but they are about
different days: the second one describes the past and does not replace the first. Deciding whether a new
statement updates or merely mentions a fact takes understanding, so real systems ask a model to judge it.

Exercise 5 (written part). The agent needs a tool to read a stored observation by handle (and start and
length); without it, compaction deletes information the model may still need. Keep the placeholder short
but informative (the tool and the size), and keep recent observations whole.
"""
from __future__ import annotations

import json
import math

from context_memory import ArtifactStore, MemoryItem, Message, Turn, count_tokens, fact_slot


# Exercise 1 -------------------------------------------------------------------

def fixed_tokens(system_prompt: str, tool_specs: list[dict]) -> int:
    return count_tokens(system_prompt) + sum(count_tokens(json.dumps(s)) for s in tool_specs)


# Exercise 2 -------------------------------------------------------------------

def pinned_window(turns: list[Turn], budget_tokens: int, pinned: int) -> list[Turn]:
    """The first `pinned` turns, then the newest of the rest that fit in what remains."""
    head = turns[:pinned]
    used = sum(t.tokens for t in head)
    if used > budget_tokens:
        raise ValueError("the pinned turns alone exceed the budget")
    tail: list[Turn] = []
    for turn in reversed(turns[pinned:]):
        if used + turn.tokens > budget_tokens:
            break
        tail.append(turn)
        used += turn.tokens
    return head + tail[::-1]


# Exercise 3 -------------------------------------------------------------------

def latest_per_slot(items: list[MemoryItem]) -> list[MemoryItem]:
    newest: dict[str, MemoryItem] = {}
    for item in sorted(items, key=lambda i: i.step):
        newest[fact_slot(item.text)] = item
    return sorted(newest.values(), key=lambda i: i.step)


# Exercise 4 -------------------------------------------------------------------

def half_life(decay: float) -> float:
    """The age at which decay ** age equals 0.5."""
    if not 0 < decay < 1:
        raise ValueError("decay must be strictly between 0 and 1")
    return math.log(0.5) / math.log(decay)


def decay_for_half_life(turns: float) -> float:
    return 0.5 ** (1 / turns)


# Exercise 5 -------------------------------------------------------------------

def compact_transcript(messages: list[Message], keep_last: int, store: ArtifactStore) -> list[Message]:
    """Replace all but the last `keep_last` observation messages with a placeholder and a handle."""
    obs_positions = [i for i, m in enumerate(messages) if m["content"].startswith("Observation: ")]
    to_compact = set(obs_positions[:max(0, len(obs_positions) - keep_last)])
    out: list[Message] = []
    for i, m in enumerate(messages):
        if i in to_compact:
            text = m["content"].removeprefix("Observation: ")
            handle = store.put(text)
            out.append({"role": m["role"],
                        "content": f"Observation: [{len(text)} characters stored as {handle}]"})
        else:
            out.append(m)
    return out
