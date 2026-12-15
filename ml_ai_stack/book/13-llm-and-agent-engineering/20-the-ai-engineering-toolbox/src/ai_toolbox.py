"""A provider-agnostic layer for LLM apps: message formats, fake providers, a router
with fallback, cost accounting, and a swappable vector-store interface.

Everything here runs offline. The providers are deterministic fakes that stand in for
hosted model APIs, so the routing and cost logic can be tested without a network.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import sqrt
from typing import Callable, Protocol

Message = dict  # {"role": "system" | "user" | "assistant", "content": str}


# ---------------------------------------------------------------- message formats
def to_system_field_format(messages: list[Message]) -> dict:
    """Format used by APIs that take the system prompt as a separate top-level field
    (Anthropic's Messages API works this way). Consecutive turns of the same role
    are merged, because such APIs expect user and assistant turns to alternate."""
    system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
    turns: list[Message] = []
    for m in messages:
        if m["role"] == "system":
            continue
        if turns and turns[-1]["role"] == m["role"]:
            turns[-1] = {"role": m["role"], "content": turns[-1]["content"] + "\n\n" + m["content"]}
        else:
            turns.append({"role": m["role"], "content": m["content"]})
    if not turns or turns[0]["role"] != "user":
        raise ValueError("the first non-system turn must come from the user")
    out: dict = {"messages": turns}
    if system:
        out["system"] = system
    return out


def to_chat_completions_format(messages: list[Message]) -> dict:
    """Format used by OpenAI-compatible Chat Completions APIs: the system prompt is
    simply the first message in the list. Many servers and routers accept it."""
    for m in messages:
        if m["role"] not in ("system", "user", "assistant"):
            raise ValueError(f"unknown role {m['role']!r}")
    return {"messages": [dict(m) for m in messages]}


def estimate_tokens(text: str) -> int:
    """Rough token count for English text: about 4 characters per token.
    Real tokenizers differ by model; use the provider's counter for billing."""
    return max(1, round(len(text) / 4)) if text else 0


# ---------------------------------------------------------------- providers
class ProviderError(RuntimeError):
    """A provider failed: rate limit, timeout or server error."""


@dataclass
class FakeProvider:
    """A deterministic stand-in for a hosted model API.

    price_in / price_out are US dollars per million tokens. `fails_on` lists the call
    numbers (1-based) that raise ProviderError, to simulate outages and rate limits.
    """
    name: str
    price_in: float
    price_out: float
    quality: float              # your own eval score for this model, 0..1
    context_window: int
    latency_ms: int
    fails_on: set[int] = field(default_factory=set)
    calls: int = 0

    def complete(self, messages: list[Message], max_tokens: int = 100) -> dict:
        self.calls += 1
        if self.calls in self.fails_on:
            raise ProviderError(f"{self.name}: 429 rate limited")
        prompt = " ".join(m["content"] for m in messages)
        tokens_in = estimate_tokens(prompt)
        if tokens_in > self.context_window:
            raise ProviderError(f"{self.name}: prompt of {tokens_in} tokens exceeds the context window")
        text = f"[{self.name}] answer to: {messages[-1]['content'][:40]}"
        return {"text": text, "tokens_in": tokens_in, "tokens_out": min(max_tokens, estimate_tokens(text)),
                "latency_ms": self.latency_ms}


def cost_usd(tokens_in: int, tokens_out: int, price_in: float, price_out: float) -> float:
    """Cost of one call, with prices in dollars per million tokens."""
    return (tokens_in * price_in + tokens_out * price_out) / 1_000_000


# ---------------------------------------------------------------- routing
@dataclass
class Router:
    """Sends each request to the cheapest provider that is good enough, and falls back
    to the next candidate when a provider fails. Keeps a trace of every attempt."""
    providers: list[FakeProvider]
    min_quality: float = 0.0
    trace: list[tuple[str, str]] = field(default_factory=list)

    def candidates(self, tokens_in: int) -> list[FakeProvider]:
        ok = [p for p in self.providers if p.quality >= self.min_quality and p.context_window >= tokens_in]
        return sorted(ok, key=lambda p: (p.price_in + p.price_out, -p.quality))

    def complete(self, messages: list[Message], max_tokens: int = 100) -> dict:
        tokens_in = estimate_tokens(" ".join(m["content"] for m in messages))
        cands = self.candidates(tokens_in)
        if not cands:
            raise ProviderError("no provider meets the quality and context requirements")
        for p in cands:
            try:
                out = p.complete(messages, max_tokens)
            except ProviderError as e:
                self.trace.append((p.name, f"failed: {e}"))
                continue
            self.trace.append((p.name, "ok"))
            out["provider"] = p.name
            out["cost_usd"] = cost_usd(out["tokens_in"], out["tokens_out"], p.price_in, p.price_out)
            return out
        raise ProviderError("every candidate provider failed")


# ---------------------------------------------------------------- vector stores
class VectorStore(Protocol):
    """The small interface an app should depend on, whatever database sits behind it."""
    def upsert(self, doc_id: str, vector: list[float], metadata: dict) -> None: ...
    def query(self, vector: list[float], k: int, where: dict | None = None) -> list[tuple[str, float]]: ...


def cosine(a: list[float], b: list[float]) -> float:
    na, nb = sqrt(sum(x * x for x in a)), sqrt(sum(x * x for x in b))
    if na == 0 or nb == 0:
        return 0.0
    return sum(x * y for x, y in zip(a, b)) / (na * nb)


class InMemoryVectorStore:
    """Exact cosine search over a dict. Fine up to tens of thousands of vectors;
    a vector database adds approximate indexes, persistence and replication."""

    def __init__(self, dim: int):
        self.dim = dim
        self.rows: dict[str, tuple[list[float], dict]] = {}

    def upsert(self, doc_id: str, vector: list[float], metadata: dict) -> None:
        if len(vector) != self.dim:
            raise ValueError(f"expected {self.dim} dimensions, got {len(vector)}")
        self.rows[doc_id] = (list(vector), dict(metadata))

    def query(self, vector: list[float], k: int, where: dict | None = None) -> list[tuple[str, float]]:
        hits = [(doc_id, cosine(vector, v)) for doc_id, (v, meta) in self.rows.items()
                if not where or all(meta.get(key) == val for key, val in where.items())]
        return sorted(hits, key=lambda h: (-h[1], h[0]))[:k]


def retrieve_then_answer(store: VectorStore, embed: Callable[[str], list[float]],
                         llm: Callable[[list[Message]], dict], question: str, k: int = 2,
                         where: dict | None = None) -> dict:
    """A minimal RAG call written only against the interfaces, so the store and the
    model can be swapped without touching this function."""
    hits = store.query(embed(question), k, where)
    context = ", ".join(doc_id for doc_id, _ in hits)
    out = llm([{"role": "system", "content": f"Answer from these documents: {context}"},
               {"role": "user", "content": question}])
    return {"answer": out["text"], "sources": [doc_id for doc_id, _ in hits]}
