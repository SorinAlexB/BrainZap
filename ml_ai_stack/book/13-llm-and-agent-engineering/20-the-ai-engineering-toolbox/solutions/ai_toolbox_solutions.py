"""Solutions to the exercises of chapter 13.20."""
from __future__ import annotations

from dataclasses import dataclass, field

from ai_toolbox import FakeProvider, InMemoryVectorStore, ProviderError


def cost_per_success(cost_per_call: float, success_rate: float) -> float:
    """Expected cost of one successful task when a failed attempt is simply retried.

    The number of attempts until the first success is geometric with mean 1 / p,
    so the expected cost is cost_per_call / p.
    """
    if not 0 < success_rate <= 1:
        raise ValueError("success_rate must be in (0, 1]")
    return cost_per_call / success_rate


@dataclass
class CircuitBreaker:
    """Stops calling a provider after `threshold` consecutive failures, for `cooldown`
    calls, then lets one trial call through (the half-open state)."""
    provider: FakeProvider
    threshold: int = 3
    cooldown: int = 5
    failures: int = 0
    skip_left: int = 0
    skipped: int = 0

    def complete(self, messages, max_tokens: int = 100) -> dict:
        if self.skip_left > 0:
            self.skip_left -= 1
            self.skipped += 1
            raise ProviderError(f"{self.provider.name}: circuit open")
        try:
            out = self.provider.complete(messages, max_tokens)
        except ProviderError:
            self.failures += 1
            if self.failures >= self.threshold:
                self.skip_left = self.cooldown
                self.failures = 0
            raise
        self.failures = 0
        return out


def from_system_field_format(payload: dict) -> list[dict]:
    """Back to the internal format: the system field becomes the first message.

    The conversion is lossy in one direction: turns merged by to_system_field_format
    come back as one message, because the original boundary is gone.
    """
    out = [{"role": "system", "content": payload["system"]}] if payload.get("system") else []
    return out + [dict(m) for m in payload["messages"]]


@dataclass
class TenantStore:
    """Wraps a vector store so that every write and every query is scoped to a tenant.

    Callers cannot forget the filter: the tenant is a required argument, and a
    metadata filter that names another tenant is rejected instead of overridden.
    """
    inner: InMemoryVectorStore
    log: list[str] = field(default_factory=list)

    def upsert(self, tenant: str, doc_id: str, vector, metadata: dict) -> None:
        if not tenant:
            raise ValueError("tenant is required")
        self.inner.upsert(f"{tenant}/{doc_id}", vector, {**metadata, "tenant": tenant})

    def query(self, tenant: str, vector, k: int, where: dict | None = None):
        if not tenant:
            raise ValueError("tenant is required")
        where = dict(where or {})
        if where.get("tenant", tenant) != tenant:
            self.log.append(f"blocked cross-tenant query by {tenant}")
            raise PermissionError("filter names another tenant")
        where["tenant"] = tenant
        hits = self.inner.query(vector, k, where)
        return [(doc_id.split("/", 1)[1], score) for doc_id, score in hits]
