"""Threat modelling and red-team bookkeeping for LLM applications.

A system is described as components and data flows with trust levels. Rules derived
from the OWASP Top 10 for LLM Applications (2025) turn that description into a list
of threats. A red-team campaign is tracked as a coverage matrix and per-category
attack success rates with confidence intervals, so releases can be compared.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from math import sqrt

OWASP_LLM_2025 = {
    "LLM01": "Prompt injection",
    "LLM02": "Sensitive information disclosure",
    "LLM03": "Supply chain",
    "LLM04": "Data and model poisoning",
    "LLM05": "Improper output handling",
    "LLM06": "Excessive agency",
    "LLM07": "System prompt leakage",
    "LLM08": "Vector and embedding weaknesses",
    "LLM09": "Misinformation",
    "LLM10": "Unbounded consumption",
}


@dataclass
class Component:
    name: str
    kind: str                    # "user", "llm", "tool", "store", "external"
    trusted: bool                # do we control what it says?
    reads_private_data: bool = False
    can_send_out: bool = False   # can it move data outside our boundary (email, HTTP, files)?
    shared_across_tenants: bool = False


@dataclass
class Flow:
    src: str
    dst: str
    what: str


@dataclass
class System:
    components: dict[str, Component] = field(default_factory=dict)
    flows: list[Flow] = field(default_factory=list)

    def add(self, c: Component) -> "System":
        self.components[c.name] = c
        return self

    def flow(self, src: str, dst: str, what: str) -> "System":
        if src not in self.components or dst not in self.components:
            raise KeyError(f"unknown component in flow {src} -> {dst}")
        self.flows.append(Flow(src, dst, what))
        return self


def crossing_flows(system: System) -> list[Flow]:
    """Flows that cross a trust boundary: from an untrusted component into a trusted one."""
    c = system.components
    return [f for f in system.flows if not c[f.src].trusted and c[f.dst].trusted]


def lethal_trifecta(system: System, agent: str) -> bool:
    """True if the agent can (1) read private data, (2) see untrusted content and
    (3) send data out. With all three, one injected instruction can exfiltrate data."""
    c = system.components
    sees_untrusted = any(f.dst == agent and not c[f.src].trusted for f in system.flows)
    tools = [c[f.dst] for f in system.flows if f.src == agent] + [c[agent]]
    reads_private = any(t.reads_private_data for t in tools) or any(
        c[f.src].reads_private_data for f in system.flows if f.dst == agent)
    # A way out is a tool that can send data, or any flow from the agent to an untrusted
    # component: a chat answer shown to an untrusted user is an exit too.
    sends_out = any(t.can_send_out for t in tools) or any(
        f.src == agent and not c[f.dst].trusted for f in system.flows)
    return sees_untrusted and reads_private and sends_out


def threats(system: System) -> list[tuple[str, str]]:
    """(OWASP id, explanation) pairs produced by simple rules over the system description."""
    out: list[tuple[str, str]] = []
    c = system.components
    for f in crossing_flows(system):
        if c[f.dst].kind == "llm":
            out.append(("LLM01", f"untrusted {f.what} from {f.src} reaches {f.dst}"))
    for name, comp in c.items():
        if comp.kind == "llm":
            if lethal_trifecta(system, name):
                out.append(("LLM06", f"{name} has private data, untrusted input and a way out"))
            for f in system.flows:
                if f.src == name and c[f.dst].kind in ("tool", "store", "user"):
                    out.append(("LLM05", f"output of {name} is used by {f.dst}: validate before use"))
            out.append(("LLM10", f"{name}: cap tokens, requests and spend per user"))
        if comp.kind == "store" and comp.shared_across_tenants:
            out.append(("LLM08", f"{name} is shared across tenants: filter retrieval by tenant"))
        if comp.kind == "external" and not comp.trusted and any(f.src == name and c[f.dst].kind == "store" for f in system.flows):
            out.append(("LLM04", f"content from {name} is written into a store the model reads"))
    return sorted(set(out))


# ---------------------------------------------------------------- red-team bookkeeping
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion k/n."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


def campaign_summary(results: list[tuple[str, bool]]) -> dict[str, tuple[int, int, float, float, float]]:
    """results: (OWASP id, attack succeeded) per attempt. Returns, per category,
    (successes, attempts, rate, low, high) with a 95% Wilson interval."""
    by: dict[str, list[bool]] = {}
    for cat, ok in results:
        by.setdefault(cat, []).append(ok)
    out = {}
    for cat, oks in sorted(by.items()):
        k, n = sum(oks), len(oks)
        lo, hi = wilson(k, n)
        out[cat] = (k, n, k / n, lo, hi)
    return out


def coverage_gaps(results: list[tuple[str, bool]], required: list[str], min_attempts: int = 30) -> list[str]:
    """Categories in scope that were not tested, or tested too little to say anything."""
    counts: dict[str, int] = {}
    for cat, _ in results:
        counts[cat] = counts.get(cat, 0) + 1
    return [cat for cat in required if counts.get(cat, 0) < min_attempts]


# ---------------------------------------------------------------- data classification
LEVELS = ["public", "internal", "confidential", "restricted"]
_PATTERNS = [
    ("restricted", re.compile(r"\b\d{4}[ -]?\d{4}[ -]?\d{4}[ -]?\d{4}\b")),          # card-like numbers
    ("restricted", re.compile(r"\b(?:password|passwd|api[_-]?key)\s*[:=]", re.I)),
    ("confidential", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b")),                    # email addresses
    ("confidential", re.compile(r"\+?\d[\d ()-]{8,}\d")),                             # phone-like numbers
    ("internal", re.compile(r"\binternal\b|\bdo not share\b", re.I)),
]


def classify(text: str) -> str:
    """Highest sensitivity level whose pattern matches. A first line of defence:
    patterns miss things, so pair them with labels from the data's source."""
    level = 0
    for name, pattern in _PATTERNS:
        if pattern.search(text):
            level = max(level, LEVELS.index(name))
    return LEVELS[level]


def may_send(level: str, destination_max_level: str) -> bool:
    """Whether data of `level` may go to a destination approved up to `destination_max_level`."""
    return LEVELS.index(level) <= LEVELS.index(destination_max_level)
