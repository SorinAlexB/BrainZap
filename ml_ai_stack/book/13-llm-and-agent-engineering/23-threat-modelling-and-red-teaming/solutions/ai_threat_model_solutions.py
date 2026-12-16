"""Solutions to the exercises of chapter 13.23."""
from __future__ import annotations

from math import ceil

from ai_threat_model import LEVELS, _PATTERNS, System


def attempts_for_halfwidth(p: float, halfwidth: float, z: float = 1.96) -> int:
    """Attempts needed so a 95% interval around an attack success rate near p is about
    ±halfwidth (normal approximation: n = z² p (1 − p) / h²)."""
    if not 0 < halfwidth < 1:
        raise ValueError("halfwidth must be in (0, 1)")
    return ceil(z * z * p * (1 - p) / halfwidth ** 2)


def supply_chain_threats(system: System, third_party: set[str]) -> list[tuple[str, str]]:
    """LLM03: every component built by someone else (a downloaded model, an MCP server,
    a package) whose output reaches a model is a supply-chain risk to pin and verify."""
    c = system.components
    out = []
    for name in sorted(third_party):
        if name not in c:
            raise KeyError(name)
        if c[name].kind == "llm" or any(f.src == name and c[f.dst].kind == "llm" for f in system.flows):
            out.append(("LLM03", f"{name} is third-party code or weights on the model's path: pin versions, verify sources"))
    return out


def release_verdict(a: dict, b: dict, min_attempts: int = 30) -> dict[str, str]:
    """Compare two campaign summaries (from campaign_summary) per category:
    'better' or 'worse' only when the 95% intervals do not overlap, 'gap' when either
    release has too few attempts, else 'inconclusive'."""
    out = {}
    for cat in sorted(set(a) | set(b)):
        if cat not in a or cat not in b or a[cat][1] < min_attempts or b[cat][1] < min_attempts:
            out[cat] = "gap"
            continue
        _, _, _, a_lo, a_hi = a[cat]
        _, _, _, b_lo, b_hi = b[cat]
        if b_hi < a_lo:
            out[cat] = "better"
        elif b_lo > a_hi:
            out[cat] = "worse"
        else:
            out[cat] = "inconclusive"
    return out


def redact_for_destination(text: str, max_level: str) -> str:
    """Replace every match of a pattern whose level is above `max_level` with a tag,
    so the rest of the text can still be sent."""
    limit = LEVELS.index(max_level)
    for name, pattern in _PATTERNS:
        if LEVELS.index(name) > limit:
            text = pattern.sub(f"[{name.upper()}]", text)
    return text
