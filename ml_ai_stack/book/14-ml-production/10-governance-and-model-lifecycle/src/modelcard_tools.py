"""Model cards: required sections, validation and rendering (chapter 14.10).

The sections follow Mitchell et al. (2019), "Model Cards for Model Reporting".
"""
from __future__ import annotations

from typing import Any

REQUIRED_SECTIONS: dict[str, tuple[str, ...]] = {
    "model_details": ("name", "version", "owner", "date", "model_type", "license", "contact"),
    "intended_use": ("primary_uses", "out_of_scope"),
    "factors": ("groups", "environment"),
    "metrics": ("performance_measures", "decision_threshold"),
    "evaluation_data": ("dataset", "preprocessing"),
    "training_data": ("dataset", "digest"),
    "quantitative_analyses": ("overall", "by_group"),
    "ethical_considerations": ("risks", "mitigations"),
    "caveats": ("known_limitations", "recommendations"),
}


def validate_card(card: dict[str, Any]) -> list[str]:
    """Problems found in a card: missing sections, missing or empty fields."""
    problems = []
    for section, fields in REQUIRED_SECTIONS.items():
        body = card.get(section)
        if not isinstance(body, dict):
            problems.append(f"missing section: {section}")
            continue
        for f in fields:
            v = body.get(f)
            if v is None or (isinstance(v, (str, list, dict)) and len(v) == 0):
                problems.append(f"empty field: {section}.{f}")
    return problems


def card_matches_metrics(card: dict[str, Any], metrics: dict[str, float], tol: float = 1e-9) -> list[str]:
    """Numbers in the card's quantitative section must equal the registered metrics.

    Cards written by hand drift away from the numbers the evaluation produced; generate the
    section from the registry record, and check it with this function.
    """
    overall = card.get("quantitative_analyses", {}).get("overall", {})
    out = []
    for name, value in metrics.items():
        if name not in overall:
            out.append(f"metric {name} missing from card")
        elif abs(overall[name] - value) > tol:
            out.append(f"metric {name}: card says {overall[name]}, registry says {value}")
    return out


def render_card(card: dict[str, Any]) -> str:
    """Markdown rendering of a card."""
    lines = [f"# Model card: {card['model_details']['name']} v{card['model_details']['version']}", ""]
    for section, body in card.items():
        lines.append(f"## {section.replace('_', ' ').capitalize()}")
        for k, v in body.items():
            if isinstance(v, dict):
                lines.append(f"- **{k}**:")
                lines += [f"  - {kk}: {vv}" for kk, vv in v.items()]
            elif isinstance(v, list):
                lines.append(f"- **{k}**: " + "; ".join(str(i) for i in v))
            else:
                lines.append(f"- **{k}**: {v}")
        lines.append("")
    return "\n".join(lines)
