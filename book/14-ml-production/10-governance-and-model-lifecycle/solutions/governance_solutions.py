"""Reference solutions for the chapter 14.10 exercises."""
from __future__ import annotations

from typing import Any

from audit_chain import GENESIS, AuditLog, entry_hash
from governed_registry import GovernedRegistry
from modelcard_tools import REQUIRED_SECTIONS


def card_completeness(card: dict[str, Any]) -> float:
    """Exercise 1: share of the required fields that are present and non-empty."""
    total = filled = 0
    for section, fields in REQUIRED_SECTIONS.items():
        body = card.get(section) if isinstance(card.get(section), dict) else {}
        for f in fields:
            total += 1
            v = body.get(f)
            if not (v is None or (isinstance(v, (str, list, dict)) and len(v) == 0)):
                filled += 1
    return filled / total


def find_tampering(entries: list[dict[str, Any]]) -> tuple[int, str] | None:
    """Exercise 2: (1-based position of the first bad entry, reason), or None if the chain is intact.

    Reasons: 'sequence gap' (an entry was removed or reordered), 'hash mismatch' (the entry's own
    content was changed), 'chain break' (its prev does not match the previous entry's hash).
    """
    prev = GENESIS
    for i, e in enumerate(entries, start=1):
        if e["seq"] != i:
            return i, "sequence gap"
        if e["hash"] != entry_hash(e):
            return i, "hash mismatch"
        if e["prev"] != prev:
            return i, "chain break"
        prev = e["hash"]
    return None


def dataset_recall_report(reg: GovernedRegistry, data_digest: str) -> dict[str, list[str]]:
    """Exercise 3: what to do about every model version trained on a recalled dataset.

    Versions still serving (production, deprecated) must be pulled or retrained; versions that
    could be promoted or rolled back to (registered, staging, archived) must be blocked; retired
    versions need only a note in the record. Also lists the consumers of serving versions.
    """
    report: dict[str, list[str]] = {"pull_or_retrain": [], "block": [], "document": [], "notify_consumers": []}
    for name, version, stage in reg.trained_on(data_digest):
        label = f"{name}:{version}"
        if stage in ("production", "deprecated"):
            report["pull_or_retrain"].append(label)
            report["notify_consumers"] += [f"{c} (uses {label})" for c in reg.get(name, version)["consumers"]]
        elif stage in ("registered", "staging", "archived"):
            report["block"].append(label)
        else:
            report["document"].append(label)
    return report


def truncate_and_check(log: AuditLog, k: int, anchored_head: str) -> tuple[bool, bool]:
    """Exercise 4: delete the last k entries. Returns (passes plain verify, passes verify with the anchor).

    Deleting from the end leaves a valid shorter chain, so plain verification passes; only a
    head hash stored outside the log reveals the truncation.
    """
    log.entries = log.entries[:len(log.entries) - k]
    return log.verify() is None, log.verify(expected_head=anchored_head) is None


def separation_of_duties_violations(entries: list[dict[str, Any]]) -> list[tuple[str, str]]:
    """Exercise 5: (actor, subject) pairs where someone approved a transition of a model version
    they registered, in an audit log's entries. Denied approvals ('approve.denied') are not
    violations: the policy blocked them."""
    author = {e["subject"]: e["actor"] for e in entries if e["action"] == "register"}
    return [(e["actor"], e["subject"]) for e in entries
            if e["action"] == "approve" and author.get(e["subject"]) == e["actor"]]


# Answers to the questions.
# Exercise 1: a score hides which field is missing and lets a card with a blank "out of scope"
#   pass at 97 percent; a gate must list every problem and fail on any of them.
# Exercise 2: the chain alone detects all three reasons if the attacker edits a single entry. An
#   attacker who can write the whole file can recompute every hash and hide all of them; only an
#   anchor (the head hash stored elsewhere) detects that.
# Exercise 4: deleting the last k entries leaves a valid shorter chain, so plain verification
#   passes. Store the anchor where the log's writers have no write access: a separate system, an
#   append-only service, a signed periodic report to the audit team, or a ticket.
# Exercise 5: the registry's rules may have been bypassed, misconfigured, or changed over time;
#   a log may also come from another system. Independent checks on the evidence catch what the
#   control missed (defence in depth, "trust but verify").
