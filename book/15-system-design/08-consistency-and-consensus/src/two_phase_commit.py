"""Two-phase commit with injectable coordinator crashes, and the blocking it causes.

States of a participant: "init" (has not voted), "prepared" (voted yes and
promised to obey the decision, so it is *in doubt* until it hears it),
"committed", "aborted". The coordinator may crash at one of three points;
`cooperative_termination` then asks what the participants can work out among
themselves without the coordinator.
"""
from __future__ import annotations

from dataclasses import dataclass, field

CRASH_POINTS = (None, "before_prepare", "after_votes", "after_decision")


@dataclass
class Outcome:
    states: dict[str, str]
    coordinator_decision: str | None      # what the coordinator durably logged, if anything
    log: list[str] = field(default_factory=list)

    @property
    def in_doubt(self) -> list[str]:
        return [p for p, s in self.states.items() if s == "prepared"]


def run_two_phase_commit(votes: dict[str, bool], crash: str | None = None, decision_reaches: int | None = None) -> Outcome:
    """Run one round of two-phase commit.

    votes: each participant's answer to the prepare request (True = yes).
    crash: None, "before_prepare" (coordinator dies before asking anyone),
           "after_votes" (dies after collecting votes, before logging a decision),
           "after_decision" (logs the decision, then dies after sending it to
           only the first `decision_reaches` participants).
    """
    if crash not in CRASH_POINTS:
        raise ValueError(f"crash must be one of {CRASH_POINTS}")
    names = list(votes)
    states = {p: "init" for p in names}
    log: list[str] = []
    if crash == "before_prepare":
        log.append("coordinator crashed before sending prepare")
        return Outcome(states, None, log)
    # Phase 1: prepare. A "yes" is a promise: the participant has made its changes durable
    # and will commit if told to, so it may no longer abort on its own.
    for p in names:
        if votes[p]:
            states[p] = "prepared"
            log.append(f"{p} votes yes and becomes prepared")
        else:
            states[p] = "aborted"
            log.append(f"{p} votes no and aborts")
    if crash == "after_votes":
        log.append("coordinator crashed after collecting votes, before writing a decision")
        return Outcome(states, None, log)
    decision = "commit" if all(votes.values()) else "abort"
    log.append(f"coordinator writes decision {decision!r} to its log")
    # Phase 2: send the decision.
    reach = (decision_reaches or 0) if crash == "after_decision" else len(names)
    for k, p in enumerate(names):
        if k >= reach:
            break
        if states[p] == "prepared":
            states[p] = "committed" if decision == "commit" else "aborted"
        log.append(f"{p} receives {decision!r}")
    if crash == "after_decision":
        log.append("coordinator crashed while sending the decision")
    return Outcome(states, decision, log)


def cooperative_termination(states: dict[str, str]) -> tuple[str | None, str]:
    """What can the participants decide among themselves, with the coordinator down?

    Returns (decision or None, reason). Rules, in order:
    * somebody already committed -> the decision was commit, so everyone commits;
    * somebody aborted, or has not voted yet (and so will refuse to vote yes) -> abort is safe;
    * everybody is prepared -> nobody can tell whether the coordinator decided
      commit or abort, and it may have told someone who is also down: blocked.
    """
    values = list(states.values())
    if "committed" in values:
        return "commit", "a peer already committed"
    if "aborted" in values:
        return "abort", "a peer already aborted"
    if "init" in values:
        return "abort", "a peer never voted, so the coordinator cannot have decided commit"
    return None, "all participants are prepared and the decision is unknown: blocked until the coordinator returns"


def apply_decision(states: dict[str, str], decision: str) -> dict[str, str]:
    """Deliver a decision to every participant that is still undecided."""
    final = {"commit": "committed", "abort": "aborted"}[decision]
    return {p: (final if s in ("init", "prepared") else s) for p, s in states.items()}


# ------------------------------------------------------------ locks held in doubt

def blocked_during_outage(outage_ticks: int, arrivals_per_tick: float = 5.0, n_rows: int = 100, locked_rows: int = 10,
                          rows_per_txn: int = 2, seed: int = 0) -> dict[str, int]:
    """A prepared participant holds locks on `locked_rows` rows until the
    coordinator returns. Meanwhile other transactions arrive (Poisson, mean
    `arrivals_per_tick` a tick) and each wants `rows_per_txn` random rows. One
    that wants a locked row must wait for the outage to end. Returns how many
    arrived and how many were blocked."""
    import numpy as np
    rng = np.random.default_rng(seed)
    locked = set(range(locked_rows))
    arrived = blocked = 0
    for _ in range(outage_ticks):
        for _ in range(int(rng.poisson(arrivals_per_tick))):
            rows = rng.choice(n_rows, size=rows_per_txn, replace=False)
            arrived += 1
            blocked += any(int(r) in locked for r in rows)
    return {"arrived": arrived, "blocked": blocked}
