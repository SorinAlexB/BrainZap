"""A ZooKeeper-style coordination service as a single in-memory linearizable
store (no network), with sessions, ephemeral and sequential nodes and one-shot
watches, and three recipes built on it: leader election, service discovery and
partition assignment. Chapter 15.8."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


@dataclass
class Node:
    data: str
    owner: int | None          # session id for an ephemeral node, else None
    zxid: int                  # id of the change that created it (a growing counter)


class CoordinationService:
    """All state lives in one place, so every operation is atomic and in a
    single order (that is what the real service gets from consensus). Time
    is a number you pass in."""

    def __init__(self, session_timeout: float = 10.0) -> None:
        self.nodes: dict[str, Node] = {}
        self.sessions: dict[int, float] = {}          # session id -> time of last heartbeat
        self.timeout = session_timeout
        self.zxid = 0
        self._next_session = 1
        self._seq: dict[str, int] = {}
        self._watches: dict[str, list[Callable[[str, str], None]]] = {}
        self._child_watches: dict[str, list[Callable[[str, str], None]]] = {}

    # ------------------------------------------------------------ sessions
    def open_session(self, now: float) -> int:
        sid = self._next_session
        self._next_session += 1
        self.sessions[sid] = now
        return sid

    def heartbeat(self, sid: int, now: float) -> None:
        if sid not in self.sessions:
            raise KeyError("session expired")
        self.sessions[sid] = now

    def tick(self, now: float) -> list[int]:
        """Expire sessions that have not sent a heartbeat for `timeout`; delete
        their ephemeral nodes, firing watches. Returns the expired ids."""
        dead = [s for s, t in self.sessions.items() if now - t > self.timeout]
        for s in dead:
            del self.sessions[s]
            for path in [p for p, n in self.nodes.items() if n.owner == s]:
                self._remove(path)
        return dead

    # --------------------------------------------------------------- nodes
    @staticmethod
    def _parent(path: str) -> str:
        return path.rsplit("/", 1)[0] or "/"

    def create(self, path: str, data: str = "", ephemeral_session: int | None = None, sequential: bool = False) -> str:
        """Create a node; a sequential node gets a 10-digit counter appended
        (counters are per parent and never reused). Returns the real path."""
        if ephemeral_session is not None and ephemeral_session not in self.sessions:
            raise KeyError("session expired")
        parent = self._parent(path)
        if sequential:
            self._seq[parent] = self._seq.get(parent, 0) + 1
            path = f"{path}{self._seq[parent]:010d}"
        if path in self.nodes:
            raise FileExistsError(path)
        self.zxid += 1
        self.nodes[path] = Node(data, ephemeral_session, self.zxid)
        self._fire(self._child_watches, parent, "children")
        return path

    def set(self, path: str, data: str) -> None:
        self.zxid += 1
        self.nodes[path].data = data
        self._fire(self._watches, path, "changed")

    def get(self, path: str) -> Node | None:
        return self.nodes.get(path)

    def delete(self, path: str) -> None:
        self._remove(path)

    def _remove(self, path: str) -> None:
        if path in self.nodes:
            del self.nodes[path]
            self.zxid += 1
            self._fire(self._watches, path, "deleted")
            self._fire(self._child_watches, self._parent(path), "children")

    def children(self, parent: str) -> list[str]:
        """Names of the direct children of `parent`, sorted."""
        prefix = parent.rstrip("/") + "/"
        return sorted(p[len(prefix):] for p in self.nodes if p.startswith(prefix) and "/" not in p[len(prefix):])

    # ------------------------------------------------------------- watches
    def watch(self, path: str, callback: Callable[[str, str], None]) -> None:
        """Call `callback(path, event)` once when the node changes or is deleted."""
        self._watches.setdefault(path, []).append(callback)

    def watch_children(self, parent: str, callback: Callable[[str, str], None]) -> None:
        """Call `callback(parent, 'children')` once when a child appears or disappears."""
        self._child_watches.setdefault(parent, []).append(callback)

    def _fire(self, table: dict, path: str, event: str) -> None:
        for cb in table.pop(path, []):       # one-shot: a watch is removed when it fires
            cb(path, event)


# ------------------------------------------------------------------ recipes

class LeaderElection:
    """Each candidate creates an ephemeral sequential node under `group`. The
    lowest number leads. A candidate that is not the leader watches only the
    node just below its own, so a leader's death wakes exactly one candidate
    instead of all of them."""

    def __init__(self, svc: CoordinationService, session: int, name: str, group: str = "/election") -> None:
        self.svc, self.session, self.name, self.group = svc, session, name, group
        self.path = svc.create(f"{group}/c-", name, ephemeral_session=session, sequential=True)
        self.is_leader = False
        self._token = svc.nodes[self.path].zxid          # remembered: the node may be deleted later
        self._check()

    def _check(self, *_: str) -> None:
        if self.path not in self.svc.nodes:
            self.is_leader = False                      # our own session expired
            return
        mine = self.path.rsplit("/", 1)[1]
        kids = self.svc.children(self.group)
        if kids[0] == mine:
            self.is_leader = True
        else:
            self.is_leader = False
            predecessor = kids[kids.index(mine) - 1]
            self.svc.watch(f"{self.group}/{predecessor}", self._check)

    def holds_leadership(self) -> bool:
        """The service's truth: is our node alive and the lowest? `is_leader` is only
        what we last heard; after a pause or a partition it can be stale, which is why
        a leader's writes still need a fencing token."""
        return self.path in self.svc.nodes and self.svc.children(self.group)[0] == self.path.rsplit("/", 1)[1]

    @property
    def token(self) -> int:
        """The zxid of the node's creation: grows with every election, so it can serve as a fencing token."""
        return self._token


def register_worker(svc: CoordinationService, session: int, worker: str, address: str, group: str = "/workers") -> str:
    """Service discovery: a worker announces itself with an ephemeral node, which vanishes if it dies."""
    return svc.create(f"{group}/{worker}", address, ephemeral_session=session)


def discover(svc: CoordinationService, group: str = "/workers") -> dict[str, str]:
    return {name: svc.nodes[f"{group}/{name}"].data for name in svc.children(group)}


def assign_partitions(svc: CoordinationService, n_partitions: int, group: str = "/workers",
                      target: str = "/assignment") -> dict[str, list[int]]:
    """Spread partitions evenly over the live workers (round robin over the sorted names)
    and publish the result in one node. The leader runs this whenever membership changes."""
    workers = svc.children(group)
    plan: dict[str, list[int]] = {w: [] for w in workers}
    for p in range(n_partitions):
        if workers:
            plan[workers[p % len(workers)]].append(p)
    text = ";".join(f"{w}={','.join(map(str, ps))}" for w, ps in plan.items())
    if target in svc.nodes:
        svc.set(target, text)
    else:
        svc.create(target, text)
    return plan
