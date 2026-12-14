"""Compatibility across a service call and across actors, from chapter 15.4.

A tiny in-process "service" has several API versions with Avro-style request
and response schemas; a call is safe when the server can read the client's
request (backward compatibility) and the client can read the server's response
(forward compatibility). An actor system passes schema-tagged messages through
mailboxes and shows how to keep fields a version does not know."""
from __future__ import annotations

import random
import re
from collections import deque
from dataclasses import dataclass, field
from typing import Callable

from encoding_evolution import SchemaRegistry, avro_decode, avro_encode, avro_resolve, can_read


def _f(name: str, type_: str, **kw) -> dict:
    return {"name": name, "type": type_, **kw}


def classify(old: dict, new: dict) -> str:
    """'full', 'backward' (new code reads old data), 'forward' (old code reads
    new data) or 'none' for a change from schema `old` to schema `new`."""
    backward, forward = not can_read(new, old), not can_read(old, new)
    return "full" if backward and forward else "backward" if backward else "forward" if forward else "none"


# --------------------------------------------------------------- a service

@dataclass
class ApiVersion:
    request: dict
    response: dict
    handler: Callable[[dict], dict]


def _classify_text(req: dict) -> dict:
    text = req["text"]
    label = "spam" if "free" in text.lower() else "ok"
    return {"label": label, "score": 0.9 if label == "spam" else 0.1}


API: dict[str, ApiVersion] = {
    "v1": ApiVersion({"name": "Req", "fields": [_f("text", "string")]},
                     {"name": "Resp", "fields": [_f("label", "string")]}, _classify_text),
    # v2: new optional request field, new response field with a default
    "v2": ApiVersion({"name": "Req", "fields": [_f("text", "string"), _f("threshold", "double", default=0.5)]},
                     {"name": "Resp", "fields": [_f("label", "string"), _f("score", "double", default=0.0)]},
                     lambda r: {**_classify_text(r), "label": "spam" if _classify_text(r)["score"] >= r["threshold"] else "ok"}),
    # v3: a REQUIRED new request field (breaks old clients), and the response drops `label` (breaks old clients too)
    "v3": ApiVersion({"name": "Req", "fields": [_f("text", "string"), _f("threshold", "double", default=0.5),
                                                _f("tenant", "string")]},
                     {"name": "Resp", "fields": [_f("score", "double", default=0.0)]},
                     lambda r: {"score": _classify_text(r)["score"]}),
}


def call(client: str, server: str, request: dict, api: dict[str, ApiVersion] = API) -> dict:
    """One RPC. The client encodes with its request schema; the server reads it
    with its own and answers with its response schema; the client reads that
    with its own. Raises ValueError when either side cannot read the other."""
    c, s = api[client], api[server]
    wire_req = avro_encode(c.request, request)
    server_view = avro_resolve(c.request, s.request, wire_req)          # server reads old/new client
    wire_resp = avro_encode(s.response, s.handler(server_view))
    return avro_resolve(s.response, c.response, wire_resp)               # client reads old/new server


def safe_calls(api: dict[str, ApiVersion] = API) -> dict[tuple[str, str], str]:
    """For every (client, server) pair: 'ok' or why not, decided from the
    schemas alone with `can_read`, with no call made."""
    out = {}
    for c, cv in api.items():
        for s, sv in api.items():
            problems = [f"server cannot read request: {p}" for p in can_read(sv.request, cv.request)]
            problems += [f"client cannot read response: {p}" for p in can_read(cv.response, sv.response)]
            out[(c, s)] = "ok" if not problems else "; ".join(problems)
    return out


def pick_version(path: str, headers: dict[str, str], key_versions: dict[str, str], api_key: str | None,
                 default: str = "v1") -> str:
    """Three common ways to say which API version you mean: in the URL, in the
    Accept header, or remembered per API key. The first one present wins."""
    m = re.match(r"/(v\d+)/", path)
    if m:
        return m.group(1)
    m = re.search(r"\.(v\d+)\+json", headers.get("Accept", ""))
    if m:
        return m.group(1)
    if api_key in key_versions:
        return key_versions[api_key]
    return default


# ------------------------------------------------------------------ actors

RATING_V1 = {"name": "Rating", "fields": [_f("user", "string"), _f("item", "string"), _f("rating", "long")]}
RATING_V2 = {"name": "Rating", "fields": [_f("user", "string"), _f("item", "string"), _f("rating", "long"),
                                          _f("device", "string", default="unknown")]}


@dataclass
class Actor:
    """State plus a mailbox. It handles one message at a time and shares no
    memory with anyone: it can only send messages (bytes with a schema id)."""
    name: str
    schema: dict
    handler: Callable[["Actor", dict], dict | None]    # returns changes to the record to forward, or None
    forward_to: str | None = None
    keep_unknown: bool = True
    state: dict = field(default_factory=dict)
    mailbox: deque = field(default_factory=deque)


class ActorSystem:
    def __init__(self) -> None:
        self.actors: dict[str, Actor] = {}
        self.registry = SchemaRegistry()
        self.delivered = 0

    def add(self, actor: Actor) -> Actor:
        self.actors[actor.name] = actor
        return actor

    def send(self, to: str, schema: dict, record: dict) -> None:
        self.actors[to].mailbox.append(self.registry.pack(schema, record))

    def _step(self, a: Actor) -> None:
        msg = a.mailbox.popleft()
        writer = self.registry.schemas[int.from_bytes(msg[1:5], "big")]
        full = avro_decode(writer, msg[5:])                         # everything the sender wrote
        mine = avro_resolve(writer, a.schema, msg[5:])              # what this version understands
        changes = a.handler(a, mine)
        if a.forward_to is not None and changes is not None:
            if a.keep_unknown:       # start from the full record and change only fields we know
                out = {**full, **{k: v for k, v in changes.items() if k in {f['name'] for f in a.schema['fields']}}}
                self.send(a.forward_to, writer, out)
            else:                    # re-encode from our own view: unknown fields are dropped
                self.send(a.forward_to, a.schema, {**mine, **changes})
        self.delivered += 1

    def run(self, seed: int | None = None, max_steps: int = 100_000) -> int:
        """Process one message at a time until all mailboxes are empty. The
        order in which actors with waiting messages get their turn is random
        (seeded) when `seed` is given, and by name otherwise."""
        rng = random.Random(seed)
        steps = 0
        while steps < max_steps:
            ready = sorted(n for n, a in self.actors.items() if a.mailbox)
            if not ready:
                return steps
            self._step(self.actors[rng.choice(ready) if seed is not None else ready[0]])
            steps += 1
        raise RuntimeError("did not settle")


def clamp_handler(actor: Actor, msg: dict) -> dict:
    """The validator: ratings are clamped to 1..5."""
    actor.state["seen"] = actor.state.get("seen", 0) + 1
    return {"rating": min(5, max(1, msg["rating"]))}


def sum_handler(actor: Actor, msg: dict) -> None:
    """The sink: total rating per item and the devices seen (commutative state)."""
    actor.state.setdefault("total", {})
    actor.state["total"][msg["item"]] = actor.state["total"].get(msg["item"], 0) + msg["rating"]
    if "device" in msg:
        actor.state.setdefault("devices", {})
        actor.state["devices"][msg["device"]] = actor.state["devices"].get(msg["device"], 0) + 1
    return None


def last_handler(actor: Actor, msg: dict) -> None:
    """A sink whose state depends on arrival order: the last rating wins."""
    actor.state[msg["item"]] = msg["rating"]
    return None
