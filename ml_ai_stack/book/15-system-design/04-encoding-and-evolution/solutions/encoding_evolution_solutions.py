"""Reference solutions for the chapter 15.4 exercises.

Exercise 1 (written part). 1337 needs 2 varint bytes (it has 11 significant
bits and each byte carries 7). The int -1 needs 10 bytes because it is stored
as a 64-bit two's complement number; zigzag(-1) = 1 needs one byte, which is
why Avro and protobuf's sint types zigzag signed values.

Exercise 2 (written part). Base64 turns every 3 bytes into 4 characters, so
binary data in JSON grows by about 33%. JSON numbers are doubles in many
parsers (JavaScript), so integers above 2**53 silently change.

Exercise 3 (written part). v1 -> v2 is fully compatible. v2 -> v3 is only
forward compatible (old code reads new data, but new code cannot read old data
because `email` has no default). v3 -> v4 is only backward compatible.

Exercise 4 (written part). Reusing a field number with a different meaning is
the dangerous protobuf change: old data is silently reinterpreted.

Exercise 5 (written part). During a rolling upgrade old and new versions
coexist, so both backward and forward compatibility are needed. A change that
is only forward compatible fails exactly when an old writer's message reaches
a new reader.
"""
from __future__ import annotations

import random

from encoding_evolution import PField, can_read


def varint_size(n: int) -> int:
    """Bytes a varint takes for the non-negative integer n (negatives take 10)."""
    if n < 0:
        return 10
    size = 1
    while n >= 128:
        n >>= 7
        size += 1
    return size


def base64_size(n_bytes: int) -> int:
    """Characters in the padded base64 encoding of n_bytes bytes."""
    return 4 * ((n_bytes + 2) // 3)


def safe_json_integer(n: int) -> bool:
    """True if n survives a round trip through an IEEE double (what JavaScript uses)."""
    return int(float(n)) == n


def classify_change(old: dict, new: dict) -> str:
    """'full', 'backward' (new code reads old data), 'forward' (old code reads
    new data) or 'none', for an Avro style schema change."""
    backward = not can_read(new, old)
    forward = not can_read(old, new)
    return "full" if backward and forward else "backward" if backward else "forward" if forward else "none"


def pb_field_number_problems(old: list[PField], new: list[PField]) -> list[str]:
    """Problems when `new` replaces `old`: a field number now means something else."""
    by_number = {f.number: f for f in old}
    problems = []
    for f in new:
        o = by_number.get(f.number)
        if o is not None and (o.name != f.name or o.kind != f.kind):
            problems.append(f"number {f.number} was {o.name}:{o.kind}, now {f.name}:{f.kind}")
        if o is None and f.required:
            problems.append(f"new field {f.name} is required: old data cannot supply it")
    return problems


def rolling_upgrade_failures(old: dict, new: dict, upgraded: int, n_servers: int, messages: int, seed: int = 0) -> int:
    """Messages between random servers (first `upgraded` run `new`) that cannot
    be read: the sender writes with its own schema, the receiver reads with its own."""
    rng = random.Random(seed)
    schemas = [new] * upgraded + [old] * (n_servers - upgraded)
    failures = 0
    for _ in range(messages):
        sender, receiver = rng.choice(schemas), rng.choice(schemas)
        failures += bool(can_read(receiver, sender))
    return failures
