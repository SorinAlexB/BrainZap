"""Tiny encoders and schema evolution checks, from chapter 15.4: JSON, a
MessagePack subset, a Protocol Buffers style tagged encoding, an Avro style
schema-driven encoding with writer/reader schema resolution, and a schema
registry. They follow the public wire formats for the types they support."""
from __future__ import annotations

import json
import struct
from dataclasses import dataclass, field
from typing import Any


# ------------------------------------------------------------------- JSON

def json_encode(obj: Any) -> bytes:
    """Compact JSON (no spaces) as UTF-8 bytes."""
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def json_decode(data: bytes) -> Any:
    return json.loads(data.decode("utf-8"))


# ------------------------------------------------------ MessagePack subset

def msgpack_encode(obj: Any) -> bytes:
    """MessagePack for None, bool, int (64-bit), float, str, list and dict."""
    out = bytearray()
    _mp_write(obj, out)
    return bytes(out)


def _mp_write(obj: Any, out: bytearray) -> None:
    if obj is None:
        out.append(0xC0)
    elif obj is True:
        out.append(0xC3)
    elif obj is False:
        out.append(0xC2)
    elif isinstance(obj, int):
        if 0 <= obj < 128:
            out.append(obj)
        elif -32 <= obj < 0:
            out.append(0x100 + obj)
        elif 0 <= obj < 1 << 64:
            for limit, code, fmt in [(1 << 8, 0xCC, ">B"), (1 << 16, 0xCD, ">H"), (1 << 32, 0xCE, ">I"), (1 << 64, 0xCF, ">Q")]:
                if obj < limit:
                    out += bytes([code]) + struct.pack(fmt, obj)
                    break
        elif -(1 << 63) <= obj < 0:
            for limit, code, fmt in [(1 << 7, 0xD0, ">b"), (1 << 15, 0xD1, ">h"), (1 << 31, 0xD2, ">i"), (1 << 63, 0xD3, ">q")]:
                if -obj <= limit:
                    out += bytes([code]) + struct.pack(fmt, obj)
                    break
        else:
            raise OverflowError("integer does not fit in 64 bits")
    elif isinstance(obj, float):
        out += b"\xcb" + struct.pack(">d", obj)
    elif isinstance(obj, str):
        b = obj.encode("utf-8")
        n = len(b)
        if n < 32:
            out.append(0xA0 | n)
        elif n < 1 << 8:
            out += bytes([0xD9, n])
        elif n < 1 << 16:
            out += b"\xda" + struct.pack(">H", n)
        else:
            out += b"\xdb" + struct.pack(">I", n)
        out += b
    elif isinstance(obj, (list, tuple)):
        n = len(obj)
        if n < 16:
            out.append(0x90 | n)
        elif n < 1 << 16:
            out += b"\xdc" + struct.pack(">H", n)
        else:
            out += b"\xdd" + struct.pack(">I", n)
        for x in obj:
            _mp_write(x, out)
    elif isinstance(obj, dict):
        n = len(obj)
        if n < 16:
            out.append(0x80 | n)
        elif n < 1 << 16:
            out += b"\xde" + struct.pack(">H", n)
        else:
            out += b"\xdf" + struct.pack(">I", n)
        for k, v in obj.items():
            _mp_write(k, out)
            _mp_write(v, out)
    else:
        raise TypeError(f"cannot encode {type(obj).__name__}")


def msgpack_decode(data: bytes) -> Any:
    obj, pos = _mp_read(data, 0)
    if pos != len(data):
        raise ValueError("trailing bytes")
    return obj


def _mp_read(d: bytes, p: int) -> tuple[Any, int]:
    t = d[p]
    p += 1
    if t < 0x80:
        return t, p
    if t >= 0xE0:
        return t - 256, p
    if 0xA0 <= t <= 0xBF:
        n = t & 0x1F
        return d[p:p + n].decode("utf-8"), p + n
    if 0x90 <= t <= 0x9F:
        return _mp_array(d, p, t & 0x0F)
    if 0x80 <= t <= 0x8F:
        return _mp_map(d, p, t & 0x0F)
    fixed = {0xCC: ">B", 0xCD: ">H", 0xCE: ">I", 0xCF: ">Q", 0xD0: ">b", 0xD1: ">h", 0xD2: ">i", 0xD3: ">q", 0xCB: ">d"}
    if t in fixed:
        size = struct.calcsize(fixed[t])
        return struct.unpack(fixed[t], d[p:p + size])[0], p + size
    if t == 0xC0:
        return None, p
    if t == 0xC2:
        return False, p
    if t == 0xC3:
        return True, p
    if t in (0xD9, 0xDA, 0xDB):
        fmt = {0xD9: ">B", 0xDA: ">H", 0xDB: ">I"}[t]
        size = struct.calcsize(fmt)
        n = struct.unpack(fmt, d[p:p + size])[0]
        p += size
        return d[p:p + n].decode("utf-8"), p + n
    if t in (0xDC, 0xDD):
        fmt = ">H" if t == 0xDC else ">I"
        size = struct.calcsize(fmt)
        return _mp_array(d, p + size, struct.unpack(fmt, d[p:p + size])[0])
    if t in (0xDE, 0xDF):
        fmt = ">H" if t == 0xDE else ">I"
        size = struct.calcsize(fmt)
        return _mp_map(d, p + size, struct.unpack(fmt, d[p:p + size])[0])
    raise ValueError(f"unsupported MessagePack type byte {t:#x}")


def _mp_array(d: bytes, p: int, n: int) -> tuple[list, int]:
    items = []
    for _ in range(n):
        x, p = _mp_read(d, p)
        items.append(x)
    return items, p


def _mp_map(d: bytes, p: int, n: int) -> tuple[dict, int]:
    m = {}
    for _ in range(n):
        k, p = _mp_read(d, p)
        v, p = _mp_read(d, p)
        m[k] = v
    return m, p


# --------------------------------------------- Protocol Buffers style tagging

@dataclass(frozen=True)
class PField:
    """One field of a tagged schema. `kind` is int, bool, string or strings
    (a repeated string). The field *number*, not the name, identifies the
    field on the wire."""
    name: str
    number: int
    kind: str
    required: bool = False
    default: Any = None


def varint_encode(n: int) -> bytes:
    """Base-128 varint: 7 bits per byte, low bits first, high bit set when more follow.
    Negative numbers use 64-bit two's complement (always 10 bytes)."""
    if n < 0:
        n += 1 << 64
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def varint_decode(data: bytes, pos: int) -> tuple[int, int]:
    result, shift = 0, 0
    while True:
        b = data[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not b & 0x80:
            return result, pos
        shift += 7


def pb_encode(schema: list[PField], record: dict) -> bytes:
    """Tag = (field number << 3) | wire type; wire type 0 is a varint, 2 is length-delimited."""
    out = bytearray()
    for f in schema:
        value = record.get(f.name)
        if value is None:
            if f.required:
                raise ValueError(f"required field {f.name} is missing")
            continue
        if f.kind in ("int", "bool"):
            out += varint_encode((f.number << 3) | 0) + varint_encode(int(value))
        elif f.kind == "string":
            b = value.encode("utf-8")
            out += varint_encode((f.number << 3) | 2) + varint_encode(len(b)) + b
        elif f.kind == "strings":
            for s in value:
                b = s.encode("utf-8")
                out += varint_encode((f.number << 3) | 2) + varint_encode(len(b)) + b
        else:
            raise ValueError(f"unknown kind {f.kind}")
    return bytes(out)


def pb_decode(schema: list[PField], data: bytes) -> dict:
    """Decode with the reader's schema. Unknown field numbers are skipped using
    their wire type; missing fields get their default; a missing required field fails."""
    by_number = {f.number: f for f in schema}
    result: dict[str, Any] = {}
    pos = 0
    while pos < len(data):
        tag, pos = varint_decode(data, pos)
        number, wire = tag >> 3, tag & 7
        if wire == 0:
            value, pos = varint_decode(data, pos)
        elif wire == 2:
            n, pos = varint_decode(data, pos)
            value, pos = data[pos:pos + n], pos + n
        elif wire == 1:
            value, pos = data[pos:pos + 8], pos + 8
        elif wire == 5:
            value, pos = data[pos:pos + 4], pos + 4
        else:
            raise ValueError(f"unsupported wire type {wire}")
        f = by_number.get(number)
        if f is None:
            continue                       # unknown field: skip it (forward compatibility)
        if f.kind == "int":
            result[f.name] = value - (1 << 64) if value >= 1 << 63 else value
        elif f.kind == "bool":
            result[f.name] = bool(value)
        elif f.kind == "string":
            result[f.name] = value.decode("utf-8")
        elif f.kind == "strings":
            result.setdefault(f.name, []).append(value.decode("utf-8"))
    for f in schema:
        if f.name not in result:
            if f.required:
                raise ValueError(f"required field {f.name} is missing")
            result[f.name] = [] if f.kind == "strings" and f.default is None else f.default
    return result


# ------------------------------------------------------- Avro style encoding

def zigzag(n: int) -> int:
    """Map signed to unsigned so small magnitudes stay small: 0, -1, 1, -2 -> 0, 1, 2, 3."""
    return (n << 1) ^ (n >> 63)


def unzigzag(n: int) -> int:
    return (n >> 1) ^ -(n & 1)


def long_encode(n: int) -> bytes:
    return varint_encode(zigzag(n))


def long_decode(data: bytes, pos: int) -> tuple[int, int]:
    v, pos = varint_decode(data, pos)
    return unzigzag(v), pos


def avro_encode(schema: dict, record: dict) -> bytes:
    """Fields are written in schema order with no names and no tags. Supported
    types: "long", "string", "boolean", "double", arrays and unions."""
    out = bytearray()
    for f in schema["fields"]:
        _avro_write(f["type"], record.get(f["name"], f.get("default")), out)
    return bytes(out)


def _avro_write(t: Any, value: Any, out: bytearray) -> None:
    if isinstance(t, list):                              # union: index of the branch, then the value
        branch = 0 if value is None and "null" in t else next(
            (i for i, b in enumerate(t) if b != "null"), None)
        if branch is None:
            raise ValueError("no matching union branch")
        out += long_encode(branch)
        if t[branch] != "null":
            _avro_write(t[branch], value, out)
    elif t == "null":
        pass
    elif t == "long":
        out += long_encode(value)
    elif t == "boolean":
        out.append(1 if value else 0)
    elif t == "double":
        out += struct.pack("<d", value)
    elif t == "string":
        b = value.encode("utf-8")
        out += long_encode(len(b)) + b
    elif isinstance(t, dict) and t["type"] == "array":
        if value:
            out += long_encode(len(value))
            for x in value:
                _avro_write(t["items"], x, out)
        out += long_encode(0)                            # end of array
    else:
        raise ValueError(f"unsupported type {t!r}")


def avro_decode(schema: dict, data: bytes) -> dict:
    """Decode exactly with the schema the data was written with (the writer's schema)."""
    pos = 0
    rec = {}
    for f in schema["fields"]:
        rec[f["name"]], pos = _avro_read(f["type"], data, pos)
    if pos != len(data):
        raise ValueError("trailing bytes: wrong schema?")
    return rec


def _avro_read(t: Any, d: bytes, p: int) -> tuple[Any, int]:
    if isinstance(t, list):
        i, p = long_decode(d, p)
        if not 0 <= i < len(t):
            raise ValueError("union index out of range: wrong schema?")
        return _avro_read(t[i], d, p)
    if t == "null":
        return None, p
    if t == "long":
        return long_decode(d, p)
    if t == "boolean":
        return bool(d[p]), p + 1
    if t == "double":
        return struct.unpack("<d", d[p:p + 8])[0], p + 8
    if t == "string":
        n, p = long_decode(d, p)
        if n < 0 or p + n > len(d):
            raise ValueError("string length out of range: wrong schema?")
        return d[p:p + n].decode("utf-8"), p + n
    if isinstance(t, dict) and t["type"] == "array":
        items = []
        while True:
            n, p = long_decode(d, p)
            if n == 0:
                return items, p
            if n < 0:
                raise ValueError("negative block count: wrong schema?")
            for _ in range(n):
                x, p = _avro_read(t["items"], d, p)
                items.append(x)
    raise ValueError(f"unsupported type {t!r}")


def can_read(reader: dict, writer: dict) -> list[str]:
    """Problems that stop `reader` from reading data written with `writer`
    (empty list = compatible). Fields are matched by name. A reader field
    that the writer lacks needs a default; a field both have must have the
    same type, except that a writer's long may be read as a double. Writer
    fields the reader does not know are ignored."""
    problems = []
    wfields = {f["name"]: f for f in writer["fields"]}
    for f in reader["fields"]:
        w = wfields.get(f["name"])
        if w is None:
            if "default" not in f:
                problems.append(f"field {f['name']!r} is missing from the data and has no default")
        elif w["type"] != f["type"] and not (w["type"] == "long" and f["type"] == "double"):
            problems.append(f"field {f['name']!r} changed type {w['type']!r} -> {f['type']!r}")
    return problems


def avro_resolve(writer: dict, reader: dict, data: bytes) -> dict:
    """Read bytes written with `writer` into the shape `reader` expects."""
    problems = can_read(reader, writer)
    if problems:
        raise ValueError("; ".join(problems))
    written = avro_decode(writer, data)
    out = {}
    for f in reader["fields"]:
        if f["name"] in written:
            v = written[f["name"]]
            out[f["name"]] = float(v) if f["type"] == "double" and isinstance(v, int) else v
        else:
            out[f["name"]] = f["default"]
    return out


# ------------------------------------------------------------ schema registry

@dataclass
class SchemaRegistry:
    """Maps schema ids to schemas. Each message starts with a magic byte and
    the 4-byte id of its writer schema, so a reader can look the schema up."""
    schemas: dict[int, dict] = field(default_factory=dict)

    def register(self, schema: dict) -> int:
        canonical = json.dumps(schema, sort_keys=True)
        for i, s in self.schemas.items():
            if json.dumps(s, sort_keys=True) == canonical:
                return i
        new_id = len(self.schemas) + 1
        self.schemas[new_id] = schema
        return new_id

    def pack(self, schema: dict, record: dict) -> bytes:
        return b"\x00" + struct.pack(">I", self.register(schema)) + avro_encode(schema, record)

    def unpack(self, reader: dict, message: bytes) -> dict:
        if message[:1] != b"\x00":
            raise ValueError("bad magic byte")
        writer = self.schemas[struct.unpack(">I", message[1:5])[0]]
        return avro_resolve(writer, reader, message[5:])


# --------------------------------------------- a Person record over four versions

def _afield(name: str, type_: Any, **kw: Any) -> dict:
    return {"name": name, "type": type_, **kw}


_INTERESTS = {"type": "array", "items": "string"}
AVRO_VERSIONS: dict[str, dict] = {
    "v1": {"name": "Person", "fields": [_afield("userName", "string"), _afield("favoriteNumber", "long")]},
    "v2": {"name": "Person", "fields": [_afield("userName", "string"), _afield("favoriteNumber", "long"),
                                        _afield("interests", _INTERESTS, default=[])]},
    "v3": {"name": "Person", "fields": [_afield("userName", "string"), _afield("favoriteNumber", "long"),
                                        _afield("interests", _INTERESTS, default=[]), _afield("email", "string")]},
    "v4": {"name": "Person", "fields": [_afield("userName", "string"), _afield("interests", _INTERESTS, default=[])]},
}
PB_VERSIONS: dict[str, list[PField]] = {
    "v1": [PField("userName", 1, "string", required=True), PField("favoriteNumber", 2, "int", required=True)],
    "v2": [PField("userName", 1, "string", required=True), PField("favoriteNumber", 2, "int", required=True),
           PField("interests", 3, "strings")],
    "v3": [PField("userName", 1, "string", required=True), PField("favoriteNumber", 2, "int", required=True),
           PField("interests", 3, "strings"), PField("email", 4, "string", required=True)],
    "v4": [PField("userName", 1, "string", required=True), PField("interests", 3, "strings")],
}
# JSON has no schema; this is what each version of the application code expects:
# a field is required unless a default is listed.
JSON_REQUIRED = object()
JSON_VERSIONS: dict[str, dict[str, Any]] = {
    "v1": {"userName": JSON_REQUIRED, "favoriteNumber": JSON_REQUIRED},
    "v2": {"userName": JSON_REQUIRED, "favoriteNumber": JSON_REQUIRED, "interests": []},
    "v3": {"userName": JSON_REQUIRED, "favoriteNumber": JSON_REQUIRED, "interests": [], "email": JSON_REQUIRED},
    "v4": {"userName": JSON_REQUIRED, "interests": []},
}


def json_write(version: dict[str, Any], record: dict) -> bytes:
    """Application code at some version writes exactly the fields it knows."""
    return json_encode({k: record[k] for k in version})


def json_read(version: dict[str, Any], data: bytes) -> dict:
    """Application code at some version reads the fields it knows, ignores
    others, and fails (KeyError) on a missing field with no default."""
    obj = json_decode(data)
    out = {}
    for name, default in version.items():
        if name in obj:
            out[name] = obj[name]
        elif default is JSON_REQUIRED:
            raise KeyError(name)
        else:
            out[name] = default
    return out


def compat_matrix(versions: list[str], write, read, record: dict, fields_of) -> dict[tuple[str, str], bool]:
    """For every (writer version, reader version): does reading succeed, and are
    the values of the fields the writer wrote returned unchanged?
    `write(version, record)` returns bytes, `read(version, data)` returns a dict
    or raises, `fields_of(version)` names the fields that version writes."""
    result = {}
    for w in versions:
        data = write(w, record)
        for r in versions:
            try:
                got = read(r, data)
            except (KeyError, ValueError, IndexError, UnicodeDecodeError):
                result[(w, r)] = False
                continue
            result[(w, r)] = all(got[k] == record[k] for k in fields_of(w) if k in got)
    return result
