# 15.4 Encoding and schema evolution

> Track: **Deep** · Time: ~80 min · Prerequisites: [15.1 Reliable, scalable, maintainable systems](../01-reliability-scalability-maintainability/README.md), [1.8 SQL and relational databases](../../01-cs-foundations/08-sql-and-databases/README.md)
>
> You will be able to: encode one record in JSON, MessagePack, a Protocol Buffers style tagged format and an Avro style schema-driven format and explain every byte; state forward and backward compatibility and check them for each format; reproduce the silent failures (reused field numbers, reading with the wrong schema); and plan a rolling upgrade of data and code.

This chapter accompanies chapter 4 of Kleppmann's *Designing Data-Intensive Applications* (DDIA, 2017), "Encoding and Evolution". Text is paraphrased; the encoders, schemas and experiments are our own. Our encoders follow the public wire formats for the types they support (checked against byte examples from the format specifications), but they are teaching code: use the real libraries in production.

**Origin.** MessagePack is a binary format that mirrors JSON's data model ([MessagePack specification](#references)). Protocol Buffers was developed at Google and open-sourced in 2008; Thrift came from Facebook; Avro began in the Hadoop project in 2009, designed so that schemas need no hand-assigned field numbers ([Protocol Buffers documentation](#references), [Avro specification](#references)). The base-128 variable-length integer and zigzag coding used here are part of Protocol Buffers' wire format.

## Why this matters

A feature pipeline writes records to a log today; a training job will read them six months from now, after the producer has been changed three times. A model server is upgraded one machine at a time while the old and new versions keep exchanging messages. Both situations need data written by one version of the code to be read by another. If it is not designed for, you get an outage during the rollout, or worse, a silent corruption where a field quietly means something new and the model trains on it. Encoding formats and schema rules are the contract that prevents this.

## Intuition

Programs keep data in memory as objects, pointers and hash tables that make sense only inside one process. To store data in a file or send it over a network you must turn it into a self-contained sequence of bytes: **encoding** (also called serialisation or marshalling); the reverse is **decoding**. Three questions decide which format to use:

1. **Efficiency:** how many bytes, how fast to parse.
2. **Who can read it:** a browser, another language, a human.
3. **Evolution:** can code written today read data written last year (**backward compatibility**) and can code written last year read data written today (**forward compatibility**)?

```mermaid
flowchart LR
  subgraph "Old code (v1)"
    R1[reads data]
    W1[writes data]
  end
  subgraph "New code (v2)"
    R2[reads data]
    W2[writes data]
  end
  W1 -->|"new code reads old data: backward compatibility"| R2
  W2 -->|"old code reads new data: forward compatibility"| R1
```

Backward compatibility is the easier one: the author of the new code knows the old format. Forward compatibility is harder: the old code must ignore what it does not understand, without losing it if it writes the record back.

## The idea, precisely

### Language formats, text formats

Languages offer built-in serialisation (Python's `pickle`, Java serialization). These tie the data to one language, can be a security hole (decoding may instantiate arbitrary classes, so never unpickle untrusted data) and usually neglect versioning and efficiency. Use them only for short-lived, trusted, same-language purposes.

JSON, XML and CSV are text formats readable by humans and every language. Their weak points: numbers (XML and CSV cannot distinguish a number from a string of digits; JSON does not distinguish integers from floating point and many parsers use 64-bit doubles, so integers above 2⁵³ lose precision), no native binary strings (the usual workaround, base64, grows data by a third), and optional or missing schemas. JSON is still the default for interchange between organisations, because agreeing on anything at all matters more than efficiency.

### Binary encodings of JSON's data model

**MessagePack** keeps JSON's data model but writes it compactly. Each value starts with a type byte (small integers and short strings fit in that byte), then the data. Object field *names* are still written in every record, which limits the saving.

### Schema-driven formats

If both sides share a **schema**, field names need not travel with the data.

**Protocol Buffers** (and Thrift, whose binary formats work similarly) give each field a **number** in the schema. A record is a sequence of fields, each prefixed by a **tag** that combines the field number and a wire type (varint, length-delimited, and so on). Integers use a **varint**: seven data bits per byte, least significant group first, with the top bit meaning "more bytes follow", so small numbers take one byte. A reader that meets a field number it does not know uses the wire type to skip the right number of bytes. That is forward compatibility. Rules that follow:

- You may rename a field (names are not in the data) but never change its number, and never reuse a number once it has been used.
- You may add a field with a new number. Old code skips it; new code reading old data sees it absent, so a new field cannot be **required** (or old data fails the check) and should have a default. (proto3 removed `required` entirely; our `required=True` models proto2 or application-level validation.)
- You may remove only an optional field, and its number must be retired.
- Changing a field's type is risky: a 32-bit value read from a 64-bit one loses bits.

**Avro** writes no tags and no field names. A record is just the field values one after another in schema order. To decode it you need the exact schema it was written with, the **writer's schema**. The reader has its own schema, the **reader's schema**, which may differ. Avro's library resolves the two by **field name**: fields in the writer's schema but not the reader's are ignored; fields in the reader's but not the writer's are filled from the reader's default; the types of a shared field must be compatible. So the two schemas need not be identical, only compatible. Consequences:

- Adding a field is compatible in both directions only if it has a default; removing a field likewise.
- Because no tags are stored, Avro suits schemas generated from a database or changing often: nobody maintains field numbers by hand.
- The writer's schema has to be available to the reader: stored once at the start of a big file, in a schema version number at the start of each message looked up in a **schema registry**, or negotiated at connection setup.
- Optional values are written with a **union** type such as `["null", "long"]`, which costs one byte to say which branch follows. A field missing from the data is only allowed to take a default; null is not an implicit default.

### The merits of schemas

Schema-driven formats (Protocol Buffers, Thrift, Avro) are sometimes said to be a step backwards from "schemaless" JSON. DDIA's case for them, in brief:

- They are **compact**: field names (or, in Avro, tags) are not repeated in every record.
- The schema is **documentation that cannot go stale**, because the code needs it to decode.
- A schema **registry** lets you check compatibility of a proposed change against every earlier version before you deploy (Step 6).
- For statically typed languages, **generated classes** give type checking at compile time.
- You still get the flexibility of schema-on-read ([15.2](../02-data-models-and-query-languages/README.md)), plus checks: the data may vary, but what each reader expects is written down.

### Dataflow

Data and code meet in three main ways. **Through a database:** a process writes, another (or the same one, later) reads; data outlives code, so a row written five years ago must still be readable (migrations rewriting everything are expensive, so databases allow a null for missing columns, and a new code version must not lose an unknown column it did not write, for example when it reads a record, updates one field and writes it back). **Through services** (REST or RPC): a client calls a server; the server and client are deployed independently, so the server must stay backward compatible with old clients and the client forward compatible with new servers. A remote call is not a local call: it can time out without telling you whether it ran, it is slow and variable, and its arguments must be encoded. **Through asynchronous messages** (a broker such as Kafka or a queue): the sender does not wait; the same compatibility needs apply, and a consumer that republishes a record must preserve fields it does not know.

During a **rolling upgrade** (new version on some servers at a time, to avoid downtime) old and new code run together, so both directions of compatibility are needed at once.

### Services, REST and RPC

When the two sides of a call are different organisations or teams, the call goes over a network as a **web service**. **REST** is a design philosophy built on HTTP rather than a protocol: resources are named by URLs, HTTP methods say what to do with them (GET, PUT, POST, DELETE), and HTTP's own features handle caching, authentication and content type. APIs are described with a format such as OpenAPI. **SOAP** is an XML-based protocol for the same job, described with a WSDL file and designed to be used through generated code, which many found harder to work across vendors. An **RPC** framework (gRPC on Protocol Buffers, Thrift's own RPC, Avro RPC) makes a remote call look like a local function call. That convenience is a trap, because the two are not alike:

- A local call either succeeds, fails or does not return; a network request can be **lost or delayed**, and you may not know which.
- A request can **time out** without telling you whether the server acted. A retry may therefore **perform the action twice** unless the operation is idempotent or the server de-duplicates by request id ([15.19](../19-dataflow-and-correctness/README.md)).
- A remote call takes a time that **varies** wildly, from microseconds to timeouts.
- Arguments must be **encoded** into bytes, so large objects are costly and references cannot be passed.
- Client and server may be in **different languages**, so types must be translated (JSON's missing 64-bit integer, for example).

Modern frameworks are honest about this: they return futures (promises) that may fail, support streams of calls, and come with **service discovery**, so a client can find a server instance without a fixed address. An application with many clients you do not control (mobile apps that never update) must keep old API versions working for years.

**Compatibility direction in a service.** Servers are normally upgraded before clients (you control the former, not the latter). So the server must read requests from old clients (**backward compatible requests**), and old clients must read responses from the new server (**forward compatible responses**). When breaking changes are unavoidable, run several API versions side by side. The version can go in the URL (`/v2/predict`), in the `Accept` header, or be stored per API key so that a client keeps its version until it chooses to move. Step 8 builds a three-version service and checks every client and server pairing.

### Message passing and actors

**Asynchronous message passing** sits between RPC and a database: the sender gives a message to an intermediary, a **message broker** (queue), which delivers it to the receiver. Compared with a direct call it has several advantages: the broker is a buffer when the recipient is down or overloaded; it can redeliver a message to a process that crashed; the sender need not know the recipient's address (useful when addresses change in a cloud); one message can go to several recipients; and sender and recipient are decoupled, because the sender publishes without caring who reads. The difference from RPC is that communication is usually one way: the sender does not wait for a reply.

The **actor model** is a programming model built on the same idea, inside one process or across machines. Each **actor** has private state and a mailbox, handles one message at a time, and talks to other actors only by sending messages, so there are no locks and no shared memory. Delivery is not guaranteed, and an actor's messages are processed in order. Frameworks (Akka, Orleans, Erlang/OTP) distribute actors across nodes and use the same message-passing code locally and remotely, which also means a rolling upgrade of an actor application still needs messages that old and new versions can both read. Step 9 builds a small actor system on top of the chapter's Avro encoding.

## Build it

The code is in [`src/encoding_evolution.py`](src/encoding_evolution.py) (Steps 1 to 7) and [`src/services_actors.py`](src/services_actors.py) (Steps 8 and 9).

### Step 1: one record, four encodings

DDIA's example record, a person with a name, a favourite number and a list of interests.

```python
import json
import struct

from encoding_evolution import (AVRO_VERSIONS, JSON_VERSIONS, PB_VERSIONS, PField, SchemaRegistry, avro_decode,
                                avro_encode, avro_resolve, can_read, compat_matrix, json_decode, json_encode,
                                json_read, json_write, long_encode, msgpack_decode, msgpack_encode, pb_decode,
                                pb_encode, varint_encode, zigzag)

person = {"userName": "Martin", "favoriteNumber": 1337, "interests": ["daydreaming", "hacking"]}
tagged_schema = PB_VERSIONS["v2"]
avro_schema = {"name": "Person", "fields": [
    {"name": "userName", "type": "string"},
    {"name": "favoriteNumber", "type": ["null", "long"], "default": None},
    {"name": "interests", "type": {"type": "array", "items": "string"}, "default": []}]}

encodings = {"JSON": json_encode(person), "MessagePack": msgpack_encode(person),
             "tagged (Protocol Buffers style)": pb_encode(tagged_schema, person),
             "schema-driven (Avro style)": avro_encode(avro_schema, person)}
for name, data in encodings.items():
    print(f"{name:<32} {len(data):>3} bytes")
print()
print("tagged hex:", encodings["tagged (Protocol Buffers style)"].hex(" "))
print("Avro hex  :", encodings["schema-driven (Avro style)"].hex(" "))
print("round trips:", json_decode(encodings["JSON"]) == person, msgpack_decode(encodings["MessagePack"]) == person,
      pb_decode(tagged_schema, encodings["tagged (Protocol Buffers style)"]) == person,
      avro_decode(avro_schema, encodings["schema-driven (Avro style)"]) == person)
```

```text
JSON                              81 bytes
MessagePack                       66 bytes
tagged (Protocol Buffers style)   33 bytes
schema-driven (Avro style)        32 bytes

tagged hex: 0a 06 4d 61 72 74 69 6e 10 b9 0a 1a 0b 64 61 79 64 72 65 61 6d 69 6e 67 1a 07 68 61 63 6b 69 6e 67
Avro hex  : 0c 4d 61 72 74 69 6e 02 f2 14 04 16 64 61 79 64 72 65 61 6d 69 6e 67 0e 68 61 63 6b 69 6e 67 00
round trips: True True True True
```

The sizes are the ones DDIA reports for this record: 81, 66, 33 and 32 bytes. MessagePack saves only the quotes, colons and commas, because it still writes every field name (`userName`, `favoriteNumber`, `interests`). The schema-driven formats write no names at all.

Read the tagged bytes: `0a 06` is tag 0x0a = (field 1 << 3) | wire type 2 (length-delimited), then length 6, then `Martin`; `10 b9 0a` is tag (2 << 3) | 0 (varint) and the varint 1337; then two `1a` entries for field 3, one per interest. The Avro bytes: `0c` is the length 6, zigzag-encoded as 12, then `Martin`; `02` selects the second branch of the union (non-null); `f2 14` is 1337 zigzag-coded and varint-coded; `04` says an array block of two items follows; each item is a length and text; `00` ends the array. Nothing says which field is which: the schema does.

### Step 2: varints and zigzag

```python
for n in [0, 1, 127, 128, 300, 1337, 2**32]:
    print(f"{n:>11} -> {varint_encode(n).hex(' '):<14} ({len(varint_encode(n))} bytes)")
print("-1 as a plain int64 varint:", len(varint_encode(-1)), "bytes")
print("zigzag:", {n: zigzag(n) for n in [0, -1, 1, -2, 2, -64, 64]})
print("-1 zigzag + varint:", long_encode(-1).hex(" "), "|  27:", long_encode(27).hex(" "))
```

```text
          0 -> 00             (1 bytes)
          1 -> 01             (1 bytes)
        127 -> 7f             (1 bytes)
        128 -> 80 01          (2 bytes)
        300 -> ac 02          (2 bytes)
       1337 -> b9 0a          (2 bytes)
 4294967296 -> 80 80 80 80 10 (5 bytes)
-1 as a plain int64 varint: 10 bytes
zigzag: {0: 0, -1: 1, 1: 2, -2: 3, 2: 4, -64: 127, 64: 128}
-1 zigzag + varint: 01 |  27: 36
```

Each byte carries seven data bits, so numbers below 128 take one byte and below 16,384 two. A negative number in two's complement has its top bits set, so a plain varint always needs 10 bytes. **Zigzag** interleaves signs (0, −1, 1, −2 become 0, 1, 2, 3) so small magnitudes of either sign stay small; Avro uses it for every integer.

### Step 3: JSON's number and binary problems

```python
big = 2**53 + 1
as_double = json.loads(json.dumps(big), parse_int=float)       # what a parser that reads numbers as doubles does
print("2^53 + 1 =", big, "-> through a double:", int(as_double), "(changed:", int(as_double) != big, ")")

import base64
blob = bytes(range(256)) * 4                                     # 1,024 bytes of binary
print("binary bytes:", len(blob), "-> base64 text:", len(base64.b64encode(blob)),
      f"(+{len(base64.b64encode(blob)) / len(blob) - 1:.0%})")
```

```text
2^53 + 1 = 9007199254740993 -> through a double: 9007199254740992 (changed: True )
binary bytes: 1024 -> base64 text: 1368 (+34%)
```

A 64-bit identifier such as a tweet or order id above 2⁵³ is changed by any parser that reads numbers as doubles; the common fix is to also send it as a string. Base64 repairs JSON's lack of binary strings at a cost of about a third.

### Step 4: backward and forward compatibility, checked

Four versions of the person schema in each format. `v2` adds `interests` (optional, default empty), `v3` adds a required `email`, `v4` is `v2` without `favoriteNumber` (it never had v3's `email`), so it removes a required field. For every (writer version, reader version) pair we write a record with the writer and read it with the reader, and check it works and returns the written values. JSON readers are application code that ignores unknown keys and defaults missing ones; the tagged format skips unknown field numbers; Avro uses a schema registry to give the reader the writer's schema.

```python
versions = ["v1", "v2", "v3", "v4"]
record = {**person, "email": "martin@example.org"}
registry = SchemaRegistry()
matrices = {
    "JSON": compat_matrix(versions, lambda v, r: json_write(JSON_VERSIONS[v], r),
                          lambda v, d: json_read(JSON_VERSIONS[v], d), record, lambda v: list(JSON_VERSIONS[v])),
    "tagged": compat_matrix(versions, lambda v, r: pb_encode(PB_VERSIONS[v], r),
                            lambda v, d: pb_decode(PB_VERSIONS[v], d), record,
                            lambda v: [f.name for f in PB_VERSIONS[v]]),
    "Avro": compat_matrix(versions, lambda v, r: registry.pack(AVRO_VERSIONS[v], r),
                          lambda v, d: registry.unpack(AVRO_VERSIONS[v], d), record,
                          lambda v: [f["name"] for f in AVRO_VERSIONS[v]["fields"]]),
}
for fmt, m in matrices.items():
    print(f"{fmt}: rows = writer, columns = reader")
    print("      " + " ".join(f"{r:>4}" for r in versions))
    for w in versions:
        print(f"  {w}  " + " ".join(f"{'ok' if m[(w, r)] else 'FAIL':>4}" for r in versions))
print("all three formats fail in exactly the same places:", matrices["JSON"] == matrices["tagged"] == matrices["Avro"])
```

```text
JSON: rows = writer, columns = reader
        v1   v2   v3   v4
  v1    ok   ok FAIL   ok
  v2    ok   ok FAIL   ok
  v3    ok   ok   ok   ok
  v4  FAIL FAIL FAIL   ok
tagged: rows = writer, columns = reader
        v1   v2   v3   v4
  v1    ok   ok FAIL   ok
  v2    ok   ok FAIL   ok
  v3    ok   ok   ok   ok
  v4  FAIL FAIL FAIL   ok
Avro: rows = writer, columns = reader
        v1   v2   v3   v4
  v1    ok   ok FAIL   ok
  v2    ok   ok FAIL   ok
  v3    ok   ok   ok   ok
  v4  FAIL FAIL FAIL   ok
all three formats fail in exactly the same places: True
```

Read the matrix. Row v1, column v2 is ok: **backward compatibility**, new code reads old data, because the new field has a default. Row v2, column v1 is ok: **forward compatibility**, old code ignores the unknown field. Column v3 fails for writers v1 and v2: new code that requires `email` cannot read data without it, so adding a *required* field breaks backward compatibility. Row v4 fails for readers v1 to v3: they require `favoriteNumber`, which v4 stopped writing (reader v3 also misses `email`, which v4 never wrote), so removing a required field breaks forward compatibility. The lesson is the same in all three formats: new fields must be optional or have a default, and only optional fields may be removed. The formats differ in *how* they achieve it (names in JSON, numbers in tagged formats, writer schema in Avro) and in how they fail when you break the rules.

The Avro library gives you the reasons as well:

```python
v = AVRO_VERSIONS
print("v3 reading v1 data:", can_read(v["v3"], v["v1"]))
print("v1 reading v3 data:", can_read(v["v1"], v["v3"]))
print("v3 reading v4 data:", can_read(v["v3"], v["v4"]))
print("v2 reading v1 data:", can_read(v["v2"], v["v1"]))
```

```text
v3 reading v1 data: ["field 'email' is missing from the data and has no default"]
v1 reading v3 data: []
v3 reading v4 data: ["field 'favoriteNumber' is missing from the data and has no default", "field 'email' is missing from the data and has no default"]
v2 reading v1 data: []
```

### Step 5: the silent failures

The worst changes raise no error. In the tagged format, suppose version 1 had `favoriteNumber` as field 2. Someone removes it, later adds a different integer, `age`, and reuses number 2.

```python
old_bytes = pb_encode(PB_VERSIONS["v2"], person)
reused = [PField("userName", 1, "string"), PField("age", 2, "int"), PField("interests", 3, "strings")]
print("new code reads old bytes:", pb_decode(reused, old_bytes))
```

```text
new code reads old bytes: {'userName': 'Martin', 'age': 1337, 'interests': ['daydreaming', 'hacking']}
```

The decoder happily reports `age = 1337`: the field number matches, the wire type matches, and nothing signals that its meaning changed. This is why numbers are never reused (protobuf lets you mark them `reserved`).

In Avro the bytes carry no structure at all, so decoding with the wrong schema gives garbage or a lucky success:

```python
point = {"name": "Point", "fields": [{"name": "x", "type": "long"}, {"name": "y", "type": "long"}]}
swapped = {"name": "Point", "fields": [{"name": "y", "type": "long"}, {"name": "x", "type": "long"}]}
data = avro_encode(point, {"x": 1, "y": 2})
print("decoded with the right schema  :", avro_decode(point, data))
print("decoded with the swapped schema:", avro_decode(swapped, data), "(no error: x and y are exchanged)")
try:
    avro_decode(AVRO_VERSIONS["v1"], avro_encode(AVRO_VERSIONS["v2"], person))
except ValueError as e:
    print("v2 data read as v1:", e)
print("resolving by name instead (writer schema + reader schema):",
      avro_resolve(point, swapped, data))
```

```text
decoded with the right schema  : {'x': 1, 'y': 2}
decoded with the swapped schema: {'y': 1, 'x': 2} (no error: x and y are exchanged)
v2 data read as v1: trailing bytes: wrong schema?
resolving by name instead (writer schema + reader schema): {'y': 2, 'x': 1}
```

The remedy is never to guess the writer's schema. Avro resolves the writer's and reader's schemas by field name, so reordering fields in the reader is harmless; decoding with a schema that is *not* the writer's is the bug.

### Step 6: a schema registry

A streaming system writes millions of small messages; storing the whole schema in each would defeat the point. Instead each message starts with a magic byte and a 4-byte schema id (the layout is similar to the one Confluent's schema registry uses with Kafka), and a registry maps ids to schemas.

```python
registry = SchemaRegistry()
msg_v1 = registry.pack(v["v1"], {"userName": "Ana", "favoriteNumber": 7})
msg_v2 = registry.pack(v["v2"], {"userName": "Ben", "favoriteNumber": 8, "interests": ["chess"]})
print("message 1 header (magic, schema id):", msg_v1[:5].hex(" "), "| message 2 header:", msg_v2[:5].hex(" "))
print("consumer at v2 reads the v1 message:", registry.unpack(v["v2"], msg_v1))
print("consumer at v1 reads the v2 message:", registry.unpack(v["v1"], msg_v2))
print("registry holds", len(registry.schemas), "schemas; registering v1 again returns id", registry.register(v["v1"]))
```

```text
message 1 header (magic, schema id): 00 00 00 00 01 | message 2 header: 00 00 00 00 02
consumer at v2 reads the v1 message: {'userName': 'Ana', 'favoriteNumber': 7, 'interests': []}
consumer at v1 reads the v2 message: {'userName': 'Ben', 'favoriteNumber': 8}
registry holds 2 schemas; registering v1 again returns id 1
```

A registry can also **refuse** a new schema that breaks the compatibility rule you chose (backward, forward or both), so that the failing change is caught when it is registered, not in production. `classify_change` in the exercises does exactly that check.

### Step 7: a rolling upgrade

Ten servers swap messages at random. Upgrade them one at a time from v2 to v3 (the change that added a required field). A message fails if its reader cannot read its writer's schema.

```python
import random

def failures(old, new, upgraded, n_servers=10, messages=20_000, seed=0):
    rng = random.Random(seed)
    schemas = [new] * upgraded + [old] * (n_servers - upgraded)
    return sum(bool(can_read(rng.choice(schemas), rng.choice(schemas))) for _ in range(messages)) / messages

print(f"{'servers on new':>14} {'v1->v2 (add with default)':>26} {'v2->v3 (add required)':>22}")
for u in [0, 1, 3, 5, 9, 10]:
    print(f"{u:>14} {failures(v['v1'], v['v2'], u):>26.1%} {failures(v['v2'], v['v3'], u):>22.1%}")
```

```text
servers on new  v1->v2 (add with default)  v2->v3 (add required)
             0                       0.0%                   0.0%
             1                       0.0%                   9.0%
             3                       0.0%                  20.9%
             5                       0.0%                  25.2%
             9                       0.0%                   9.0%
            10                       0.0%                   0.0%
```

Adding a field with a default never fails at any stage. Adding a required field fails exactly when an old writer's message reaches an upgraded reader: the probability is (old fraction) × (new fraction), which peaks at 25% with half the fleet upgraded and is 0 only before and after the upgrade. The standard fix is two steps: first release code that *reads* the field if present but does not require it, then, once every producer has been upgraded, tighten.

### Step 8: a service with three API versions

`services_actors.py` builds a tiny in-process "prediction service" whose versions have Avro-style request and response schemas. v2 adds an optional request field and a response field with a default. v3 adds a *required* request field and drops a response field. A call is safe when the server can read the client's request and the client can read the server's response. We decide that from the schemas alone with `can_read`, and then actually make the calls.

```python
from services_actors import API, call, classify, pick_version, safe_calls

print("v1 -> v2 request :", classify(API["v1"].request, API["v2"].request),
      "| v2 -> v3 request:", classify(API["v2"].request, API["v3"].request))
print("v1 -> v2 response:", classify(API["v1"].response, API["v2"].response),
      "| v2 -> v3 response:", classify(API["v2"].response, API["v3"].response))
print()
matrix = safe_calls()
print("client (row) calls server (column):")
print("        " + " ".join(f"{s:>5}" for s in API))
for c in API:
    print(f"  {c:>4}  " + " ".join(f"{'ok' if matrix[(c, s)] == 'ok' else 'FAIL':>5}" for s in API))
print()
print("old client, new server  :", call("v1", "v2", {"text": "free credits"}))
print("new client, old server  :", call("v2", "v1", {"text": "free credits", "threshold": 0.2}))
try:
    call("v2", "v3", {"text": "free credits"})
except ValueError as err:
    print("v2 client, v3 server    : failed:", err)
print("why v1 -> v3 fails:", matrix[("v1", "v3")])
print()
print("version from URL / Accept header / API key / nothing:",
      pick_version("/v2/predict", {}, {}, None), pick_version("/predict", {"Accept": "application/vnd.ml.v3+json"}, {}, None),
      pick_version("/predict", {}, {"key-9": "v2"}, "key-9"), pick_version("/predict", {}, {}, None))
```

Expected output:

```text
v1 -> v2 request : full | v2 -> v3 request: forward
v1 -> v2 response: full | v2 -> v3 response: backward

client (row) calls server (column):
           v1    v2    v3
    v1     ok    ok  FAIL
    v2     ok    ok  FAIL
    v3     ok    ok    ok

old client, new server  : {'label': 'spam'}
new client, old server  : {'label': 'spam', 'score': 0.0}
v2 client, v3 server    : failed: field 'tenant' is missing from the data and has no default
why v1 -> v3 fails: server cannot read request: field 'tenant' is missing from the data and has no default; client cannot read response: field 'label' is missing from the data and has no default

version from URL / Accept header / API key / nothing: v2 v3 v2 v1
```

`classify` reports which directions of a schema change are safe: `full` means new code can read old data and old code can read new data, `forward` only the second, `backward` only the first. So the v2 to v3 request change is forward-only (old code still reads new requests, new code cannot read old ones) and the response change is backward-only. An old v1 client against the v2 server works: the server fills the missing `threshold` from its default, and the client ignores the new `score`. A v2 client against the v1 server works too: the server ignores the `threshold` it has never heard of, and the client fills `score` from its default (note the answer is `0.0`, not a real score, which is a reminder that a default is a lie the reader agrees to believe). Against v3 both old clients fail, for two separate reasons the matrix lists: the server needs `tenant`, which no old client sends, and the old clients need `label`, which v3 no longer returns. The first is a backward-compatibility break for requests, the second a forward-compatibility break for responses, which is why a breaking change gets a new version and the old one stays up.

### Step 9: actors and a rolling upgrade

A ratings pipeline: a `validator` actor clamps each rating to 1 to 5 and forwards it to a `sink` that totals ratings per item and counts devices. Messages are Avro bytes tagged with a schema id from the registry of Step 6. The sink is on schema v2 (which has a `device` field); the validator is still on v1 and has never heard of `device`. Producers write v2. We run it twice: once with a validator that forwards the whole record, changing only the fields it understands, and once with a lazy validator that rebuilds the message from its own v1 view.

```python
from services_actors import (RATING_V1, RATING_V2, Actor, ActorSystem, clamp_handler, last_handler, sum_handler)

events = [{"user": "u1", "item": "m1", "rating": 9, "device": "phone"},
          {"user": "u2", "item": "m1", "rating": 3, "device": "web"},
          {"user": "u3", "item": "m2", "rating": 0, "device": "phone"}]

def pipeline(keep_unknown):
    system = ActorSystem()
    system.add(Actor("validator", RATING_V1, clamp_handler, forward_to="sink", keep_unknown=keep_unknown))
    system.add(Actor("sink", RATING_V2, sum_handler))
    for e in events:
        system.send("validator", RATING_V2, e)
    system.run()
    return system

for keep in (True, False):
    system = pipeline(keep)
    print(f"validator keeps unknown fields = {keep}: sink state {system.actors['sink'].state}")
```

Expected output:

```text
validator keeps unknown fields = True: sink state {'total': {'m1': 8, 'm2': 1}, 'devices': {'phone': 2, 'web': 1}}
validator keeps unknown fields = False: sink state {'total': {'m1': 8, 'm2': 1}, 'devices': {'unknown': 3}}
```

The totals are the same (9 became 5 and 0 became 1 in both runs), but the lazy validator destroyed the device information on the way through: the sink's v2 default `unknown` took its place. This is the read-modify-write hazard described under "Dataflow" above, in actor form: an old component that reads and re-writes a record must pass on what it does not understand.

Now the scheduling. In an actor system the order in which different actors get their turn is not fixed. Two independent chains must end in the same state however their turns are interleaved; a shared sink whose state does not depend on arrival order must too; a shared sink whose state does (last rating wins) need not.

```python
import json

def two_chains():
    system = ActorSystem()
    for c in "ab":
        system.add(Actor("validator_" + c, RATING_V1, clamp_handler, forward_to="sink_" + c))
        system.add(Actor("sink_" + c, RATING_V2, sum_handler))
    for e in events:
        system.send("validator_a", RATING_V2, e)
        system.send("validator_b", RATING_V1, {k: v for k, v in e.items() if k != "device"})
    return system

outcomes = set()
for seed in range(30):
    system = two_chains()
    system.run(seed=seed)
    outcomes.add(json.dumps({n: a.state for n, a in system.actors.items() if n.startswith("sink")}, sort_keys=True))
print("two independent chains, 30 random schedules ->", len(outcomes), "distinct final state")

def shared_last_wins(seed):
    system = ActorSystem()
    for name in ("producer_1", "producer_2"):
        system.add(Actor(name, RATING_V1, clamp_handler, forward_to="sink"))
    system.add(Actor("sink", RATING_V2, last_handler))
    system.send("producer_1", RATING_V1, {"user": "a", "item": "m", "rating": 1})
    system.send("producer_2", RATING_V1, {"user": "b", "item": "m", "rating": 5})
    system.run(seed=seed)
    return system.actors["sink"].state["m"]

print("shared 'last rating wins' sink, 30 schedules ->", sorted({shared_last_wins(s) for s in range(30)}))
```

Expected output:

```text
two independent chains, 30 random schedules -> 1 distinct final state
shared 'last rating wins' sink, 30 schedules -> [1, 5]
```

One of the strengths of the model is visible here: each actor handles one message at a time and owns its state, so no locks were needed, and any state that is a commutative fold (a sum, a count) is the same under every schedule. The last case is the price: when two producers race to one consumer, the outcome depends on the network, and it is up to the design to make the consumer's state insensitive to order, or to give the messages sequence numbers.

## Use it

Python's standard library and PyArrow cover the neighbours of what we built. First the language-specific format and the cost of binary packing by hand:

```python
import pickle

fixed = struct.pack(">I", 1337)
print("pickle of the person record:", len(pickle.dumps(person)), "bytes vs", len(json_encode(person)), "bytes of JSON")
print("a 32-bit integer packed with struct:", fixed.hex(" "), "-> with no schema you must know it is an int, and its width")
print("json from the standard library equals ours:", json.dumps(person, separators=(",", ":")).encode() == json_encode(person))
```

```text
pickle of the person record: 96 bytes vs 81 bytes of JSON
a 32-bit integer packed with struct: 00 00 05 39 -> with no schema you must know it is an int, and its width
json from the standard library equals ours: True
```

Pickle is larger than compact JSON here and ties the data to Python; `struct` is compact but is exactly the "you must know the layout" problem that schemas solve.

For columnar analytics data the Parquet format stores its schema in each file, so files written at different times can differ. PyArrow can read them together against one schema, filling missing columns with nulls. This is Avro-style resolution, done by the reader.

```python
import os
import tempfile

import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

folder = tempfile.mkdtemp()
pq.write_table(pa.table({"user_id": [1, 2], "country": ["DE", "FR"]}), os.path.join(folder, "day1.parquet"))
pq.write_table(pa.table({"user_id": [3], "country": ["US"], "clicked": [True]}), os.path.join(folder, "day2.parquet"))
files = [os.path.join(folder, "day1.parquet"), os.path.join(folder, "day2.parquet")]

unified = pa.schema([("user_id", pa.int64()), ("country", pa.string()), ("clicked", pa.bool_())])
print("read with the new schema:", ds.dataset(files, schema=unified, format="parquet").to_table().to_pydict())
print("schema guessed from the first file only:", ds.dataset(files, format="parquet").schema.names)
```

```text
read with the new schema: {'user_id': [1, 2, 3], 'country': ['DE', 'FR', 'US'], 'clicked': [None, None, True]}
schema guessed from the first file only: ['user_id', 'country']
```

With the explicit schema, the old file's missing column reads as null. Without it, PyArrow's dataset reader takes the schema from the first file, so the new column silently disappears: the same lesson as Step 5, in a tool you will use for training data. Always pass the schema you intend.

## Common mistakes

- **Adding a required field.** It breaks backward compatibility the moment old data is read (Step 4). Add optional fields with defaults.
- **Reusing or renumbering a field in a tagged format.** Old data is reinterpreted without any error (Step 5).
- **Decoding Avro data without the writer's schema.** Ship the schema (file header, registry id, handshake) with the data.
- **Believing JSON is "schemaless, so safe".** The schema lives in the code that reads it; a renamed key or a changed unit breaks readers silently. Validate at the boundary and version payloads.
- **Putting 64-bit ids in JSON numbers.** Parsers that use doubles corrupt values above 2⁵³. Send big identifiers as strings.
- **Dropping unknown fields when copying a record.** An old service that reads a record, edits one field and writes it back deletes the fields it never knew. Preserve unknown fields or update in place.
- **Treating a remote call like a local one.** A timeout does not say whether the call happened; make operations idempotent.

## Summary

- Encoding turns in-memory data into bytes; compatibility means old and new code can read each other's data. **Backward**: new code reads old data. **Forward**: old code reads new data. Rolling upgrades and long-lived data need both.
- JSON is universal but ambiguous about numbers and binary. MessagePack shrinks it a little (66 vs 81 bytes here). Tagged formats (Protocol Buffers, Thrift) and Avro use schemas to reach 33 and 32 bytes by leaving out field names.
- Tagged formats identify fields by number: never reuse or change a number, new fields get new numbers and must be optional. Avro identifies fields by position and resolves writer and reader schemas by name; defaults make added and removed fields compatible; the writer's schema must travel with the data (file header or registry id).
- Safe evolution rule in all formats: add optional fields or fields with defaults; remove only optional fields.
- The dangerous failures are silent: a reused field number is read as a different field, a wrong Avro schema decodes to wrong values.
- ML link: feature logs, event streams, Parquet training sets and model I/O contracts all outlive the code that wrote them, so schema compatibility is a data-quality control (see [5.7 File formats and pipelines](../../05-data-science/07-file-formats-and-pipelines/README.md) and, for stream consumers, [15.10 Stream processing](../10-stream-processing/README.md)).

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Kleppmann, M. (2017). *Designing Data-Intensive Applications*. O'Reilly. Chapter 4, "Encoding and Evolution".
- MessagePack specification. https://github.com/msgpack/msgpack/blob/master/spec.md
- Protocol Buffers documentation. Encoding. https://protobuf.dev/programming-guides/encoding/
- Apache Avro specification. https://avro.apache.org/docs/current/specification/
- Apache Parquet documentation. https://parquet.apache.org/docs/
- Apache Arrow documentation. Tabular datasets. https://arrow.apache.org/docs/python/dataset.html
