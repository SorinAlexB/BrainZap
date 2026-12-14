# 15.3 Storage engines: B-trees and LSM trees

> Track: **Deep** · Time: ~80 min · Prerequisites: [15.1 Reliable, scalable, maintainable systems](../01-reliability-scalability-maintainability/README.md), [1.1 Complexity and Big-O](../../01-cs-foundations/01-complexity-and-big-o/README.md), [1.8 SQL and relational databases](../../01-cs-foundations/08-sql-and-databases/README.md)
>
> You will be able to: build an append-only log with a hash index, an LSM tree with SSTables, a Bloom filter and compaction, and a B+tree; measure write and read amplification on the same workload; explain when each wins; and explain why column storage suits analytics.

This chapter accompanies chapter 3 of Kleppmann's *Designing Data-Intensive Applications* (DDIA, 2017), "Storage and Retrieval". Text is paraphrased; the engines, workload and measurements are our own. The engines are teaching models: "disk" is a set of counters, there is no crash safety beyond what we state (Step 7 adds the checksum idea), and no concurrency.

**Origin.** B-trees were introduced by Bayer and McCreight in 1972 ([Bayer and McCreight 1972](#references)). The log-structured merge-tree was described by O'Neil and colleagues in 1996 ([O'Neil et al. 1996](#references)); its memtable-plus-SSTable form was popularised by Google's Bigtable ([Chang et al. 2006](#references)). Bloom filters are from Bloom (1970) ([Bloom 1970](#references)). The hash-indexed append-only log is the design of Bitcask, the storage engine of the Riak database.

## Why this matters

A feature store takes millions of small writes a second and answers key lookups in milliseconds; a training pipeline scans one column of a billion-row table; a model registry does a few hundred writes a day. These are three different storage problems. The engine inside the database decides how much extra data it writes per byte you store (write amplification, which wears out SSDs and caps throughput), how many disk reads a lookup costs, and whether a scan reads the columns you need or everything. Knowing the structures lets you read a database's tuning guide and predict what it will do, not just copy settings.

## Intuition

The simplest database is two shell functions: append a key and value to a file, and search the file from the end for the newest line with a key. Writes are as fast as a disk can be (sequential appends), but a read scans the whole file. Every storage engine is a way of making reads fast without losing too much of that write speed.

```mermaid
flowchart LR
  A[append-only log] -->|add a hash index in memory| B[hash-indexed log, Bitcask]
  A -->|keep it sorted, merge in the background| C[SSTables and LSM tree]
  A -->|update fixed-size pages in place| D[B-tree]
```

- **Hash-indexed log.** Keep an in-memory map from each key to where its newest value sits in the log. One read per lookup; no range queries; all keys must fit in memory.
- **LSM tree.** Collect writes in a sorted in-memory table, write it out as an immutable sorted file, and merge files in the background. Writes are sequential; reads may check several files.
- **B-tree.** Keep sorted keys in fixed-size pages arranged as a tree and overwrite pages where they are. A lookup reads a handful of pages; a write rewrites a whole page.

## The idea, precisely

### Three costs

For a workload of puts and gets, three ratios summarise an engine.

- **Write amplification** = bytes written to storage / bytes the application wrote. A value rewritten by compaction, or a whole page rewritten for one small change, raises it.
- **Read amplification** = blocks (or pages) read per lookup.
- **Space amplification** = bytes stored / bytes of live data. Old versions of overwritten keys waiting to be cleaned up raise it.

No engine minimises all three at once. A **block** or **page** is the unit a disk transfers, commonly 4 KB for SSDs and file systems.

### Append-only log with a hash index

Writes append `(key, value)` records to the current **segment** file; when a segment reaches a size limit a new one starts. A hash map in memory sends each key to the segment and offset of its newest record. A get is one hash lookup and one disk read. A delete appends a **tombstone**, a special record meaning "deleted". Old records of overwritten keys stay behind, so a background **compaction** copies only the newest record of each live key into new segments and discards the old ones. After a crash the index is lost; it can be rebuilt by scanning segments from oldest to newest (or restored from a snapshot). The log is easy to make safe: records are only appended, never changed in place. The limits: the index must fit in memory, and range queries must scan everything. Two details make it usable. A crash can leave a half-written record at the end of the file, so each record carries a **checksum** and recovery stops at the first record that is short or does not match (Step 7). And one writer thread can append while many readers serve gets, because a record that has been written is never changed and compaction writes new files instead of editing old ones.

### SSTables and LSM trees

A **sorted string table** (SSTable) is a file of entries sorted by key, written once and never changed. Because it is sorted, you can keep one index entry per block (a **sparse index**), find the block that could hold a key by binary search, and read only that block. Several sorted files can be merged into one in a single pass like the merge step of merge sort, keeping the newest value of each key.

An **LSM tree** (log-structured merge-tree) uses this as follows:

1. Writes go to an in-memory sorted table, the **memtable**, and to an append-only **write-ahead log** so the memtable survives a crash.
2. When the memtable reaches its size limit, it is written out as a new SSTable and the write-ahead log is discarded.
3. A read checks the memtable, then SSTables from newest to oldest.
4. In the background, SSTables are merged (**compaction**) so reads check fewer files and overwritten or deleted entries disappear. Two common strategies are size-tiered compaction (merge tables of similar size into a bigger one; our code does this) and leveled compaction (small tables arranged in levels with non-overlapping key ranges).
5. A delete writes a tombstone, which is only dropped when it has reached the bottom of the tree, because an older value of the key may still exist below.

A read for a key that does not exist would have to check every SSTable. A **Bloom filter** avoids most of that: a bit array of m bits with k hash functions. Adding a key sets k bits; testing a key checks the same k bits. If any is 0 the key is definitely absent; if all are 1 it is probably present. No false negatives, some false positives. With n keys, after all insertions a given bit is still 0 with probability (1 − 1/m)^(kn) ≈ e^(−kn/m), so the false-positive probability is

```text
p ≈ (1 − e^(−kn/m))^k
```

and k = (m/n)·ln 2 minimises it, giving p ≈ 0.6185^(m/n). With 10 bits per key, k = 7 and p ≈ 0.8%.

The write amplification of a tiered LSM tree is roughly the number of levels an entry is rewritten through, plus the write-ahead log and flush; reads cost about one block per table that passes the Bloom filter.

### B-trees

A **B-tree** breaks the data into fixed-size pages (typically 4 KB) and organises them as a tree. Each page holds sorted keys and references to child pages; a lookup starts at the root and follows references down to a leaf page that holds the value. The number of references per page is the **branching factor**. A tree with branching factor b and n keys has height about log_b(n): with b = 500, four levels of 4 KB pages hold up to 500⁴ pages, about 256 TB, so lookups read about four pages. Our code is a **B+tree**: values live in the leaves, upper pages only hold separator keys, and leaves are linked so a range scan walks along them.

An insert finds the leaf and adds the entry there. If the page is full it **splits** into two half-full pages and the parent gets a new separator, possibly splitting in turn. Because pages are overwritten in place, a crash in the middle of a split can leave the tree corrupt, so B-trees keep a write-ahead log of changes to repair after a crash. They write a whole page for a small change, which is why their write amplification is high for small random updates, and why most databases buffer dirty pages and write them in batches.

Three further details. **Concurrency:** if several threads use the tree at once, a thread in the middle of a split must not be seen half done, so B-trees protect their pages with lightweight locks called **latches** (short-lived, held for the duration of one tree operation, unlike transaction locks, which last until commit). **Copy-on-write:** some databases (LMDB is the usual example) never overwrite a page. A modified page is written to a new place, and so is each of its ancestors up to the root, which is then the new root; the old root still describes the old tree, which gives free snapshots and makes crash recovery easy because the old tree is intact until the new root is installed (Step 8). **Abbreviated keys:** a page above the leaves only needs enough of each key to tell which child to follow, so it can store a prefix, fit more keys per page, and have a higher branching factor and fewer levels.

### Which one when

| | Hash log | LSM tree | B-tree |
| --- | --- | --- | --- |
| Writes | sequential appends | sequential, in batches | random page overwrites |
| Point read | 1 block (index in memory) | several tables, fewer with Bloom filters | height of the tree |
| Range scan | not supported | merge across tables | follow leaf links |
| Write amplification | low | moderate, from compaction | high for random small writes |
| Space | old data until compaction | old data until compaction | pages partly empty |

DDIA's rule of thumb is that LSM trees suit write-heavy workloads and B-trees give more predictable reads, but you should measure your own workload. More points favour one side or the other:

- **Compression and fragmentation.** An LSM tree writes sorted tables sequentially and compresses them well, and it has no half-empty pages left behind by splits, so it often uses less space for the same data.
- **Compaction debt.** Compaction shares disk bandwidth with foreground traffic. If the incoming write rate exceeds the rate at which compaction can merge, unmerged tables pile up: reads must check more of them and the disk eventually fills. Many engines do not slow writers down by default, so monitor the table count (Step 9).
- **Locking.** In a B-tree each key lives in exactly one place, so a transaction's lock on a key or key range can be attached to the tree directly, which is why this structure sits under the isolation levels of [15.7](../07-transactions/README.md). An LSM tree can hold several versions of a key in different tables at once. A compaction in an LSM tree can compete with foreground reads and writes for disk bandwidth and so affect tail latency (15.1).

### Other indexing structures

Everything so far indexes one key and returns one value. Real systems add more.

- **Secondary indexes** map a column value to the rows that have it; values need not be unique, so an entry is either a list of row ids or the key made unique by appending the row id. Where the row itself lives matters. A **heap file** stores rows in no particular order and every index holds a pointer to a row's place, so several indexes share one copy of the row. A **clustered index** stores the row inside the index (for example, the primary key's B-tree holds the whole row), which saves one hop on reads and costs space and write work when a row is stored in several places. A **covering index** keeps some columns inside a secondary index, so a query that needs only those columns never touches the table. These are trade-offs between read speed and the duplication and write cost they add. Step 10 shows each as a query plan.
- **Concatenated indexes** combine several columns into one key, such as (last name, first name). The index is sorted by last name, then by first name within it, so it answers "last name = X" and "last = X and first = Y" and a range on first name within one last name, but not "first name = Y" alone: matching first names are scattered all over the index.
- **Multi-dimensional indexes** answer queries on several columns at once, such as "latitude between a and b and longitude between c and d". A single B-tree on (latitude, longitude) can narrow one dimension only. One remedy is to map the two numbers to one with a **space-filling curve**. The **Z-order** (Morton) curve interleaves the bits of the coordinates: the lowest bit of x, the lowest of y, the next of x, and so on. Nearby points mostly get nearby keys, so an ordinary sorted index can serve a box query, at the price of scanning some keys that lie outside the box (Step 11). Specialised structures such as **R-trees** (Guttman 1984) group nearby rectangles in a tree, and are what spatial databases use. The same need appears whenever two numeric features are filtered together, such as price and rating in a product search.
- **Full-text and fuzzy search.** A text index is an inverted index, a map from each term to the documents that contain it ([13.5](../../13-llm-and-agent-engineering/05-advanced-rag/README.md) builds one). To match misspelled terms the search must find terms within a small **edit distance** of the query ([1.9](../../01-cs-foundations/09-dynamic-programming/README.md) defines it). Lucene does this by representing the term dictionary as a finite automaton, which is a close relative of a trie, and intersecting it with an automaton for "within k edits" of the query; Step 12 does the same job with a trie and one row of the edit-distance table per node.
- **In-memory databases** (Redis, Memcached, VoltDB and others) keep all data in RAM. They are not fast mainly because they avoid reading from disk: an ordinary disk-based engine with enough memory already serves reads from the operating system's cache. They are fast because they avoid the work of encoding data structures into a form that can be written to disk, and because they can offer data structures that are awkward on disk, such as priority queues and sets. Durability comes from a log, periodic snapshots or replication ([15.5](../05-replication/README.md)). Some can also handle data bigger than memory with **anti-caching**: evict the least recently used records to disk and bring them back when a query needs them, like the operating system's swapping but at record granularity.

### Column storage

Transaction processing (OLTP) reads and writes a few rows by key. Analytics (OLAP) scans millions of rows but a few columns, e.g. the sum of one column. Row storage keeps all columns of a row together, so scanning one column still reads every column. **Column storage** keeps each column in its own file. A scan reads only the columns it needs, and a column of similar values compresses well: if a column with few distinct values is sorted, **run-length encoding** (RLE) replaces each run of identical values by (value, count). A **bitmap** per distinct value (1 where the row has that value) turns `WHERE product IN (a, b)` into a bitwise OR of two bitmaps. The price is slower single-row writes: a row is spread over many files.

## Build it

The code is in [`src/storage_engines.py`](src/storage_engines.py) (Steps 1 to 6) and [`src/storage_extras.py`](src/storage_extras.py) (Steps 7 to 12). Every engine counts bytes written and read in an `IOStats` record. One stored entry costs `len(key) + len(value) + 8` bytes.

### Step 1: the append-only log and its hash index

```python
import numpy as np

from storage_engines import (BTree, BloomFilter, HashLogStore, LSMTree, bitmaps, bloom_false_positive_rate,
                             rle_decode, rle_encode, scan_bytes_column_layout, scan_bytes_row_layout)

rng = np.random.default_rng(0)
N, DISTINCT = 20_000, 5_000
keys = [f"key{k:06d}" for k in rng.integers(0, DISTINCT, N)]
values = [f"value-{i:014d}" for i in range(N)]
reference = dict(zip(keys, values))                      # the latest value of every key

log = HashLogStore(max_segment_bytes=64 * 1024)
for k, v in zip(keys, values):
    log.put(k, v)

print("puts:", N, " distinct keys:", len(log.index), " segments:", len(log.segments))
print("log size:", log.size_bytes(), "bytes; live data", len(reference) * 37, "bytes")
log.compact()
print("after compaction:", log.size_bytes(), "bytes in", len(log.segments), "segments")
print("all keys still read back correctly:", all(log.get(k) == v for k, v in reference.items()))
print("index rebuilt by scanning equals live index:", log.rebuild_index() == log.index)
print("write amplification including compaction:", round(log.stats.write_amplification, 2))
```

```text
puts: 20000  distinct keys: 4909  segments: 12
log size: 740000 bytes; live data 181633 bytes
after compaction: 182854 bytes in 4 segments
all keys still read back correctly: True
index rebuilt by scanning equals live index: True
write amplification including compaction: 1.22
```

A record is 37 bytes here, so the 20,000 puts wrote 740,000 bytes while the 4,909 distinct keys (5,000 were possible, a few were never drawn) need 181,633. Compaction keeps the newest record per key. The segment being written (the last one) is not compacted, so a little extra remains. Write amplification is the best of the three engines, because the only repeated writes are the ones compaction copies.

### Step 2: a Bloom filter and its false-positive rate

We check the formula by adding 5,000 keys and probing 100,000 keys that were never added.

```python
members = [f"member{i:06d}" for i in range(5000)]
strangers = [f"stranger{i:06d}" for i in range(100_000)]
print(f"{'bits/key':>8} {'k':>3} {'measured':>9} {'formula':>8}")
for bits in [4, 8, 10, 14]:
    bf = BloomFilter(len(members), bits)
    for m in members:
        bf.add(m)
    assert all(bf.might_contain(m) for m in members)          # no false negatives
    measured = sum(bf.might_contain(s) for s in strangers) / len(strangers)
    print(f"{bits:>8} {bf.k:>3} {measured:>9.4f} {bloom_false_positive_rate(len(members), bf.m, bf.k):>8.4f}")
```

```text
bits/key   k  measured  formula
       4   3    0.1454   0.1469
       8   6    0.0220   0.0216
      10   7    0.0083   0.0082
      14  10    0.0012   0.0012
```

The measured rate matches the formula, and each added bit per key cuts the false-positive rate by a constant factor (about 0.62). Ten bits per key is a common trade: 1.25 bytes per key to skip about 99% of useless table reads.

### Step 3: the LSM tree

The same 20,000 puts, with a 256-entry memtable and four tables per level triggering a merge. We compare with compaction off, and with the Bloom filters off.

```python
def load(engine):
    for k, v in zip(keys, values):
        engine.put(k, v)
    engine.flush()
    return engine

lsm = load(LSMTree(memtable_limit=256, fanout=4, block_entries=16, bits_per_key=10))
no_compact = load(LSMTree(256, 4, 16, 10, compaction=False))
no_bloom = load(LSMTree(256, 4, 16, 0))

s = lsm.stats
print("tables per level:", lsm.levels_shape(), " entries stored:", lsm.stored_entries(), "for", len(reference), "live keys")
print(f"write amplification {s.write_amplification:.2f} = log {s.log_bytes / s.user_bytes:.2f} + flush "
      f"{s.flush_bytes / s.user_bytes:.2f} + compaction {s.compact_bytes / s.user_bytes:.2f}")
print("all keys read back correctly:", all(lsm.get(k) == v for k, v in reference.items()))
print("without compaction:", no_compact.n_tables(), "tables,", no_compact.stored_entries(), "entries stored,",
      f"write amplification {no_compact.stats.write_amplification:.2f}")
```

```text
tables per level: [1, 3, 0, 1]  entries stored: 7667 for 4909 live keys
write amplification 3.68 = log 1.00 + flush 0.97 + compaction 1.71
all keys read back correctly: True
without compaction: 77 tables, 19466 entries stored, write amplification 1.97
```

Without compaction the writes are cheapest (just the log and the flushes) but there are dozens of tables and every overwritten value is still stored. With compaction, the number of stored entries drops toward the number of live keys, and the write amplification of about 3.7 is the log, the flush, and each entry's passes through the levels. Now the read side: reads of keys that exist and of keys that do not.

```python
present = [f"key{k:06d}" for k in rng.choice(sorted({int(x[3:]) for x in reference}), 2000)]
absent = [k + "a" for k in present]  # inside the key range, never stored

def blocks_per_get(engine, probe):
    engine.stats.block_reads = 0
    for k in probe:
        engine.get(k)
    return engine.stats.block_reads / len(probe)

print(f"{'engine':<22} {'present key':>12} {'absent key':>11}   (blocks read per get)")
for name, engine in [("LSM", lsm), ("LSM, no compaction", no_compact), ("LSM, no Bloom filter", no_bloom)]:
    print(f"{name:<22} {blocks_per_get(engine, present):>12.2f} {blocks_per_get(engine, absent):>11.2f}")
```

```text
engine                  present key  absent key   (blocks read per get)
LSM                            1.04        0.06
LSM, no compaction             1.18        0.69
LSM, no Bloom filter           4.02        4.98
```

The absent keys (each present key with an `a` appended) fall inside the stored key range, so a range check could not reject them; only the Bloom filter can. It turns almost every absent-key lookup into zero disk reads, while without it a missing key costs a block read in every table. Compaction brings reads for present keys toward one block.

### Step 4: the B+tree

```python
tree = BTree(max_keys=100, page_bytes=4096, flush_every=1)
for k, v in zip(keys, values):
    tree.put(k, v)
tree.flush()
tree.check_invariants()
print("height:", tree.height(), " pages:", tree.n_pages, " all keys correct:", all(tree.get(k) == v for k, v in reference.items()))

print(f"{'dirty pages flushed every':>26} {'write amplification':>20}")
for every in [1, 100, 1000, N]:
    t = BTree(100, 4096, flush_every=every)
    for k, v in zip(keys, values):
        t.put(k, v)
    t.flush()
    print(f"{every:>26} {t.stats.write_amplification:>20.1f}")
```

```text
height: 2  pages: 71  all keys correct: True
 dirty pages flushed every  write amplification
                         1                112.5
                       100                 50.2
                      1000                  7.4
                     20000                  1.4
```

The B+tree is two levels high for 4,909 keys (one root and 70 leaves) and a get reads two pages. Each put changes one 37-byte entry, but with a flush after every put the whole 4 KB leaf page is written: 4096 / 37 is about 111 times the data, plus the log. Batching lets many puts share one page write. This is the buffering a real database does with its page cache; the extreme (one flush at the end) writes each changed page once.

Key order matters too. With the same 20,000 puts in sorted order, each batch of 1,000 puts lands in a few adjacent leaves instead of in every leaf.

```python
sorted_puts = sorted(zip(keys, values))                  # the same 20,000 puts, in key order
for name, puts in [("random order", list(zip(keys, values))), ("sorted order", sorted_puts)]:
    t = BTree(100, 4096, flush_every=1000)
    for k, v in puts:
        t.put(k, v)
    t.flush()
    print(f"{name:<13} write amplification {t.stats.write_amplification:.1f}   pages {t.n_pages}")
```

```text
random order  write amplification 7.4   pages 71
sorted order  write amplification 1.8   pages 99
```

Sorted insertion needs far fewer page writes, but this simple split rule leaves each left-hand page about half full (99 pages instead of 71). Real implementations special-case appends to the right edge to keep pages full.

### Step 5: the three engines on one workload

```python
engines = {"hash log": log, "LSM tree": lsm, "B-tree (flush every 1000)": None}
bt = BTree(100, 4096, flush_every=1000)
for k, v in zip(keys, values):
    bt.put(k, v)
bt.flush()
engines["B-tree (flush every 1000)"] = bt

print(f"{'engine':<26} {'write amp':>9} {'blocks/get':>10} {'blocks/miss':>11}")
for name, e in engines.items():
    print(f"{name:<26} {e.stats.write_amplification:>9.2f} {blocks_per_get(e, present):>10.2f} {blocks_per_get(e, absent):>11.2f}")

lo, hi = "key001000", "key001100"
expected = sorted((k, v) for k, v in reference.items() if lo <= k < hi)
for name, e in [("LSM tree", lsm), ("B-tree", bt)]:
    e.stats.block_reads = 0
    result = e.scan(lo, hi)
    print(f"range scan [{lo}, {hi}) in {name}: {len(result)} entries, {e.stats.block_reads} blocks, correct: {result == expected}")
```

```text
engine                     write amp blocks/get blocks/miss
hash log                        1.22       1.00        0.00
LSM tree                        3.68       1.04        0.06
B-tree (flush every 1000)       7.36       2.00        2.00
range scan [key001000, key001100) in LSM tree: 98 entries, 13 blocks, correct: True
range scan [key001000, key001100) in B-tree: 98 entries, 4 blocks, correct: True
```

The hash log row reflects its state after the compaction in Step 1. It reads one block per present key and none for absent keys (the index answers), at the lowest write amplification, but it has no `scan` at all: a range query would read every segment. Both sorted structures answer the range query by merging or following sorted data. The LSM tree reads its blocks from several tables; the B-tree reads the descent plus the leaves.

### Step 6: rows versus columns

A table with 1,000,000 rows and 10 integer columns of 4 bytes. Summing one column:

```python
n_rows, n_cols, width = 1_000_000, 10, 4
row_bytes = scan_bytes_row_layout(n_rows, n_cols, width)
col_bytes = scan_bytes_column_layout(n_rows, 1, width)
print(f"row layout reads {row_bytes / 1e6:.0f} MB, column layout reads {col_bytes / 1e6:.0f} MB ({row_bytes // col_bytes}x less)")

product = np.sort(rng.integers(0, 5, 100_000))           # low-cardinality column, sorted
runs = rle_encode(product)
print("runs:", runs)
print("RLE round trip exact:", np.array_equal(rle_decode(runs), product),
      "| stored values:", 2 * len(runs), "instead of", len(product))

unsorted = rng.integers(0, 5, 100_000)
print("same values unsorted -> runs:", len(rle_encode(unsorted)))

bm = bitmaps(unsorted)
rows = bm[1] | bm[3]                                     # WHERE product IN (1, 3)
print("bitmap OR matches direct filter:", np.array_equal(rows, np.isin(unsorted, [1, 3])), "| rows:", int(rows.sum()))
```

```text
row layout reads 40 MB, column layout reads 4 MB (10x less)
runs: [(0, 19959), (1, 19954), (2, 20021), (3, 20111), (4, 19955)]
RLE round trip exact: True | stored values: 10 instead of 100000
same values unsorted -> runs: 80157
bitmap OR matches direct filter: True | rows: 39925
```

Sorting is what makes RLE work: the sorted column collapses to five runs, while the same values in random order barely compress. Column stores therefore pick a sort order for the table (DDIA's example is date first) and compress the leading sort column best.

### Step 7: a checksum, and a torn write

A crash in the middle of an append leaves a partial record at the end of the log. `ChecksumLog` stores a CRC32 of the key and value in every record's header (`zlib.crc32`). Recovery replays records from the start and stops at the first one that is short or whose checksum is wrong, then discards the tail.

```python
from storage_extras import ChecksumLog

clog = ChecksumLog()
for i in range(6):
    clog.put(f"model-{i}", f"checkpoint-{i}")
whole = bytes(clog.data)

state, good, torn = ChecksumLog.recover(whole)
print("intact log     :", len(state), "records, valid bytes", good, "of", len(whole), "| torn tail:", torn)

cut = whole[:-5]                                  # the machine died 5 bytes before the end of the last record
state, good, torn = ChecksumLog.recover(cut)
print("torn write     :", len(state), "records, valid bytes", good, "of", len(cut), "| torn tail:", torn,
      "| lost:", sorted(set(f"model-{i}" for i in range(6)) - set(state)))

flipped = bytearray(whole)
flipped[len(whole) // 2] ^= 1                     # bit rot inside the middle of the log
state, good, torn = ChecksumLog.recover(bytes(flipped))
print("one bit flipped:", len(state), "records before the damage, torn tail:", torn)
```

Expected output:

```text
intact log     : 6 records, valid bytes 186 of 186 | torn tail: False
torn write     : 5 records, valid bytes 155 of 181 | torn tail: True | lost: ['model-5']
one bit flipped: 3 records before the damage, torn tail: True
```

The cut record was never acknowledged to a client in a real system (the write was not durable until it was complete), so dropping it is correct. A flipped bit in the middle is caught as well, but the sketch then ignores every later record, even though they may be fine; real engines either repair from a replica or skip the bad record and carry on, depending on the guarantee they sell.

### Step 8: a copy-on-write B-tree

`insert_cow` never modifies a node. It builds copies of the nodes along the path from the root to the leaf (plus the new nodes created by a split) and returns a new root. The old root keeps describing the old tree.

```python
from storage_extras import EMPTY_TREE, cow_get, cow_height, cow_items, insert_cow

root, versions, copied = EMPTY_TREE, [], []
for i in range(40):
    key = (i * 7) % 40                              # a scrambled order
    root, n = insert_cow(root, key, f"v{i}", max_keys=4)
    versions.append(root)
    copied.append(n)

print("height:", cow_height(root), "| keys:", len(cow_items(root)), "| nodes written per insert: min", min(copied),
      "max", max(copied), f"avg {sum(copied) / len(copied):.2f}")
old = versions[9]                                    # the snapshot after the 10th insert
print("snapshot after 10 inserts has", len(cow_items(old)), "keys; the current tree has", len(cow_items(root)))
print("key 5 now:", cow_get(root, 5), "| in the old snapshot:", cow_get(old, 5))
root2, _ = insert_cow(root, 0, "changed")
print("an update leaves the previous version intact:", cow_get(root, 0), "->", cow_get(root2, 0))
print("items sorted:", [k for k, _ in cow_items(root)] == sorted(range(40)))
```

Expected output:

```text
height: 3 | keys: 40 | nodes written per insert: min 1 max 5 avg 2.92
snapshot after 10 inserts has 10 keys; the current tree has 40
key 5 now: v35 | in the old snapshot: None
an update leaves the previous version intact: v0 -> changed
items sorted: True
```

An insert writes only the pages on one root-to-leaf path (about the tree's height, plus a few more when a node splits) and shares every other page with the old version, so holding on to an old root is a cheap, consistent snapshot. The cost is that every update rewrites its whole path, and that something must eventually reclaim pages that no live root points to.

### Step 9: compaction debt

Every tick one 100-byte memtable is flushed as a new table. Compaction may rewrite only a fixed number of bytes per tick and merges four equal-sized tables into one. We watch the number of tables, which is also the number of places a read may have to look.

```python
from storage_extras import compaction_debt

print(f"{'merge budget/tick':>18} " + " ".join(f"{'t=' + str(t):>6}" for t in (100, 200, 400, 800)))
for budget in (100, 200, 400):
    counts = compaction_debt(100, budget, 800)
    print(f"{budget:>18} " + " ".join(f"{counts[t - 1]:>6}" for t in (100, 200, 400, 800)))
```

Expected output:

```text
 merge budget/tick  t=100  t=200  t=400  t=800
               100     25     50    100    200
               200      7     14     25     50
               400      4      5      4      5
```

With a budget of 400 bytes per tick, four times the flush rate, the table count stays bounded (four or five at the ticks shown, never above 14 at any tick of this run): each byte is rewritten once per level, and the tree has about log₄(n) levels, so keeping up needs a budget a few times the write rate. At 100 or 200 bytes per tick the count grows in proportion to time: compaction debt that never gets repaid, with read cost growing with it.

### Step 10: heap file, clustered and covering indexes, as query plans

SQLite is enough to see where a query goes. Its ordinary table is itself a B-tree keyed by a hidden row id, and a secondary index maps the indexed column to that row id, so "index then table" is two tree lookups. A `WITHOUT ROWID` table stores the row inside the primary-key tree (clustered).

```python
import sqlite3

def plan(conn, sql, params=()):
    return [r[3] for r in conn.execute("EXPLAIN QUERY PLAN " + sql, params)]

db2 = sqlite3.connect(":memory:")
db2.executescript("""
CREATE TABLE heapish   (id INTEGER PRIMARY KEY, last TEXT, first TEXT, age INT, bio TEXT);
CREATE INDEX heapish_last ON heapish(last);
CREATE TABLE clustered (last TEXT, first TEXT, age INT, bio TEXT, PRIMARY KEY (last, first)) WITHOUT ROWID;
CREATE TABLE covered   (id INTEGER PRIMARY KEY, last TEXT, first TEXT, age INT, bio TEXT);
CREATE INDEX covered_idx ON covered(last, age, first);
CREATE TABLE concat    (id INTEGER PRIMARY KEY, last TEXT, first TEXT, age INT);
CREATE INDEX concat_idx ON concat(last, first);
""")
print("secondary index, then fetch the row :", plan(db2, "SELECT bio FROM heapish WHERE last = ?", ("Ng",)))
print("clustered: the row is in the index  :", plan(db2, "SELECT bio FROM clustered WHERE last = ?", ("Ng",)))
print("covering: needed columns in index   :", plan(db2, "SELECT first, age FROM covered WHERE last = ?", ("Ng",)))
print("not covered (bio is not in index)   :", plan(db2, "SELECT bio FROM covered WHERE last = ?", ("Ng",)))
print()
print("concatenated index (last, first):")
for where, params in [("last = ? AND first = ?", ("Ng", "Lu")), ("last = ?", ("Ng",)), ("first = ?", ("Lu",))]:
    print(f"  WHERE {where:<22}", plan(db2, "SELECT age FROM concat WHERE " + where, params))
```

Expected output (plan wording varies between SQLite versions):

```text
secondary index, then fetch the row : ['SEARCH heapish USING INDEX heapish_last (last=?)']
clustered: the row is in the index  : ['SEARCH clustered USING PRIMARY KEY (last=?)']
covering: needed columns in index   : ['SEARCH covered USING COVERING INDEX covered_idx (last=?)']
not covered (bio is not in index)   : ['SEARCH covered USING INDEX covered_idx (last=?)']

concatenated index (last, first):
  WHERE last = ? AND first = ? ['SEARCH concat USING INDEX concat_idx (last=? AND first=?)']
  WHERE last = ?               ['SEARCH concat USING INDEX concat_idx (last=?)']
  WHERE first = ?              ['SCAN concat']
```

The first line is the heap-like case: `USING INDEX` means the engine finds row ids in the index and then looks each row up in the table. In the clustered table the search goes straight to the row. In the covering case the plan says `COVERING INDEX`: the answer is read from the index alone, and the same query asking for `bio` cannot do that. For the concatenated index, `first = ?` alone has no usable prefix, so the engine scans the table.

### Step 11: Z-order keys for a bounding box

Bucket 20,000 random (latitude, longitude) points to 10 bits per axis, interleave the bits into one integer, and keep the integers sorted. A box query scans the key range from the box's lower corner to its upper corner and filters.

```python
import numpy as np

from storage_extras import box_query_z, bucket, z_decode, z_key

bits = 10
print("z_key((0b11, 0b00), 2 bits):", z_key((3, 0), 2), "| z_key((0b00, 0b11), 2 bits):", z_key((0, 3), 2),
      "| round trip:", z_decode(z_key((613, 97), bits), 2, bits))

rg = np.random.default_rng(0)
lat, lon = rg.uniform(-90, 90, 20_000), rg.uniform(-180, 180, 20_000)
points = [(bucket(a, -90, 90, bits), bucket(o, -180, 180, bits)) for a, o in zip(lat, lon)]
zs = sorted(z_key(p, bits) for p in points)

box_lo = (bucket(40, -90, 90, bits), bucket(0, -180, 180, bits))     # roughly central Europe
box_hi = (bucket(50, -90, 90, bits), bucket(20, -180, 180, bits))
matches, scanned = box_query_z(zs, box_lo, box_hi, bits)
brute = [p for p in points if box_lo[0] <= p[0] <= box_hi[0] and box_lo[1] <= p[1] <= box_hi[1]]
print("box matches:", len(matches), "| brute force:", len(brute), "| exact:", sorted(matches) == sorted(z_key(p, bits) for p in brute))
print("keys scanned on the 1-D index:", scanned, "of", len(zs), f"({scanned / len(matches):.0f} scanned per match)")
```

Expected output:

```text
z_key((0b11, 0b00), 2 bits): 5 | z_key((0b00, 0b11), 2 bits): 10 | round trip: (613, 97)
box matches: 66 | brute force: 66 | exact: True
keys scanned on the 1-D index: 929 of 20000 (14 scanned per match)
```

The answer is exact because every key in the scanned range is decoded and checked. The waste is the part of the Z-curve that leaves the box and re-enters it: the range from the lower to the upper corner contains many keys outside the box. Real implementations skip ahead to the next key inside the box instead of scanning through (the "BIGMIN" trick), and R-trees avoid the problem by indexing rectangles directly.

### Step 12: fuzzy search by walking a trie

A **trie** stores words as paths of letters. While walking down it we carry one row of the edit-distance table for the path so far, and stop descending when the whole row exceeds the allowed distance. Compare with a brute-force pass over the word list, using the edit distance of chapter [1.9](../../01-cs-foundations/09-dynamic-programming/README.md) (the table algorithm, copied into `edit_distance_rows` so that this chapter runs on its own).

```python
import random

from storage_extras import edit_distance_rows as edit_distance, fuzzy_search, trie_build, trie_count

r = random.Random(0)
words = sorted({"".join(r.choice("abcdef") for _ in range(r.randint(4, 8))) for _ in range(3000)})
trie = trie_build(words)
for query, k in [("abcdab", 1), ("fedcba", 1), ("badfe", 2)]:
    found, visited = fuzzy_search(trie, query, k)
    brute = {w: edit_distance(w, query) for w in words if edit_distance(w, query) <= k}
    print(f"{query!r} within {k}: {len(found)} words, equals brute force: {found == brute}, "
          f"trie nodes visited {visited} of {trie_count(trie)}")
```

Expected output:

```text
'abcdab' within 1: 2 words, equals brute force: True, trie nodes visited 379 of 7152
'fedcba' within 1: 1 words, equals brute force: True, trie nodes visited 373 of 7152
'badfe' within 2: 66 words, equals brute force: True, trie nodes visited 2140 of 7152
```

The trie answers each query by visiting only part of its nodes (about 5% for one edit, 30% for two), because most branches are abandoned after a few letters, whereas the brute-force version computes a full table for every word. The words share prefixes and the trie computes each shared prefix's row once.

## Use it

SQLite stores tables and indexes as B-trees on 4 KB pages (by default) ([SQLite file format](#references)). We load the same key-value workload into it and compare answers and page counts with our B+tree. Then we compare column storage with row storage for the same table using Parquet, a columnar file format, through PyArrow.

```python
import sqlite3

db = sqlite3.connect(":memory:")
db.execute("CREATE TABLE kv (k TEXT PRIMARY KEY, v TEXT) WITHOUT ROWID")
db.executemany("INSERT OR REPLACE INTO kv VALUES (?, ?)", zip(keys, values))
db.commit()

print("same values for every key:", all(db.execute("SELECT v FROM kv WHERE k = ?", (k,)).fetchone()[0] == v
                                          for k, v in reference.items()))
rows = db.execute("SELECT k, v FROM kv WHERE k >= ? AND k < ? ORDER BY k", (lo, hi)).fetchall()
print("same range scan as our B+tree:", rows == bt.scan(lo, hi))
page_size, page_count = db.execute("PRAGMA page_size").fetchone()[0], db.execute("PRAGMA page_count").fetchone()[0]
print(f"ours: {bt.n_pages} pages for {len(reference)} keys")
print(f"SQLite: {page_size}-byte pages, {page_count} pages (count varies with SQLite version)")
print(db.execute("EXPLAIN QUERY PLAN SELECT v FROM kv WHERE k = 'key000001'").fetchall()[0][3])
```

```text
same values for every key: True
same range scan as our B+tree: True
ours: 71 pages for 4909 keys
SQLite: 4096-byte pages, 47 pages (count varies with SQLite version)
SEARCH kv USING PRIMARY KEY (k=?)
```

SQLite agrees on every answer. A `WITHOUT ROWID` table is itself a B-tree keyed by the primary key. SQLite's page count is close to the minimum of 181,633 bytes / 4,096 = 44 pages (the exact count can differ by a page or two between SQLite versions, because each version fills and splits pages slightly differently); ours uses more because we cap a page at 100 keys (3.7 KB) and random inserts leave split pages only about 70% full. For an LSM engine in practice see RocksDB or LevelDB (not installed here; the code below is for reference only).

```python
# no-run
import rocksdb   # python-rocksdb, optional; requires the RocksDB C++ library
db = rocksdb.DB("kv.db", rocksdb.Options(create_if_missing=True))
db.put(b"key", b"value")      # memtable + write-ahead log
db.get(b"key")                # memtable, then SSTables newest to oldest, Bloom filters first
```

Now row versus column on disk.

```python
import os
import tempfile

import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

rng2 = np.random.default_rng(1)
table = pd.DataFrame({"day": np.sort(rng2.integers(0, 30, 200_000)), "product": rng2.integers(0, 5, 200_000),
                      "price": np.round(rng2.uniform(1, 100, 200_000), 2)})
tmp = tempfile.mkdtemp()
pacsv.write_csv(pa.Table.from_pandas(table), os.path.join(tmp, "t.csv"))
pq.write_table(pa.Table.from_pandas(table), os.path.join(tmp, "t.parquet"))
csv_size, pq_size = os.path.getsize(os.path.join(tmp, "t.csv")), os.path.getsize(os.path.join(tmp, "t.parquet"))
one_col = pq.read_table(os.path.join(tmp, "t.parquet"), columns=["price"])
print("parquet smaller than csv:", pq_size < csv_size, f"({csv_size / pq_size:.1f}x, approximate)")
print("read one column only:", one_col.column_names, "sum matches pandas:", np.isclose(one_col["price"].to_numpy().sum(), table["price"].sum()))
```

```text
parquet smaller than csv: True (4.4x, approximate)
read one column only: ['price'] sum matches pandas: True
```

Parquet stores each column separately, compresses it, and lets the reader fetch only the columns it asks for, the same ideas as Step 6. The size ratio depends on data and library versions; the direction does not.

## Common mistakes

- **Reading write throughput off the application's write rate.** Compaction in an LSM tree and page rewrites in a B-tree can write many times the data you sent; measure bytes written to the device, and remember that SSD lifetime is spent on those.
- **Forgetting the log in the B-tree and the LSM tree.** The B-tree needs a write-ahead log to recover from a crash during a page split; the memtable needs one to survive a crash. Both count in write amplification (our counters include them).
- **Dropping a tombstone too early.** If the deletion marker is removed before the older value below it is gone, the old value reappears. Our compaction drops tombstones only when merging into the bottom of the tree.
- **Expecting Bloom filters to help range scans or present keys.** They only prove absence of a single key.
- **Choosing by slogan.** "LSM is faster at writes" depends on amplification, batch size, key order and cache; key order and batching change a B-tree's write cost several-fold (Step 4). Benchmark your workload.
- **Putting a column second in a concatenated index and expecting it to help alone.** An index on (last, first) does not help `WHERE first = ?`; check the plan.
- **Ignoring compaction debt.** A write rate that exceeds the merge rate does not fail loudly; reads simply get slower until someone notices the table count.
- **Using a row store for wide scans.** A scan of one column in a 100-column row layout reads about 100 times as many bytes as needed. Analytics belongs in a column layout.

## Summary

- Append-only logs make writes cheap and reads need an index; a hash index gives one read per get but holds all keys in memory and cannot do ranges.
- SSTables are sorted, immutable and mergeable. An LSM tree is a memtable plus write-ahead log, flushed to SSTables, merged by compaction, with Bloom filters (p ≈ (1 − e^(−kn/m))^k) to skip tables that cannot hold a key.
- A B-tree keeps sorted keys in fixed pages updated in place; height is about log_b(n), so lookups read a few pages; small random writes rewrite whole pages unless batched.
- Write, read and space amplification trade off: here the hash log wrote about 1.2 times the data after compaction, the LSM tree about 3.7 times, and the B-tree 1.4 to 112 times depending on how writes were batched.
- Columns beat rows for analytics: scan only needed columns, compress runs of equal values, filter with bitmaps. Sort order decides how well RLE works.
- Real logs checksum every record so a torn tail is detected and dropped; a copy-on-write B-tree writes one new path and keeps the old root as a snapshot; an LSM tree whose compaction cannot keep up accumulates tables and read cost without bound.
- Beyond one key: a heap file keeps rows once and indexes point to them, a clustered index stores the row in the index, a covering index answers from the index alone; a concatenated index serves its prefixes only; Z-order keys let a sorted index serve a box query at the price of extra scanning; tries serve fuzzy search.
- ML link: feature stores and event ingestion are write-heavy key-value workloads (LSM engines such as RocksDB), training data lives in column formats (Parquet), and the metadata catalogue behind a model registry is usually a B-tree database.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Kleppmann, M. (2017). *Designing Data-Intensive Applications*. O'Reilly. Chapter 3, "Storage and Retrieval".
- Guttman, A. (1984). R-trees: a dynamic index structure for spatial searching. *Proceedings of ACM SIGMOD*, 47-57.
- Morton, G. M. (1966). A computer oriented geodetic data base and a new technique in file sequencing. IBM technical report.
- Bayer, R., McCreight, E. (1972). Organization and maintenance of large ordered indexes. *Acta Informatica*, 1(3), 173-189. https://doi.org/10.1007/BF00288683
- O'Neil, P., Cheng, E., Gawlick, D., O'Neil, E. (1996). The log-structured merge-tree (LSM-tree). *Acta Informatica*, 33(4), 351-385. https://doi.org/10.1007/s002360050048
- Chang, F., Dean, J., Ghemawat, S., et al. (2006). Bigtable: a distributed storage system for structured data. *7th USENIX Symposium on Operating Systems Design and Implementation (OSDI)*.
- Bloom, B. H. (1970). Space/time trade-offs in hash coding with allowable errors. *Communications of the ACM*, 13(7), 422-426. https://doi.org/10.1145/362686.362692
- SQLite documentation. Database file format. https://www.sqlite.org/fileformat2.html
- Apache Parquet documentation. https://parquet.apache.org/docs/
