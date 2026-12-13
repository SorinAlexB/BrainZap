# 1.2 Core data structures

> Track: **Core** · Time: ~75 min · Prerequisites: [1.1 Complexity and Big-O](../01-complexity-and-big-o/README.md), [0.5 Functions, classes, and modules](../../00-start-here/05-python-functions-classes-modules/README.md)
>
> You will be able to: build a growable array, a queue, a hash table, a heap and a binary search tree from scratch, state the cost of each operation, and pick the right built-in (`list`, `deque`, `dict`, `set`, `heapq`, `bisect`) for a job.

**Origin.** The hash table goes back to an internal IBM memorandum by Hans Peter Luhn in 1953 ([Knuth 1998, §6.4](#references)). The binary heap was published by J. W. J. Williams in 1964 as the data structure behind heapsort ([Williams 1964](#references)).

## Why this matters

A data structure is a way of laying out data in memory so that some operations are cheap. The choice decides the Big-O of your code more often than the algorithm does. Machine learning code is full of these choices: a tokenizer maps 50,000 strings to integer ids (a hash table), a reinforcement-learning replay buffer drops the oldest experience when it is full (a queue), k-nearest neighbours and beam search keep the best k candidates seen so far (a heap), and deduplicating a training set needs fast "have I seen this before?" (a set). Pick a list where a set belongs and a job that should take a second takes an hour.

## Intuition

Think of four ways to store a pile of numbered cards.

| Structure | Picture | Cheap | Expensive |
| --- | --- | --- | --- |
| Array | cards in a row of numbered boxes | read box i; add at the end | insert at the front (shift everything) |
| Linked list | each card has a note saying where the next card is | add or remove at either end | find card number i (follow notes one by one) |
| Hash table | 1,000 drawers; a rule turns a card's name into a drawer number | find a card by name | anything that needs order |
| Heap | cards in a pyramid, each card smaller than the two below it | look at or remove the smallest | find an arbitrary card |

Every structure is a trade: it makes some questions O(1) or O(log n) by making others slow or impossible. The skill is matching the trade to the questions your code asks most often.

## The idea, precisely

Let n be the number of items stored.

**Array.** n items in one contiguous block of memory. Item i lives at address `start + i * item_size`, so reading or writing `a[i]` is O(1). A *dynamic* array (Python's `list`) keeps spare capacity at the end. Appending into spare room is O(1); when the room runs out it allocates a bigger block and copies all n items, which is O(n).

**Amortized cost.** The average cost per operation over a long sequence of operations, in the worst case over sequences. If capacity doubles on each resize, n appends trigger copies of 1, 2, 4, ..., up to n items:

```text
1 + 2 + 4 + ... + 2^k  =  2^(k+1) - 1  <  2n      (where 2^k < n)
```

So n appends cost fewer than n writes plus 2n copies: O(n) total, O(1) amortized per append. Any growth factor r > 1 works; the copies then total at most n·r/(r − 1) (2n for r = 2, 3n for r = 1.5).

**Linked list.** Each item lives in a separate *node* holding the value and a pointer to the next node. With pointers to both the first and last node, adding at the end and removing at the front are O(1). Reaching item i takes i pointer hops, O(n).

**Stack and queue.** These are interfaces, not layouts. A *stack* is last-in, first-out (LIFO): push and pop at the same end. A *queue* is first-in, first-out (FIFO): push at the back, pop from the front. A Python list is a good stack (`append`, `pop`) and a bad queue: `list.pop(0)` shifts every remaining item, O(n). A linked list or `collections.deque` gives a queue with O(1) at both ends.

**Hash table.** An array of m *buckets* plus a *hash function* h that maps a key to an integer. Key k goes in bucket `h(k) mod m`. With *separate chaining*, each bucket holds a small list of (key, value) pairs, and a lookup scans only one bucket. The *load factor* is α = n / m. If h spreads keys like a uniformly random function, the expected chain length is α. Keep α below a constant (we grow m when α > 0.75) and lookups, inserts and deletes are O(1) on average. If many keys collide, one chain holds them all and every operation degrades to O(n). Python's `dict` and `set` use *open addressing* instead of chains (a colliding key probes other slots of the same array) but make the same average-case promise. Deleting a key from an open-addressing table cannot simply empty its slot, because a later probe sequence may need to pass through it; the slot gets a "dummy" marker instead.

Only *hashable* keys may be used: the hash must never change while the key is stored. That is why Python lets you use a tuple as a dict key but not a list.

**Binary heap.** A complete binary tree stored level by level in an array. For the node at index i:

```text
left child  = 2i + 1
right child = 2i + 2
parent      = (i - 1) // 2
```

A *min-heap* keeps the invariant "every parent ≤ its children", so the minimum is always at index 0. A complete tree with n nodes has height ⌊log₂ n⌋, so:

- **push**: put the item at the end and *sift it up* (swap with its parent while smaller): O(log n).
- **pop**: move the last item to the root and *sift it down* (swap with the smaller child while larger): O(log n).
- **heapify** a whole list bottom-up: O(n), not O(n log n), because most nodes are near the bottom and sift down only a short way. About n/4 nodes can move one level, n/8 two levels, and so on, and Σ h/2^(h+1) over h ≥ 1 equals 1, so the total work is at most about n swaps.

**Binary search tree (BST).** Each node holds a key, a left subtree whose keys are all smaller, and a right subtree whose keys are all larger. To find a key, compare it with the root and go left or right: each comparison discards a whole subtree, so a search costs O(height). Insert works the same way and attaches a new leaf. Reading the keys left, node, right (an *in-order* walk) lists them in sorted order. If the keys arrive in random order the height is about O(log n); if they arrive already sorted every key goes to the right, the tree becomes a linked list of height n, and every operation costs O(n). *Balanced* trees (red-black trees, AVL trees) re-arrange nodes on insert to guarantee height O(log n). A **B-tree** is the balanced tree built for disks: each node holds many keys (hundreds), so the tree is very shallow and a lookup reads only a few disk pages; database indexes ([1.8](../08-sql-and-databases/README.md)) are B-trees. A **trie** (prefix tree) stores strings one character per level, so the cost of a lookup depends on the length of the string, not on the number of strings; tokenizers and autocomplete use it. Compared with a hash table, a search tree also answers *ordered* questions: the smallest key, the next larger key, and "all keys between a and b" (a range query). In Python the practical ordered structure is a sorted `list` plus the `bisect` module.

| Operation | dynamic array (`list`) | linked list / `deque` | hash table (`dict`, `set`) | binary heap (`heapq`) | balanced search tree |
| --- | --- | --- | --- | --- | --- |
| access item i | O(1) | O(n) | n/a | n/a | n/a |
| append at end | O(1) amortized | O(1) | n/a | push: O(log n) | insert: O(log n) |
| remove from front | O(n) | O(1) | n/a | pop min: O(log n) | O(log n) |
| find by value / key | O(n) | O(n) | O(1) average | O(n) | O(log n) |
| smallest item | O(n) | O(n) | O(n) | O(1) | O(log n) |
| all keys in a range | O(n) | O(n) | O(n) | O(n) | O(log n + output size) |

## Build it

All the code is in [`src/dstructs.py`](src/dstructs.py). We show the key parts here and import the rest.

### Step 1: a dynamic array that counts its copies

```python
class DynamicArray:
    """Doubles its capacity when full and counts element copies."""

    def __init__(self):
        self.capacity, self.size, self.copies = 1, 0, 0
        self.slots = [None]

    def append(self, x):
        if self.size == self.capacity:          # full: allocate twice the room
            new_slots = [None] * (2 * self.capacity)
            for i in range(self.size):          # O(size) copy
                new_slots[i] = self.slots[i]
                self.copies += 1
            self.slots, self.capacity = new_slots, 2 * self.capacity
        self.slots[self.size] = x
        self.size += 1


for n in [10, 1_000, 1_000_000]:
    a = DynamicArray()
    for i in range(n):
        a.append(i)
    print(f"n={n:>9,}  capacity={a.capacity:>9,}  copies={a.copies:>9,}  copies/n={a.copies / n:.3f}")
```

Expected output:

```text
n=       10  capacity=       16  copies=       15  copies/n=1.500
n=    1,000  capacity=    1,024  copies=    1,023  copies/n=1.023
n=1,000,000  capacity=1,048,576  copies=1,048,575  copies/n=1.049
```

Copies per append stay below 2, exactly as the sum 1 + 2 + 4 + ... predicted. A single append can cost half a million copies (the last resize copied 524,288 items); the average never exceeds 2.

CPython's real `list` grows by about 1/8 each time rather than doubling, trading more frequent copies for less wasted memory. You can watch the capacity change through `sys.getsizeof` (each slot is an 8-byte pointer on a 64-bit build):

```python
import sys

lst, last, growth = [], sys.getsizeof([]), []
for i in range(1, 41):
    lst.append(i)
    size = sys.getsizeof(lst)
    if size != last:
        growth.append((len(lst), (size - sys.getsizeof([])) // 8))
        last = size
print("(length when it grew, new capacity):", growth)
```

On 64-bit CPython 3.13 this prints the following; other versions may differ slightly.

```text
(length when it grew, new capacity): [(1, 4), (5, 8), (9, 16), (17, 24), (25, 32), (33, 40)]
```

### Step 2: a queue on a linked list

`LinkedQueue` in `src/dstructs.py` keeps a pointer to the oldest node (`_head`) and the newest (`_tail`). `push` hangs a new node after the tail; `pop` unhooks the head. Neither touches the other nodes, so both are O(1).

```python
from dstructs import LinkedQueue

q = LinkedQueue()
for task in ["load", "clean", "train"]:
    q.push(task)
print(q.pop(), q.pop(), len(q))
```

Expected output:

```text
load clean 1
```

### Step 3: a hash table with chaining

The core of `HashMap` is one line: the bucket for a key is `hash(key) % n_buckets`. Everything else is scanning that one short list.

```python
from dstructs import HashMap

vocab = HashMap()
for token in ["the", "cat", "sat", "on", "the", "mat"]:
    if token not in vocab:
        vocab[token] = len(vocab)
print(len(vocab), vocab["the"], vocab["mat"], "dog" in vocab)
```

Expected output:

```text
5 0 4 False
```

That is the core of a tokenizer's vocabulary: each new string gets the next free id. Now check the "chains stay short" claim. We insert 10,000 random integer keys (Python's `hash` of an int is the int itself for values below 2⁶¹ − 1, so this run is reproducible) and look at the bucket lengths.

```python
import math
import random
from collections import Counter

rng = random.Random(0)
h = HashMap()
for _ in range(10_000):
    h[rng.randrange(10**12)] = True

alpha = len(h) / h.n_buckets
lengths = Counter(len(b) for b in h._buckets)
print(f"items={len(h)}, buckets={h.n_buckets}, load factor={alpha:.3f}, longest chain={h.longest_chain()}")
for length in range(4):
    expected = h.n_buckets * math.exp(-alpha) * alpha**length / math.factorial(length)
    print(f"chains of length {length}: {lengths[length]:>5}   (random-hash model: {expected:7.1f})")
```

Expected output:

```text
items=10000, buckets=16384, load factor=0.610, longest chain=6
chains of length 0:  8908   (random-hash model:  8899.1)
chains of length 1:  5410   (random-hash model:  5431.6)
chains of length 2:  1666   (random-hash model:  1657.6)
chains of length 3:   351   (random-hash model:   337.2)
```

When keys land in buckets independently and uniformly, the chain lengths follow a Poisson distribution with mean α, and the counts match it closely. With α = 0.61 here, a successful lookup scans on average about 1 + α/2 ≈ 1.3 items and an unsuccessful one about α ≈ 0.6. A bad hash function breaks this. Give every key the same hash and the table becomes one long list:

```python
class BadKey:
    def __init__(self, v):
        self.v = v

    def __hash__(self):
        return 42            # every key collides

    def __eq__(self, other):
        return self.v == other.v


bad = HashMap()
for i in range(1_000):
    bad[BadKey(i)] = i
print("buckets:", bad.n_buckets, " longest chain:", bad.longest_chain())
```

Expected output:

```text
buckets: 2048  longest chain: 1000
```

Each lookup now scans up to 1,000 pairs: O(n). This is the "rare worst case" of dict lookups from chapter 1.1, made on purpose.

### Step 4: a min-heap and top-k

The two helper methods of `MinHeap` do all the work. Here is `_sift_down`, used by `pop` and by heapify:

```text
while True:
    left, right, smallest = 2i + 1, 2i + 2, i
    pick whichever of a[left], a[right] is smaller than a[smallest]
    if no child is smaller: stop
    swap a[i] with a[smallest]; continue from smallest
```

Popping repeatedly returns items in sorted order. That is heapsort.

```python
from dstructs import MinHeap

heap = MinHeap([5, 3, 8, 1, 9, 2])
print("valid heap:", heap.is_valid(), " min:", heap.peek())
heap.push(0)
print("popped in order:", [heap.pop() for _ in range(len(heap))])
```

Expected output:

```text
valid heap: True  min: 1
popped in order: [0, 1, 2, 3, 5, 8, 9]
```

To keep the k *largest* of a stream, keep a min-heap of size k. Its root is the smallest of the current top k, the one to evict when a bigger item arrives. Each of the n items costs at most O(log k), so the total is O(n log k), and memory is O(k), not O(n). This is the pattern a nearest-neighbour search uses to keep its k best candidates. For the k *smallest* distances, flip it: a max-heap of size k, for example by pushing `-distance` into `heapq`.

```python
from dstructs import top_k

scores = [0.12, 0.93, 0.45, 0.88, 0.07, 0.61, 0.99, 0.30]
print(top_k(scores, 3))
```

Expected output:

```text
[0.99, 0.93, 0.88]
```

### Step 5: a binary search tree

`BinarySearchTree` in `src/dstructs.py` implements insert, membership, `height` and an in-order walk with loops (no recursion, so a tall tree cannot hit Python's recursion limit). We insert the same 1,000 keys twice, once shuffled and once already sorted:

```python
from dstructs import BinarySearchTree

keys = list(range(1000))
random.Random(0).shuffle(keys)
for name, order in [("random order", keys), ("sorted order", sorted(keys))]:
    tree = BinarySearchTree()
    for k in order:
        tree.insert(k)
    print(f"{name:13s} n={len(tree)} height={tree.height()} "
          f"sorted={tree.inorder() == sorted(keys)} 500 in tree: {500 in tree}, 1000 in tree: {1000 in tree}")
```

Expected output:

```text
random order  n=1000 height=21 sorted=True 500 in tree: True, 1000 in tree: False
sorted order  n=1000 height=1000 sorted=True 500 in tree: True, 1000 in tree: False
```

Both trees hold the same keys and give the same answers, but searching the sorted-order tree can take 1,000 comparisons and the shuffled one about 21 at most. That is why production code uses balanced trees, or a B-tree, and not this plain version.

## Use it

Python ships tuned versions of every structure above. Check that ours agree with them:

```python
import heapq
from collections import deque

rng = random.Random(1)
data = [rng.randint(0, 1_000) for _ in range(500)]

assert top_k(data, 10) == heapq.nlargest(10, data)

h_ours, h_std = HashMap(), {}
for x in data:
    h_ours[x] = h_ours[x] + 1 if x in h_ours else 1
    h_std[x] = h_std.get(x, 0) + 1
assert dict(h_ours.items()) == h_std

q_ours, q_std = LinkedQueue(), deque()
for x in data:
    q_ours.push(x)
    q_std.append(x)
assert [q_ours.pop() for _ in data] == [q_std.popleft() for _ in data]
print("ours agree with heapq, dict and deque")
```

Expected output:

```text
ours agree with heapq, dict and deque
```

Which built-in to reach for:

| Need | Use | Not |
| --- | --- | --- |
| ordered items, index access, append | `list` | |
| queue (FIFO), sliding window, fixed-size buffer | `collections.deque` (with `maxlen=` for a buffer) | `list.pop(0)` |
| look up by key, count things | `dict`, `collections.Counter`, `collections.defaultdict` | a list of pairs |
| membership tests, deduplication | `set` | `x in list` in a loop |
| ordered lookup, "how many keys between a and b" | sorted `list` with `bisect` | scanning the whole list |
| repeatedly take the smallest, top-k | `heapq` (`heappush`, `heappop`, `nlargest`) | sorting the whole list each time |
| large arrays of numbers | NumPy arrays ([0.6 NumPy essentials](../../00-start-here/06-numpy-essentials/README.md)) | a list of Python floats |

`bisect` finds a position in a sorted list by binary search (O(log n)), which gives ordered lookups and range counts without writing a tree:

```python
import bisect

sorted_ids = [3, 8, 15, 21, 34, 55, 89]
print(bisect.bisect_left(sorted_ids, 21), bisect.bisect_left(sorted_ids, 22))
print(bisect.bisect_right(sorted_ids, 60) - bisect.bisect_left(sorted_ids, 10))   # keys in [10, 60]
bisect.insort(sorted_ids, 40)                                                    # insert, keeping order
print(sorted_ids)
```

Expected output:

```text
3 4
4
[3, 8, 15, 21, 34, 40, 55, 89]
```

(`insort` still shifts items, so one insert is O(n); use it when lookups far outnumber inserts.)

The queue row is worth seeing once. Draining a queue of 100,000 items:

```python
import time

n = 100_000
lst = list(range(n))
t0 = time.perf_counter()
while lst:
    lst.pop(0)                     # shifts all remaining items: O(n) each
t_list = time.perf_counter() - t0

dq = deque(range(n))
t0 = time.perf_counter()
while dq:
    dq.popleft()                   # O(1) each
t_deque = time.perf_counter() - t0
print(f"list.pop(0): {t_list:.3f} s   deque.popleft(): {t_deque:.4f} s")
```

The times vary by machine. On a laptop the list version is typically tens to hundreds of times slower, and the gap grows linearly with n.

A replay buffer for reinforcement learning is one line, `deque(maxlen=100_000)`: appending to a full deque silently drops the oldest item.

```python
buffer = deque(maxlen=3)
for step in range(5):
    buffer.append(step)
print(list(buffer))
```

Expected output:

```text
[2, 3, 4]
```

## Common mistakes

- **Using a list as a queue.** `pop(0)` and `insert(0, x)` are O(n). A breadth-first search written this way is quadratic. Use `deque`.
- **Membership tests on a list inside a loop.** `if x in seen_list` makes the loop O(n²). Use a set. This is the single most common performance bug in data-processing scripts.
- **Mutable or unstable dict keys.** Lists cannot be keys; convert to a tuple. A custom class whose `__hash__` depends on fields you later change will "lose" its entries. Objects that compare equal must have equal hashes.
- **Expecting `heapq` to be a max-heap.** `heapq` is a min-heap only. For a max-heap push `-x` (or `(-score, item)` tuples) and negate on the way out.
- **Relying on set order.** Iteration order of a `set` is not insertion order, and for strings it changes between runs because Python randomizes string hashes (set `PYTHONHASHSEED` to fix it). `dict` does keep insertion order, guaranteed since Python 3.7.

## Summary

- A dynamic array gives O(1) index access and O(1) *amortized* append because geometric growth makes the total copying O(n).
- A linked list or `deque` gives O(1) at both ends but O(n) access by position; use it for queues.
- A hash table gives O(1) average lookup, insert and delete by keeping the load factor bounded; a bad hash turns it into O(n).
- A binary heap in an array (children at 2i+1, 2i+2) gives O(1) peek at the minimum, O(log n) push and pop, and O(n) heapify.
- Top-k of n items: a size-k min-heap, O(n log k) time and O(k) memory.
- A binary search tree answers ordered queries in O(height): O(log n) when balanced or randomly built, O(n) when keys arrive sorted. B-trees (database indexes) and tries (prefix search) are the same idea shaped for disks and strings.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Knuth, D. E. (1998). *The Art of Computer Programming, Vol. 3: Sorting and Searching*, 2nd ed. Addison-Wesley. §5.2.3 (heaps and heapsort) and §6.4 (hashing, including its history).
- Williams, J. W. J. (1964). Algorithm 232: Heapsort. *Communications of the ACM*, 7(6), 347–348. https://doi.org/10.1145/512274.512284
- Cormen, T. H., Leiserson, C. E., Rivest, R. L., Stein, C. (2022). *Introduction to Algorithms*, 4th ed. MIT Press. Chapters 6 (heaps), 10 (elementary data structures), 11 (hash tables), 16 (amortized analysis).
- Cormen et al. (2022), chapters 12 (binary search trees), 13 (red-black trees) and 18 (B-trees).
- Python Software Foundation. `collections`, `heapq`, `bisect` documentation. https://docs.python.org/3/library/collections.html, https://docs.python.org/3/library/heapq.html, https://docs.python.org/3/library/bisect.html
