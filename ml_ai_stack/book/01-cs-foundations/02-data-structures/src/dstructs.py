"""From-scratch data structures for chapter 1.2 (Core data structures)."""
from __future__ import annotations

from typing import Any, Iterable, Iterator


class DynamicArray:
    """A growable array that doubles its capacity when full.

    `copies` counts how many element moves the resizes have cost in total.
    """

    def __init__(self) -> None:
        self._capacity = 1
        self._size = 0
        self._slots: list[Any] = [None] * self._capacity
        self.copies = 0

    def __len__(self) -> int:
        return self._size

    def __getitem__(self, i: int) -> Any:
        if not 0 <= i < self._size:
            raise IndexError("index out of range")
        return self._slots[i]

    @property
    def capacity(self) -> int:
        return self._capacity

    def append(self, x: Any) -> None:
        if self._size == self._capacity:
            self._resize(2 * self._capacity)
        self._slots[self._size] = x
        self._size += 1

    def _resize(self, new_capacity: int) -> None:
        new_slots: list[Any] = [None] * new_capacity
        for i in range(self._size):          # copy every element: O(size)
            new_slots[i] = self._slots[i]
            self.copies += 1
        self._slots = new_slots
        self._capacity = new_capacity


class _Node:
    __slots__ = ("value", "next")

    def __init__(self, value: Any) -> None:
        self.value = value
        self.next: _Node | None = None


class LinkedQueue:
    """First-in, first-out queue on a singly linked list: O(1) push and pop."""

    def __init__(self) -> None:
        self._head: _Node | None = None   # oldest item, popped first
        self._tail: _Node | None = None   # newest item
        self._size = 0

    def __len__(self) -> int:
        return self._size

    def push(self, x: Any) -> None:
        node = _Node(x)
        if self._tail is None:
            self._head = self._tail = node
        else:
            self._tail.next = node
            self._tail = node
        self._size += 1

    def pop(self) -> Any:
        if self._head is None:
            raise IndexError("pop from empty queue")
        node = self._head
        self._head = node.next
        if self._head is None:
            self._tail = None
        self._size -= 1
        return node.value


class HashMap:
    """A hash table with separate chaining.

    Each bucket is a list of [key, value] pairs. When the load factor
    (items / buckets) would exceed `max_load`, the number of buckets doubles.
    """

    def __init__(self, n_buckets: int = 8, max_load: float = 0.75) -> None:
        self._buckets: list[list[list[Any]]] = [[] for _ in range(n_buckets)]
        self._size = 0
        self.max_load = max_load

    def __len__(self) -> int:
        return self._size

    @property
    def n_buckets(self) -> int:
        return len(self._buckets)

    def _bucket(self, key: Any) -> list[list[Any]]:
        return self._buckets[hash(key) % len(self._buckets)]

    def __setitem__(self, key: Any, value: Any) -> None:
        bucket = self._bucket(key)
        for pair in bucket:
            if pair[0] == key:
                pair[1] = value
                return
        if (self._size + 1) / len(self._buckets) > self.max_load:
            self._grow()
            bucket = self._bucket(key)
        bucket.append([key, value])
        self._size += 1

    def __getitem__(self, key: Any) -> Any:
        for k, v in self._bucket(key):
            if k == key:
                return v
        raise KeyError(key)

    def __contains__(self, key: Any) -> bool:
        return any(k == key for k, _ in self._bucket(key))

    def __delitem__(self, key: Any) -> None:
        bucket = self._bucket(key)
        for i, (k, _) in enumerate(bucket):
            if k == key:
                bucket.pop(i)
                self._size -= 1
                return
        raise KeyError(key)

    def _grow(self) -> None:
        old = self._buckets
        self._buckets = [[] for _ in range(2 * len(old))]
        for bucket in old:
            for k, v in bucket:
                self._bucket(k).append([k, v])

    def longest_chain(self) -> int:
        """Length of the longest bucket: the worst-case cost of one lookup."""
        return max(len(b) for b in self._buckets)

    def items(self) -> Iterator[tuple[Any, Any]]:
        for bucket in self._buckets:
            for k, v in bucket:
                yield k, v


class MinHeap:
    """A binary min-heap stored in a Python list.

    The children of index i are 2i+1 and 2i+2; its parent is (i-1)//2.
    Invariant: every parent is <= its children, so the minimum is at index 0.
    """

    def __init__(self, items: Iterable[Any] = ()) -> None:
        self._a = list(items)
        # Bottom-up heapify: sift down every internal node, last one first. O(n).
        for i in range(len(self._a) // 2 - 1, -1, -1):
            self._sift_down(i)

    def __len__(self) -> int:
        return len(self._a)

    def peek(self) -> Any:
        if not self._a:
            raise IndexError("peek at empty heap")
        return self._a[0]

    def push(self, x: Any) -> None:
        self._a.append(x)
        self._sift_up(len(self._a) - 1)

    def pop(self) -> Any:
        if not self._a:
            raise IndexError("pop from empty heap")
        a = self._a
        a[0], a[-1] = a[-1], a[0]
        smallest = a.pop()
        if a:
            self._sift_down(0)
        return smallest

    def _sift_up(self, i: int) -> None:
        a = self._a
        while i > 0:
            parent = (i - 1) // 2
            if a[i] < a[parent]:
                a[i], a[parent] = a[parent], a[i]
                i = parent
            else:
                return

    def _sift_down(self, i: int) -> None:
        a, n = self._a, len(self._a)
        while True:
            left, right, smallest = 2 * i + 1, 2 * i + 2, i
            if left < n and a[left] < a[smallest]:
                smallest = left
            if right < n and a[right] < a[smallest]:
                smallest = right
            if smallest == i:
                return
            a[i], a[smallest] = a[smallest], a[i]
            i = smallest

    def is_valid(self) -> bool:
        """Check the heap invariant (used by the tests)."""
        a = self._a
        return all(a[(i - 1) // 2] <= a[i] for i in range(1, len(a)))


def top_k(items: Iterable[Any], k: int) -> list[Any]:
    """The k largest items, largest first, in O(n log k) with a size-k min-heap."""
    if k <= 0:
        return []
    heap = MinHeap()
    for x in items:
        if len(heap) < k:
            heap.push(x)
        elif x > heap.peek():
            heap.pop()
            heap.push(x)
    out = [heap.pop() for _ in range(len(heap))]
    return out[::-1]


class _TreeNode:
    """One node of a binary search tree: a key and two children."""

    __slots__ = ("key", "left", "right")

    def __init__(self, key: Any) -> None:
        self.key = key
        self.left: _TreeNode | None = None
        self.right: _TreeNode | None = None


class BinarySearchTree:
    """An unbalanced binary search tree: left keys < node key < right keys.

    Duplicates are ignored. `insert` and `__contains__` cost O(height), which
    is O(log n) for random insertion order and O(n) for sorted input.
    The loops are iterative, so a degenerate tree cannot hit the recursion limit.
    """

    def __init__(self) -> None:
        self._root: _TreeNode | None = None
        self._size = 0

    def __len__(self) -> int:
        return self._size

    def insert(self, key: Any) -> None:
        if self._root is None:
            self._root = _TreeNode(key)
            self._size = 1
            return
        node = self._root
        while True:
            if key == node.key:
                return
            side = "left" if key < node.key else "right"
            child = getattr(node, side)
            if child is None:
                setattr(node, side, _TreeNode(key))
                self._size += 1
                return
            node = child

    def __contains__(self, key: Any) -> bool:
        node = self._root
        while node is not None:
            if key == node.key:
                return True
            node = node.left if key < node.key else node.right
        return False

    def height(self) -> int:
        """Number of nodes on the longest root-to-leaf path (0 for an empty tree)."""
        best, stack = 0, [(self._root, 1)] if self._root else []
        while stack:
            node, depth = stack.pop()
            best = max(best, depth)
            for child in (node.left, node.right):
                if child is not None:
                    stack.append((child, depth + 1))
        return best

    def inorder(self) -> list[Any]:
        """All keys in sorted order (left, node, right)."""
        out: list[Any] = []
        stack: list[_TreeNode] = []
        node = self._root
        while stack or node is not None:
            while node is not None:
                stack.append(node)
                node = node.left
            node = stack.pop()
            out.append(node.key)
            node = node.right
        return out
