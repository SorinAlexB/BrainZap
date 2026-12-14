# 1.4 Graphs, BFS, DFS, and shortest paths

> Track: **Core** · Time: ~75 min · Prerequisites: [1.2 Core data structures](../02-data-structures/README.md), [1.3 Recursion, divide and conquer, sorting](../03-recursion-and-sorting/README.md)
>
> You will be able to: store a graph as an adjacency list, run breadth-first and depth-first search, order a computation graph topologically, and find weighted shortest paths with Dijkstra's algorithm.

**Origin.** Graph theory starts with Leonhard Euler's 1736 solution of the Königsberg bridge problem (published 1741). Edsger Dijkstra published his shortest-path algorithm in 1959 ([Dijkstra 1959](#references)), and Arthur Kahn his topological sorting algorithm in 1962 ([Kahn 1962](#references)).

## Why this matters

A graph is a set of things and the connections between them, and that describes a surprising share of ML. A neural network's forward pass is a directed graph of operations; backpropagation visits it in reverse topological order (you will build exactly this in [8.4 An autograd engine from scratch](../../08-deep-learning-core/04-autograd-from-scratch/README.md)). A data pipeline in Airflow or a build system is a graph of tasks that must run in dependency order. Knowledge graphs, citation networks, molecules and social networks are graphs; graph neural networks learn on them. Search-based AI and LLM agents plan by searching a graph of states ([4.1 Intelligent agents and uninformed search](../../04-roots-of-ai/01-agents-and-uninformed-search/README.md)). The three algorithms in this chapter are the ones all of these build on.

## Intuition

Take a small road map: eight towns, nine roads, each road labelled with its length in km.

```mermaid
graph LR
    A ---|4| B
    A ---|1| C
    C ---|2| B
    B ---|5| D
    C ---|8| D
    D ---|3| E
    E ---|1| F
    D ---|6| F
    G ---|2| H
```

Three questions, three algorithms:

- **Fewest roads from A to F?** Explore in rings: first every town one road from A, then every town two roads away, and so on. The first time you reach F you have the answer. That is **breadth-first search (BFS)**.
- **Can I reach H from A at all?** Walk down one road as far as you can, back up when stuck, try the next road. That is **depth-first search (DFS)**. (You cannot: G and H form a separate *component*.)
- **Shortest *distance* from A to F?** Fewest roads is not shortest distance: A–B is 4 km, but A–C–B is 1 + 2 = 3 km. Always extend the closest town not yet settled. That is **Dijkstra's algorithm**.

## The idea, precisely

A **graph** G = (V, E) is a set of *vertices* (nodes) V and a set of *edges* E, each edge joining two vertices. In an *undirected* graph an edge {u, v} goes both ways; in a *directed* graph an edge (u, v) goes from u to v. A *weighted* graph gives each edge a number w(u, v). We write V = |V| and E = |E| for the counts. A *path* is a sequence of vertices joined by edges; a *cycle* is a path of at least one edge that returns to its start without reusing an edge (in an undirected graph, at least three vertices); a *DAG* is a directed acyclic graph.

**Representations.**

| | adjacency matrix | adjacency list |
| --- | --- | --- |
| storage | V × V table, `M[u][v]` = weight or 0 | for each u, a list (here a dict) of neighbours |
| memory | Θ(V²) | Θ(V + E) |
| "is (u, v) an edge?" | O(1) | O(1) average with a dict per node |
| "list u's neighbours" | Θ(V) | Θ(degree of u) |

Real graphs are usually *sparse*, E much smaller than V². A social network with a billion people and a few hundred friends each would need a 10¹⁸-cell matrix, so adjacency lists are the default. Dense matrices come back for small dense graphs, and as sparse matrices in graph neural networks.

**BFS.** Keep a FIFO queue, starting with the source s. Pop u; for each neighbour v not yet seen, record dist[v] = dist[u] + 1 and parent[v] = u, and push v. Every vertex enters the queue at most once and every edge is examined at most twice, so BFS is **Θ(V + E)**. Claim: dist[v] is the fewest edges on any path from s to v. Reason: the queue holds vertices in non-decreasing order of dist, so all vertices at distance k are popped before any at distance k + 1, and v is first seen from a vertex one ring closer.

**DFS.** The same loop with a stack (LIFO) instead of a queue, or written recursively: visit u, then recursively visit each unvisited neighbour. Also Θ(V + E). DFS does not find shortest paths, but it is the natural tool for reachability, connected components, cycle detection and topological sorting.

**Topological order.** An ordering of the vertices of a directed graph in which every edge (u, v) has u before v. One exists exactly when the graph is a DAG. **Kahn's algorithm**: count each vertex's in-degree (incoming edges); repeatedly output a vertex with in-degree 0 and delete its outgoing edges. If vertices remain but none has in-degree 0, there is a cycle. Θ(V + E). Alternatively, run DFS and list the vertices in reverse order of when they finish (when all their descendants are done); the result is also a topological order.

**Dijkstra's algorithm.** For non-negative weights. Keep a tentative distance d[v] (initially ∞, and 0 for s) and a min-heap of (d[v], v). Pop the vertex u with the smallest tentative distance; it is now *settled*. *Relax* each edge (u, v): if d[u] + w(u, v) < d[v], lower d[v] and push the new pair. Why the popped distance is final: take any other path from s to u and let x be its first unsettled vertex. The predecessor of x on the path is settled, so its edge into x was relaxed and d[x] ≤ (length of the path up to x). Since u was popped first, d[u] ≤ d[x]. The rest of the path adds weights w ≥ 0, so the whole path is at least d[u] long. A negative edge breaks exactly this step. With a binary heap the cost is **O((V + E) log V)**. For negative weights use Bellman–Ford, O(V·E).

| Problem | Algorithm | Time |
| --- | --- | --- |
| fewest edges from s | BFS | Θ(V + E) |
| reachability, components, cycles | DFS or BFS | Θ(V + E) |
| order a DAG | Kahn or DFS | Θ(V + E) |
| shortest weighted path, weights ≥ 0 | Dijkstra (binary heap) | O((V + E) log V) |
| shortest weighted path, negative weights allowed | Bellman–Ford | O(V·E) |

## Build it

The code is in [`src/graphs_scratch.py`](src/graphs_scratch.py). A graph is a dict of dicts, `g[u][v] = weight`.

### Step 1: build the road map

```python
from graphs_scratch import make_graph

roads = [("A", "B", 4), ("A", "C", 1), ("C", "B", 2), ("B", "D", 5), ("C", "D", 8),
         ("D", "E", 3), ("E", "F", 1), ("D", "F", 6), ("G", "H", 2)]
g = make_graph(roads)
print(g["A"])
print(g["D"])
```

Expected output:

```text
{'B': 4, 'C': 1}
{'B': 5, 'C': 8, 'E': 3, 'F': 6}
```

### Step 2: BFS for fewest roads

BFS ignores the weights and counts edges. `path_to` walks the parent pointers back from the target.

```python
from graphs_scratch import bfs, path_to

dist, parent = bfs(g, "A")
print(dist)
print("fewest roads A -> F:", path_to(parent, "F"))
print("A -> H:", path_to(parent, "H"))
```

Expected output:

```text
{'A': 0, 'B': 1, 'C': 1, 'D': 2, 'E': 3, 'F': 3}
fewest roads A -> F: ['A', 'B', 'D', 'F']
A -> H: []
```

G and H never appear: BFS reaches exactly the vertices connected to the source.

### Step 3: DFS and connected components

DFS with an explicit stack avoids the recursion limit from chapter 1.3. Repeating a search from every vertex not yet seen splits the graph into its components.

```python
from graphs_scratch import dfs_order, connected_components

print("DFS order from A:", dfs_order(g, "A"))
print("components:", [sorted(c) for c in connected_components(g)])
```

Expected output:

```text
DFS order from A: ['A', 'B', 'C', 'D', 'E', 'F']
components: [['A', 'B', 'C', 'D', 'E', 'F'], ['G', 'H']]
```

Compare the two orders. BFS settles both of A's neighbours, B and C, before anything further away. DFS goes A → B → C → D → E → F, one long dive, because each time it takes the first unvisited neighbour of the newest vertex.

### Step 4: topological order of a computation graph

The expression `loss = L(relu(x * w + b), y)` is a DAG of operations. To evaluate it, every node must come after its inputs:

```mermaid
graph LR
    x --> mul
    w --> mul
    mul --> add
    b --> add
    add --> relu
    relu --> loss
    y --> loss
```

```python
from graphs_scratch import topological_sort

ops = make_graph([("x", "mul"), ("w", "mul"), ("mul", "add"), ("b", "add"),
                  ("add", "relu"), ("relu", "loss"), ("y", "loss")], directed=True)
order = topological_sort(ops)
print("forward order :", order)
print("backward order:", order[::-1])

ops["loss"]["x"] = 1                       # add an edge that closes a cycle
try:
    topological_sort(ops)
except ValueError as err:
    print("with a cycle  :", err)
```

Expected output:

```text
forward order : ['x', 'w', 'b', 'y', 'mul', 'add', 'relu', 'loss']
backward order: ['loss', 'relu', 'add', 'mul', 'y', 'b', 'w', 'x']
with a cycle  : graph has a cycle; no topological order exists
```

The forward pass runs in this order; backpropagation runs in the reverse order, so each node's gradient is complete before it is passed to that node's inputs.

### Step 5: Dijkstra for shortest distance

```python
from graphs_scratch import dijkstra

dist_km, parent_km = dijkstra(g, "A")
print(dist_km)
print("shortest A -> F:", path_to(parent_km, "F"), dist_km["F"], "km")
fewest = path_to(parent, "F")
print("fewest-roads path is", sum(g[u][v] for u, v in zip(fewest, fewest[1:])), "km")
```

Expected output:

```text
{'A': 0, 'B': 3, 'C': 1, 'D': 8, 'E': 11, 'F': 12}
shortest A -> F: ['A', 'C', 'B', 'D', 'E', 'F'] 12 km
fewest-roads path is 15 km
```

The shortest route uses five roads instead of three and saves 3 km. Dijkstra found that A → C → B (3 km) beats the direct road A → B (4 km) because it settled C (distance 1) before B.

## Use it

[NetworkX](https://networkx.org/) is the standard Python graph library. It is pure Python, convenient for graphs up to a few million edges; for bigger graphs use `scipy.sparse.csgraph` or a graph database. Check our results against it:

```python
import networkx as nx

G = nx.Graph()
G.add_weighted_edges_from(roads)
assert nx.single_source_dijkstra_path_length(G, "A") == dist_km
assert nx.single_source_shortest_path_length(G, "A") == dist
assert sorted(map(sorted, nx.connected_components(G))) == [sorted(c) for c in connected_components(g)]

D = nx.DiGraph([("x", "mul"), ("w", "mul"), ("mul", "add"), ("b", "add"),
                ("add", "relu"), ("relu", "loss"), ("y", "loss")])
nx_order = list(nx.topological_sort(D))
assert all(nx_order.index(u) < nx_order.index(v) for u, v in D.edges)
print("networkx agrees; its topological order:", nx_order)
print("shortest path A -> F:", nx.dijkstra_path(G, "A", "F"))
```

Expected output:

```text
networkx agrees; its topological order: ['x', 'w', 'b', 'y', 'mul', 'add', 'relu', 'loss']
shortest path A -> F: ['A', 'C', 'B', 'D', 'E', 'F']
```

NetworkX happens to return the same order as ours here, but a DAG usually has many valid orders: x, w, b and y may come in any of 4! = 24 orders, and y may even come after mul or add. That is why the test checks the property (every edge points forward) rather than one specific order.

For large numeric graphs, SciPy works on a sparse adjacency matrix in compiled code:

```python
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra as sp_dijkstra

names = sorted(g)                                # ['A', ..., 'H']
idx = {n: i for i, n in enumerate(names)}
rows, cols, w = zip(*[(idx[u], idx[v], g[u][v]) for u in g for v in g[u]])
M = csr_matrix((w, (rows, cols)), shape=(len(names), len(names)))
d = sp_dijkstra(M, indices=idx["A"])
print(dict(zip(names, d.tolist())))
```

Expected output:

```text
{'A': 0.0, 'B': 3.0, 'C': 1.0, 'D': 8.0, 'E': 11.0, 'F': 12.0, 'G': inf, 'H': inf}
```

Unreachable vertices get distance ∞, the textbook initial value that never got lowered.

## Common mistakes

- **Marking a vertex visited when it is popped instead of when it is pushed (BFS).** The search is still correct but the same vertex can enter the queue many times, and on dense graphs the queue grows far beyond V. Mark it when you first see it, as `bfs` does.
- **Using a list as the BFS queue.** `queue.pop(0)` is O(V) per pop, making BFS quadratic. Use `collections.deque`.
- **Running Dijkstra with negative weights.** It returns wrong distances without any error, because a settled vertex could later be reached more cheaply. Our version raises an error when it meets a negative edge; NetworkX also raises `ValueError` when it detects a contradictory path. Use Bellman–Ford.
- **Recursive DFS on a large graph.** A recursive DFS started at one end of a 10,000-vertex path graph is 10,000 calls deep and raises `RecursionError` in Python. Use an explicit stack.
- **Testing for one exact topological order or one exact shortest path.** When ties exist, several answers are correct. Test properties: edges point forward, path length equals the reference distance.

## Summary

- A graph is vertices plus edges; store sparse graphs as adjacency lists, Θ(V + E) memory.
- BFS (a queue) finds fewest-edge paths in Θ(V + E); DFS (a stack or recursion) explores reachability, components and cycles in Θ(V + E).
- A topological order puts every edge u → v with u first; it exists exactly for DAGs, and Kahn's algorithm finds it or detects a cycle in Θ(V + E). Autograd runs backward in reverse topological order.
- Dijkstra settles vertices in order of distance with a min-heap: O((V + E) log V), correct only for non-negative weights.
- Use NetworkX for convenience and `scipy.sparse.csgraph` for speed on large numeric graphs.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Euler, L. (1741). Solutio problematis ad geometriam situs pertinentis. *Commentarii academiae scientiarum Petropolitanae*, 8, 128–140 (presented 1736).
- Dijkstra, E. W. (1959). A note on two problems in connexion with graphs. *Numerische Mathematik*, 1, 269–271. https://doi.org/10.1007/BF01386390
- Kahn, A. B. (1962). Topological sorting of large networks. *Communications of the ACM*, 5(11), 558–562. https://doi.org/10.1145/368996.369025
- Cormen, T. H., Leiserson, C. E., Rivest, R. L., Stein, C. (2022). *Introduction to Algorithms*, 4th ed. MIT Press. Chapters 20 (elementary graph algorithms) and 22 (single-source shortest paths).
- Hagberg, A., Schult, D., Swart, P. (2008). Exploring network structure, dynamics, and function using NetworkX. *Proceedings of the 7th Python in Science Conference*, 11–15.
