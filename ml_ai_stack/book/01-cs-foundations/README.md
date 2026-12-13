# Part 1: CS foundations

This part gives you the computer-science toolkit that every later chapter leans on: how to tell whether code will scale, which data structure to reach for, how recursion, sorting and graph search work, the sets, counting and logic that mathematical writing assumes, what the hardware actually does, why floating-point numbers misbehave, how to query a relational database, how dynamic programming turns exponential searches into tables, and how to test, debug and profile ML code. Nine chapters are Core; dynamic programming is Deep.

## What you will be able to do

- Count the steps an algorithm takes, state its growth with Big-O, and predict run time on a much larger input.
- Build and choose between arrays, queues, hash tables, heaps and search trees; write recursive and divide-and-conquer algorithms and sort in Θ(n log n).
- Represent graphs, run BFS, DFS, topological sort and Dijkstra's algorithm.
- Use set notation, counting rules, propositional logic and induction.
- Explain caches, vectorization, GPUs and the GIL well enough to make code fast, and avoid the traps of float64, float32, float16 and bfloat16.
- Write SQL with joins, grouping and window functions without leaking future data into features.
- Solve problems with dynamic programming (Deep), and test, type-check, log, debug and profile your own ML code.

## Chapters

| # | Chapter | Track | Time |
| --- | --- | --- | --- |
| 1.1 | [Complexity and Big-O](01-complexity-and-big-o/README.md) | Core | ~60 min |
| 1.2 | [Core data structures](02-data-structures/README.md) | Core | ~75 min |
| 1.3 | [Recursion, divide and conquer, sorting](03-recursion-and-sorting/README.md) | Core | ~75 min |
| 1.4 | [Graphs, BFS, DFS, and shortest paths](04-graphs-and-search/README.md) | Core | ~75 min |
| 1.5 | [Discrete math, sets, and logic](05-discrete-math-and-logic/README.md) | Core | ~70 min |
| 1.6 | [How computers work: CPU, memory, GPU, parallelism](06-how-computers-work/README.md) | Core | ~75 min |
| 1.7 | [Floating point and numerical precision](07-floating-point/README.md) | Core | ~75 min |
| 1.8 | [SQL and relational databases](08-sql-and-databases/README.md) | Core | ~80 min |
| 1.9 | [Dynamic programming](09-dynamic-programming/README.md) | Deep | ~80 min |
| 1.10 | [Software engineering for ML: tests, types, debugging](10-software-engineering-for-ml/README.md) | Core | ~80 min |

Times are for a first careful read with the code; exercises take about as long again. On the Fast track, skip 1.9; nothing in a Core chapter depends on it.

## Placement check

If you have taken an algorithms or data-structures course, or program professionally, take [placement.yaml](placement.yaml) (10 questions, no preparation, answers are 0-based indexes) before reading:

- **8 or more right:** read the Summary of each chapter behind a question you missed, read 1.7 and 1.10 anyway if you have not worked with floating-point error or tested numerical code, then take the checkpoint.
- **Fewer than 8:** read the part. The `why` of each question you missed names the chapter to focus on.

## Checkpoint

When you finish the part, take [checkpoint.yaml](checkpoint.yaml) (12 questions covering all ten chapters) from memory. With 10 or more right, go on to [Part 2: Math foundations](../02-math-foundations/README.md) and start with its placement check. Otherwise, reread the chapters named in the `why` of the questions you missed. On the Fast track, the one question on 1.9 does not count; 9 of the other 11 is a pass.

## After this part

Part 2 (Math foundations) uses the floating-point ideas of 1.7 again in numerical derivatives and numerical stability. Graph search returns in [Part 4: Roots of AI](../04-roots-of-ai/01-agents-and-uninformed-search/README.md), SQL in [Part 5: Data science](../05-data-science/01-pandas-essentials/README.md), dynamic programming in hidden Markov models and reinforcement learning, and the testing habits of 1.10 in every chapter that follows.
