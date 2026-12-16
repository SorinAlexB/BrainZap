# Exercises: 2.3 Design patterns that still matter

1. **Easy: spot them.** Read the request pipeline of the web framework you use. Name the patterns you find (middleware chain, factory, decorator, observer) and where.
2. **Medium: decorators.** Wrap an HTTP client used by the orders service in three decorators: timing metrics, retries with backoff for idempotent calls, and a small in-memory cache. Write a test showing the order of layers changes what the metric counts.
3. **Medium: state machine.** Implement the order lifecycle with an explicit transition table, including refunds. Write a test that enumerates every pair of states and checks which moves are allowed.
4. **Hard: remove a pattern.** Find a place in real code where a pattern adds ceremony (a factory with one product, a strategy hierarchy with one strategy). Simplify it to a function or a plain class and show the tests still pass.
