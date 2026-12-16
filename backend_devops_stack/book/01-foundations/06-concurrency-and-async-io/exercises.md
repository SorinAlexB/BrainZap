# Exercises: 1.6 Concurrency, parallelism and async I/O

1. **Easy: Little's law.** Your API serves 1,200 requests per second at 25 ms average, and each request makes two sequential 8 ms database queries. How many requests are in flight on average? How many database connections are busy?
2. **Medium: block the loop.** In an async framework of your choice, write two endpoints: `/fast` returns immediately, `/slow` does 300 ms of CPU work. Load `/fast` with a load tool, then call `/slow` repeatedly and watch `/fast` latency. Fix it and measure again.
3. **Medium: lost updates.** Write a program where 8 threads each increment a shared counter 100,000 times without a lock (in a language where this races). Show the wrong result, then fix it two ways: a lock, and no shared state.
4. **Hard: pool exhaustion.** Give the orders service a database pool of 5 and add a 500 ms sleep to one query. Load-test at 50 requests per second. Describe what happens to latency on every endpoint and why, then propose two fixes.
