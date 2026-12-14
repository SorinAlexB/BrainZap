# Exercises: 2.6 Caching

1. **Easy: headers.** For each response of the orders API and its static frontend, choose a `Cache-Control` value and explain it: the JS bundle, the product list, a single order, the login response.
2. **Medium: cache-aside.** Add Redis cache-aside for `GET /products/{id}` with TTL plus jitter and invalidation on update. Measure p50 and p99 latency and database queries per second before and after under load.
3. **Medium: the stale write race.** Write a test that interleaves two writers and one reader so that "set on write" leaves a stale value, and show that "delete on write" does not (except for the narrow reader race; describe it).
4. **Hard: stampede.** Make the product query take 200 ms. Expire a hot key under 500 requests per second and count database queries in that second. Implement single-flight coalescing and repeat. Then restart Redis entirely and see whether the database survives.
