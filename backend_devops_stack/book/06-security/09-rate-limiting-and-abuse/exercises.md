# Exercises: 6.9 Rate limiting and abuse prevention

1. **Easy: headers.** Add a per-API-key limit to the orders API (in the gateway or with a library) that returns 429 with `Retry-After`. Write a client that respects it with exponential backoff and jitter.
2. **Medium: token bucket.** Implement the Redis token bucket from the chapter and test it under 1,000 concurrent requests. Show that a GET-then-SET version lets bursts through and the script does not.
3. **Medium: login protection.** Add per-account and per-IP limits to login, uniform responses for unknown accounts, and a breached-password check using the k-anonymity API. Write tests for each.
4. **Hard: abuse cases.** Simulate a scraper paging through all products and a bot redeeming one coupon from 50 accounts. Design and implement defences for both, and measure their effect.
