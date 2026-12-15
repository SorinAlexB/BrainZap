# Exercises: 0.2 What production-ready means

1. **Easy: nines.** Compute the allowed downtime per 30 days and per year for 99.5%, 99.9% and 99.99%. For each, say whether a human could notice and roll back a bad deploy within the monthly budget.
2. **Easy: serial dependencies.** A checkout request calls auth, cart, pricing, payments and inventory in series, each at 99.95%. What availability can checkout promise at best? Name two design changes that would raise it.
3. **Medium: tail latency.** A page makes 30 independent backend calls, each with a 1% chance of taking more than 1 s. What fraction of page loads take more than 1 s? How does that change with 100 calls?
4. **Hard: a readiness review of something real.** Take a service you know (at work or an open-source one). Go through the dimensions table and write one sentence per row: what is in place, what is missing. Keep the result; you will compare it with the full review in chapter 15.1.
