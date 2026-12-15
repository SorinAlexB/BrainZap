# Exercises: 14.2 System design practice

1. **Easy: estimates.** For a chat service with 10 million daily active users, each sending 40 messages per day of 200 bytes, estimate messages per second (average and peak), storage per year, and outbound fan-out if the average chat has 5 members.
2. **Medium: design a rate limiter.** In 45 minutes, design a distributed rate limiter for a public API (per key, per IP, global limits). Write requirements, estimates, the algorithm, where state lives, and what happens when that state store fails.
3. **Medium: design the orders platform.** Design the orders system of a shop at 1,000 orders per minute at peak with payments, inventory and notifications. Use at least five patterns from this book and state each trade-off as "X because Y, at the cost of Z".
4. **Hard: review a real design.** Take a published system design (from Alex Xu's books, the System Design Primer or an engineering blog). Review it with this chapter's checklist and write what it leaves out about failures, operations and cost.
