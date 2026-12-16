# Exercises: 8.3 Case studies: rate limiter, chat and news feed

1. **Easy: estimates.** Redo the three estimates for your own assumptions (users, actions, sizes) and state which design choice each number drives.
2. **Medium: rate limiter.** Implement the Lua token bucket, expose RateLimit and Retry-After headers, and load-test 20 concurrent clients sharing one key to prove the limit holds.
3. **Medium: chat sync.** Build a minimal chat with per-conversation sequences and cursor sync; disconnect a client mid-conversation and show it catches up without gaps or duplicates.
4. **Hard: feed with celebrities.** Implement hybrid fan-out with a follower threshold, generate a celebrity with 100,000 followers, and compare write volume and read latency against pure fan-out on write.
