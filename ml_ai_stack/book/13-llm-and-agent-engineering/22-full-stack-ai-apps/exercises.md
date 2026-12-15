# Exercises: 13.22 Full-stack AI apps

Solutions are in [`solutions/ai_streaming_solutions.py`](solutions/ai_streaming_solutions.py) and are checked by the tests. Try each one before you look.

1. **Easy: keep the line open.** Write `keepalive()` returning an SSE comment, and show that `SSEParser` ignores it while still parsing the event that follows in the same chunk.
2. **Medium: resume after a dropped connection.** A phone loses signal mid-answer and reconnects, sending `Last-Event-ID: 2`. Write `resume_events(answer_tokens, last_event_id)` that sends only the tokens after that id, then `done`. What must the server have stored for this to work, and for how long?
3. **Medium: a daily budget.** A rate limit caps requests per second, not money per day. Write `DailyBudget(limit)` with `can_spend(user, day, estimate)` and `record(user, day, tokens)`. With a 10,000-token daily limit, a user who used 9,500 tokens asks for an answer estimated at 800: is it allowed, and what is a friendly response if not?
4. **Hard: smooth rendering.** A fast model can stream 100 tokens a second; re-rendering the page for each token makes typing in the input box lag. Write `coalesce(arrivals, frame_ms)` that groups tokens arriving in the same 50 ms window into one UI update. For arrivals at 0, 10, 20, 60, 70 and 130 ms, how many updates are there instead of six?
