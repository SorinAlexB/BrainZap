# Exercises: 2.4 Error handling and debugging

1. **Easy: audit.** Search a codebase for empty catch blocks, `except Exception: pass` or ignored Go errors (`_ = err`). Fix three of them, either by handling or by re-raising with context.
2. **Medium: one boundary.** Add an error middleware to the orders service that maps domain errors to problem+json 4xx responses and unexpected ones to a 500 with a request id, logging only the 500s with a stack trace. Write tests for both paths.
3. **Medium: bisect.** In a repository with history, introduce a bug ten commits back on a branch, then find it with `git bisect run` and a failing test. Time how long it takes.
4. **Hard: incident drill.** Ask a colleague to break the orders service in one hidden way (wrong config value, slow query, bad deploy). Find the cause using only logs, metrics and the debugging method, and write down each hypothesis you tested.
