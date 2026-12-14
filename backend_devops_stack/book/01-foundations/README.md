# Part 1: Foundations

What happens between a user's click and your code, and what the operating system does for your service. These three chapters are the ones most often skipped and most often behind confusing production bugs: DNS caching, TLS handshakes, connection reuse, file descriptor limits, signals during deploys, and a blocked event loop.

## What you will be able to do

- Trace a request from DNS lookup through TCP, TLS and HTTP, and say where latency comes from.
- Use Linux to inspect a running service: processes, ports, files, logs, resource limits and signals.
- Choose between threads, processes and async I/O for a workload, and recognise a blocked event loop.

## Chapters

| # | Chapter | Track | Time |
| --- | --- | --- | --- |
| 1.1 | [How the web works: DNS, TCP, TLS, HTTP](01-how-the-web-works/README.md) | Core | ~40 min |
| 1.2 | [Linux for backend engineers](02-linux-for-backend-engineers/README.md) | Core | ~40 min |
| 1.3 | [Concurrency, parallelism and async I/O](03-concurrency-and-async-io/README.md) | Core | ~35 min |
