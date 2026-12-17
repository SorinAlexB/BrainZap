# Part 1: Foundations

What happens between a user's click and your code, and what the operating system and the network do for your service. These chapters are the most often skipped and the most often behind confusing production bugs: DNS caching, TLS handshakes, connection reuse, file descriptor limits, signals during deploys, a misconfigured load balancer and a blocked event loop.

Roadmaps this part serves: Backend, DevOps, DevSecOps.

## What you will be able to do

- Trace a request from DNS lookup through TCP, TLS, load balancers and HTTP, and say where latency comes from.
- {'Inspect a running service on Linux': 'processes, ports, files, logs, limits and signals.'}
- {'Administer Linux hosts': 'systemd dependencies, restart limits and timers, cgroup limits, online disk growth and routine patching.'}
- Troubleshoot network paths through proxies, firewalls and private networks.
- Automate routine work with safe, testable Bash and Python scripts.
- Work in Git with short-lived branches and useful code review.
- Choose between threads, processes and async I/O, and choose a backend language for a team.

## Chapters

| # | Chapter | Track | Time |
| --- | --- | --- | --- |
| 1.1 | [How the web works: DNS, TCP, TLS, HTTP](01-how-the-web-works/README.md) | Core | ~20 min |
| 1.2 | [Linux for backend engineers and operators](02-linux-for-backend-engineers/README.md) | Core | ~15 min |
| 1.3 | [Networking for operators: load balancers, proxies, firewalls, CDNs](03-networking-for-operators/README.md) | Core | ~20 min |
| 1.4 | [Scripting and automation: Bash and Python](04-scripting-and-automation/README.md) | Core | ~20 min |
| 1.5 | [Git workflows and code review](05-git-workflows-and-code-review/README.md) | Core | ~15 min |
| 1.6 | [Concurrency, parallelism and async I/O](06-concurrency-and-async-io/README.md) | Core | ~20 min |
| 1.7 | [Choosing a backend language](07-choosing-a-backend-language/README.md) | Core | ~15 min |
| 1.8 | [Linux administration in depth: systemd, resources, storage and patching](08-linux-administration-in-depth/README.md) | Deep | ~30 min |

On the fast track, read the Core chapters and skip the Deep ones (1.8) until you need them; no Core chapter depends on a Deep one.
