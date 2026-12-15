# Exercises: 1.2 Linux for backend engineers and operators

1. **Easy: find your service.** Start the orders service. Using only `ps`, `ss` and `/proc`, find its PID, the port it listens on, its open fd count and its fd limit.
2. **Easy: signals.** Send your service SIGTERM while a slow request (add an artificial 5 s delay) is in flight. Does the request complete? Change the code so it does, and so the process exits within 10 s.
3. **Medium: systemd.** Write a unit file for the orders service with a dedicated user, restart on failure and an environment file. Kill the process with SIGKILL and watch systemd restart it in `journalctl`.
4. **Hard: the OOM killer.** Run a container with `--memory=64m` that allocates memory in a loop. Observe the exit code and find the evidence of the kill in `docker inspect` and the kernel log. How would you notice this in production?
