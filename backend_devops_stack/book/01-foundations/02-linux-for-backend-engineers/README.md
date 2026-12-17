# 1.2 Linux for backend engineers and operators

> Track: **Core** · Time: ~15 min · Prerequisites: [1.1 How the web works](../01-how-the-web-works/README.md)
>
> You will be able to: inspect a running service on Linux (processes, ports, files, logs, limits), explain signals and graceful shutdown, and run a service under systemd.

## Why this matters

Almost every backend runs on Linux, in a VM or a container. When something goes wrong, the questions are Linux questions: is the process running, what port is it on, why did it die, what is filling the disk, why did it get "too many open files", why did the deploy drop requests. Containers do not change this; they add namespaces and cgroups on top of the same kernel.

## The essentials

### Processes and signals

```mermaid
sequenceDiagram
  autonumber
  participant O as Orchestrator (systemd, Docker, Kubernetes)
  participant P as Service process
  participant LB as Load balancer
  O->>P: SIGTERM
  P->>LB: Fail readiness, stop accepting new work
  P->>P: Finish in-flight requests and jobs
  P->>P: Close connections, flush logs
  P-->>O: Exit 0 before the grace period ends
  Note over O,P: If still running when the grace period ends, SIGKILL: in-flight work is lost

```

*A good service treats SIGTERM as "drain and leave"; SIGKILL only arrives if it takes longer than the grace period.*

A process has a PID, a parent, an owner, environment variables, open file descriptors, and limits. You talk to it with signals:

| Signal | Default meaning | What a good service does |
| --- | --- | --- |
| SIGTERM (15) | Please terminate | Stop accepting new work, finish in-flight requests, close connections, exit |
| SIGINT (2) | Interrupt (Ctrl-C) | Same as SIGTERM |
| SIGKILL (9) | Kill now; cannot be caught | Nothing: the process is gone, in-flight work is lost |
| SIGHUP (1) | Hang up; often "reload config" | Reload configuration if supported |

Orchestrators (systemd, Docker, Kubernetes) send SIGTERM, wait a grace period, then send SIGKILL. Handling SIGTERM correctly is what makes zero-downtime deploys possible (chapter 3.1).

Two container-specific traps: the process with PID 1 does not get default signal handlers, so an app that never installs a SIGTERM handler ignores it and is killed after the grace period; and a shell-form command (`CMD npm start`) runs your app as a child of a shell that may not forward signals. Use exec form, or a tiny init such as `tini`.

### Everything is a file descriptor

Files, sockets, pipes: each open one is a file descriptor (fd). Every process has a limit (`ulimit -n`); a busy server with thousands of connections can hit a low default and fail with "too many open files". Raise it in the service manager, and look for leaks first.

### The filesystem, logs and disk

- `/etc` configuration, `/var/log` logs, `/tmp` temporary files, `/proc` live process and kernel information.
- A full disk breaks databases, logging and deploys. The usual culprits: unrotated logs, old container images, core dumps.
- A deleted file that a process still holds open keeps using space until the process closes it; `df` and `du` then disagree.

### Users and permissions

Run services as an unprivileged user, never as root. Files have owner, group and mode bits (`rwx` for user, group, others). The principle is least privilege: a compromised process should be able to do as little as possible.

### systemd

On most distributions systemd starts, restarts and supervises services and collects their logs in the journal.

### Namespaces and cgroups (what containers are)

A container is an ordinary process the kernel isolates with **namespaces** (its own view of PIDs, network, mounts, hostname, users) and limits with **cgroups** (CPU, memory, I/O). When a container exceeds its memory limit, the kernel's OOM killer kills it: exit code 137 (128 + 9, SIGKILL). Chapter 9.1 builds on this.

## In practice

```bash
ps aux --sort=-%mem | head            # biggest processes by memory
ss -ltnp                               # listening TCP sockets and their processes
lsof -p <pid> | wc -l                  # open fds of a process
cat /proc/<pid>/limits | grep 'open files'
df -h; du -sh /var/log/* | sort -h     # disk usage
journalctl -u orders --since '10 min ago'   # logs of a systemd service
kill -TERM <pid>                       # ask a process to shut down gracefully
```

A minimal systemd unit:

```ini
# /etc/systemd/system/orders.service
[Unit]
Description=Orders API
After=network-online.target

[Service]
User=orders
ExecStart=/opt/orders/bin/orders --port 8080
Restart=on-failure
EnvironmentFile=/etc/orders/env
LimitNOFILE=65536
TimeoutStopSec=30

[Install]
WantedBy=multi-user.target
```

## Production checklist

- [ ] The service runs as a non-root user.
- [ ] It handles SIGTERM: stops accepting work, drains, exits within the grace period.
- [ ] The file descriptor limit fits the expected number of connections.
- [ ] Logs go to stdout/stderr or the journal and are rotated or shipped.
- [ ] Disk usage is monitored and alerted on.
- [ ] Memory limits are set and OOM kills are visible in monitoring.

## Common mistakes

- **Ignoring SIGTERM.** The orchestrator waits, then SIGKILLs: every deploy drops in-flight requests.
- **Running as root "because it works".** Any bug becomes full control of the machine.
- **Deleting a huge log file that is still open.** The space is not freed. Truncate it, or restart the writer.
- **Reading exit code 137 as an application crash.** It usually means the OOM killer or a SIGKILL after a grace period.

## Summary

- Services receive SIGTERM, then SIGKILL after a grace period; handle SIGTERM to drain cleanly.
- Sockets and files are file descriptors, limited per process; raise the limit and watch for leaks.
- Run as an unprivileged user; watch disk, memory and fd usage.
- systemd supervises services on hosts; containers are processes isolated by namespaces and limited by cgroups.
- Exit code 137 means killed by SIGKILL, often the OOM killer.

For unit dependencies, restart limits, timers, cgroup limits, disks, LVM and patching, read the Deep chapter [1.8 Linux administration in depth](../08-linux-administration-in-depth/README.md) when you run hosts yourself.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- William Shotts, [*The Linux Command Line*](https://linuxcommand.org/tlcl.php), 2nd ed. (No Starch Press, 2019), free online. Start here if the shell is new.
- Brian Ward, *How Linux Works*, 3rd ed. (No Starch Press, 2021). What the kernel, boot, processes, devices and networking actually do.
- Brendan Gregg, *Systems Performance*, 2nd ed. (Addison-Wesley, 2020). The reference when you need to find out why a machine is slow.
- Julia Evans, [wizardzines.com](https://wizardzines.com/): short illustrated guides to Linux tools such as `strace`, `/proc` and networking commands.

### Watch

- MIT, [The Missing Semester of Your CS Education](https://missing.csail.mit.edu/): the shell, scripting, job control, and command-line environment lectures.

### Reference

- [systemd.service manual](https://www.freedesktop.org/software/systemd/man/latest/systemd.service.html).
- [signal(7) manual page](https://man7.org/linux/man-pages/man7/signal.7.html).
- Brendan Gregg, [The USE Method](https://www.brendangregg.com/usemethod.html): utilisation, saturation, errors for every resource.
