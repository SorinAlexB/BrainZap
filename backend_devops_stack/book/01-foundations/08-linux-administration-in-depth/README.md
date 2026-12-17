# 1.8 Linux administration in depth: systemd, resources, storage and patching

> Track: **Deep** · Time: ~30 min · Prerequisites: [1.2 Linux for backend engineers and operators](../02-linux-for-backend-engineers/README.md), [1.4 Scripting and automation](../04-scripting-and-automation/README.md)
>
> You will be able to: design systemd units with dependencies, restart limits, timers and drop-ins; read and set resource limits with cgroups v2, ulimits and pressure stall information; lay out and grow disks with partitions, LVM and fstab without downtime; keep a fleet patched with unattended upgrades and planned reboots; and choose a distribution by its support lifecycle.

## Why this matters

Chapter 1.2 is enough to find a process, read its logs and run it under systemd. The pages here are what an operator reaches for the week a server misbehaves: a service that restarts in a tight loop and fills the journal, a batch job that starves the API on the same host, a disk at 100% at 3 a.m. whose volume must grow while the database runs, a critical OpenSSL patch on two hundred machines, or an image based on a distribution that loses security support next month. Containers and Kubernetes move some of this into the platform, but the nodes underneath are still Linux machines, and the same knobs appear under other names (a pod's memory limit is a cgroup; its restart back-off is a restart policy).

## The essentials

### systemd: units, dependencies and restarts

```mermaid
flowchart TD
  FW[Firmware and boot loader]:::infra -->|"loads kernel and initramfs"| K[Linux kernel]:::infra
  K -->|"starts PID 1"| SD[systemd]:::service
  SD -->|"reaches default.target, usually multi-user.target"| T[Targets: groups of units]:::service
  T -->|"Wants= and After= order the start"| U[orders.service]:::service
  T -->|"activates on schedule"| TM[backup.timer -> backup.service]:::async
  U -->|"placed in a cgroup under"| SL[system.slice: MemoryMax, CPUQuota, TasksMax]:::infra
  U -->|"stdout and stderr"| J[(journald: /var/log/journal)]:::data
  U -.->|"exits non-zero"| R{Restart=on-failure}:::note
  R -.->|"under StartLimitBurst in StartLimitIntervalSec"| U
  R -.->|"limit hit: unit marked failed"| F[Alert on failed units]:::risk
  SL -.->|"exceeds MemoryMax"| OOM[Kernel OOM-kills the unit's processes]:::risk
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
  classDef async fill:#FCE7F3,stroke:#BE185D,color:#831843
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
  classDef note fill:#F1F5F9,stroke:#64748B,color:#334155
```

*systemd starts units in dependency order, puts each in a cgroup that enforces its limits, and restarts failures until a rate limit says the problem will not fix itself.*

A **unit** is anything systemd manages: a `.service`, a `.timer`, a `.mount`, a `.socket`, a `.target` (a named group, such as `multi-user.target`). Two kinds of relation are easy to confuse. `Wants=` and `Requires=` say *what else to start*; `After=` and `Before=` say *in which order*. One without the other is a common bug: `After=postgresql.service` alone does not start PostgreSQL, and `Wants=` alone may start both at the same time. A dependency on the network means `Wants=network-online.target` plus `After=network-online.target`, and even then the service should retry its first connection, because "online" only means an address was configured.

**Restart policy.** `Restart=on-failure` restarts after a non-zero exit, a crash or a watchdog timeout; `RestartSec=` waits between tries. On their own they will restart a broken service forever, every few seconds, filling the journal and hiding the failure. The rate limit stops that: if a unit starts more than `StartLimitBurst=` times within `StartLimitIntervalSec=` (both in `[Unit]`; the defaults are 5 starts in 10 seconds), systemd gives up and marks it *failed*, which is the state to alert on (`systemctl --failed`). Recent systemd versions can also lengthen the wait on each try (`RestartSteps=` and `RestartMaxDelaySec=`), the same exponential back-off Kubernetes applies in `CrashLoopBackOff`.

**Change units with drop-ins, not edits.** A package owns `/usr/lib/systemd/system/nginx.service` and will overwrite it on upgrade. `systemctl edit nginx` writes `/etc/systemd/system/nginx.service.d/override.conf`, which is merged on top and survives upgrades; `systemctl cat nginx` shows the merged result. After any change: `systemctl daemon-reload`.

**Timers instead of cron.** A `.timer` unit runs a `.service` on a schedule (`OnCalendar=*-*-* 03:00`) and gets everything a service gets: logs in the journal, resource limits, a failed state to alert on, and the same sandboxing. `Persistent=true` runs a missed job after the machine was off; `RandomizedDelaySec=` spreads a fleet's jobs so two hundred machines do not hit the backup server in the same second.

**journald.** The journal keeps structured logs with metadata (unit, PID, priority, boot). Whether it survives a reboot depends on `Storage=` (with the default `auto`, logs are persistent only if `/var/log/journal` exists), and its size is capped by `SystemMaxUse=` (by default a share of the file system, capped at 4 GiB). Set both explicitly, and still ship logs off the host ([12.1](../../12-operations/01-observability/README.md)): a host that died is the one whose logs you need. `RateLimitIntervalSec=` and `RateLimitBurst=` drop messages from a unit that floods the journal; you will see "Suppressed N messages" when it happens.

**Sandboxing.** `systemd-analyze security orders` scores a unit's exposure and lists the directives that would lower it: `NoNewPrivileges=`, `ProtectSystem=strict`, `ProtectHome=`, `PrivateTmp=`, `ReadWritePaths=`, `CapabilityBoundingSet=`, `RestrictAddressFamilies=`, `SystemCallFilter=@system-service`. Each is one line, and together they give a plain host service much of a container's isolation.

### Resources: cgroups, limits and pressure

Every unit lives in a **cgroup**, and on current distributions that means cgroup v2, a single tree under `/sys/fs/cgroup` that systemd manages in **slices** (`system.slice` for services, `user.slice` for logins). Resource directives in a unit write into its cgroup:

| Directive | cgroup v2 file | Effect |
| --- | --- | --- |
| `MemoryHigh=1.5G` | `memory.high` | Above it the kernel reclaims and throttles the cgroup hard: a soft limit |
| `MemoryMax=2G` | `memory.max` | Hard limit; beyond it the OOM killer kills processes in the cgroup |
| `CPUQuota=150%` | `cpu.max` | At most 1.5 CPUs of time per period |
| `CPUWeight=50` | `cpu.weight` | Relative share when CPUs are contended (default 100) |
| `TasksMax=512` | `pids.max` | Caps processes and threads: stops a fork bomb or thread leak |
| `IOWeight=50` | `io.weight` | Relative share of disk bandwidth |

`systemd-cgtop` shows live use per cgroup, and `systemctl show orders -p MemoryCurrent,MemoryPeak` the numbers for one unit. Containers use exactly these files: a Docker `--memory` or a Kubernetes memory limit becomes `memory.max` on the container's cgroup.

**ulimits are a different mechanism.** Per-process limits (open files, processes per user, core file size, stack) come from `setrlimit`, are inherited by children, and are what `ulimit -a` and `/proc/<pid>/limits` show. For a systemd service, `/etc/security/limits.conf` does not apply (that file is read by PAM at login); set `LimitNOFILE=`, `LimitNPROC=` or `LimitCORE=` in the unit.

**The OOM killer.** When the whole machine, or a cgroup at its `memory.max`, cannot reclaim memory, the kernel picks a victim by its `oom_score` (mostly its memory use) adjusted by `oom_score_adj` (−1000 never, +1000 first; systemd's `OOMScoreAdjust=`). Evidence goes to the kernel log: `journalctl -k | grep -i oom`. Protect the processes the host needs (the SSH daemon, the node agent) with a negative adjustment, and give batch jobs a positive one.

**Pressure stall information (PSI)** tells you how much time tasks spent *waiting* for a resource, which utilisation cannot. `/proc/pressure/cpu`, `memory` and `io` (and `cpu.pressure`, `memory.pressure` and `io.pressure` in each cgroup) report the share of time in the last 10, 60 and 300 seconds that some (or all) runnable tasks were stalled. A CPU at 100% with low CPU pressure is busy but fine; memory pressure above a few percent means the workload is waiting on reclaim and will soon be slow or killed. `systemd-oomd` and Kubernetes use PSI to act before the kernel OOM killer does. Brendan Gregg's USE method ([12.4](../../12-operations/04-performance-and-capacity/README.md)) is the way to read all of this together.

### Storage: from disk to mount point

```mermaid
flowchart LR
  subgraph block[Block devices]
    D1[/dev/nvme1n1: cloud volume/]:::infra
    D2[/dev/nvme2n1: second volume/]:::infra
  end
  subgraph lvm[LVM]
    PV[Physical volumes]:::service
    VG[Volume group data_vg]:::service
    LV[Logical volume pgdata]:::service
  end
  FS[XFS or ext4 file system]:::data
  MNT[(/var/lib/postgresql via /etc/fstab UUID, nofail)]:::data
  D1 -->|"pvcreate"| PV
  D2 -->|"pvcreate, vgextend to grow"| PV
  PV -->|"pooled into"| VG
  VG -->|"lvcreate, lvextend -r online"| LV
  LV -->|"mkfs"| FS
  FS -->|"mount"| MNT
  MNT -.->|"inodes or blocks at 100 percent"| FULL[Writes fail: database stops, logs lost]:::risk
  MNT -.->|"wrong fstab entry, no nofail"| BOOT[Boot drops to emergency mode]:::risk
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
```

*LVM sits between disks and file systems so space can be pooled and grown online; the two classic storage incidents are a full file system and an fstab mistake that stops the next boot.*

`lsblk -f` shows the stack on a machine: disks, partitions, LVM volumes, file system types, UUIDs and mount points. Three layers matter in practice.

**File systems.** ext4 is the Debian and Ubuntu default and can grow and shrink; XFS is the RHEL default, handles large files and parallel writes well, and can grow but never shrink. Both run out in two ways: blocks (`df -h`) and inodes (`df -i`), where millions of tiny files, often a session or cache directory, exhaust the inode table while gigabytes remain free.

**LVM.** Physical volumes (whole disks or partitions) are pooled into a volume group, from which logical volumes are cut. The value is flexibility: a logical volume can grow across a newly attached disk, and `lvextend -r` grows the volume and its file system in one online step. Snapshots exist but are copy-on-write and slow down writes while they live; for databases use the database's own backups or the cloud provider's volume snapshots instead ([12.5](../../12-operations/05-backups-and-disaster-recovery/README.md)).

**Mounting.** `/etc/fstab` makes mounts permanent. Name devices by `UUID=` (device names such as `/dev/sdb` can change between boots, and on cloud NVMe instances they often do), and add `nofail` to data volumes so a missing disk lets the machine boot and be reached instead of stopping in emergency mode. Test every edit with `findmnt --verify` and `mount -a` before the next reboot finds the typo for you. Mount options can also harden: `noexec,nosuid,nodev` on `/tmp` and upload directories.

**Growing a cloud volume** is the routine version of the 3 a.m. incident: enlarge the volume in the provider's console or Terraform, then on the host `growpart` the partition (if there is one), grow the LVM physical volume (`pvresize`), and grow the file system (`lvextend -r`, or `resize2fs` for ext4 and `xfs_growfs` for XFS on a plain partition). Nothing is unmounted. Alert at 80% full so this happens during the day.

### Packages, patching and reboots

Each distribution family has a package manager that installs signed packages from repositories: `apt` on Debian and Ubuntu, `dnf` on RHEL, Rocky, Alma and Fedora, `zypper` on SUSE, `apk` on Alpine. Third-party repositories add a signing key; scope it to that repository (`signed-by=` in the apt source) rather than trusting it for all packages. Pin what must not move: `apt-mark hold postgresql-16` or `dnf versionlock`.

**Security updates should install themselves.** `unattended-upgrades` (Debian, Ubuntu) and `dnf-automatic` (RHEL family) apply security updates daily. The harder part is that an update is not in effect until the processes using the old code restart: a patched OpenSSL library on disk does nothing for a daemon that loaded the old one a month ago. `needrestart` (Debian, Ubuntu) and `dnf needs-restarting` list the services to restart, and a kernel update needs a reboot (`/var/run/reboot-required` on Ubuntu, `dnf needs-restarting -r` on RHEL). Live-patching services (Canonical Livepatch, RHEL's kpatch) apply critical kernel fixes without a reboot, which buys time, not a way out of rebooting.

**Reboot as a routine.** A fleet that never reboots accumulates unapplied kernels and unknown state. Reboot in waves behind the load balancer (drain, reboot, health-check, next), the same rolling pattern as a deploy ([9.5](../../09-delivery/05-continuous-delivery-and-deployment-strategies/README.md)). On Kubernetes, `kured` reboots nodes one at a time when the reboot-required flag appears. Teams that bake images ([10.4](../../10-cloud-and-infrastructure/04-configuration-management-and-images/README.md)) replace machines with a freshly built image instead of patching them in place, which turns patching into a deploy.

### Distributions and their lifecycles

| Family | Members | Notes |
| --- | --- | --- |
| Debian | Debian, Ubuntu | apt and .deb; Ubuntu LTS releases every two years with five years of standard security support, longer with a paid subscription |
| Red Hat | RHEL, Rocky Linux, AlmaLinux, CentOS Stream, Fedora | dnf and .rpm; RHEL major releases have about ten years of support; Rocky and Alma rebuild RHEL; Fedora is the fast-moving upstream |
| SUSE | SLES, openSUSE | zypper and .rpm; common in enterprises and SAP estates |
| Alpine | Alpine Linux | musl libc and BusyBox; tiny container images, but software built for glibc can behave differently (DNS resolution, performance) |
| Not Linux | FreeBSD, OpenBSD, NetBSD, Windows Server | BSDs share Unix tools but differ in kernel, init and networking; Windows is managed with PowerShell |

Choose by the support window, not by taste: a server or base image should run a release with security support for longer than you plan to keep it, and the end-of-life date belongs in your inventory with an alert in front of it (endoflife.date tracks them). The kernel and C library matter most for containers: an image based on Alpine and one based on Debian slim can behave differently with the same application.

## In practice

A unit for a service that should not crash-loop forever, should not starve its neighbours and is sandboxed:

```ini
# /etc/systemd/system/orders.service
[Unit]
Description=Orders API
Wants=network-online.target
After=network-online.target postgresql.service
StartLimitIntervalSec=300
StartLimitBurst=5

[Service]
User=orders
Group=orders
ExecStart=/opt/orders/bin/orders --port 8080
Restart=on-failure
RestartSec=5
TimeoutStopSec=30
MemoryHigh=1536M
MemoryMax=2G
CPUQuota=150%
TasksMax=512
LimitNOFILE=65536
OOMScoreAdjust=200
NoNewPrivileges=true
ProtectSystem=strict
ReadWritePaths=/var/lib/orders
PrivateTmp=true

[Install]
WantedBy=multi-user.target
```

A nightly job as a timer:

```ini
# /etc/systemd/system/backup.timer   (runs backup.service)
[Timer]
OnCalendar=*-*-* 03:00
RandomizedDelaySec=30m
Persistent=true

[Install]
WantedBy=timers.target
```

The commands you will use most:

```bash
systemctl --failed                          # units that gave up: alert on this
systemctl cat orders; systemctl edit orders # merged unit; add a drop-in override
systemctl list-timers                       # when each timer last ran and runs next
journalctl -u orders -p warning -b          # this boot's warnings and worse for one unit
journalctl --disk-usage; journalctl --vacuum-size=1G
systemd-cgtop                               # live CPU, memory, I/O per cgroup
cat /proc/pressure/memory                   # PSI: time stalled waiting for memory
journalctl -k | grep -i 'out of memory'     # OOM kills
lsblk -f; df -h; df -i                      # layout, free blocks, free inodes
findmnt --verify                            # check /etc/fstab before you reboot
sudo growpart /dev/nvme1n1 1 && sudo pvresize /dev/nvme1n1p1 && sudo lvextend -r -l +100%FREE data_vg/pgdata
needrestart -r l                            # services still running old libraries (Debian, Ubuntu)
sudo dnf needs-restarting -r                # does this host need a reboot? (RHEL family)
```

## Production checklist

- [ ] Units declare both `Wants=` and `After=` for what they need, and retry their first connection anyway.
- [ ] Every service has `Restart=` with a `RestartSec=` and a start limit, and failed units raise an alert.
- [ ] Local changes live in drop-ins under `/etc/systemd/system/*.d/`, never in vendor unit files.
- [ ] Scheduled jobs are timers with logging, limits and a failure alert, not untracked cron lines.
- [ ] The journal's storage and size are set explicitly, and logs are shipped off the host.
- [ ] Services that share a host have `MemoryMax=`, `CPUQuota=` or weights, and `TasksMax=`; critical agents have a negative `OOMScoreAdjust=`.
- [ ] Disk blocks and inodes are alerted on at 80%, and the volume-growth procedure is written down and rehearsed.
- [ ] fstab uses `UUID=` and `nofail` for data volumes, and is checked with `findmnt --verify` after every edit.
- [ ] Security updates install automatically; services are restarted after library updates and hosts are rebooted in waves after kernel updates.
- [ ] Every base image and host OS has a known end-of-life date in the inventory.

## Common mistakes

- **`After=` without `Wants=` (or the reverse).** Order without dependency, or dependency without order. Use both.
- **Restart forever with no start limit.** A broken service restarts every few seconds, floods the journal and never shows as failed. Set `StartLimitBurst=` and `StartLimitIntervalSec=` and alert on failed units.
- **Editing the vendor unit file.** The next package upgrade reverts it silently. Use `systemctl edit`.
- **Setting limits in `limits.conf` for a systemd service.** PAM never reads it for services. Use `LimitNOFILE=` in the unit.
- **Watching CPU and memory utilisation only.** A host can look fine on averages while tasks stall. Read PSI and the USE method's saturation signals.
- **`/dev/sdb` in fstab and no `nofail`.** The device is renamed or missing, and the machine does not come back after a reboot.
- **Ignoring inodes.** `df -h` says 40% free and every write fails. Check `df -i`.
- **Patching without restarting.** The new library is on disk and the old one is in memory. Restart what `needrestart` lists and reboot for kernels.
- **Running a release past its end of life.** No more security fixes, and the upgrade is now an emergency.

## Summary

- systemd orders units with `After=`, pulls them in with `Wants=`, restarts failures with `Restart=` and stops crash loops with a start limit; drop-ins and timers replace edited vendor files and cron.
- Units live in cgroup v2 slices: `MemoryHigh`/`MemoryMax`, `CPUQuota`/`CPUWeight`, `TasksMax` and `IOWeight` keep neighbours apart; ulimits are separate and set in the unit for services.
- PSI measures time stalled on CPU, memory and I/O; the OOM killer's choice follows `oom_score_adj`.
- Storage: disks, LVM, file system, fstab by UUID with `nofail`; grow online with `growpart`, `pvresize` and `lvextend -r`; watch blocks and inodes.
- Patching: automatic security updates, restarts for updated libraries, rolling reboots for kernels, or replace machines from fresh images.
- Pick distributions and base images by their support lifecycle and track end-of-life dates.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Evi Nemeth, Garth Snyder, Trent R. Hein, Ben Whaley and Dan Mackin, *UNIX and Linux System Administration Handbook*, 5th ed. (Addison-Wesley, 2017). The administrator's reference: boot, storage, packages, logging, security.
- Brian Ward, *How Linux Works*, 3rd ed. (No Starch Press, 2021). The boot process, systemd, devices and file systems explained from the inside.
- Brendan Gregg, *Systems Performance*, 2nd ed. (Addison-Wesley, 2020). Resource controls, PSI and the USE method in depth.

### Watch

- Linux Foundation, [Introduction to Linux (LFS101)](https://training.linuxfoundation.org/training/introduction-to-linux/), a free self-paced course that covers the same ground with labs.

### Reference

- [systemd.unit](https://www.freedesktop.org/software/systemd/man/latest/systemd.unit.html), [systemd.service](https://www.freedesktop.org/software/systemd/man/latest/systemd.service.html), [systemd.resource-control](https://www.freedesktop.org/software/systemd/man/latest/systemd.resource-control.html), [systemd.timer](https://www.freedesktop.org/software/systemd/man/latest/systemd.timer.html) and [journald.conf](https://www.freedesktop.org/software/systemd/man/latest/journald.conf.html) manuals.
- Linux kernel documentation: [Control Group v2](https://docs.kernel.org/admin-guide/cgroup-v2.html) and [Pressure Stall Information](https://docs.kernel.org/accounting/psi.html).
- Red Hat, [Configuring and managing logical volumes](https://docs.redhat.com/en/documentation/red_hat_enterprise_linux/9/html/configuring_and_managing_logical_volumes/index) (RHEL 9).
- Debian wiki, [UnattendedUpgrades](https://wiki.debian.org/UnattendedUpgrades).
- [endoflife.date](https://endoflife.date/): support and end-of-life dates for distributions and much else.
