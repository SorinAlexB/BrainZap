# 12.5 Backups and disaster recovery

> Track: **Core** · Time: ~20 min · Prerequisites: [4.2 Relational databases in production](../../04-data/02-postgres-in-production/README.md), [10.1 Cloud fundamentals](../../10-cloud-and-infrastructure/01-cloud-fundamentals/README.md)
>
> You will be able to: set RPO and RTO targets, design backups that survive operator error, ransomware and region loss, choose a disaster recovery strategy, and prove recovery works with regular restore tests.

## Why this matters

In January 2017 an engineer at GitLab accidentally deleted a production database directory during an incident. Of the several backup mechanisms they believed they had, none worked as expected, and about six hours of data was lost (their public postmortem is a classic). Replication does not help in such cases: it faithfully copies the deletion. The only proof that backups work is a restore you have actually done.

## The essentials

### RPO and RTO

- **RPO** (recovery point objective): how much data you can afford to lose, measured in time. RPO 5 minutes means after a disaster you may lose at most the last 5 minutes of writes.
- **RTO** (recovery time objective): how long until the service is working again.

Set them per system with the business; they drive everything else, including cost. A payments ledger might need RPO near zero and RTO of minutes; an analytics store might accept RPO 24 hours and RTO of a day.

### Replication is not backup

| Threat | Replicas help? | Backups help? |
| --- | --- | --- |
| Disk or server failure | Yes | Yes (slower) |
| AZ failure | Yes, with a standby in another AZ | Yes |
| Accidental `DELETE` or bad migration | No: replicated instantly | Yes, with point-in-time recovery |
| Application bug corrupting data for days | No | Yes, if retention is long enough |
| Ransomware or compromised admin account | No | Only if backups are immutable and isolated |
| Region loss | Only with cross-region replicas | Yes, if copies are in another region |

### Backup design

- **Point-in-time recovery (PITR)** for databases: periodic base backups plus continuous archiving of the write-ahead log, so you can restore to any second within the retention window (just before the bad `DELETE`). Managed databases offer this; for self-managed PostgreSQL, tools such as pgBackRest and WAL-G do it.
- The **3-2-1 rule**: at least three copies of the data, on two different kinds of storage, with one copy off-site. Modern variants add one **immutable or offline** copy and zero errors after verification (3-2-1-1-0).
- **Immutability**: object lock (write-once-read-many) or a separate backup account that production credentials cannot delete from. Ransomware and attackers go for backups first.
- **Cross-region copies** for region-level disasters.
- **Retention** long enough to catch slow corruption (weeks to months), and compliant with data protection rules (deleted personal data must eventually leave backups too).
- **Encryption** at rest, with keys you will still have during a disaster.
- **Back up more than the database**: object storage (enable versioning), secrets and keys, infrastructure code and state, configuration, and the knowledge of how to restore (runbooks).

### Disaster recovery strategies

```mermaid
flowchart LR
  BR["Backup and restore<br/>RTO hours, lowest cost"]:::data -->|"more spend, faster recovery"| PL["Pilot light<br/>data replicated, core idle"]:::data
  PL -->|"more spend"| WS["Warm standby<br/>small working copy"]:::infra
  WS -->|"more spend"| AA["Active-active<br/>full capacity in each region"]:::infra
  AA -.->|"new problem:<br/>cross-region data consistency"| Risk[Conflict handling]:::risk
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
```

*Each step to the right buys a shorter RTO and RPO with more running infrastructure and, at the end, harder data consistency.*

| Strategy | How | RTO | RPO | Cost |
| --- | --- | --- | --- | --- |
| Backup and restore | Restore data and rebuild infrastructure from code in another region | Hours to a day | Minutes to hours (backup and log shipping interval) | Lowest |
| Pilot light | Data replicated to a second region; minimal core infrastructure running, scaled up on failover | Tens of minutes to hours | Seconds to minutes | Low |
| Warm standby | A scaled-down but working copy running in the second region | Minutes | Seconds to minutes | Medium |
| Multi-site active-active | Full capacity serving traffic in several regions | Near zero | Near zero (depends on replication) | Highest, plus data consistency complexity |

Infrastructure as code (chapter 10.3) is what makes "rebuild in another region" realistic.

### Test restores

- Automate a **restore test** regularly (weekly for critical data): restore the latest backup into an isolated environment, run integrity checks (row counts, checksums, application smoke tests), record the time taken, and alert on failure.
- Measure actual RTO against the target.
- Run a full **DR exercise** at least yearly: fail over to the secondary region, serve traffic, fail back.
- Monitor backup jobs: last success time, size trend (a sudden drop is a red flag), and verification results.

## In practice

Restore drills for PostgreSQL PITR follow this shape:

```bash
# 1. Restore the base backup taken before the incident into a fresh instance
# 2. Configure recovery to replay WAL up to just before the bad statement, e.g.
#    recovery_target_time = '2026-12-14 09:41:00+00'
# 3. Start PostgreSQL; it replays archived WAL and stops at the target
# 4. Verify: row counts, key business invariants, application smoke test
# 5. Either promote it, or copy the lost rows back into production
```

On managed services this is one API call ("restore to point in time") that creates a new instance; practise the follow-up steps (verification, switching the application, copying data back).

## Production checklist

- [ ] RPO and RTO are agreed per system.
- [ ] Databases have PITR with retention long enough to catch slow corruption.
- [ ] At least one backup copy is immutable and in a separate account; one is in another region.
- [ ] Object storage has versioning; infrastructure code, state, secrets and keys are recoverable.
- [ ] Automated restore tests run regularly with integrity checks and timing, and alert on failure.
- [ ] Backup job success and size are monitored.
- [ ] A DR strategy matching the RTO and RPO is documented and exercised at least yearly.

## Common mistakes

- **Counting replicas as backups.** They replicate the mistake.
- **Never testing restores.** The backup turns out to be empty, corrupt, or unrestorable in time.
- **Backups deletable with production credentials.** One compromised account destroys both.
- **Forgetting everything except the database.** Files, secrets, keys and configuration are lost.
- **An RTO nobody measured.** The restore of a 5 TB database takes 14 hours, not 1.

## Summary

- RPO is acceptable data loss, RTO acceptable downtime; set them per system.
- Replication protects against hardware failure, not against deletion, corruption or attackers.
- PITR plus 3-2-1 with an immutable, isolated, cross-region copy.
- Choose a DR strategy from backup-and-restore to active-active based on RTO, RPO and cost.
- Untested backups are not backups: automate restore tests and run DR exercises.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- GitLab, [Postmortem of database outage of January 31](https://about.gitlab.com/blog/postmortem-of-database-outage-of-january-31/) (2017).
- AWS, [Disaster Recovery of Workloads on AWS: Recovery in the Cloud](https://docs.aws.amazon.com/whitepapers/latest/disaster-recovery-workloads-on-aws/disaster-recovery-workloads-on-aws.html) (whitepaper). The four strategies in detail; the ideas apply to any cloud.
- Google SRE book, chapter 26, [Data Integrity: What You Read Is What You Wrote](https://sre.google/sre-book/data-integrity/).

### Watch

- [SREcon conference talks](https://www.usenix.org/srecon) (USENIX): search the archives for disaster recovery and data integrity talks.

### Reference

- PostgreSQL, [Continuous Archiving and Point-in-Time Recovery](https://www.postgresql.org/docs/current/continuous-archiving.html).
- [pgBackRest](https://pgbackrest.org/) and [WAL-G](https://github.com/wal-g/wal-g).
- AWS, [S3 Object Lock](https://docs.aws.amazon.com/AmazonS3/latest/userguide/object-lock.html).
