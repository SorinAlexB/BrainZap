# Exercises: 12.5 Backups and disaster recovery

1. **Easy: objectives.** Propose RPO and RTO for the orders database, the uploaded files, the analytics warehouse and the logs. Justify each with the business impact of loss and downtime.
2. **Medium: point-in-time recovery.** Set up PostgreSQL with WAL archiving (pgBackRest or WAL-G to a local MinIO bucket). Insert data, note the time, run a destructive `DELETE`, then restore to just before it in a new instance and verify the rows.
3. **Medium: an automated restore test.** Script a weekly job that restores the latest backup to a throwaway instance, checks row counts and a business invariant, records duration, and exits non-zero on failure.
4. **Hard: a DR plan.** Write the DR plan for the orders service in a second region using pilot light: what is replicated and how, what runs there, the failover steps with commands, how DNS or traffic moves, the expected RTO and RPO, and how you fail back.
