# Exercises: 12.2 SLOs, error budgets and alerting

1. **Easy: budgets.** For SLOs of 99%, 99.9% and 99.95% over 30 days at 2 million requests per day, compute the error budget in requests and the time a total outage would take to exhaust it.
2. **Medium: write SLOs.** Define availability and latency SLIs and SLOs for `POST /orders` and `GET /orders/{id}`, and an error budget policy. Justify each target.
3. **Medium: burn-rate alerts.** Implement the two paging and one ticket rule from the table in Prometheus for your SLOs (by hand or with Sloth). Inject 2% errors and then 0.3% errors and note when, and whether, each fires.
4. **Hard: an alert audit.** Take an existing alert set (yours, or a public example such as kube-prometheus rules). Classify each alert as symptom or cause, page or ticket, and with or without runbook. Propose what to delete, demote and add.
