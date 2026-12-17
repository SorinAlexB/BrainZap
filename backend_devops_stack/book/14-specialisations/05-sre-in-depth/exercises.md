# Exercises: 14.5 SRE in depth: error budget policy, toil and chaos

1. **Easy: policy.** Write an error budget policy for the orders API checkout SLO, with thresholds, actions, exceptions and escalation.
2. **Medium: toil audit.** Log one week of operational tasks (real or simulated), rank them, and automate the top one.
3. **Medium: chaos experiment.** Run a latency or pod-kill experiment with Chaos Mesh in a test cluster, with a written hypothesis, abort criteria and results.
4. **Hard: game day.** Plan and run a game day for a zone failure of the database, including roles, a script, observers and a postmortem.
5. **Medium: SLOs for things that are not APIs.** Write SLOs, with SLIs and the queries that measure them, for (a) the hourly sales report pipeline, (b) the invoice PDF store and (c) the nightly billing job. Draw checkout's dependency graph and compute the highest availability it can promise; propose one architectural change that raises that ceiling.
6. **Hard: a production readiness review.** Turn the PRR list in this chapter into a checklist with evidence fields, run it against one of your services, and write the three actions that would most reduce its risk. Then design an automated chaos experiment for it with a stop condition on its burn-rate alert, and schedule it.
