# Exercises: 6.11 Compliance as code, privacy and security culture

1. **Easy: control map.** List ten engineering controls of the orders SaaS and map each to the SOC 2 criteria and ISO 27001 Annex A controls it supports.
2. **Medium: evidence job.** Implement the branch protection evidence job (or the equivalent for GitLab), run it daily, store results in a versioned bucket and open an issue for failures.
3. **Medium: data inventory.** Tag every table, event and log field that holds personal data, with purpose and retention. Remove personal data from logs.
4. **Hard: deletion end to end.** Build a user deletion workflow that reaches the database, search index, cache, warehouse and one vendor, and write a test that proves nothing remains except what the law requires.
