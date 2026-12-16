# Exercises: 6.6 Code security in the pipeline: SAST, secrets detection, review

1. **Easy: pre-commit.** Add gitleaks and a formatter as pre-commit hooks to the orders repository. Try to commit a fake AWS key and watch it get blocked.
2. **Medium: PR scanning.** Add a GitHub Actions or GitLab CI job that runs Semgrep on the diff with a baseline and fails only on ERROR severity. Measure how long it takes.
3. **Medium: custom rule.** Write a Semgrep rule for a dangerous pattern in your codebase (raw SQL formatting, a missing `authorize()` call in handlers, `verify=False` in HTTP calls). Add tests for the rule with true and false positives.
4. **Hard: noise budget.** Run your SAST tool on a real project. Classify 30 findings as true or false positives, compute the precision, and tune the rule set until precision is above 70%. Write down which rules you removed and why.
