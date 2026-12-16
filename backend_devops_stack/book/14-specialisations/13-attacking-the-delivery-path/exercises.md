# Exercises: 14.13 Attacking the delivery path: CI/CD red teaming

1. **Easy: rules of engagement.** Write rules of engagement for assessing the orders SaaS pipelines: scope, techniques, data handling, contacts and stop conditions.
2. **Medium: enumerate.** Run zizmor across your own repositories and classify every finding by OWASP CI/CD risk.
3. **Medium: lab PPE.** In a private test repository you own, reproduce the pull_request_target mistake with a canary secret, then apply the fix and show the canary can no longer be reached.
4. **Hard: detection.** Build alerts for workflow file changes on default branches, new self-hosted runners and use of the CI cloud role outside expected workflows, and test each.
