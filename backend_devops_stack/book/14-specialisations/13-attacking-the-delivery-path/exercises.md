# Exercises: 14.13 Attacking the delivery path: CI/CD red teaming

1. **Easy: rules of engagement.** Write rules of engagement for assessing the orders SaaS pipelines: scope, techniques, data handling, contacts and stop conditions.
2. **Medium: enumerate.** Run zizmor across your own repositories and classify every finding by OWASP CI/CD risk.
3. **Medium: lab PPE.** In a private test repository you own, reproduce the pull_request_target mistake with a canary secret, then apply the fix and show the canary can no longer be reached.
4. **Hard: detection.** Build alerts for workflow file changes on default branches, new self-hosted runners and use of the CI cloud role outside expected workflows, and test each.
5. **Medium: hunt for script injection.** In repositories you own, list every `run:` step that interpolates `github.event.*`, `github.head_ref` or step outputs derived from them. Fix each by passing the value through an environment variable, and add zizmor to CI so new ones fail the build.
6. **Hard: a purple-team exercise.** With written authorisation and a test organisation, pick two techniques (registering a self-hosted runner, overriding branch protection), write the hypothesis and the Sigma rules from the chapter, perform each technique, measure time to alert, fix any gap, and record the result in a coverage matrix.
