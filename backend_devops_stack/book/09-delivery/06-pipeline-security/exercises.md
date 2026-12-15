# Exercises: 9.6 Pipeline security and hardening

1. **Easy: audit.** Run actionlint and zizmor on your workflows (or review your Jenkinsfile or `.gitlab-ci.yml` by hand) and fix every finding about permissions, pinning and injection.
2. **Medium: least privilege.** Set default token permissions to read-only, grant writes per job, and move production credentials into a protected environment with a required reviewer.
3. **Medium: no stored keys.** Replace a stored cloud key with OIDC federation restricted to `main` and the production environment. Prove a feature branch cannot assume the role.
4. **Hard: PPE drill.** In a throwaway repository, build a vulnerable `pull_request_target` workflow, demonstrate from a fork that a secret is exposed (use a dummy secret), then fix it and show the attack fails.
