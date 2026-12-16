# Exercises: 9.3 Continuous integration with GitHub Actions and GitLab CI

1. **Easy: a first pipeline.** Add a CI workflow to the orders service that runs lint, unit and integration tests (with a PostgreSQL service container) on every pull request.
2. **Medium: make it fast.** Add dependency and Docker layer caching and split tests into parallel jobs. Record pipeline time before and after for a cached run and an uncached run.
3. **Medium: build once.** On main, build the image once, tag it with the commit SHA, generate an SBOM, sign it with cosign keyless, and push it. Make the deploy step (a placeholder for now) reference the image by digest.
4. **Hard: harden.** Set `permissions: contents: read` at the top, grant extra permissions per job only where needed, pin every action by SHA, and add Renovate or Dependabot to update the pins. Explain what an attacker who compromises one action could do before and after.
