# 9.3 Continuous integration with GitHub Actions and GitLab CI

> Track: **Core** · Time: ~20 min · Prerequisites: [1.5 Git workflows and code review](../../01-foundations/05-git-workflows-and-code-review/README.md), [9.1 Containers and Docker](../01-containers-and-docker/README.md), [2.5 Testing backend services](../../02-programming-craft/05-testing-strategy/README.md)
>
> You will be able to: design a CI pipeline with the right stages, make it fast with caching and parallelism, keep it reliable, secure it, and produce one immutable, traceable artifact per commit.

## Why this matters

Continuous integration means everyone integrates their work into the main branch frequently, and every integration is verified by an automated build and tests. A good pipeline is the safety net that makes small, frequent changes possible. A slow one (40 minutes) makes people batch changes and skip running it; a flaky one teaches them to ignore red builds; an insecure one hands attackers the keys to production.

## The essentials

### Stages

```mermaid
flowchart LR
  A[Checkout]:::service -->|"source at commit SHA"| B[Lint, format, type-check]:::service
  B -->|"pass"| C[Unit tests]:::service
  B -->|"pass"| D[Build artifact or image]:::service
  C -->|"pass"| E[Integration tests]:::service
  D -->|"image digest"| E
  D -->|"image digest"| F[Security scans: SAST, deps, image, secrets]:::service
  E -->|"pass"| G[Publish signed artifact + SBOM]:::data
  F -->|"no blocking findings"| G
  B -.->|"fail: stop early"| X[Red build, author notified]:::risk
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
```

*Cheap checks gate expensive ones, independent jobs run in parallel, and only one signed artifact leaves the pipeline.*

Fail fast: the cheapest checks run first. Run independent jobs in parallel.

### Build once, promote everywhere

The pipeline builds **one** artifact (usually a container image) per commit, tags it with the commit SHA, signs it, and pushes it to a registry. Staging and production deploy that same artifact by digest with different configuration. Rebuilding per environment means production runs something that was never tested.

### Fast

Target under 10 minutes from push to result for the main checks.

- Cache dependencies (keyed on the lock file) and container layers (BuildKit cache export to the registry or the CI cache).
- Run tests in parallel and split large suites across runners.
- Only run what a change affects in a monorepo (path filters, or a build system such as Bazel, Nx or Turborepo that knows the dependency graph).
- Keep slow suites (full end-to-end, load tests) out of the per-commit path; run them on a schedule or before release.

### Reliable

- Pin tool versions and use lock files, so builds are reproducible.
- Hermetic tests: no calls to real external services; dependencies in containers (chapter 2.5).
- Track flaky tests and fix or quarantine them quickly.
- Use a merge queue on busy repositories so main is always tested with the exact combination that lands.

### Secure

CI systems hold credentials to your registry and often to production, which makes them prime targets.

- Least-privilege tokens per job (`permissions:` in GitHub Actions; read-only by default).
- No secrets exposed to pull requests from forks; be very careful with `pull_request_target` workflows.
- Pin third-party actions or plugins to a full commit SHA.
- Use OIDC federation to cloud providers instead of stored keys (chapter 6.5).
- Treat pipeline definitions as code: reviewed, with CODEOWNERS.

### Shift checks left, but not everything

Linters, type checkers, secret scanning and dependency scanning are cheap and belong on every change. Developers can also run the fast checks locally with pre-commit hooks; CI remains the authority.

## In practice

A GitHub Actions workflow for the orders service:

```yaml
name: ci
on:
  pull_request:
  push:
    branches: [main]
permissions:
  contents: read
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@<full-commit-sha>   # pin by SHA
      - uses: actions/setup-go@<full-commit-sha>
        with: { go-version-file: go.mod, cache: true }
      - run: go vet ./... && go test -race ./...
  image:
    needs: test
    if: github.ref == 'refs/heads/main'
    runs-on: ubuntu-latest
    permissions:
      contents: read
      packages: write
      id-token: write          # OIDC for keyless signing
    steps:
      - uses: actions/checkout@<full-commit-sha>
      - uses: docker/setup-buildx-action@<full-commit-sha>
      - uses: docker/login-action@<full-commit-sha>
        with: { registry: ghcr.io, username: "${{ github.actor }}", password: "${{ secrets.GITHUB_TOKEN }}" }
      - uses: docker/build-push-action@<full-commit-sha>
        with:
          push: true
          tags: ghcr.io/example/orders:${{ github.sha }}
          cache-from: type=gha
          cache-to: type=gha,mode=max
```

Replace each `<full-commit-sha>` with the SHA of the release you reviewed; Dependabot or Renovate can keep them current.

The same pipeline in GitLab CI. The concepts map one to one: workflow and jobs become `stages` and jobs, `needs:` builds the same graph, `rules:` replaces `on:` filters, CI/CD variables (masked and protected) replace secrets, and `id_tokens:` gives OIDC tokens for cloud access.

```yaml
# .gitlab-ci.yml
stages: [check, build, verify]
default:
  image: python:3.13-slim
  interruptible: true
workflow:
  rules:
    - if: $CI_PIPELINE_SOURCE == "merge_request_event"
    - if: $CI_COMMIT_BRANCH == $CI_DEFAULT_BRANCH
lint:
  stage: check
  script: [pip install -e .[dev], ruff check ., mypy src]
unit-tests:
  stage: check
  script: [pip install -e .[dev], pytest -q --junitxml=report.xml]
  artifacts: { reports: { junit: report.xml } }
image:
  stage: build
  image: docker:27
  services: [docker:27-dind]
  needs: [lint]
  script:
    - echo "$CI_REGISTRY_PASSWORD" | docker login -u "$CI_REGISTRY_USER" --password-stdin "$CI_REGISTRY"
    - docker build -t "$CI_REGISTRY_IMAGE:$CI_COMMIT_SHA" .
    - docker push "$CI_REGISTRY_IMAGE:$CI_COMMIT_SHA"
include:
  - template: Jobs/SAST.gitlab-ci.yml
  - template: Jobs/Secret-Detection.gitlab-ci.yml
```

GitLab's built-in templates add SAST and secret detection; the same pinning, least-privilege and fork rules from [9.6](../06-pipeline-security/README.md) apply (protected branches and protected variables are GitLab's equivalent of protected environments).

## Production checklist

- [ ] Every push to a pull request and to main runs lint, tests, build and security scans.
- [ ] Main checks finish in under 10 minutes; their duration is tracked.
- [ ] One artifact per commit, tagged with the SHA, signed, with an SBOM, promoted unchanged across environments.
- [ ] Dependencies and layers are cached; tool versions are pinned.
- [ ] Flaky tests are tracked and fixed or quarantined.
- [ ] Jobs have least-privilege permissions; third-party actions are pinned by SHA; forks get no secrets.
- [ ] Cloud access uses OIDC federation.

## Common mistakes

- **Rebuilding for each environment.** The artifact in production was never tested.
- **A 45-minute pipeline.** People batch changes and stop waiting for green.
- **"Just re-run it."** Flaky tests hide real failures.
- **Broad tokens in CI.** A compromised dependency or action can push to production.
- **Running untrusted pull request code with secrets.** The classic `pull_request_target` mistake.

## Summary

- CI verifies every integration automatically; cheap checks first, independent jobs in parallel.
- Build one signed artifact per commit and promote it unchanged.
- Keep it under 10 minutes with caching, parallelism and affected-only builds.
- Keep it reliable with pinned versions, hermetic tests and no tolerance for flakiness.
- Secure it with least-privilege jobs, SHA-pinned actions, no secrets for forks, and OIDC.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Martin Fowler, [Continuous Integration](https://martinfowler.com/articles/continuousIntegration.html) (2006, revised 2024). The defining article.
- Jez Humble and David Farley, *Continuous Delivery* (Addison-Wesley, 2010). The deployment pipeline, explained in full.
- Titus Winters, Tom Manshreck and Hyrum Wright (eds.), [*Software Engineering at Google*](https://abseil.io/resources/swe-book) (O'Reilly, 2020), chapter 23 on continuous integration.

### Watch

- Dave Farley, [Continuous Delivery YouTube channel](https://www.youtube.com/@ContinuousDelivery): many short episodes on CI practices and pipeline design.

### Reference

- [GitHub Actions documentation](https://docs.github.com/en/actions), including the [secure use reference](https://docs.github.com/en/actions/reference/security/secure-use).
- [GitLab CI/CD documentation](https://docs.gitlab.com/ci/).
- Docker, [Cache storage backends](https://docs.docker.com/build/cache/backends/).
