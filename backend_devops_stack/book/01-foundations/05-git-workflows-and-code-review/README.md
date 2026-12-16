# 1.5 Git workflows and code review

> Track: **Core** · Time: ~15 min · Prerequisites: [0.1 How to use this book](../../00-start-here/01-how-to-use-this-cookbook/README.md)
>
> You will be able to: choose a branching model, work trunk-based with short-lived branches, protect the main branch, write useful commits and pull requests, and review code effectively.

## Why this matters

Long-lived feature branches cause painful merges, hide integration problems until the end, and make releases large and risky. Research behind the DORA metrics associates trunk-based development (few, short-lived branches merged into main at least daily) with higher delivery performance. Code review, done well, is the cheapest place to catch design problems and spread knowledge; done badly, it is a queue that slows everything down.

## The essentials

### Branching models

```mermaid
flowchart LR
  B["Short-lived branch<br/>(hours to 2 days)"]:::client -->|"pull request"| CI[CI: lint, tests, scans]:::service
  CI -->|"green"| RV[Review by a code owner]:::service
  RV -->|"squash merge"| M[(main: always releasable)]:::data
  M -->|"every merge"| D[Deploy pipeline]:::infra
  D -->|"unfinished work hidden"| FF[Feature flag off in production]:::note
  CI -.->|"red: fix before merge"| B
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
  classDef note fill:#F1F5F9,stroke:#64748B,color:#334155
```

*Trunk-based development keeps branches short and main always deployable; unfinished features ship dark behind flags.*

| Model | How | Fits |
| --- | --- | --- |
| Trunk-based development | Short-lived branches (hours to a day or two) merged to `main`; `main` always releasable; unfinished work hidden behind feature flags | Services deployed continuously; most teams |
| GitHub flow | Branch per change, pull request, merge to main, deploy | A light form of trunk-based development |
| Git flow | Long-lived `develop` and `release` branches | Software shipped in versioned releases to customers (libraries, installed products) |

For backend services, default to trunk-based development. Big features land in small, safe slices behind a flag (chapter 9.5).

### Protect main

- Changes only through pull requests, with at least one approving review.
- Required CI checks must pass before merging; branches must be up to date (or use a merge queue).
- No force-pushes or deletions of `main`.
- CODEOWNERS routes reviews to the owning team for sensitive paths (infrastructure, auth).
- Signed commits or verified identities where your threat model requires it.

### Commits and pull requests

- Small pull requests get better reviews and merge faster. Aim for a size a reviewer can understand in under 30 minutes.
- A pull request description says **why**, what changed, how it was tested, and any risk or rollout plan.
- Commit messages: a short imperative subject ("Add idempotency keys to POST /orders"), a blank line, then the why. Conventional Commits (`feat:`, `fix:`) help when you generate changelogs automatically.
- Keep refactoring and behaviour changes in separate pull requests.

### Reviewing well

Look at, in roughly this order: does it solve the right problem; design and boundaries; correctness and failure cases (timeouts, retries, concurrency, migrations); security (authorization, input handling, secrets); tests; operability (logs, metrics, flags, rollback); then readability. Leave style to formatters and linters. Distinguish blocking comments from suggestions, explain the why, and review promptly: a review that waits a day costs more than one that takes an hour now.

### History and versions

Merge with squash (one commit per pull request on main) or rebase-and-merge for a linear, readable history. Tag releases with semantic versions (`v1.4.2`) when others consume your artifacts; for continuously deployed services, the commit SHA is often the version.

## In practice

```bash
git switch -c feat/idempotency-keys
# ... small, focused changes ...
git commit -m "Add idempotency keys to POST /orders" -m "Retries from mobile clients created duplicate orders. Store the key with the response in the same transaction and replay it."
git fetch origin && git rebase origin/main     # keep the branch current
git push -u origin feat/idempotency-keys
```

## Production checklist

- [ ] `main` is protected: pull requests only, required reviews, required checks, no force-push.
- [ ] Branches live for days at most; work-in-progress is merged behind flags.
- [ ] CODEOWNERS covers sensitive paths.
- [ ] A pull request template asks for why, testing and rollout or rollback notes.
- [ ] Formatters and linters run automatically, so reviews focus on substance.
- [ ] Review turnaround time is tracked and kept short.

## Common mistakes

- **Week-long branches.** Merge conflicts and late integration bugs.
- **Giant pull requests.** Reviewers skim and approve; bugs pass.
- **Reviews about formatting.** Automate it.
- **Direct pushes to main "just this once".** It is always the one change that breaks production.
- **Mixed refactoring and behaviour change.** Impossible to review or revert cleanly.

## Summary

- Default to trunk-based development: short-lived branches, `main` always releasable, flags for unfinished work.
- Protect `main` with required reviews and checks.
- Small pull requests that explain why get better and faster reviews.
- Review for problem, design, correctness, security, tests and operability; automate style.
- Keep history clean and versions traceable to commits.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Paul Hammant and contributors, [trunkbaseddevelopment.com](https://trunkbaseddevelopment.com/).
- Scott Chacon and Ben Straub, [*Pro Git*](https://git-scm.com/book/en/v2), 2nd ed. (Apress, 2014), free online.
- Google, [Code Review Developer Guide](https://google.github.io/eng-practices/review/): how Google's engineers review and get reviewed.
- Nicole Forsgren, Jez Humble and Gene Kim, *Accelerate* (IT Revolution, 2018). The research linking practices such as trunk-based development to delivery performance.

### Watch

- MIT, [The Missing Semester](https://missing.csail.mit.edu/): the version control (git) lecture builds the right mental model of commits and branches.

### Reference

- GitHub, [About protected branches](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/managing-protected-branches/about-protected-branches) and [About code owners](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/about-code-owners).
- [Conventional Commits](https://www.conventionalcommits.org/) and [Semantic Versioning](https://semver.org/).
