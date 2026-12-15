# 6.6 Code security in the pipeline: SAST, secrets detection, review

> Track: **Core** · Time: ~20 min · Prerequisites: [6.1 Secure development and the OWASP Top 10](../01-application-security/README.md), [9.3 Continuous integration with GitHub Actions and GitLab CI](../../09-delivery/03-continuous-integration-with-github-actions/README.md)
>
> You will be able to: place secret detection, static analysis and dependency checks at the right stage (editor, pre-commit, pull request, main), tune them so developers trust them, set security gates that block only what matters, and review code for security efficiently.

## Why this matters

"Shift left" fails in a predictable way: a team turns on every scanner, each pull request gets 200 findings, most are noise, and within a month everyone clicks "dismiss" or the checks are made optional. Useful pipeline security is fast, precise and owned: few findings, each one real, with a clear fix, at the moment the developer can still act.

## The essentials

### Where each check runs

```mermaid
flowchart LR
  ED[Editor: linter and SAST plugin]:::client --> PC[Pre-commit: secret scan, format]:::client
  PC --> PUSH[Push: forge push protection for secrets]:::infra
  PUSH --> PR[Pull request: SAST diff, SCA, IaC scan, tests]:::service
  PR -->|"new high-severity finding"| BLOCK[Block merge, comment inline with fix]:::risk
  PR -->|"clean or only low"| MAIN[Merge to main]:::service
  MAIN --> FULL[Nightly full scan, DAST on staging]:::infra
  FULL -->|"findings"| TRIAGE[Triage queue with owners and SLAs]:::data
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
```

*Fast, precise checks run early and block; slow and noisy ones run on a schedule and feed a triage queue instead of blocking every pull request.*

### The checks

| Check | Finds | Tools (examples) | Where |
| --- | --- | --- | --- |
| Secret detection | Keys, tokens, passwords in code and history | gitleaks, TruffleHog, GitHub push protection, GitLab secret detection | Pre-commit, push, PR |
| SAST (static analysis) | Injection, unsafe deserialisation, path traversal, weak crypto, by reading code | Semgrep, CodeQL, SonarQube, language linters (Bandit, gosec, ESLint security plugins) | Editor, PR (diff only) |
| SCA (dependencies) | Known-vulnerable or malicious packages | Dependabot, Renovate, OSV-Scanner, Trivy | PR, nightly ([6.7](../07-software-supply-chain/README.md)) |
| IaC scanning | Public buckets, open security groups, privileged pods | Checkov, Trivy config, tfsec successors, KICS | PR ([10.5](../../10-cloud-and-infrastructure/05-iac-security-and-policy-as-code/README.md)) |
| DAST | Vulnerabilities in the running app | OWASP ZAP, Nuclei | Staging, nightly ([6.8](../08-dast-api-testing-and-fuzzing/README.md)) |

### Making SAST useful

- **Scan the diff on pull requests**, the whole codebase on a schedule. Developers fix what they just wrote.
- **Start with a small, high-precision rule set** (injection, secrets, dangerous functions) and grow it. One true positive in five is the point where people stop reading.
- **Write custom rules** for your own footguns: "never call `raw_sql()` with an f-string", "every handler must call `authorize()`". Semgrep rules look like the code they match.
- **Baseline existing findings** so the gate blocks only new issues; burn the baseline down separately.
- **Every finding has a fix**: message, link to the safe pattern, ideally an autofix.

### Security gates

Block a merge only for findings that are high-confidence and high-impact: a verified live secret, a new critical SAST rule hit, a dependency with a known exploited vulnerability. Everything else becomes a ticket with a due date. Exceptions are allowed, with an owner, a reason and an expiry date, recorded in code (for example an inline suppression with a ticket id) so they are reviewed, not forgotten.

### Code review for security

Reviews catch what tools cannot: missing authorisation, business-logic abuse, unsafe trust in input. Make it efficient:

- Label pull requests that touch authentication, authorisation, crypto, payments, file handling or input parsing, and route them to a security champion.
- Use a short checklist: who can call this, what do they control, what happens with a second request in parallel, what is logged.
- Read the tests: is the negative case (other user's id, missing permission) tested?

## In practice

A Semgrep rule for a team-specific footgun, and a GitHub Actions job that scans only the diff:

```yaml
# .semgrep/no-fstring-sql.yml
rules:
  - id: no-fstring-in-raw-sql
    languages: [python]
    severity: ERROR
    message: "Raw SQL built with an f-string. Pass parameters instead: db.execute(sql, params)."
    pattern: db.execute(f"...", ...)
```

```yaml
# .github/workflows/security.yml
on: pull_request
permissions: { contents: read }
jobs:
  scan:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@<pinned-sha>
        with: { fetch-depth: 0 }
      - name: Secrets
        uses: gitleaks/gitleaks-action@<pinned-sha>
        env: { GITHUB_TOKEN: "${{ secrets.GITHUB_TOKEN }}" }
      - name: SAST on the diff
        run: |
          pipx run semgrep scan --config p/default --config .semgrep/ \
            --baseline-commit "origin/${{ github.base_ref }}" --error
```

## Production checklist

- [ ] Secret scanning runs pre-commit and on push, with push protection where the forge offers it.
- [ ] SAST runs on every pull request diff in under a few minutes, with a curated rule set.
- [ ] Existing findings are baselined; the gate blocks only new high-severity ones.
- [ ] Custom rules encode the team's own dangerous patterns.
- [ ] Exceptions have an owner, reason and expiry, recorded in code.
- [ ] Changes to auth, crypto, payments and parsing get a security-aware reviewer.

## Common mistakes

- **Turning everything on at once.** Noise trains people to ignore the tool.
- **Blocking on every finding.** Teams make the check optional; block only on high-confidence, high-impact issues.
- **Full scans on every pull request.** Slow pipelines get bypassed; scan the diff.
- **Suppressions without expiry.** Exceptions become permanent and invisible.
- **Relying on tools for authorisation bugs.** Scanners rarely understand who may call what; reviews and tests must.

## Summary

- Place each check where it is fast and actionable: editor, pre-commit, push, PR, nightly.
- Keep SAST precise: diff scans, curated and custom rules, baselines, a fix for every finding.
- Gate only on high-confidence, high-impact findings; everything else gets an owner and a deadline.
- Code review covers authorisation and business logic that tools miss.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- OWASP, [DevSecOps Guideline](https://owasp.org/www-project-devsecops-guideline/) and [Code Review Guide](https://owasp.org/www-project-code-review-guide/).
- Laura Bell, Michael Brunton-Spall, Rich Smith and Jim Bird, *Agile Application Security* (O'Reilly, 2017).

### Watch

- Semgrep, talks and tutorials on writing custom rules on the [Semgrep YouTube channel](https://www.youtube.com/@semgrep).

### Reference

- [Semgrep documentation](https://semgrep.dev/docs/), [CodeQL documentation](https://codeql.github.com/docs/), [gitleaks](https://github.com/gitleaks/gitleaks).
- GitHub, [Secret scanning push protection](https://docs.github.com/code-security/secret-scanning/introduction/about-push-protection); GitLab, [Application security](https://docs.gitlab.com/user/application_security/).
