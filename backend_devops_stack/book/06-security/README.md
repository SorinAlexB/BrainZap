# Part 6: Security and DevSecOps

Security for people who build and ship software, from the OWASP Top 10 to a secure delivery pipeline. The first half is what every backend engineer needs (secure development, authentication, browser-facing security, threat modelling, secrets). The second half is DevSecOps: scanning code and dependencies in CI, SBOMs and signed builds, testing running systems, rate limiting, vulnerability management and compliance as code.

Roadmaps this part serves: DevSecOps, Backend, Software Architect.

## What you will be able to do

- Prevent the OWASP Top 10 classes of bugs in your own code.
- Implement sessions, tokens, OAuth 2.0 and OpenID Connect, and authorisation checks that hold.
- Threat-model a feature and turn the result into requirements and tests.
- Keep secrets out of code and use workload identity instead of long-lived keys.
- Build security checks into CI without drowning developers in noise.
- Produce SBOMs, sign artifacts, and triage vulnerabilities by real risk.

## Chapters

| # | Chapter | Track | Time |
| --- | --- | --- | --- |
| 6.1 | [Secure development and the OWASP Top 10](01-application-security/README.md) | Core | ~40 min |
| 6.2 | [Authentication and authorization](02-authentication-and-authorization/README.md) | Core | ~45 min |
| 6.3 | [Browser-facing security: cookies, CORS, CSRF, CSP](03-browser-facing-security/README.md) | Core | ~20 min |
| 6.4 | [Threat modelling and secure design](04-threat-modelling/README.md) | Core | ~20 min |
| 6.5 | [Secrets, workload identity and human access](05-secrets-and-identity/README.md) | Core | ~20 min |
| 6.6 | [Code security in the pipeline: SAST, secrets detection, review](06-code-security-in-the-pipeline/README.md) | Core | ~20 min |
| 6.7 | [Software supply chain: SCA, SBOMs, signing and provenance](07-software-supply-chain/README.md) | Core | ~20 min |
| 6.8 | [DAST, API security testing and fuzzing](08-dast-api-testing-and-fuzzing/README.md) | Deep | ~20 min |
| 6.9 | [Rate limiting and abuse prevention](09-rate-limiting-and-abuse/README.md) | Core | ~15 min |
| 6.10 | [Vulnerability management and security incidents](10-vulnerability-management/README.md) | Core | ~15 min |
| 6.11 | [Compliance as code, privacy and security culture](11-compliance-as-code-and-privacy/README.md) | Deep | ~20 min |

On the fast track, read the Core chapters and skip the Deep ones (6.8, 6.11) until you need them; no Core chapter depends on a Deep one.
