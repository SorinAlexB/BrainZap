# Exercises: 14.11 AppSec and supply-chain security in depth

1. **Easy: SAMM self-assessment.** Score the orders SaaS team on five SAMM practices and set a one-year target for each.
2. **Medium: ASVS.** Choose an ASVS level for the orders API and turn ten relevant requirements into automated tests or review checklist items.
3. **Medium: custom rule.** Write a Semgrep or CodeQL rule for a dangerous pattern specific to the codebase (for example raw SQL string building) and add it to CI.
4. **Hard: verified supply chain.** Sign images keylessly with provenance and an SBOM attestation, and enforce identity-bound verification at admission in a kind cluster; prove a locally built image is rejected.
5. **Medium: close dependency confusion.** In a test project with one internal package, show that an unscoped internal name can be shadowed by a higher version on a public registry (use a local registry such as Verdaccio as the "public" one). Then scope the package, pin the scope to the private registry, turn off install scripts and add a cooldown to the update bot, and show the attack no longer works.
6. **Hard: reproducible and verified.** Make a small service's container build reproducible (pinned base image digest, `SOURCE_DATE_EPOCH`, sorted file lists), build it twice on different machines and compare digests. Then publish SLSA provenance from CI and write a Kyverno policy that admits the image only when the provenance says it was built from your repository's `main` branch; prove an image built from a feature branch is rejected.
