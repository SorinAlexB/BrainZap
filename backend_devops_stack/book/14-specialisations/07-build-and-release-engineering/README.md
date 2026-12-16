# 14.7 Build and release engineering

> Track: **Deep** · Time: ~20 min · Prerequisites: [9.5 Continuous delivery and deployment strategies](../../09-delivery/05-continuous-delivery-and-deployment-strategies/README.md), [6.7 Software supply chain](../../06-security/07-software-supply-chain/README.md)
>
> You will be able to: make builds fast, hermetic and reproducible with caching, choose between monorepo and polyrepo tooling, automate versioning and changelogs, and promote one signed artifact through environments with provenance.

## Why this matters

When a build takes 40 minutes, engineers batch changes and lose flow; when a release is a manual checklist, it happens rarely and goes wrong. Build and release engineers own the machinery between a merged commit and running software: build systems, caches, artifact stores, versioning, release automation and the provenance that proves what was shipped. Their metrics are build time, cache hit rate, flaky test rate, release frequency and the time from merge to production.

## The essentials

### Builds: fast, hermetic, reproducible

- **Hermetic**: the build sees only declared inputs (pinned toolchains, locked dependencies, no network during compile), so it behaves the same everywhere.
- **Reproducible**: the same inputs produce bit-for-bit the same output, so anyone can verify a binary came from its source.
- **Incremental and cached**: only rebuild what changed; share results through a **remote cache**, and spread work with **remote execution** for very large codebases.

| Tool family | Typical use |
| --- | --- |
| Bazel, Buck2, Pants | Large polyglot monorepos, strict hermeticity, remote execution |
| Gradle, Maven with build cache | JVM projects |
| Nx, Turborepo | JavaScript and TypeScript monorepos with task graphs and caching |
| Go build cache, Cargo, uv | Language-native caching that covers most single-language repos |
| Docker BuildKit cache mounts and registry cache | Container images ([9.1](../../09-delivery/01-containers-and-docker/README.md)) |

### Monorepo or polyrepo

A monorepo makes atomic cross-project changes and shared tooling easy but needs build graph tooling, code ownership (CODEOWNERS) and affected-only CI. Polyrepos give independent lifecycles but make cross-cutting changes and dependency alignment slow. Either works; the tooling must match the choice.

### Releases

```mermaid
flowchart LR
  PR[Merged PR with<br/>conventional commit]:::client -->|"CI builds once"| Art[Image or package,<br/>SBOM, provenance, signature]:::service
  Art -->|"push by digest"| Reg[(Artifact registry)]:::data
  PR -->|"release bot opens<br/>release PR"| Rel[Version bump and changelog]:::note
  Rel -->|"merged, tag v2.4.0"| Reg
  Reg -->|"promote same digest"| Stg[Staging]:::infra
  Stg -->|"tests and soak pass,<br/>verify signature"| Prod[Production, progressive rollout]:::infra
  Stg -.->|"fails"| Stop[Release blocked]:::risk
  Prod -.->|"SLO burn"| RB[Roll back to previous digest]:::risk
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
  classDef note fill:#F1F5F9,stroke:#64748B,color:#334155
```

*Build once, promote the same signed digest everywhere; versions and changelogs come from commit history automatically.*

- **Versioning**: Semantic Versioning for libraries and APIs others depend on; calendar versioning or simply build numbers and digests for continuously deployed services.
- **Automation**: Conventional Commits plus release-please, semantic-release or changesets produce version bumps, tags and changelogs from history.
- **Build once, promote**: never rebuild per environment; promote by digest and verify signatures and SLSA provenance at deploy ([6.7](../../06-security/07-software-supply-chain/README.md)).
- **Release trains** for things users install (mobile apps, on-premises software): fixed cadence, branch cut, stabilisation, with hotfix branches.
- **Flaky tests**: track flake rates, quarantine with owners and deadlines, never ignore.

## In practice

A GitHub Actions release job using release-please and building with a remote cache:

```yaml
on:
  push:
    branches: [main]
permissions:
  contents: write
  pull-requests: write
jobs:
  release:
    runs-on: ubuntu-latest
    steps:
      - uses: googleapis/release-please-action@v4   # pin to a commit SHA in real use
        id: rp
        with:
          release-type: go
      - uses: actions/checkout@v4
        if: ${{ steps.rp.outputs.release_created }}
      - name: Build with remote cache
        if: ${{ steps.rp.outputs.release_created }}
        run: bazel build //services/orders:image --remote_cache=${{ vars.BAZEL_CACHE_URL }}
```

release-please keeps a release pull request up to date with the next version and changelog; merging it creates the tag and triggers the build.

## Production checklist

- [ ] Toolchains and dependencies are pinned; builds do not fetch unpinned inputs.
- [ ] A shared cache serves CI and developers, and cache hit rate and build time are tracked.
- [ ] CI builds only what changed in monorepos.
- [ ] Each artifact is built once, signed, has an SBOM and provenance, and is promoted by digest.
- [ ] Versions and changelogs are generated from commit history.
- [ ] Flaky tests are measured and fixed with owners.

## Common mistakes

- **Rebuilding for each environment.** Production runs something never tested.
- **Unpinned `latest` toolchains.** Builds break or change without any commit.
- **A cache everyone can write to.** Cache poisoning becomes a supply-chain attack; only trusted CI should write.
- **Manual changelogs.** They are forgotten or wrong.

## Summary

- Hermetic, reproducible, cached builds keep feedback fast and outputs trustworthy.
- Match build tooling to the repository strategy.
- Build once, sign, and promote by digest with provenance.
- Automate versions, changelogs and release notes from history.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Titus Winters, Tom Manshreck and Hyrum Wright, [*Software Engineering at Google*](https://abseil.io/resources/swe-book) (O'Reilly, 2020), chapters on build systems and version control.
- Jez Humble and David Farley, *Continuous Delivery* (Addison-Wesley, 2010).

### Watch

- [The Bitter and the Sweet of Running a Planet-Scale Build and CI Stack at Google](https://www.usenix.org/node/311813) (USENIX).

### Reference

- [Bazel](https://bazel.build/), [Reproducible Builds](https://reproducible-builds.org/), [Semantic Versioning](https://semver.org/), [Conventional Commits](https://www.conventionalcommits.org/), [release-please](https://github.com/googleapis/release-please), [SLSA](https://slsa.dev/).
