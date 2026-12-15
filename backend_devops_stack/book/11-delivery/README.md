# Part 5: Delivery: from commit to production

Teams that deploy small changes often have fewer and shorter outages than teams that deploy big batches rarely; the DORA research programme has measured this for a decade. This part builds the delivery pipeline: trunk-based development and review, container images, fast and reliable CI, and deployment strategies that make releases boring and reversible.

## What you will be able to do

- Work trunk-based with short-lived branches, protected main, and effective code review.
- Build small, secure, reproducible container images.
- Design a CI pipeline that is fast, reliable and secure.
- Deploy with rolling, blue-green and canary strategies, decouple deploy from release with feature flags, and measure delivery with the DORA metrics.

## Chapters

| # | Chapter | Track | Time |
| --- | --- | --- | --- |
| 5.1 | [Git workflows and code review](01-git-workflows-and-code-review/README.md) | Core | ~30 min |
| 5.2 | [Containers and Docker](02-containers-and-docker/README.md) | Core | ~40 min |
| 5.3 | [Continuous integration](04-continuous-integration-with-github-actions/README.md) | Core | ~35 min |
| 5.4 | [Continuous delivery and deployment strategies](06-continuous-delivery-and-deployment-strategies/README.md) | Core | ~40 min |
