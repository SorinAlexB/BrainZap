# Exercises: 14.7 Build and release engineering

1. **Easy: measure.** Record build time and cache hit rate for the orders SaaS CI over ten runs and find the slowest step.
2. **Medium: cache.** Add a dependency and build cache (BuildKit cache mounts, Gradle or Nx cache) and show the improvement.
3. **Medium: release automation.** Adopt Conventional Commits and release-please for one service and produce a tagged release with a changelog.
4. **Hard: promote by digest.** Change the pipeline to build once, sign, attach provenance, and promote the same digest to staging and production with signature verification at deploy.
