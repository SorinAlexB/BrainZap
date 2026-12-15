# Exercises: 6.7 Software supply chain: SCA, SBOMs, signing and provenance

1. **Easy: pin everything.** In the orders service, pin every CI action by commit SHA and the base image by digest, and set up Renovate or Dependabot to propose updates to those pins.
2. **Medium: scan and triage.** Run Trivy or Grype on the orders image and OSV-Scanner on the repository. For the top five findings, record whether the code is reachable and whether the CVE is in CISA's KEV catalog; fix or document each.
3. **Medium: SBOM query.** Generate CycloneDX SBOMs for two releases. Write a short script that answers "which release contains package X at a version below Y?".
4. **Hard: signed, verified releases.** In CI, sign the image with cosign keyless signing and attach the SBOM as an attestation. In a kind cluster, install Kyverno or Sigstore policy-controller with a policy that only admits images signed by your release workflow, and prove it rejects an image you built by hand.
