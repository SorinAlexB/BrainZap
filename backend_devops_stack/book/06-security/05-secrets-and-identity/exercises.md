# Exercises: 6.5 Secrets, workload identity and human access

1. **Easy: scan.** Run gitleaks over the orders service repository history and Trivy over its image. Fix or document every finding.
2. **Medium: no secrets in the image.** Make sure the image contains no `.env` or credentials (inspect its layers with `docker history` and `dive`). Load the database password at runtime from a secrets manager, or from a mounted file in local development.
3. **Medium: rotation drill.** Rotate the database password of the orders service without downtime: create a second credential, roll the service, revoke the first. Write the runbook as you go.
4. **Hard: signed, verified releases.** In CI, build the image, generate a CycloneDX SBOM, sign the image with cosign keyless signing, and attach the SBOM as an attestation. In a kind cluster, install a policy engine (Kyverno or Sigstore policy-controller) that rejects unsigned images, and prove it rejects one.
