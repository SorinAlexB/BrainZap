# Exercises: 6.5 Secrets, workload identity and human access

1. **Easy: scan.** Run gitleaks over the orders service repository history. Rotate anything it finds and add it to CI with push protection.
2. **Medium: no secrets in the image.** Make sure the image contains no `.env` or credentials (inspect its layers with `docker history` and `dive`). Load the database password at runtime from a secrets manager, or from a mounted file in local development.
3. **Medium: rotation drill.** Rotate the database password of the orders service without downtime: create a second credential, roll the service, revoke the first. Write the runbook as you go.
4. **Hard: no stored cloud keys.** Change the orders pipeline to deploy with OIDC federation, with a trust policy limited to the main branch of the repository. Prove that a workflow on another branch cannot assume the role, and delete the old access keys.
