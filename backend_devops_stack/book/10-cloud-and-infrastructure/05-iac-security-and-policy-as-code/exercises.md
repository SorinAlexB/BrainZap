# Exercises: 10.5 IaC security and policy as code

1. **Easy: scan.** Run Checkov or Trivy on your Terraform for the orders SaaS, fix the high findings, and record one accepted exception in code with a reason.
2. **Medium: your own rules.** Write Conftest policies for "owner tag required" and "no database in a public subnet", with unit tests (`conftest verify`) for pass and fail cases. Run them in CI on the plan JSON.
3. **Medium: admission.** Add a Kyverno or ValidatingAdmissionPolicy that rejects pods running as root or pulling images from outside your registry. Roll it out in audit mode first.
4. **Hard: drift loop.** Schedule a nightly plan for production, make a console change, and have the job alert and open an issue or PR with the diff.
