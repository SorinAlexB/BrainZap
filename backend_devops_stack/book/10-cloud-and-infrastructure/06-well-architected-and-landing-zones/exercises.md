# Exercises: 10.6 Well-architected reviews and landing zones

1. **Easy: review.** Run the AWS Well-Architected Tool (or the Azure or Google equivalent) on the orders SaaS, and pick three high risks with owners and dates.
2. **Medium: minimum landing zone.** Design the account structure for a 10-person SaaS: accounts, OUs, guardrails, SSO permission sets and logging. Draw it in Mermaid.
3. **Medium: guardrails.** Write and test SCPs (or Azure Policies) for allowed regions and protected audit logging in a non-production OU first.
4. **Hard: vend an account.** Automate creating a new workload account with Account Factory for Terraform (or a Terraform module for your provider), including budget alerts, baseline networking and SSO access, from a pull request.
