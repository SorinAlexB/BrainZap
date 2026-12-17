# Exercises: 14.10 Cloud security and zero trust

1. **Easy: key hunt.** List every long-lived credential used by the orders SaaS (CI, apps, people) and plan a replacement for each.
2. **Medium: federation.** Replace stored cloud keys in CI with OIDC federation restricted to one repository and branch, and prove another branch is refused.
3. **Medium: posture.** Run Prowler or a cloud-native posture scanner on a test account, triage the findings and fix the top five.
4. **Hard: zero trust access.** Put an internal admin app behind an identity-aware proxy with SSO, MFA and a device or group condition, and remove its VPN-only access.
5. **Medium: find the escalation path.** A CI role has `lambda:CreateFunction`, `lambda:InvokeFunction`, `iam:PassRole` on `*` and read access to S3. The account also has an `ops-admin` role that Lambda may assume. Write down the steps an attacker with the CI credentials would take to become admin, then rewrite the CI policy so PassRole is limited to one named execution role, and add a permission boundary that caps any role CI creates.
6. **Hard: leaked-key game day.** In a sandbox account, create an access key, "leak" it to a teammate who uses it to create a user and read a bucket, then run the runbook from the chapter: deactivate, revoke sessions, scope the activity from the audit log, remove what was created, and write a one-page postmortem with the guardrail that would have limited the blast radius.
