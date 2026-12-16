# Exercises: 14.10 Cloud security and zero trust

1. **Easy: key hunt.** List every long-lived credential used by the orders SaaS (CI, apps, people) and plan a replacement for each.
2. **Medium: federation.** Replace stored cloud keys in CI with OIDC federation restricted to one repository and branch, and prove another branch is refused.
3. **Medium: posture.** Run Prowler or a cloud-native posture scanner on a test account, triage the findings and fix the top five.
4. **Hard: zero trust access.** Put an internal admin app behind an identity-aware proxy with SSO, MFA and a device or group condition, and remove its VPN-only access.
