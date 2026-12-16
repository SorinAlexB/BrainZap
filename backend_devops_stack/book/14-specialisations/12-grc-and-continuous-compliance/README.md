# 14.12 GRC and continuous compliance

> Track: **Deep** · Time: ~20 min · Prerequisites: [6.11 Compliance as code and privacy](../../06-security/11-compliance-as-code-and-privacy/README.md), [10.5 IaC security and policy as code](../../10-cloud-and-infrastructure/05-iac-security-and-policy-as-code/README.md)
>
> You will be able to: explain governance, risk and compliance work in an engineering organisation, map several frameworks to one common set of controls, run a risk register, and automate evidence so audits become a by-product of normal engineering.

## Why this matters

Customers ask for a SOC 2 report or ISO 27001 certificate before they sign; regulators in finance, health and critical sectors (NIS2 and DORA in the EU, for example) require demonstrable controls; the EU Cyber Resilience Act adds obligations for products with digital elements. GRC engineers make this manageable: one set of controls, implemented in code where possible, with evidence collected continuously instead of in a frantic month before each audit. Done well, compliance becomes a side effect of good engineering rather than a separate bureaucracy.

## The essentials

### The three parts

- **Governance**: who decides; policies (access control, change management, incident response, vendor management), roles and an annual review.
- **Risk**: identify, assess (likelihood times impact), treat (mitigate, transfer, accept, avoid), and track in a **risk register** with owners and review dates.
- **Compliance**: show that controls exist and work, against frameworks and laws.

### Frameworks you will meet

| Framework | What it is | Typical trigger |
| --- | --- | --- |
| SOC 2 | AICPA attestation against Trust Services Criteria (security plus optional availability, confidentiality, processing integrity, privacy); Type II covers operation over a period | US enterprise customers |
| ISO/IEC 27001:2022 | Certifiable information security management system with Annex A controls | Global and EU customers |
| NIST CSF 2.0 | Voluntary framework (govern, identify, protect, detect, respond, recover), released February 2024 | Common internal baseline |
| PCI DSS v4.0 | Card data security | Handling card data ([13.3](../../13-saas/03-billing-and-subscriptions/README.md)) |
| NIS2, DORA | EU laws for essential sectors and financial entities (DORA applies from January 2025) | Sector regulation |
| GDPR | EU data protection law ([6.11](../../06-security/11-compliance-as-code-and-privacy/README.md)) | Personal data of EU residents |

### One control set, many frameworks

```mermaid
flowchart LR
  SOC[SOC 2 criteria]:::note -->|"mapped to"| CC[Common control:<br/>AC-01 production access<br/>is SSO, MFA, least privilege,<br/>reviewed quarterly]:::service
  ISO[ISO 27001 Annex A]:::note -->|"mapped to"| CC
  CSF[NIST CSF 2.0]:::note -->|"mapped to"| CC
  CC -->|"implemented by"| Impl[Terraform SSO config,<br/>policy-as-code checks]:::infra
  Impl -->|"evidence collected daily"| Ev[(Evidence store:<br/>config snapshots, access<br/>review records, CI logs)]:::data
  Ev -->|"dashboards and exports"| Aud[Auditor and customer<br/>trust portal]:::client
  Ev -.->|"control failing:<br/>user without MFA"| Alert[Ticket to owner,<br/>exception or fix]:::risk
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
  classDef note fill:#F1F5F9,stroke:#64748B,color:#334155
```

*Map every framework onto one set of common controls, implement them in code, and collect evidence continuously so failures surface as tickets instead of audit findings.*

### Continuous compliance

- **Controls as code**: guardrails and policy checks ([10.5](../../10-cloud-and-infrastructure/05-iac-security-and-policy-as-code/README.md)) both enforce and prove a control.
- **Automated evidence**: scheduled jobs capture configuration, access lists, CI approvals and backup tests; compliance automation platforms (Vanta, Drata, Secureframe and others) connect to cloud, identity and Git providers.
- **OSCAL**: NIST's machine-readable format for catalogues, system security plans and assessment results, used heavily for FedRAMP; it lets tools exchange compliance data instead of spreadsheets.
- **Exceptions** are time-boxed, approved and tracked like risks.
- **Vendor risk**: inventory third parties, review their reports yearly, and track sub-processors for privacy.

## In practice

A common control expressed as data, linking frameworks, implementation and an automated test:

```yaml
- id: AC-01
  title: Production access uses SSO with MFA and is reviewed quarterly
  owner: platform-security
  frameworks:
    soc2: [CC6.1, CC6.2, CC6.3]
    iso27001_2022: [A.5.15, A.5.18, A.8.5]
    nist_csf_2: [PR.AA-01, PR.AA-05]
  implementation:
    - terraform/modules/sso-permission-sets
    - policy/rego/deny_iam_users_with_keys.rego
  evidence:
    - job: evidence/collect_identity_center_assignments   # daily
    - job: evidence/access_review_export                  # quarterly
  test: "no IAM users with console passwords or active keys in production accounts"
```

## Production checklist

- [ ] Policies exist, are owned, and are reviewed yearly.
- [ ] A risk register has owners, ratings, treatments and review dates.
- [ ] Frameworks map to one common control set.
- [ ] Controls are enforced in code wherever possible, with daily automated evidence.
- [ ] Control failures create tickets with owners and deadlines; exceptions expire.
- [ ] Vendors and sub-processors are inventoried and reviewed.

## Common mistakes

- **One spreadsheet per framework.** The same control is evidenced four times in four ways.
- **Screenshot evidence collected once a year.** It proves nothing about the other eleven months.
- **Policies nobody follows.** Auditors test practice, not documents.
- **Compliance as a substitute for security.** Passing an audit does not mean you are secure; it is a floor.

## Summary

- GRC is governance, risk management and compliance working as one system.
- Map frameworks to common controls and implement controls as code.
- Collect evidence continuously; treat failures and exceptions as tracked work.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- NIST, [Cybersecurity Framework 2.0](https://www.nist.gov/cyberframework) (2024).
- ISO, [ISO/IEC 27001:2022](https://www.iso.org/standard/27001) and the AICPA SOC 2 Trust Services Criteria.
- NIST, [OSCAL](https://pages.nist.gov/OSCAL/).

### Watch

- [Painless compliance and a thousand audits a day](https://leaddev.com/software-quality/painless-compliance-and-a-thousand-audits-a-day) (LeadDev).

### Reference

- [OSCAL monthly workshop presentations](https://pages.nist.gov/OSCAL/learn/presentations/mini-workshop), [EU NIS2 Directive](https://digital-strategy.ec.europa.eu/en/policies/nis2-directive).
