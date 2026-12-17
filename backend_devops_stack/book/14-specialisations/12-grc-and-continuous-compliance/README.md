# 14.12 GRC and continuous compliance

> Track: **Deep** · Time: ~40 min · Prerequisites: [6.11 Compliance as code and privacy](../../06-security/11-compliance-as-code-and-privacy/README.md), [10.5 IaC security and policy as code](../../10-cloud-and-infrastructure/05-iac-security-and-policy-as-code/README.md)
>
> You will be able to: explain governance, risk and compliance work in an engineering organisation, map several frameworks to one common set of controls, run a risk register, quantify risk in money with a FAIR-style Monte Carlo, run SOC 2 and ISO 27001 audits from readiness to report, meet the EU's NIS2, DORA, Cyber Resilience Act and AI Act duties, manage vendor risk and customer questionnaires, and automate evidence so audits become a by-product of normal engineering.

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

### Risk in money, not colours

A five-by-five heat map is a start, but "high" means different things to different people and cannot be added up. Quantitative methods such as **FAIR** (Factor Analysis of Information Risk) express each risk as how often a loss event happens per year and how much it costs when it does, both as ranges, and simulate many years to get a distribution of annual loss. Two numbers come out that executives understand: the **expected annual loss** (to compare with the cost of a control) and the **loss exceedance** curve (the chance of losing more than a given amount in a year, to compare with the risk appetite). Estimates come from incident history, industry data and calibrated experts who give 90% intervals; Hubbard and Seiersen show that such calibrated ranges beat ordinal scores.

```python
import numpy as np

rng = np.random.default_rng(7)
years = 100_000
risks = {                                   # yearly probability, 90% interval of loss if it happens (EUR)
    "Leaked cloud credential": (0.30, 20_000, 400_000),
    "Ransomware on office IT": (0.05, 100_000, 2_000_000),
    "Major vendor outage":     (0.20, 10_000, 150_000),
}
total = np.zeros(years)
for name, (p, lo, hi) in risks.items():
    mu = (np.log(lo) + np.log(hi)) / 2                       # lognormal fitted to the 90% interval
    sigma = (np.log(hi) - np.log(lo)) / (2 * 1.645)
    happens = rng.random(years) < p
    loss = np.where(happens, rng.lognormal(mu, sigma, years), 0.0)
    total += loss
    print(f"{name:<25} expected yearly loss {loss.mean():>9,.0f} EUR")
for threshold in (100_000, 500_000, 1_000_000):
    print(f"P(yearly loss > {threshold:>9,} EUR) = {np.mean(total > threshold):.1%}")
print(f"95th percentile of yearly loss: {np.percentile(total, 95):,.0f} EUR")
```

Output:

```text
Leaked cloud credential   expected yearly loss    40,347 EUR
Ransomware on office IT   expected yearly loss    34,330 EUR
Major vendor outage       expected yearly loss    10,867 EUR
P(yearly loss >   100,000 EUR) = 20.9%
P(yearly loss >   500,000 EUR) = 3.5%
P(yearly loss > 1,000,000 EUR) = 1.2%
95th percentile of yearly loss: 378,598 EUR
```

The rare ransomware event has almost the same expected loss as the frequent credential leak, but it drives the tail: most of the 1.2% chance of losing over a million comes from it. A control that removes long-lived credentials ([14.10](../10-cloud-security-and-zero-trust/README.md)) is justified if it costs less than the expected loss it removes; insurance is the classic transfer for the tail. If the board's appetite is "no more than a 5% chance of losing 500,000 EUR in a year", this portfolio is inside it, and the model shows which risk to work on if it were not.

### The audit lifecycle

```mermaid
gantt
  title First SOC 2 Type II and ISO 27001 certification (typical)
  dateFormat YYYY-MM
  axisFormat %b %Y
  section Readiness
  Scope, gap assessment, policies       :a1, 2027-01, 60d
  Implement and automate controls       :a2, after a1, 90d
  section SOC 2
  Type I (design at a point in time)    :b1, 2027-06, 30d
  Type II observation window            :b2, 2027-06, 180d
  Fieldwork and report                  :b3, after b2, 60d
  section ISO 27001
  Internal audit and management review  :c1, 2027-06, 30d
  Stage 1 (documentation)               :c2, 2027-07, 30d
  Stage 2 (implementation)              :c3, 2027-09, 30d
  Surveillance audit (yearly)           :c4, 2028-09, 30d
```

*Readiness takes months, a Type II report covers a period that has to elapse, and ISO 27001 adds yearly surveillance audits and recertification every three years.*

- **SOC 2**: a CPA firm attests to the Trust Services Criteria you put in scope. A **Type I** report says the controls are designed well at a date; a **Type II** report says they operated effectively over an observation period, usually 3 to 12 months, and customers ask for it. Between reports, a **bridge letter** from management covers the gap.
- **ISO/IEC 27001**: a certification body audits the information security management system. Stage 1 reviews documentation (scope, risk assessment, the **Statement of Applicability** saying which Annex A controls apply and why), Stage 2 tests that it works; the certificate lasts three years with surveillance audits in years two and three.
- **Sampling**: auditors do not check every change. They take the full population (all production changes in the period, all leavers) from a system of record and test a sample, often 25 to 60 items. Evidence is strong when it is complete, system-generated, timestamped and hard to alter; a screenshot of a settings page is weak, an exported query result over the whole period is strong.

Change management is the control most engineering teams own. Its evidence is already in Git: every production change came through a reviewed pull request, passed CI, and was deployed by the pipeline, not by a person. A scheduled job can prove it across the whole population:

```bash
# Merged PRs to main in the period with no review: each one is a control exception to explain
gh api -X GET "search/issues" \
  -f q="repo:acme/orders-api is:pr is:merged base:main merged:2027-01-01..2027-06-30 review:none" \
  --jq '.total_count, (.items[] | [.number, .title, .user.login] | @tsv)' \
  > evidence/unreviewed-merges-2027H1.tsv
```

With branch protection requiring reviews, the expected count is zero, and the file is evidence that it was zero, not just a claim.

### EU regulation for software companies

As of December 2026 these laws shape engineering work in Europe (check the current texts; dates move):

| Law | Who | What engineering must deliver |
| --- | --- | --- |
| **NIS2** (Directive 2022/2555, national laws from October 2024) | Essential and important entities in many sectors, including cloud, data centres, managed service providers and digital providers | Risk-management measures (incident handling, business continuity, supply-chain security, MFA, encryption), management accountability, and incident reporting: an early warning within 24 hours, a notification within 72 hours, a final report within one month |
| **DORA** (Regulation 2022/2554, applies from 17 January 2025) | Financial entities and their critical ICT providers | ICT risk framework, major-incident reporting, resilience testing (including threat-led penetration tests for the largest), and a register of ICT third-party arrangements with exit plans |
| **Cyber Resilience Act** (Regulation 2024/2847) | Makers of products with digital elements sold in the EU, including software | Reporting of actively exploited vulnerabilities and severe incidents from 11 September 2026; from 11 December 2027 secure-by-design requirements, vulnerability handling, security updates for the support period, an SBOM and conformity assessment |
| **AI Act** (Regulation 2024/1689, amended by the 2026 Digital Omnibus) | Providers and deployers of AI systems | Prohibited practices banned since 2 February 2025; general-purpose model duties since 2 August 2025; transparency duties (telling people they deal with AI, marking generated content) from 2 August 2026; high-risk system duties (risk management, data governance, logging, human oversight, documentation) from 2 December 2027 for Annex III systems and 2 August 2028 for systems in regulated products |
| **GDPR** | Anyone processing EU residents' personal data | Lawful basis, data-subject rights, records of processing, breach notification within 72 hours, data protection by design ([6.11](../../06-security/11-compliance-as-code-and-privacy/README.md)) |

Most of these duties map onto controls you already have: incident response with clocks that start at detection, an SBOM and vulnerability process ([14.11](../11-appsec-and-supply-chain-depth/README.md)), a supplier register, logging and documentation. Add each law as another column in the common control set rather than a separate programme, and give the reporting clocks a named owner and a rehearsed runbook, because 24 hours includes nights and weekends.

### Vendors and customer questionnaires

Every SaaS company is both a customer and a vendor. Tier your own suppliers by the data and access they have: a tier-one vendor (production data, admin access) gets a security review before signing, contract clauses (breach notification, audit rights, sub-processor approval, exit assistance) and a yearly review of its SOC 2 or ISO certificate, including the **complementary user entity controls** the report says you must operate yourself; a tier-three vendor (no data) gets a light check. Track sub-processors for GDPR and the DORA register.

In the other direction, customers send questionnaires (the Shared Assessments SIG, the Cloud Security Alliance CAIQ, or their own spreadsheets). Answer them once, from the common control set, in a **trust centre**: a page with your reports under NDA, policies, sub-processors and a maintained answer library. Sales cycles shorten, and the answers stay consistent with what the auditors tested.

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
- [ ] Top risks have quantified ranges and expected annual loss, compared against a stated risk appetite.
- [ ] Audit evidence covers whole populations from systems of record, not screenshots.
- [ ] Change-management evidence (reviewed PRs, pipeline deploys) is generated automatically for each period.
- [ ] NIS2, DORA, CRA, AI Act and GDPR duties that apply are mapped into the common control set, with owners for each reporting clock.
- [ ] Vendors are tiered; tier-one reports are reviewed yearly, including complementary user entity controls.
- [ ] A trust centre and answer library serve customer questionnaires from the same control set.

## Common mistakes

- **One spreadsheet per framework.** The same control is evidenced four times in four ways.
- **Screenshot evidence collected once a year.** It proves nothing about the other eleven months.
- **Policies nobody follows.** Auditors test practice, not documents.
- **Compliance as a substitute for security.** Passing an audit does not mean you are secure; it is a floor.
- **Risk ratings nobody can add up.** "Medium" times "high" is not a number; quantify the top risks in money.
- **Starting the Type II window before controls work.** Every exception in the window appears in the report.
- **Ignoring complementary user entity controls.** A vendor's SOC 2 assumes you do your part, such as reviewing your own users' access.
- **Missing the reporting clock.** A 24-hour NIS2 early warning cannot wait for Monday; name an owner and rehearse.
- **A separate project per regulation.** Map each new law onto the existing controls instead of building parallel processes.

## Summary

- GRC is governance, risk management and compliance working as one system.
- Map frameworks to common controls and implement controls as code.
- Collect evidence continuously; treat failures and exceptions as tracked work.
- Quantify top risks as frequency and loss ranges and simulate annual loss; compare the expected loss with control costs and the tail with the risk appetite.
- SOC 2 Type II covers an observation period; ISO 27001 certifies a management system with yearly surveillance; auditors sample whole populations from systems of record.
- NIS2, DORA, the Cyber Resilience Act and the AI Act add reporting clocks and product duties; map them into the common controls with owners.
- Tier vendors, honour complementary controls, and answer customer questionnaires from a trust centre built on the same controls.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- NIST, [Cybersecurity Framework 2.0](https://www.nist.gov/cyberframework) (2024).
- ISO, [ISO/IEC 27001:2022](https://www.iso.org/standard/27001) and the AICPA SOC 2 Trust Services Criteria.
- NIST, [OSCAL](https://pages.nist.gov/OSCAL/).
- Jack Freund and Jack Jones, *Measuring and Managing Information Risk: A FAIR Approach* (Butterworth-Heinemann, 2014).
- Douglas W. Hubbard and Richard Seiersen, *How to Measure Anything in Cybersecurity Risk*, 2nd edition (Wiley, 2023).
- European Commission, [Cyber Resilience Act](https://digital-strategy.ec.europa.eu/en/policies/cyber-resilience-act), [CRA reporting](https://digital-strategy.ec.europa.eu/en/policies/cra-reporting) and [AI Act](https://digital-strategy.ec.europa.eu/en/policies/regulatory-framework-ai).
- ENISA, [NIS2 incident reporting infographic](https://enisa.europa.eu/topics/cybersecurity-education/awareness-campaigns/network-and-information-systems-directive-2-nis2/files/enisa_nis2_infogr05_incident-reporting.pdf).

### Watch

- [Painless compliance and a thousand audits a day](https://leaddev.com/software-quality/painless-compliance-and-a-thousand-audits-a-day) (LeadDev).

### Reference

- [FAIR Institute](https://www.fairinstitute.org/), [Cloud Security Alliance CAIQ](https://cloudsecurityalliance.org/research/topics/caiq), [DORA on EUR-Lex](https://eur-lex.europa.eu/eli/reg/2022/2554/oj).
- [OSCAL monthly workshop presentations](https://pages.nist.gov/OSCAL/learn/presentations/mini-workshop), [EU NIS2 Directive](https://digital-strategy.ec.europa.eu/en/policies/nis2-directive).
