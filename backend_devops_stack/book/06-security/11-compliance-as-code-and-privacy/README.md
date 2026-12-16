# 6.11 Compliance as code, privacy and security culture

> Track: **Deep** · Time: ~20 min · Prerequisites: [10.5 IaC security and policy as code](../../10-cloud-and-infrastructure/05-iac-security-and-policy-as-code/README.md), [6.10 Vulnerability management](../10-vulnerability-management/README.md)
>
> You will be able to: map frameworks such as SOC 2, ISO 27001 and GDPR to concrete engineering controls, collect evidence automatically instead of by screenshot, build privacy into data models and pipelines, and grow a security culture with champions and a maturity model.

## Why this matters

Sooner or later a customer sends a security questionnaire, a sales deal needs a SOC 2 report, or a user asks you to delete their data. Teams that treat compliance as a yearly scramble of screenshots lose weeks and still fail audits. Teams that express controls as code and collect evidence continuously pass audits as a side effect of good engineering, and keep their users' data safer. Culture decides whether any of it holds between audits.

## The essentials

### Frameworks are lists of controls

| Framework | What it is | Typical trigger |
| --- | --- | --- |
| **SOC 2** | AICPA attestation that your controls meet trust services criteria (security, plus optional availability, confidentiality, processing integrity, privacy); Type II covers a period, usually 6 to 12 months | US B2B customers |
| **ISO/IEC 27001:2022** | Certifiable information security management system with Annex A controls | International and European customers |
| **GDPR** (and similar laws) | Legal duties for personal data: lawful basis, minimisation, rights of access and erasure, breach notification within 72 hours, processors and transfers | Any EU personal data |
| **PCI DSS 4.0** | Rules for card data | Handling card numbers (avoid by using a payment provider's hosted fields) |
| **HIPAA** | US health data rules | Health customers |
| **EU Cyber Resilience Act** | Security requirements for products with digital elements; vulnerability reporting obligations apply from September 2026, most other obligations from December 2027 (as of December 2026) | Selling software products in the EU |

Underneath, they ask for the same engineering controls: access control and MFA, least privilege, encryption, logging and monitoring, change management (reviewed, tested changes), vulnerability management, backups and recovery, incident response, vendor management, and secure development. Map each control once to everything that satisfies it, then reuse it across frameworks.

### Compliance as code

```mermaid
flowchart LR
  Ctrl["Control: 'production changes<br/>are reviewed and tested'"]:::note --> Impl
  subgraph Impl["Implemented as code"]
    BP[Branch protection + CODEOWNERS]:::service
    CI[CI required checks]:::service
    Pol[Policy as code on IaC and clusters]:::service
  end
  Impl -->|"APIs, logs, scanners"| Ev["Evidence collector<br/>(scheduled)"]:::infra
  Ev -->|"pass"| Store[(Evidence store,<br/>timestamped)]:::data
  Ev -->|"drift or failure"| Alert[Alert owner, open ticket]:::risk
  Store -->|"export for the period"| Aud[Auditor or customer]:::client
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
  classDef note fill:#F1F5F9,stroke:#64748B,color:#334155
```

*Each control is enforced by configuration and checked on a schedule; passing checks become timestamped evidence, failing ones become tickets long before the audit.*

- **Enforce**: branch protection, required reviews and CI checks, SSO with MFA, policy as code on infrastructure and clusters ([10.5](../../10-cloud-and-infrastructure/05-iac-security-and-policy-as-code/README.md)), encryption defaults.
- **Check continuously**: cloud posture scanners (Prowler, Cloud Custodian, Steampipe, the providers' own security hubs), InSpec or OPA tests against hosts and configs, access reviews from your identity provider's API.
- **Collect evidence automatically**: scheduled jobs (or a compliance automation platform such as Vanta, Drata or Secureframe) pull settings, logs and tickets into a timestamped store mapped to controls. NIST's OSCAL is an open format for controls and evidence.
- **Exceptions** are recorded with an owner, reason and expiry, not left as silent gaps.

### Privacy by design

- **Data inventory**: know which personal data you hold, where (databases, logs, analytics, backups, vendors), why, and for how long. Tag columns and events as personal or sensitive.
- **Minimise**: do not collect what you do not need; pseudonymise analytics; keep personal data out of logs and traces ([12.1](../../12-operations/01-observability/README.md)).
- **Retention**: delete or anonymise on a schedule, enforced by jobs and storage lifecycle rules.
- **Data subject rights**: export and deletion workflows that reach every store, including search indexes, caches, warehouses and third parties. Design user ids so that deletion propagates (events with ids, not copies of personal fields, help).
- **Encryption and keys**: per-tenant or per-user keys allow crypto-shredding, deleting data by destroying its key.
- **Processors**: a list of vendors that receive personal data, with data processing agreements and data residency noted.

### Security culture

Tools only work if people use them. What helps:

- **Security champions**: one engineer per team with time and training to be the first security contact, run threat models and triage findings.
- **Paved roads**: secure defaults in templates and platforms, so the easy way is the safe way ([14.2](../../14-specialisations/02-platform-engineering/README.md)).
- **Blameless reporting**: people report mistakes and near misses early when they are not punished for it.
- **Maturity models**: OWASP SAMM or BSIMM to assess where you are and pick the next practices, and the NIST Secure Software Development Framework (SP 800-218) as a common vocabulary with customers.
- **Short, relevant training**: secure coding for your stack and your real incidents, not generic yearly slides.

## In practice

An evidence job that checks branch protection on every repository and stores the result (Python, GitHub REST API):

```python
import datetime, json, requests

def check_branch_protection(org: str, token: str) -> list[dict]:
    h = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"}
    results = []
    for repo in requests.get(f"https://api.github.com/orgs/{org}/repos?per_page=100", headers=h).json():
        r = requests.get(f"https://api.github.com/repos/{org}/{repo['name']}/branches/{repo['default_branch']}/protection", headers=h)
        p = r.json() if r.ok else {}
        reviews = p.get("required_pull_request_reviews", {}).get("required_approving_review_count", 0)
        results.append({"repo": repo["name"], "control": "CHG-01 reviewed changes",
                        "pass": r.ok and reviews >= 1 and bool(p.get("required_status_checks")),
                        "checked_at": datetime.datetime.now(datetime.UTC).isoformat()})
    return results

# run daily; write JSON to the evidence bucket (object lock on); open tickets for failures
```

## Production checklist

- [ ] Controls are mapped once and reused across SOC 2, ISO 27001 and customer questionnaires.
- [ ] Each control is enforced by configuration where possible and checked automatically on a schedule.
- [ ] Evidence is collected continuously into a tamper-resistant store; failures open tickets.
- [ ] A data inventory lists personal data, purpose, location, retention and processors.
- [ ] Export and deletion workflows reach every store, including backups by policy, search and analytics.
- [ ] Every team has a security champion; maturity is assessed yearly with SAMM or BSIMM.

## Common mistakes

- **Screenshot compliance.** A frantic month before each audit, and controls that drift the rest of the year.
- **One framework at a time.** The same control documented three ways for three frameworks.
- **Personal data in logs and analytics.** Deletion requests can never be fully honoured.
- **Policies nobody follows.** A policy that the tooling does not enforce is a finding waiting to happen.
- **Security as a separate team's job.** Champions and paved roads scale; gatekeeping does not.

## Summary

- Frameworks share a core of engineering controls; map once, reuse everywhere.
- Enforce controls in configuration, check them continuously, and collect evidence automatically.
- Privacy needs an inventory, minimisation, retention and deletion that reach every copy.
- Culture scales security: champions, paved roads, blameless reporting and a maturity model.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Nishant Bhajaria, *Data Privacy: A Runbook for Engineers* (Manning, 2022).
- Laura Bell, Michael Brunton-Spall, Rich Smith and Jim Bird, *Agile Application Security* (O'Reilly, 2017).
- NIST, [Secure Software Development Framework, SP 800-218](https://csrc.nist.gov/pubs/sp/800/218/final).
- OWASP, [Security Champions Guide](https://owasp.org/www-project-security-champions-guide/).

### Watch

- Tanya Janca, [Building Security Champions](https://www.wearedevelopers.com/videos/193/building-security-champions) (WeAreDevelopers).

### Reference

- [OWASP SAMM](https://owaspsamm.org/), [BSIMM](https://www.blackduck.com/services/security-program/bsimm-maturity-model.html), [NIST OSCAL](https://pages.nist.gov/OSCAL/).
- [Prowler](https://github.com/prowler-cloud/prowler), [Cloud Custodian](https://cloudcustodian.io/), [Chef InSpec](https://docs.chef.io/inspec/).
- [GDPR full text](https://eur-lex.europa.eu/eli/reg/2016/679/oj).
