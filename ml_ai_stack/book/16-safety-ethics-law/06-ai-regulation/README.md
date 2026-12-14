# 16.6 AI regulation and the EU AI Act

> Track: **Deep** · Time: ~80 min · Prerequisites: [16.2 Fairness](../02-fairness/README.md), [16.3 Privacy, differential privacy, federated learning](../03-privacy-and-federated-learning/README.md), [14.10 Governance and the model lifecycle](../../14-ml-production/10-governance-and-model-lifecycle/README.md)
>
> You will be able to: place an AI system in the EU AI Act's risk tiers with a simple checklist, name the duties each tier brings and the dates on which they apply, explain the GDPR concepts that matter when you train on personal data, describe the US, UK and Chinese approaches in outline, and say what a regulation does not decide for you.

**This chapter is not legal advice.** It is an engineer's map of a legal landscape. The facts below were checked against the texts of the Regulations and against the sources in the references, and are stated **as of November 2026**; the field is moving, and anything dated "as of" may have changed since. Before you rely on a rule for a real product, read the primary text and ask a lawyer.

**Origin.** The European Union's Artificial Intelligence Act is Regulation (EU) 2024/1689 of the European Parliament and of the Council of 13 June 2024. It was published in the Official Journal on 12 July 2024 and entered into force on 1 August 2024. It was amended by the Digital Omnibus on AI, Regulation (EU) 2026/1744, published on 24 July 2026 and in force since 27 July 2026, which changed several dates (see the timeline). The General Data Protection Regulation (GDPR) is Regulation (EU) 2016/679, applicable since 25 May 2018. The US NIST AI Risk Management Framework 1.0 was published in January 2023 ([references](#references)).

## Why this matters

If you build or deploy ML systems for people in the EU, the AI Act can apply to you wherever your company is based, and the GDPR applies to almost any training set that contains personal data. Both carry fines that scale with worldwide turnover. More practically, the rules ask for things this book has taught you to do anyway: documenting data and models, testing for bias and robustness, keeping logs, designing for human oversight. Knowing the regulatory vocabulary tells you which of those practices are optional good hygiene and which are a legal duty for your particular system, and it stops you from building a feature that is simply prohibited.

## Intuition

Most AI rules fall into three ideas.

1. **Regulate by use, not by technology.** The same classifier is harmless as a spam filter and heavily regulated as a hiring filter. The Act sorts systems by what they are *used for*, in tiers of risk.
2. **Put the duties on the people who can fulfil them.** The **provider** (who develops a system and puts it on the market) must design it, document it and test it. The **deployer** (who uses it professionally) must use it as instructed, supervise it and tell affected people. A downstream firm that substantially modifies a system can become a provider.
3. **Protect personal data separately.** Whether or not the Act applies, if your training data is about identifiable people the GDPR does.

```mermaid
flowchart TD
    A["AI system placed on the EU market<br/>or output used in the EU?"] -->|no| Z["outside the Act"]
    A -->|yes| B["excluded purpose?<br/>military / national security,<br/>scientific research only"]
    B -->|yes| Z
    B -->|no| C["prohibited practice (Art. 5)?"]
    C -->|yes| P["prohibited"]
    C -->|no| D["high-risk (Art. 6)?<br/>Annex I product safety component, or<br/>Annex III use area"]
    D -->|yes| H["high-risk: full duties"]
    D -->|no| E["interacts with people / generates<br/>synthetic content (Art. 50)?"]
    E -->|yes| T["transparency duties"]
    E -->|no| M["minimal risk: AI literacy,<br/>voluntary codes"]
```

General-purpose AI models are handled in a separate track that runs alongside this tree.

## The idea, precisely

### Scope

The Act applies to providers who place AI systems or general-purpose AI models on the EU market, and to deployers established or located in the Union, whatever the provider's country. It also reaches providers and deployers outside the EU when the system's output is used in the Union (Art. 2). It does not apply to systems used exclusively for military, defence or national security purposes, to systems developed and used solely for scientific research, or to purely personal, non-professional use. An **AI system** is, in short, a machine-based system, operating with some autonomy, that infers from its inputs how to generate outputs such as predictions, content, recommendations or decisions that can influence physical or virtual environments (Art. 3(1)); the definition is meant to separate AI from traditional rule-based software.

### The tiers

**Prohibited practices (Art. 5).** Among others (the original list; two practices were added in 2026, see the timeline): AI that uses subliminal, manipulative or deceptive techniques to distort behaviour and cause significant harm; exploiting vulnerabilities linked to age, disability or social or economic situation; social scoring that leads to detrimental treatment; predicting that a person will commit a crime based solely on profiling or personality traits; untargeted scraping of facial images from the internet or CCTV to build face-recognition databases; inferring emotions in the workplace or in education (with exceptions for medical or safety reasons); biometric categorisation to infer sensitive attributes such as race, political opinions or sexual orientation; and real-time remote biometric identification in public spaces for law enforcement, which is permitted only under narrow exceptions and safeguards. Several of these have exceptions that matter; the checklist below flags a practice and leaves the exceptions to you.

**High-risk systems (Art. 6).** Two routes:

- **Annex I route.** The system is a safety component of a product, or is itself a product, covered by listed EU product-safety legislation (for example machinery, medical devices, toys) that requires third-party conformity assessment.
- **Annex III route.** The system is used in one of eight areas: biometrics; critical infrastructure; education and vocational training; employment and worker management; access to essential private and public services and benefits (including credit scoring and risk assessment for life and health insurance); law enforcement; migration, asylum and border control; and the administration of justice and democratic processes. A system in an Annex III area is *not* high-risk if the provider documents that it poses no significant risk of harm because it only does something like a narrow procedural task or a preparatory task (Art. 6(3)), but this exemption never applies to a system that profiles natural persons.

High-risk **providers** must establish a risk management system (Art. 9); use training, validation and test data that meet data-governance requirements (Art. 10); keep technical documentation (Art. 11) and automatic logs (Art. 12); give deployers instructions for use (Art. 13); design for effective human oversight (Art. 14); reach appropriate accuracy, robustness and cybersecurity (Art. 15); run a quality management system (Art. 17); complete a conformity assessment, affix the CE marking and register the system in an EU database; and monitor it after release and report serious incidents. **Deployers** must use the system according to its instructions, assign competent human oversight, monitor operation and keep logs they control (Art. 26); certain deployers must also assess the impact on fundamental rights (Art. 27).

**Transparency duties (Art. 50).** People must be told when they interact with an AI system, unless that is obvious; synthetic audio, image, video or text must be marked in a machine-readable way; deepfakes must be disclosed; and people exposed to emotion recognition or biometric categorisation must be informed.

**Minimal risk.** Everything else, such as spam filters and recommendation features in games, has no Act-specific duty beyond the general **AI literacy** obligation of providers and deployers (Art. 4, which Regulation (EU) 2026/1744 softened from ensuring a sufficient level of literacy to taking measures to support it); voluntary codes of conduct are encouraged.

### General-purpose AI models

Providers of general-purpose AI (GPAI) models, which includes large language models, must (Art. 53) keep technical documentation, give downstream providers the information they need to comply, put in place a policy to comply with EU copyright law, and publish a summary of the training content. A GPAI model is presumed to have **systemic risk** if the compute used to train it exceeds 10²⁵ floating-point operations (Art. 51(2); the Commission can also designate models and the threshold can be amended). Systemic-risk models carry extra duties (Art. 55): model evaluation including adversarial testing, assessment and mitigation of systemic risks, serious-incident reporting, and adequate cybersecurity. Some obligations are relaxed for models released under free and open-source licences, but not for systemic-risk models. A voluntary General-Purpose AI Code of Practice, drafted by independent experts in a process the Commission's AI Office ran, was published on 10 July 2025, and the Commission and the AI Board confirmed it as an adequate way to demonstrate compliance on 1 August 2025.

### Timeline

The Regulation entered into force on 1 August 2024 and applies in stages (Arts. 111 and 113). Regulation (EU) 2026/1744, the Digital Omnibus on AI, was published in the Official Journal on 24 July 2026 and entered into force on 27 July 2026. The table gives the dates as amended, with the original date where it changed:

| Date | What starts to apply | Original date |
| --- | --- | --- |
| 2 February 2025 | General provisions, AI literacy (Art. 4) and the prohibited practices (Art. 5) | same |
| 2 August 2025 | Obligations for general-purpose AI models (for models placed on the market after this date), governance, penalties | same |
| 2 August 2026 | Art. 50 transparency duties, and most of the rest | same |
| 2 December 2026 | Two new prohibitions (AI that generates child sexual abuse material, and AI that generates non-consensual intimate or sexually explicit images, video or audio of identifiable people); machine-readable marking of synthetic content for generative systems already on the market before 2 August 2026 | new |
| 2 August 2027 | GPAI models placed on the market before August 2025 must comply (Art. 111(3)) | same |
| 2 December 2027 | Annex III high-risk systems | 2 August 2026 |
| 2 August 2028 | High-risk systems that are safety components of Annex I products | 2 August 2027 |

Regulation 2026/1744 also changed Art. 4: providers and deployers must now take measures to support AI literacy, instead of ensuring a sufficient level of it. The other Art. 50 duties, such as telling people they are talking to an AI system, still apply from 2 August 2026. Other changes in the Omnibus are not covered here. These dates come from the Regulation and from law-firm summaries of it listed in the references; check the Official Journal and the Commission's AI Act pages, because further amendments or guidance may follow.

### Penalties

Fines are set per infringement type (Art. 99). The ceiling is the higher of a fixed amount and a percentage of total worldwide annual turnover for the preceding year: up to €35 million or 7% for prohibited practices; up to €15 million or 3% for most other obligations; up to €7.5 million or 1% for supplying incorrect information to authorities. For small and medium-sized enterprises the ceiling is the lower of the two. These are ceilings, not typical fines.

### GDPR in the ML pipeline

The GDPR governs the processing of **personal data**: any information relating to an identified or identifiable person (Art. 4(1)). It applies when an organisation in the EU processes such data, and when an organisation elsewhere offers goods or services to people in the EU or monitors their behaviour there (Art. 3). The concepts that matter for ML:

- **Principles (Art. 5).** Lawfulness, fairness and transparency; purpose limitation (collect for a specified purpose, do not reuse incompatibly); data minimisation; accuracy; storage limitation; integrity and confidentiality; and accountability, meaning you must be able to demonstrate compliance.
- **Lawful basis (Art. 6).** You need one for each purpose: consent, contract, legal obligation, vital interests, public task, or legitimate interests (which requires a balancing test). Training a model is a processing purpose that needs its own basis. The European Data Protection Board gave an opinion in December 2024 (Opinion 28/2024) on how legitimate interest and anonymity apply to AI models.
- **Special categories (Art. 9).** Data revealing racial or ethnic origin, political opinions, religious or philosophical beliefs or trade-union membership; genetic data; biometric data used to identify a person; health data; and data on sex life or sexual orientation. Processing is prohibited unless a listed condition applies, such as explicit consent.
- **Pseudonymised is not anonymous.** Replacing identifiers with codes is pseudonymisation, and the data is still personal data if re-identification is possible with additional information (Art. 4(5), Recital 26). Truly anonymous data is outside the GDPR, but the test is whether a person is identifiable by any means reasonably likely to be used, a high bar that [chapter 16.3](../03-privacy-and-federated-learning/README.md) shows is easily missed.
- **Rights of the data subject (Arts. 12-22).** Access, rectification, erasure, restriction, portability, objection. How erasure applies to a model trained on someone's data is an open and actively debated question.
- **Automated decisions (Art. 22).** People have the right not to be subject to a decision based solely on automated processing that has legal or similarly significant effects, with exceptions and required safeguards (human intervention, the ability to express a view and to contest the decision). In the SCHUFA case (C-634/21, December 2023) the Court of Justice of the EU held that a credit score can itself count as such a decision when a third party draws strongly on it. In *Dun & Bradstreet Austria* (C-203/22, 27 February 2025) the Court held that a person subject to an automated decision is entitled, under Art. 15(1)(h), to an explanation of the procedure and principles actually applied, in a concise and intelligible form (handing over the algorithm is not enough), and that trade secrets are weighed case by case by the supervisory authority or court, not used as a blanket refusal. How far this goes beyond Art. 22 decisions is still debated.
- **Data protection by design and default (Art. 25) and impact assessments (Art. 35).** A data protection impact assessment is required for processing likely to result in high risk, which large-scale profiling usually is.
- **Penalties (Art. 83).** Up to €20 million or 4% of worldwide annual turnover for the most serious infringements, and up to €10 million or 2% for others.

The AI Act applies in addition to the GDPR and does not displace it.

Copyright is a separate question. In the EU, text and data mining for commercial purposes is allowed under Directive (EU) 2019/790, Art. 4, unless the rightholder has reserved their rights, and the AI Act requires GPAI providers to have a policy to respect such reservations. How copyright law treats training in other jurisdictions is being litigated and is not covered here.

### Before the Act: the 2019 ethics guidelines

The Act did not appear from nothing. In April 2019 the European Commission's independent High-Level Expert Group on AI published the *Ethics Guidelines for Trustworthy AI*, a voluntary framework that says trustworthy AI should be **lawful, ethical and robust**, and lists seven requirements: human agency and oversight; technical robustness and safety; privacy and data governance; transparency; diversity, non-discrimination and fairness; societal and environmental well-being; and accountability. They carry no legal force and no penalties, and their principles map onto chapters of this book (oversight in 13.16, robustness in 16.1, privacy in 16.3, fairness in 16.2, governance in 14.13). A practical checklist version of the same requirements, the Assessment List for Trustworthy AI, followed in 2020. The Act turns part of that vocabulary into binding duties for the high-risk tiers above ([Treveil et al. 2020](#references) discuss the guidelines as the starting point for corporate AI governance); the rest stays as good practice.

### Elsewhere (as of November 2026, in outline)

- **United States.** No single comprehensive federal AI statute. Existing law is applied to AI: the FTC Act on unfair or deceptive practices, the Equal Credit Opportunity Act and Fair Credit Reporting Act in lending, Title VII and the ADA in employment. Federal policy has shifted with administrations: Executive Order 14110 of October 2023 on safe, secure and trustworthy AI was rescinded in January 2025, and Executive Order 14365 of 11 December 2025, "Ensuring a National Policy Framework for Artificial Intelligence", directs the Attorney General to set up a task force to challenge state AI laws that are inconsistent with its policy, and directs agencies to prepare, among other things, a Commerce evaluation of state laws and a legislative recommendation for a uniform federal framework. States have legislated, and now face that federal pressure: New York City's Local Law 144 requires bias audits of automated employment decision tools and has been enforced since July 2023; Colorado's 2024 AI Act (SB 24-205), on high-risk systems and algorithmic discrimination, was repealed before it took effect and replaced in May 2026 by a narrower law on automated decision-making technology (SB 26-189, signed 14 May 2026), which applies from 1 January 2027 and centres on notice, disclosure after adverse decisions, correction of data and human review on request; California's governor vetoed the frontier-model bill SB 1047 in September 2024 and signed SB 53 on transparency for frontier AI developers in September 2025. NIST's AI Risk Management Framework (voluntary; functions Govern, Map, Measure, Manage) and its generative-AI profile (NIST AI 600-1, July 2024) are widely used. Check current federal and state developments, because this is the least settled of the regimes here.
- **United Kingdom.** As of November 2026 there is no AI Act equivalent; the 2023 white paper approach asks existing sector regulators to apply five cross-sector principles (safety, security and robustness; appropriate transparency and explainability; fairness; accountability and governance; contestability and redress). The UK AI Safety Institute, set up in 2023, was renamed the AI Security Institute in 2025.
- **China.** Targeted rules rather than one law: provisions on algorithmic recommendation (in force March 2022), on deep synthesis (January 2023), and the Interim Measures for the Management of Generative AI Services (August 2023). Rules requiring labelling of AI-generated content took effect in September 2025. This list is as of November 2026 and is not complete; for example, China's amended Cybersecurity Law, in force since 1 January 2026, added AI-specific provisions.
- **International.** The OECD AI Principles (2019, updated 2024) are a common reference. The Council of Europe's Framework Convention on AI and human rights, democracy and the rule of law opened for signature in September 2024 as the first legally binding international treaty on AI. ISO/IEC 42001:2023 is a certifiable management-system standard for organisations that develop or use AI.

## Build it

The code is in [`src/airegs.py`](src/airegs.py). It is a **teaching tool**: it follows the shape of the Act, ignores most exceptions, and is not a compliance test.

### Step 1: a risk-classification checklist

Describe a system with a few yes/no facts and let the checklist walk the tree above in order:

```python
from airegs import AISystem, classify

systems = [
    AISystem("spam filter"),
    AISystem("customer-support chatbot", interacts_directly_with_people=True),
    AISystem("CV ranking tool", annex_iii_areas={"employment"}, profiles_natural_persons=True),
    AISystem("loan scoring model", annex_iii_areas={"essential_services"}, profiles_natural_persons=True),
    AISystem("mood scoring of call-centre staff", practices={"emotion_recognition_work_school"}),
    AISystem("medical-device safety component", annex_i_safety_component=True),
    AISystem("internal research prototype", scientific_research_only=True),
]
for s in systems:
    r = classify(s)
    print(f"{s.name:36s} {r.tier:13s} {r.earliest_date}")
```

```text
spam filter                          minimal       None
customer-support chatbot             transparency  2026-08-02
CV ranking tool                      high_risk     2027-12-02
loan scoring model                   high_risk     2027-12-02
mood scoring of call-centre staff    prohibited    2025-02-02
medical-device safety component      high_risk     2028-08-02
internal research prototype          out_of_scope  None
```

Each result carries its reasons and its duties. For the CV tool:

```python
r = classify(systems[2])
print(r.reasons)
for d in r.duties:
    print(" -", d)
```

```text
['Annex III area: employment (recruitment, selection, promotion, termination, task allocation, monitoring)']
 - risk management system (Art. 9)
 - data and data governance (Art. 10)
 - technical documentation (Art. 11)
 - logging (Art. 12)
 - instructions for deployers (Art. 13)
 - human oversight (Art. 14)
 - accuracy, robustness, cybersecurity (Art. 15)
 - quality management system (Art. 17)
 - conformity assessment, CE marking, registration (Arts. 43, 48, 49)
```

Two details of the logic are worth testing yourself. If the CV tool's provider documents the Art. 6(3) exemption, the tool drops out of high-risk, but only if it does not profile people, and a ranking tool does. And a high-risk chatbot gets both the high-risk duties and the transparency duty. The tests check both.

### Step 2: general-purpose models and fines

```python
from airegs import max_fine_eur

for flops in (3e24, 3e25):
    g = classify(AISystem("base model", is_general_purpose_model=True, training_compute_flops=flops))
    print(f"{flops:.0e} FLOPs ->", g.gpai)

turnover = 2e9
for kind in ("ai_prohibited", "ai_other", "gdpr_severe", "gdpr_other"):
    print(f"{kind:14s} ceiling on EUR 2 billion turnover: EUR {max_fine_eur(kind, turnover) / 1e6:.0f} million")
print("SME, EUR 100 million turnover, AI Act prohibited practice:",
      f"EUR {max_fine_eur('ai_prohibited', 100e6, sme=True) / 1e6:.0f} million")
```

```text
3e+24 FLOPs -> general_purpose
3e+25 FLOPs -> systemic_risk
ai_prohibited  ceiling on EUR 2 billion turnover: EUR 140 million
ai_other       ceiling on EUR 2 billion turnover: EUR 60 million
gdpr_severe    ceiling on EUR 2 billion turnover: EUR 80 million
gdpr_other     ceiling on EUR 2 billion turnover: EUR 40 million
SME, EUR 100 million turnover, AI Act prohibited practice: EUR 7 million
```

The 7% of turnover exceeds the fixed €35 million for a large firm, and for an SME the *lower* amount applies. The compute figure is the rebuttable presumption from Art. 51(2); a model below it can still be designated as systemic risk.

### Step 3: is "anonymised" data anonymous? A k-anonymity check

A dataset is **k-anonymous** on a set of quasi-identifiers (columns that are not names but can be linked to other data, like ZIP code, age and sex) if every combination of their values is shared by at least k people (Sweeney, 2002). k = 1 means someone is unique and can be found by anyone who knows those three facts about them. Build a synthetic population with a made-up health column and measure:

```python
import numpy as np
from airegs import fraction_unique, k_anonymity

rng = np.random.default_rng(0)
rows = [{"zip": f"{rng.integers(10000, 10040):05d}", "age": int(rng.integers(18, 80)),
         "sex": "MF"[rng.integers(0, 2)], "diagnosis": int(rng.integers(0, 5))} for _ in range(3000)]
qi = ["zip", "age", "sex"]
print("raw: k =", k_anonymity(rows, qi), " unique fraction =", round(fraction_unique(rows, qi), 3))

def coarsen(rows, zip_digits, band):
    return [{**r, "zip": r["zip"][:zip_digits], "age": 18 + (r["age"] - 18) // band * band} for r in rows]

for zd, band in ((5, 10), (4, 5), (3, 1), (3, 5)):
    c = coarsen(rows, zd, band)
    print(f"zip prefix {zd}, age band {band:2d}: k = {k_anonymity(c, qi)}  unique fraction = {fraction_unique(c, qi):.3f}")
```

```text
raw: k = 1  unique fraction = 0.543
zip prefix 5, age band 10: k = 1  unique fraction = 0.009
zip prefix 4, age band  5: k = 9  unique fraction = 0.000
zip prefix 3, age band  1: k = 12  unique fraction = 0.000
zip prefix 3, age band  5: k = 48  unique fraction = 0.000
```

Removing names from this table still leaves more than half of the people unique on three innocuous columns; coarsening trades detail for protection, and the unique fraction falls to zero once ZIP codes are shortened and ages grouped. Shortening the ZIP code is what moves k the most here: with 40 ZIP codes sharing the same first three digits, a 3-digit prefix merges them all, so only age and sex are left to tell people apart. k-anonymity has well-known weaknesses: if everyone in a group has the same diagnosis, knowing the group reveals the diagnosis, and it says nothing about linking attacks that use other data. It is a quick audit, not a definition of anonymity under the GDPR, and not a substitute for the guarantee that [differential privacy](../03-privacy-and-federated-learning/README.md) gives.

## Use it

There is no library that decides whether your system complies. What exists is process and documentation, much of which you have built elsewhere in this book:

- A **model card** and **datasheet** ([14.10](../../14-ml-production/10-governance-and-model-lifecycle/README.md)) are the natural core of technical documentation (Art. 11) and of information for deployers (Art. 13).
- **Bias metrics** ([16.2](../02-fairness/README.md)) and **robustness tests** ([16.1](../01-robustness-and-adversarial-examples/README.md)) support the data-governance and accuracy duties (Arts. 10 and 15).
- **Experiment tracking and audit trails** ([14.3](../../14-ml-production/03-experiment-tracking/README.md), if you have followed that chapter) provide logs and traceability.
- Management-system standards such as **ISO/IEC 42001** and the **NIST AI RMF** give a structure for the organisational side; conformity with European harmonised standards, once published, is one route to showing compliance with the Act.

A useful habit: for every product, keep a one-page record of its intended purpose, the tier you decided it falls in, who reached that decision and when, and the date you will re-check it. Intended purpose drives the classification, so changing what a system is used for can change its tier.

## Common mistakes

- **Classifying the model instead of the use.** The tier depends on the system's intended purpose. A sentiment classifier is minimal-risk for product analytics and could be high-risk if it ranks job applicants.
- **Assuming pseudonymised or "anonymised" data is outside the GDPR.** Test re-identification, with k-anonymity as a first look and stronger methods after it.
- **Treating the AI Act as the only law.** The GDPR, product-safety rules, consumer protection, anti-discrimination law and sector rules still apply.
- **Quoting old dates.** The AI Act applies in stages and has already been amended once (Regulation (EU) 2026/1744 moved the high-risk dates). State the date and the source you took it from.
- **Using the exemption as a loophole.** The Art. 6(3) exemption needs a documented assessment and never covers profiling of people.
- **Believing compliance equals safety or fairness.** Regulation sets a floor of process and documentation. Whether your model is fair and robust is decided by the measurements of chapters 16.1 and 16.2.

## Summary

- The EU AI Act (Regulation (EU) 2024/1689) sorts AI systems by use into prohibited, high-risk, transparency-only and minimal-risk, with a separate track for general-purpose AI models; it entered into force on 1 August 2024 and applies in stages from February 2025, with the high-risk dates moved to December 2027 and August 2028 by Regulation (EU) 2026/1744.
- High-risk providers must run risk management, data governance, documentation, logging, human oversight, accuracy and robustness measures, and a quality system; deployers have their own duties.
- Fines are ceilings set as the higher of a fixed sum and a share of worldwide turnover (lower for SMEs under the AI Act): up to 7% or €35 million for prohibited practices.
- The GDPR applies whenever training data is personal data: you need a lawful basis, minimisation, special care for sensitive categories, and safeguards for solely automated significant decisions. Pseudonymised data is still personal data.
- The US relies on existing law plus state measures and voluntary frameworks, the UK on sector regulators, China on targeted rules. This landscape is changing quickly: date-stamp anything you write about it and re-check before relying on it.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Regulation (EU) 2024/1689 of the European Parliament and of the Council of 13 June 2024 laying down harmonised rules on artificial intelligence (Artificial Intelligence Act). Official Journal of the European Union, 12 July 2024. http://data.europa.eu/eli/reg/2024/1689/oj
- Regulation (EU) 2016/679 of the European Parliament and of the Council of 27 April 2016 (General Data Protection Regulation). Official Journal L 119, 4 May 2016. http://data.europa.eu/eli/reg/2016/679/oj
- Regulation (EU) 2026/1744 of the European Parliament and of the Council (Digital Omnibus on AI), amending Regulation (EU) 2024/1689. Official Journal, 24 July 2026; in force 27 July 2026. http://data.europa.eu/eli/reg/2026/1744/oj (status as of November 2026; the dates in this chapter were cross-checked against law-firm summaries: White & Case, "EU AI Omnibus enters into force, amending the AI Act"; Lewis Silkin, 27 July 2026; Cooley, "Digital AI Omnibus delays key deadlines, introduces new rules").
- Directive (EU) 2019/790 on copyright and related rights in the Digital Single Market, Article 4.
- European Data Protection Board (2024). Opinion 28/2024 on certain data protection aspects related to the processing of personal data in the context of AI models.
- Court of Justice of the European Union, Case C-634/21, SCHUFA Holding (Scoring), judgment of 7 December 2023.
- Court of Justice of the European Union, Case C-203/22, *Dun & Bradstreet Austria*, judgment of 27 February 2025 (press release no. 22/25, https://curia.europa.eu/jcms/upload/docs/application/pdf/2025-02/cp250022en.pdf).
- Colorado General Assembly, SB 26-189, Automated Decision-Making Technology (2026). https://leg.colorado.gov/bills/SB26-189 (signing date, 14 May 2026, from Constangy, Brooks, Smith and Prophete, "That was fast! Colorado repeals and replaces 2024 AI law").
- Sweeney, L. (2002). k-anonymity: a model for protecting privacy. International Journal of Uncertainty, Fuzziness and Knowledge-Based Systems 10(5), 557-570.
- NIST (2023). Artificial Intelligence Risk Management Framework (AI RMF 1.0), NIST AI 100-1. https://doi.org/10.6028/NIST.AI.100-1
- NIST (2024). Artificial Intelligence Risk Management Framework: Generative Artificial Intelligence Profile, NIST AI 600-1.
- Executive Order 14365 (11 December 2025), Ensuring a National Policy Framework for Artificial Intelligence. 90 Federal Register 58499 (16 December 2025).
- Executive Order 14110 (30 October 2023), Safe, Secure, and Trustworthy Development and Use of Artificial Intelligence; rescinded January 2025.
- UK Department for Science, Innovation and Technology (2023). A pro-innovation approach to AI regulation (white paper).
- OECD (2019, updated 2024). Recommendation of the Council on Artificial Intelligence.
- Council of Europe (2024). Framework Convention on Artificial Intelligence and Human Rights, Democracy and the Rule of Law.
- ISO/IEC 42001:2023. Information technology, Artificial intelligence, Management system.
- High-Level Expert Group on AI (2019). *Ethics Guidelines for Trustworthy AI*. European Commission, 8 April 2019. https://digital-strategy.ec.europa.eu/en/library/ethics-guidelines-trustworthy-ai
- Treveil, M. et al. (2020). *Introducing MLOps*. O'Reilly. (the ethics guidelines as a basis for AI governance)
