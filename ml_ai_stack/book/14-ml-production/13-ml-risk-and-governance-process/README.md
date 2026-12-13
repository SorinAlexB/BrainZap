# 14.13 ML risk, roles and governance in practice

> Track: **Deep** · Time: ~80 min · Prerequisites: [14.9 MLOps pipelines and CI/CD for models](../09-mlops-pipelines-and-ci-cd/README.md), [14.10 Governance and the model lifecycle](../10-governance-and-model-lifecycle/README.md), [16.2 Fairness](../../16-safety-ethics-law/02-fairness/README.md)
>
> You will be able to: score the risk of a model and map it to a governance tier, choose the measures each tier requires and check a model's evidence against them, write and validate a RACI matrix with separation of duties, state what each role needs from an MLOps system, and compute governance KPIs from an event log.

**Origin.** Risk matrices that multiply a probability by an impact are standard practice in engineering and finance; [Treveil et al. (2020)](#references), chapters 1, 2, 5 and 8, apply them to machine-learning models and add an eight-step template for building a governance process. The RACI matrix (responsible, accountable, consulted, informed) is a project-management tool for assigning ownership. The US supervisory guidance on model risk ([SR 11-7](#references)) and the NIST AI Risk Management Framework ([NIST 2023](#references)) are the two best-known public descriptions of the same organisational problem. [14.10](../10-governance-and-model-lifecycle/README.md) built the mechanisms (registry, approvals, audit chain). This chapter is about the process design that decides how heavy those mechanisms should be for a given model.

## Why this matters

A company with three models can govern them by talking to each other. With three hundred, two failures are common. Either every model goes through the same heavy review, so the team routes around it (a spreadsheet model quietly feeds a pricing decision), or every model goes through almost nothing and the one that decides who gets a loan is treated like a one-off analysis. The remedy is not more bureaucracy but sorting: score the risk, put each model in a tier, attach to each tier the measures it needs, and give every activity exactly one accountable owner. Then measure whether the sorting works, using the same event log that [14.10](../10-governance-and-model-lifecycle/README.md) already keeps.

## Intuition

Think of airport security. A staff-only door and a runway control tower do not get the same checks, and nobody argues that they should. The checks differ because the cost of an error differs. A governance process for models does the same: a short list of questions about a model (who sees its output, whom it decides about, how fast it decays) gives a tier, and the tier decides the paperwork, the tests and the number of signatures.

```mermaid
flowchart LR
    A[Risk register: probability x impact per risk kind] --> T[Tier: light, standard, strict]
    B[Use-case questions] --> T
    T --> P[Policy matrix: measures per tier]
    P --> E[Evidence check on the model record]
    R[RACI: one accountable owner per activity] --> E
    E --> K[Governance KPIs from the event log]
    K -->|refine weights, thresholds, measures| T
```

## The idea, precisely

### Words, kept short

The vocabulary of this field is loose, and [Treveil et al. (2020)](#references) separate a few terms that are often mixed up.

| Term | Meaning here |
| --- | --- |
| MLOps | Standardising and automating the whole lifecycle of ML models (data, training, deployment, monitoring) so many models can run safely and repeatably |
| ModelOps | The same for any kind of decision model, including rule sets and optimisation models, not only learned ones |
| AIOps | Applying ML to IT operations (for example grouping alerts or predicting outages). A different topic that shares three letters |
| DataOps | Practices for the quality, metadata and delivery of data, so that data is ready for business use |
| Operationalization | Getting a model into production and measuring it against its business goal. MLOps adds keeping it there |

Why is this harder than DevOps? In ordinary software the artifact is code, and it changes when people change it. A model is code plus data, and the data keeps changing on its own schedule, so a model that nobody touched can still stop working. Beyond that the book names organisational reasons that bite as the number of models grows: dependencies shift (an upstream table changes meaning), business, data science and IT lack a shared language, data scientists are not trained as software engineers, and staff turn over, so someone must maintain a model they did not build.

### A risk register

The book asks for an assessment of four kinds of risk for each model:

| Kind | Question |
| --- | --- |
| `unavailable` | What happens if the model is down for a period? |
| `bad_prediction` | What happens if one prediction is wrong? |
| `decay` | What happens if accuracy or fairness slowly degrades? |
| `skills_loss` | What happens if nobody left knows how to maintain it? |

Score each on **probability** (1 to 5) and **impact** (1 to 5). The **severity** is their product, from 1 to 25, and the worst kind sets the model's tier. The assessment is done at the start of a project and repeated, because models get used in ways nobody planned.

The book also lists where model risk comes from, a useful checklist when you fill in the register: bugs in design, training or data preparation; bugs in the runtime or in conversion; poor training data; production data that differs from training data; ordinary error rates whose failures cost more than expected; misuse or misreading of outputs; adversarial attacks ([16.1](../../16-safety-ethics-law/01-robustness-and-adversarial-examples/README.md)); legal exposure; reputational damage. Three things amplify the probability or the size of a loss: broad use, a fast-changing environment, and interaction with other models. The code adds a simple convention of its own (not from the book): each active amplifier raises the impact score by one, capped at 5.

### Classify the use case, then choose measures

The register scores a particular model. The template's Step 1 asks questions that classify a *kind* of use: Is it regulated? Who consumes the result (yourself, colleagues, the public)? Does it decide things about people? Is it real time around the clock, scheduled or ad hoc? How long do the model and the effects of its decisions last? How fast will its quality decay? How much explanation does it need? Step 4 then crosses the resulting classes with a list of governance considerations (reproducibility, documentation, human sign-off, pre-production verification, explainability, bias and harm testing, deployment mode, monitoring, data compliance) and writes down, in each cell, the measure required. The result is a **policy matrix**. Step 5 attaches each measure to a step of the delivery process and to the team that owns it.

The book is explicit about the tension in this design: lighter measures for low-risk work, or the heavy process gets bypassed (a point [14.10](../10-governance-and-model-lifecycle/README.md) also makes).

### Roles and RACI

A role is useful to a platform designer only when it comes with a lifecycle job and a requirement. The code keeps both in `ROLES`. Step 3 below prints them. In outline: the subject matter expert needs model performance in business terms and a channel to flag results that look wrong; the data scientist needs a single view of every deployed and tested model and a way into any model's pipeline whoever built it; the data engineer needs the detail of the pipelines; the software engineer needs versioning and automatic tests; DevOps needs deployment that plugs into existing CI/CD; the model risk manager needs reports on every model that is or ever was in production, with lineage; the ML architect needs a fleet-wide view of resources.

A **RACI** matrix maps each activity to the roles: **R**esponsible (does the work), **A**ccountable (answers for the result; exactly one per activity), **C**onsulted, **I**nformed. A cell may combine letters, such as `AR`. Three rules make a matrix checkable by a program: exactly one A per activity, at least one R, and **separation of duties**: whoever is accountable or responsible for validating or approving a model must not be responsible for building it ([14.10](../10-governance-and-model-lifecycle/README.md)). The book also distinguishes strategic (set the vision), tactical (implement and enforce it) and operational (execute daily) levels of responsibility, and advises building on existing governance structures with a senior sponsor instead of inventing new ones.

### Responsible AI as intentionality and accountability

The book frames responsible AI with two words. **Intentionality** is making sure models are designed and behave in line with the organisation's purpose: assessing data and bias, keeping people in the loop, and checking that the model does what it was meant to ([16.2](../../16-safety-ethics-law/02-fairness/README.md) covers the measurement). **Accountability** is knowing who answers for a model's outcomes. Two practical consequences follow. First, **no shadow IT**: every model that influences a decision must be in a central inventory, because a model nobody registered cannot be governed. Second, automating a decision moves accountability **up** the hierarchy: when a clerk used to decide, the clerk answered for it; when a model decides, the manager who owns the process answers for every outcome it produces.

Template Step 2 turns the ethical stance into a short list of questions that the organisation answers once and the process then enforces: which aspects of well-being matter (equality, privacy, dignity, employment, democracy), whether effects on human psychology such as manipulation count, whether market or financial impact needs a position, how transparent decisions must be, and how much accountability for AI-driven mistakes the organisation accepts. A responsible stance seldom costs nothing in the short run, so it is a choice that needs an owner.

**Who decides what governance is needed?** Regulation sets a floor (finance and health have long-standing rules, and [16.6](../../16-safety-ethics-law/06-ai-regulation/README.md) covers the new AI-specific ones). The book argues that public opinion moves faster than regulation: a harmful or unfair model can cost trust well before any rule exists, so an organisation often has to govern beyond what law demands.

## Build it

All code is in [`src/ml_governance.py`](src/ml_governance.py), with hand-made data in [`src/ml_governance_demo.py`](src/ml_governance_demo.py).

### Step 1: a risk register for three invented use cases

```python
from ml_governance import RISK_KINDS, RiskRegister, amplified

reg = RiskRegister()
scores = {                       # kind: (probability, impact)
    "meal-mix what-if": {"unavailable": (3, 1), "bad_prediction": (3, 2), "decay": (2, 1), "skills_loss": (2, 1)},
    "public price model": {"unavailable": (2, 4), "bad_prediction": (3, 4), "decay": (4, 4), "skills_loss": (2, 3)},
    "clinic triage score": {"unavailable": (2, 5), "bad_prediction": (3, 5), "decay": (3, 4), "skills_loss": (2, 3)},
}
for model, kinds in scores.items():
    for kind, (p, i) in kinds.items():
        reg.add(model, kind, p, i)

print(f"{'model':<20}" + "".join(f"{k:>16}" for k in RISK_KINDS) + f"{'worst':>7}  tier")
for model in scores:
    row = "".join(f"{reg.severity(model, k):>16}" for k in RISK_KINDS)
    print(f"{model:<20}{row}{reg.severity(model):>7}  {reg.tier(model)}")

# the price model is used everywhere, the world moves fast, and it feeds two other models
print("decay impact after 3 amplifiers:", amplified(4, 3), "-> severity", 4 * amplified(4, 3))
```

Expected output:

```text
model                    unavailable  bad_prediction           decay     skills_loss  worst  tier
meal-mix what-if                   3               6               2               2      6  light
public price model                 8              12              16               6     16  strict
clinic triage score               10              15              12               6     15  strict
decay impact after 3 amplifiers: 5 -> severity 20
```

The meal-mix what-if tool is light: re-running tomorrow is cheap. The price model's worst risk is decay: a slowly worsening model nobody notices. Impact scores need a shared scale (for example, 1 means a nuisance fixed by re-running, 3 a financial loss that needs a manager, 5 harm to a person or a regulatory finding), or two people will score the same risk differently. The thresholds 6 and 14 are conventions of this chapter; an organisation should set its own and review them.

### Step 2: classify the use case and read off the measures

```python
from ml_governance import classify, required_measures
from ml_governance_demo import USE_CASES

for uc in USE_CASES:
    tier, score = classify(uc)
    print(f"{uc.name:<20} score {score}  tier {tier}")

print()
for consideration, measure in required_measures("standard"):
    print(f"{consideration:<28} {measure}")
```

Expected output:

```text
meal-mix what-if     score 0  tier light
public price model   score 6  tier strict
clinic triage score  score 8  tier strict

reproducibility              record the data digest, seed and code commit; retraining must be possible
documentation                a full card, generated from the evaluation
sign-off                     one independent approver
pre-production verification  automated tests in a production-like environment
explainability               feature importance reported to the business owner
bias and harm testing        automated metrics on the main subgroups
deployment mode              a managed service with a rollback path
monitoring                   weekly drift report and a named person who reads it
data quality and compliance  automated data checks and a documented data source
```

The classifier and the register are two views of the same question and should roughly agree; where they disagree (a model with a low severity but a regulated audience), take the stricter tier. Now the evidence check. A model record has the shape of a [14.10](../10-governance-and-model-lifecycle/README.md) registry record, with approvals and checks added. A light internal tool passes with little evidence. The public price model, in the strict tier, does not until fairness and load tests are attached.

```python
from ml_governance import check_evidence

light_record = {"author": "alice", "lineage": {"data_digest": "9f2c", "seed": 0}, "metrics": {"mae": 4.1},
                "card": {"purpose": "one-off what-if"}, "checks": {}, "approvals": ["bob"]}
print("light model, light tier:", check_evidence(light_record, "light") or "complete")

price = {"author": "dan", "lineage": {"data_digest": "17ab", "seed": 1}, "metrics": {"mape": 0.07},
         "card": {"purpose": "public prices"}, "approvals": ["bob", "carol"],
         "checks": {c: {"passed": True} for c in ("independent_validation", "explanation_review",
                                                  "monitoring_plan", "data_review")}}
print("public price model, strict tier, first try:")
for problem in check_evidence(price, "strict"):
    print("  missing -", problem)

price["checks"]["fairness_review"] = {"passed": True}
price["checks"]["load_test"] = {"passed": False}
print("after attaching a fairness review and a failed load test:")
for problem in check_evidence(price, "strict"):
    print("  missing -", problem)
price["checks"]["load_test"]["passed"] = True
print("after the load test passes:", check_evidence(price, "strict") or "complete")
```

Expected output:

```text
light model, light tier: complete
public price model, strict tier, first try:
  missing - bias and harm testing: check fairness_review not passed
  missing - deployment mode: check load_test not passed
after attaching a fairness review and a failed load test:
  missing - deployment mode: check load_test not passed
after the load test passes: complete
```

Only the measures that a program can check are checked. Explainability for the standard tier, for example, is a judgement that a reviewer makes; the policy lists it, and the evidence check stays silent about it. Pretending that everything is machine-checkable is how a checklist turns into theatre.

### Step 3: roles, RACI and separation of duties

```python
from ml_governance import ROLES, validate_raci
from ml_governance_demo import RACI_OK

for role, (job, needs) in list(ROLES.items())[:3]:
    print(f"{role}\n   job:   {job}\n   needs: {needs}")

print("\nvalid matrix:", validate_raci(RACI_OK) or "no problems")

import copy
broken = copy.deepcopy(RACI_OK)
broken["deploy"]["software_engineer"] = "AR"                                   # two accountable owners
broken["validate the model"] = {"data_scientist": "AR", "risk_manager": "C"}   # the builder validates
broken["retire the model"] = {"ml_architect": "A", "sme": "C"}                 # nobody does the work
print("\nbroken matrix:")
for p in validate_raci(broken):
    print("  -", p)
```

Expected output:

```text
sme
   job:   poses the business question and judges results in business terms
   needs: model performance in business terms; a channel to flag results that look wrong
data_scientist
   job:   builds and tests models that answer the question
   needs: one place showing every deployed and tested model; drill-down into any model's pipeline, whoever built it; automatic packaging
data_engineer
   job:   keeps the data flowing and the pipelines healthy
   needs: performance of all deployed models; the full detail of each data pipeline

valid matrix: no problems

broken matrix:
  - deploy: needs exactly one A, found 2
  - retire the model: nobody is R
  - validate the model: data_scientist also builds the model (separation of duties)
```

Each rule catches a different failure: two accountable owners means each can assume the other will act; no responsible role means a step that nobody performs; a builder who validates their own model is the review-as-theatre problem of [14.10](../10-governance-and-model-lifecycle/README.md), moved from a registry rule to an organisation chart. A RACI matrix is a first draft: the book expects it to be revised once the process is mapped.

### Step 4: governance KPIs from the event log

Governance that is not measured decays into a form-filling habit. The functions below take an event log with the field layout of the [14.10](../10-governance-and-model-lifecycle/README.md) audit log and an inventory of models, and compute five numbers. The data is hand-made: eleven events and five models.

```python
from ml_governance import (bypassed, card_currency, first_pass_rate, median_days_to_approval,
                           monitored_share, overdue_reviews)
from ml_governance_demo import demo_inventory, demo_log

log, inventory = demo_log(), demo_inventory()
today = 120      # days since the log started
print(f"models with a card for their current version : {card_currency(inventory):.0%}")
print(f"first-pass approval rate                      : {first_pass_rate(log):.0%}")
print(f"median days from request to approval          : {median_days_to_approval(log)}")
print(f"production models with live monitoring        : {monitored_share(inventory):.0%}")
print(f"production reviews overdue                    : {overdue_reviews(inventory, today)}")
print(f"production models with no approval in the log : {bypassed(inventory, log)}")
```

Expected output:

```text
models with a card for their current version : 60%
first-pass approval rate                      : 60%
median days from request to approval          : 2.5
production models with live monitoring        : 50%
production reviews overdue                    : ['churn', 'triage']
production models with no approval in the log : ['forecast:1']
```

Read the numbers as questions. A first-pass rate of 60% says that two in five attempts at a transition were refused, denied or rejected the first time; is the checklist unclear, or is the work being submitted unprepared? The last line is the most important one: `forecast:1` is serving in production and no transition in the log put it there. Someone deployed it around the process, which is exactly the shadow IT the inventory exists to expose. A KPI that counts bypass catches what a KPI about the approvals themselves cannot.

Template step 7 is engagement: governance is adopted only if people understand why it exists and what each of them must do, so build the training with the teams, and let their experience shape the details. Template step 8 is monitoring and refinement: pick KPIs that measure both whether the process is followed (the numbers above) and whether its goals are met (fewer incidents, shorter recovery), automate their computation, and let teams own the metrics in their area. The book suggests light gamification: publish the KPIs, perhaps recognise teams whose work passes the first time. It also warns that excessive competition demotivates, and adds the elements slowly. A ranking that rewards a high first-pass rate can also reward submitting less, so pair every incentive with a check on what it might distort.

## Use it

Keep the policy as data, not code, so that the risk and compliance people can read and change it without touching Python. PyYAML (already in the requirements) round-trips the matrix; the same file could be checked in next to the code and reviewed like any other change.

```python
import yaml
import pandas as pd
from ml_governance import POLICY

text = yaml.safe_dump({t: {c: {"measure": m[0], "needs": list(m[1]) if m[1] else None} for c, m in cells.items()}
                       for t, cells in POLICY.items()}, sort_keys=False)
loaded = yaml.safe_load(text)
print(text.splitlines()[:5])
same = all(loaded[t][c]["measure"] == POLICY[t][c][0] for t in POLICY for c in POLICY[t])
print("round trip keeps every measure:", same)

table = pd.DataFrame({t: {c: m[1] is not None for c, m in cells.items()} for t, cells in POLICY.items()})
print(table.sum().to_dict(), "machine-checked measures per tier")
```

Expected output:

```text
['light:', '  reproducibility:', '    measure: record the data digest and the seed', '    needs:', '    - lineage']
round trip keeps every measure: True
{'light': 4, 'standard': 6, 'strict': 9} machine-checked measures per tier
```

Real tools help with the bookkeeping, not the design. A model registry (see [14.2](../02-data-and-model-versioning/README.md)) stores versions, stages and tags; a workflow or governance product tracks sign-offs and forms; neither decides which tier a model is in or whether your RACI has two accountable owners. The book's Step 6 asks for one system that centralises process definitions per class of use case, tracks gates and sign-offs, links artifacts and metrics, and gives one list of all models. In this chapter's terms that system is [14.10](../10-governance-and-model-lifecycle/README.md)'s registry plus the evidence check above, wired to your ticketing and CI tools.

## Common mistakes

- **One process for everything.** A heavy review for a throw-away analysis teaches people to avoid the process; a light one for a public decision model leaves a hole. Tier the process and keep the lightest tier genuinely light.
- **Scoring probability and impact without a scale.** "4" means different things to different people. Fix the scale with examples, and score together the first few times.
- **Two accountable owners, or none.** Shared accountability is no accountability. Validate the matrix with a program and run the check whenever the team changes.
- **Governing only the models you know about.** An inventory that depends on people volunteering their models misses the ones that matter most. Compare what runs in production with what the log approved (the `bypassed` KPI).
- **Treating the register as a one-time form.** Probabilities change as data drifts and usage broadens. Reassess on a schedule and after every incident.
- **Metrics that reward the wrong thing.** A first-pass approval rate can be raised by submitting only trivial changes. Look at KPIs together, and ask what behaviour each one encourages.

## Summary

- MLOps standardises and automates the model lifecycle; ModelOps covers any decision model; AIOps is ML for IT operations; DataOps is about data quality and metadata. A model is code plus changing data, so it can fail without anyone touching it.
- Score four risk kinds (unavailable, bad prediction, decay, loss of skills) by probability times impact; the worst severity sets the tier. Broad use, a fast-changing world and interacting models amplify risk.
- A policy matrix crosses tiers with considerations and names the measure in each cell; an evidence check reports what is missing for the tier and leaves human judgements to humans.
- A RACI matrix needs exactly one accountable owner and at least one responsible role per activity, and the people who validate or approve must not be the ones who build.
- Responsible AI means intentionality (models do what the organisation intends) and accountability (a named owner); automating a decision moves accountability up; keep one inventory of every model.
- Measure the process with KPIs from the event log (card currency, first-pass rate, time to approval, monitoring coverage, overdue reviews, and models that bypassed approval) and refine the tiers and measures from what they show.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Treveil, M., and the Dataiku Team (2020). *Introducing MLOps: How to Scale Machine Learning in the Enterprise*. O'Reilly. Chapters 1 (risk, responsible AI, terms), 2 (people of MLOps), 5 (the origins of model risk) and 8 (model governance and its eight-step template).
- Board of Governors of the Federal Reserve System (2011). SR 11-7: Supervisory guidance on model risk management (issued jointly with OCC Bulletin 2011-12).
- NIST (2023). Artificial Intelligence Risk Management Framework (AI RMF 1.0), NIST AI 100-1. https://doi.org/10.6028/NIST.AI.100-1
- Raji, I. D., Smart, A., White, R. N., et al. (2020). Closing the AI accountability gap: defining an end-to-end framework for internal algorithmic auditing. *FAT\* 2020*. https://arxiv.org/abs/2001.00973
