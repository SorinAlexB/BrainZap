# 14.10 Governance and the model lifecycle

> Track: **Deep** · Time: ~95 min · Prerequisites: [14.2 Data and model versioning](../02-data-and-model-versioning/README.md), [14.8 Monitoring and drift](../08-monitoring-and-drift/README.md), [14.9 MLOps pipelines and CI/CD for models](../09-mlops-pipelines-and-ci-cd/README.md)
>
> You will be able to: write and machine-check a model card, run a model registry where promotion needs gates, separate duties and recorded approvals, keep a tamper-evident audit log, trace which models a dataset fed, and retire a model without breaking its consumers.

**Origin.** Model cards, short documents reporting a model's intended use, evaluation by group and limitations, were proposed by [Mitchell et al. (2019)](#references); datasheets for datasets, modelled on the data sheets that accompany electronic components, by [Gebru et al. (2021)](#references). Governance of models as a discipline is older than machine learning: in banking, US supervisory guidance on model risk management dates from 2011 ([Federal Reserve SR 11-7](#references); the Federal Reserve's letter, adopted by the OCC as Bulletin 2011-12). It applies to supervised US banking organisations and covers model development, implementation, use, validation and governance, including "effective challenge" by independent reviewers. In drug development, good-practice rules (GxP) demand traceability, accountability and data integrity ([Treveil et al. 2020](#references), chapter 8). [Raji et al. (2020)](#references) described an internal audit process for AI systems that spans the whole development lifecycle.

## Why this matters

A bank's model denies a loan. A regulator, a customer or your own lawyer asks: which model version made that decision, who approved it, on what evidence, trained on which data, and was that data allowed to be used? If the answer is "somebody pushed a file", you have a problem that no accuracy number fixes. Governance is the set of controls that make those questions answerable: documentation that travels with the model, approvals that cannot be skipped or forged, a record that cannot be quietly edited, and a clean way to stop using a model. [Treveil et al. (2020)](#references) frame it as matching the amount of control to the risk: a model that a few analysts use internally needs less than one that decides things about the public, and the dimensions to weigh are the audience, the lifetime of the model and its outcomes, and the impact of the outcomes.

## Intuition

Treat a model version like a release of safety-relevant software. It goes through stages. Moving between stages is a *request* that needs evidence (documentation complete, metrics above a bar, reviews passed) and *approvals* by people who did not build it. Every step, including the refusals, is written to a log that is hard to alter after the fact.

```mermaid
stateDiagram-v2
    [*] --> registered: register (developer)
    registered --> staging: gates + 1 reviewer
    staging --> production: checks passed + 2 approvers
    production --> archived: superseded by a newer version
    archived --> production: rollback (emergency path: 1 approver)
    archived --> deprecated: retirement date and replacement announced
    deprecated --> retired: date passed, no consumers left
    registered --> retired
    staging --> archived
    retired --> [*]
```

Four things make this more than bureaucracy:

| Control | Question it answers | Mechanism in this chapter |
| --- | --- | --- |
| Documentation | What is this model for, how was it tested, where does it fail? | Model card with required sections, checked against the registry's numbers |
| Lineage | What code and data produced it, and what else used that data? | Lineage record per version; query by dataset digest |
| Approval | Who allowed it into production, on what evidence? | Gates, required checks, distinct approvers, no self-approval |
| Audit | Can anyone prove what happened and that the record was not edited? | Hash-chained log, anchored head hash |

## The idea, precisely

### Model cards and datasheets

A model card has a fixed set of sections ([Mitchell et al. 2019](#references)): model details (owner, version, type, licence, contact); intended use, including what is out of scope; relevant factors (groups, environments); metrics and decision thresholds; evaluation data; training data; quantitative analyses, overall and disaggregated by group; ethical considerations; and caveats and recommendations. A datasheet for a dataset ([Gebru et al. 2021](#references)) asks the matching questions of the data: why it was created, what it contains, how it was collected and labelled, recommended and discouraged uses, maintenance. Two rules make cards useful instead of decorative:

1. **Machine-check the structure.** A card with an empty "out of scope" field should not pass review.
2. **Never type numbers into a card by hand.** Generate the quantitative section from the evaluation output and check that it equals the metrics recorded in the registry; otherwise the card and the model drift apart.

### Lineage and impact analysis

The lineage of a version is the code commit, the data digest ([14.2](../02-data-and-model-versioning/README.md)), the parameters, the seed and, if it was fine-tuned or distilled from another version, that parent. Lineage answers the backward question (what made this model) and, indexed by data digest, the forward one: *if this dataset must be withdrawn (a consent was revoked, a licence expired, a labelling error was found), which models are affected?*

### Approvals: gates, separation of duties, emergencies

A transition has **preconditions on the model version** (the card is valid, metrics meet the gates, required checks such as a fairness review and a security scan have passed, nothing still depends on it before retirement) and **conditions on the people** (holding the right role, being different people from the author and requester, and being different from each other). Separation of duties is the same idea as the four-eyes principle in finance: nobody can both build a model and wave it into production. Rollbacks are the exception: when a production model misbehaves, waiting for two approvals is itself a risk, so a narrow emergency path (only a rollback to a previously approved version, one approver, a stated reason) is allowed and is flagged in the log so it can be reviewed afterwards.

### A tamper-evident audit log

Give each log entry the hash of the previous entry, and compute its own hash over its content:

```text
entry_i.hash = SHA-256( canonical_json( entry_i without hash, including entry_i.prev ) )
entry_i.prev = entry_{i-1}.hash          (entry_1.prev = 64 zeros)
```

An edited entry fails its own hash check, and recomputing that hash breaks the next entry's `prev`; deleting or reordering entries breaks the sequence. Verification is one pass over the log. The limit is important: whoever can rewrite the whole file can recompute every hash, and a truncated log is still a valid chain. The protection is to store the **head hash** (the last entry's hash) somewhere the log's writers cannot change, such as another system, a signed message or a ticket, and to compare against it during audits. Hash chaining of records goes back to linked timestamping ([Haber and Stornetta 1991](#references)); Merkle's hash trees ([Merkle 1987](#references)) are the tree-shaped relative that makes verifying large batches efficient. Version-control systems and blockchains use the same hash-linked blocks, here without any consensus machinery.

### Retirement

Models do not stop on their own. A responsible retirement has stages: announce a date and a replacement; stop accepting new consumers (deprecation); move existing consumers; verify nothing depends on it; switch it off; keep the record (artifact digest, card, lineage, audit entries) for as long as the retention policy or regulation requires, since you may have to explain a past decision. The registry enforces the order: no retirement while consumers remain and not before the announced date.

### What regulation asks for (as of 2026, in outline)

Rules differ by industry and country and change often, so treat this as orientation, not legal advice. Finance expects a model inventory, risk governance, lifecycle controls and effective challenge by independent reviewers (SR 11-7 above; [Treveil et al. 2020](#references), chapter 8, discuss it for ML). Regulated drug and device development expects traceability and data integrity. Data protection law such as the EU's GDPR (applicable since May 2018) restricts how personal data may be processed, which is why the dataset-to-model index above matters. The EU's AI Act (Regulation (EU) 2024/1689) entered into force in 2024 with obligations applying in stages; see [16.6 AI regulation](../../16-safety-ethics-law/06-ai-regulation/README.md), and check the current status of any rule before relying on it. Management-system standards such as ISO/IEC 42001 and the NIST AI Risk Management Framework describe organisational processes of the kind built here.

## Build it

The code is in [`src/modelcard_tools.py`](src/modelcard_tools.py) (cards), [`src/audit_chain.py`](src/audit_chain.py) (audit log), [`src/governed_registry.py`](src/governed_registry.py) (registry, policy, workflow), plus two helpers: [`src/governance_demo_data.py`](src/governance_demo_data.py) trains the demo model and its evaluation, and [`src/governance_flow.py`](src/governance_flow.py) wires up users and calls. The demo model is a logistic regression on scikit-learn's breast cancer dataset, and the "groups" are tumour-size buckets standing in for the real sensitive or business-relevant slices of a real model. It is a demonstration of process, not a medical model. [14.2](../02-data-and-model-versioning/README.md) built a minimal registry with stages; this one adds roles, approvals, policy gates, an audit chain and retirement.

### Step 1: a model card that checks itself

```python
from governance_demo_data import data, data_digest, evaluate, make_card, train_model
from modelcard_tools import card_matches_metrics, render_card, validate_card

Xtr, Xte, ytr, yte = data()
digest = data_digest(Xtr, ytr)
ev1 = evaluate(train_model(C=1.0))
print("training data digest:", digest)
print("overall:", ev1["overall"])
for g, m in ev1["by_group"].items():
    print(f"  {g}: {m}")

card = make_card("cancer-clf", 1, "alice", ev1, digest, C=1.0)
print("\nproblems in the card:", validate_card(card))
print("\n".join(render_card(card).splitlines()[:9]))
```

Expected output:

```text
training data digest: 7acb5ec729995cb8
overall: {'accuracy': 0.9591, 'recall_malignant': 0.9531, 'worst_group_recall_malignant': 0.8333}
  mean_radius_below_median: {'n': 78, 'n_malignant': 6, 'accuracy': 0.9872, 'recall_benign': 1.0, 'recall_malignant': 0.8333}
  mean_radius_above_median: {'n': 93, 'n_malignant': 58, 'accuracy': 0.9355, 'recall_benign': 0.8857, 'recall_malignant': 0.9655}

problems in the card: []
# Model card: cancer-clf v1

## Model details
- **name**: cancer-clf
- **version**: 1
- **owner**: alice
- **date**: 2026-03-02
- **model_type**: standardised logistic regression, C=1.0
- **license**: internal use only
```

Note the group with 6 malignant cases: its recall of 0.8333 is 5 out of 6, so one more mistake moves it by 17 points. A gate on a group metric needs enough examples per group to mean anything; a card should show the counts, and the demo does.

Now break the card: remove one section, empty one field, and change a number by hand.

```python
import copy

broken = copy.deepcopy(card)
del broken["ethical_considerations"]
broken["intended_use"]["out_of_scope"] = []
broken["quantitative_analyses"]["overall"]["accuracy"] = 0.99      # typed by hand
print("structure problems:", validate_card(broken))
print("number problems   :", card_matches_metrics(broken, ev1["overall"]))
```

Expected output:

```text
structure problems: ['empty field: intended_use.out_of_scope', 'missing section: ethical_considerations']
number problems   : ['metric accuracy: card says 0.99, registry says 0.9591']
```

### Step 2: a hash-chained audit log

```python
from audit_chain import AuditLog
from governance_flow import Clock

log = AuditLog(clock=Clock())       # a fake clock keeps the printed hashes stable; real logs use time.time
for i, (actor, action) in enumerate([("alice", "register"), ("bob", "approve"), ("carol", "approve"), ("system", "transition")]):
    log.append(actor, action, "model:1", step=i)
print("intact:", log.verify() is None)
print("entry 2 prev -> hash:", log.entries[1]["prev"][:12], "->", log.entries[1]["hash"][:12])
anchor = log.head                                  # store this somewhere the log's writers cannot edit
print("head hash (the anchor):", anchor[:16], "...")

log.entries[1]["actor"] = "mallory"                # edit history
print("after editing entry 2, first bad entry:", log.verify())
log.entries[1]["actor"] = "bob"                    # undo
print("restored, intact:", log.verify() is None)

removed = log.entries.pop()                        # delete the last entry: still a valid chain
print("after deleting the last entry, plain verify passes:", log.verify() is None,
      "| verify against the anchor:", "caught" if log.verify(expected_head=anchor) is not None else "missed")
```

Expected output:

```text
intact: True
entry 2 prev -> hash: 54307f280196 -> 80c232a0c74e
head hash (the anchor): bf833698675dd58f ...
after editing entry 2, first bad entry: 2
restored, intact: True
after deleting the last entry, plain verify passes: True | verify against the anchor: caught
```

Plain verification cannot see a deleted tail. The anchored head hash does. That is why the log's head belongs in a place with different write access.

### Step 3: the registry lifecycle

Set up users and roles (`alice` and `dan` are developers; `rita` a reviewer; `bob`, `carol` approvers; `erin` holds both the developer and approver roles, which the separation-of-duties rule must handle) and a policy: accuracy of at least 0.95 and worst-group malignant recall of at least 0.8 to enter staging, one reviewer for staging, passed fairness and security checks and two distinct approvers for production. The helper `attempt` prints either the result or the reasons a call was refused.

```python
from governance_flow import MODEL, make_registry, promote, register_version, to_production
from governed_registry import PolicyError

reg = make_registry(today="2026-03-10")

def attempt(label, fn, *args, **kw):
    try:
        out = fn(*args, **kw)
        print(f"ok      {label}" + (f" -> {out}" if out is not None else ""))
        return out
    except PolicyError as e:
        print(f"DENIED  {label}: {e}")

attempt("bob (approver) registers a model", register_version, reg, digest, ev1, actor="bob")
v1 = register_version(reg, digest, ev1)
print("alice registered version", v1)
attempt("alice asks for production directly", reg.request, MODEL, v1, "production", "alice", "skip staging")
attempt("staging: alice requests, rita approves", promote, reg, v1, "staging", "alice", ["rita"])
attempt("alice asks for production, no checks yet", reg.request, MODEL, v1, "production", "alice", "go live")
for check in ("fairness_review", "security_scan"):
    reg.record_check(MODEL, v1, "rita", check, True, "reviewed, no blocking findings")
rid = reg.request(MODEL, v1, "production", "alice", "go live")
attempt("alice approves her own request", reg.approve, rid, "alice")
attempt("bob approves", reg.approve, rid, "bob")
attempt("bob approves again", reg.approve, rid, "bob")
attempt("carol approves", reg.approve, rid, "carol")
print("production version:", reg.production(MODEL)["version"])
```

Expected output:

```text
DENIED  bob (approver) registers a model: bob lacks role developer
alice registered version 1
DENIED  alice asks for production directly: transition registered -> production is not allowed
ok      staging: alice requests, rita approves -> applied
DENIED  alice asks for production, no checks yet: required check not passed: fairness_review; required check not passed: security_scan
DENIED  alice approves her own request: alice lacks role approver; the author cannot approve their own model; the requester cannot approve their own request
ok      bob approves -> open
DENIED  bob approves again: bob already approved
ok      carol approves -> applied
production version: 1
```

Every refusal names every reason it found, so the person can fix them all in one go. Now two more versions. Version 2 is a badly regularised model (C = 0.0005) that fails the gates; version 3 is an update that passes.

```python
ev_bad = evaluate(train_model(C=0.0005))
ev3 = evaluate(train_model(C=100.0))
v2 = register_version(reg, digest, ev_bad, C=0.0005, actor="dan")
attempt("dan requests staging for the weak model", reg.request, MODEL, v2, "staging", "dan", "try it")
v3 = register_version(reg, digest, ev3, C=100.0, actor="dan", parent=v1)
attempt("v3 to production", to_production, reg, v3)
print("stages:", {r["version"]: r["stage"] for r in reg.models[MODEL]})
print("lineage of v3:", reg.lineage_chain(MODEL, v3))
```

Expected output:

```text
DENIED  dan requests staging for the weak model: gate failed: accuracy = 0.8304 is not >= 0.95; gate failed: worst_group_recall_malignant = 0.1667 is not >= 0.8
ok      v3 to production -> applied
stages: {1: 'archived', 2: 'registered', 3: 'production'}
lineage of v3: [3, 1]
```

Promoting v3 moved v1 to `archived` automatically: there is at most one production version. Suppose v3 misbehaves in production. The emergency path rolls back to v1 with a single approval, and the reason and the emergency flag go into the log.

```python
rid = reg.request(MODEL, v1, "production", "alice", "v3 predictions drifting on live traffic", emergency=True)
print("rollback:", reg.approve(rid, "bob"))
print("stages:", {r["version"]: r["stage"] for r in reg.models[MODEL]})
emergencies = [e for e in reg.audit.query(action="transition") if e["details"]["emergency"]]
print("emergency transitions in the audit log:", [(e["subject"], e["details"]["approvals"]) for e in emergencies])
```

Expected output:

```text
rollback: applied
stages: {1: 'production', 2: 'registered', 3: 'archived'}
emergency transitions in the audit log: [('cancer-clf:1', ['bob'])]
```

### Step 4: deprecate and retire

After the rollback, version 3 is archived, and suppose an application still uses it. To retire a version we first announce a date and a replacement, deprecate it, wait for consumers to move, and then retire it. The registry checks each condition.

```python
reg.add_consumer(MODEL, v3, "triage-app", "alice")           # v3 is archived but still has a consumer
attempt("retire v3 immediately", reg.request, MODEL, v3, "retired", "alice", "cleanup")
attempt("deprecate v3 without an announcement", reg.request, MODEL, v3, "deprecated", "alice", "old")
attempt("alice announces a retirement date", reg.set_retire_after, MODEL, v3, "alice", "2026-04-01", v1)
reg.set_retire_after(MODEL, v3, "bob", "2026-04-01", replacement=v1)
attempt("deprecate v3", promote, reg, v3, "deprecated", "alice", ["bob"], "superseded by v1")
attempt("a new app tries to use v3", reg.add_consumer, MODEL, v3, "new-app", "alice")
print("v3 can still be served by existing consumers:", reg.can_serve(MODEL, v3))
attempt("retire v3, consumer still attached", reg.request, MODEL, v3, "retired", "alice", "date passed")
reg.remove_consumer(MODEL, v3, "triage-app", "alice")
attempt("retire v3 before the date", reg.request, MODEL, v3, "retired", "alice", "early")
reg.today = lambda: "2026-04-02"                              # time passes
attempt("retire v3 after the date", promote, reg, v3, "retired", "alice", ["carol"], "retirement date passed")
print("v3 stage:", reg.get(MODEL, v3)["stage"], "| can serve:", reg.can_serve(MODEL, v3))
attempt("revive v3", reg.request, MODEL, v3, "production", "alice", "oops")
```

Expected output:

```text
DENIED  retire v3 immediately: still used by ['triage-app']
DENIED  deprecate v3 without an announcement: announce a retirement date and replacement first
DENIED  alice announces a retirement date: alice lacks role approver
ok      deprecate v3 -> applied
DENIED  a new app tries to use v3: no new consumers in stage deprecated
v3 can still be served by existing consumers: True
DENIED  retire v3, consumer still attached: still used by ['triage-app']; retirement date 2026-04-01 has not arrived
DENIED  retire v3 before the date: retirement date 2026-04-01 has not arrived
ok      retire v3 after the date -> applied
v3 stage: retired | can serve: False
DENIED  revive v3: transition retired -> production is not allowed
```

The retired version stays in the registry with its card, lineage and audit entries. Retirement ends serving, not accountability.

### Step 5: which models used this data?

A dataset is recalled (the digest below). The registry's lineage index answers which versions it fed, and the stage tells you the required action.

```python
print("versions trained on", digest, ":")
for name, version, stage in reg.trained_on(digest):
    print(f"  {name}:{version}  stage={stage}")
print("versions trained on an unrelated digest:", reg.trained_on("ffffffffffffffff"))
```

Expected output:

```text
versions trained on 7acb5ec729995cb8 :
  cancer-clf:1  stage=production
  cancer-clf:2  stage=registered
  cancer-clf:3  stage=retired
versions trained on an unrelated digest: []
```

Versions in `production` or `deprecated` are still serving and must be pulled or retrained, those in `registered`, `staging` or `archived` must be blocked from promotion, and retired ones need a note in the record. This is why the data digest is mandatory in the lineage.

### Step 6: read the audit trail, then verify it

```python
print(f"{'seq':>3}  {'actor':<7} {'action':<22} subject")
for e in reg.audit.entries[:6] + reg.audit.entries[-6:]:
    print(f"{e['seq']:>3}  {e['actor']:<7} {e['action']:<22} {e['subject']}")
print("...", len(reg.audit.entries), "entries in total")
print("denied actions recorded:", len([e for e in reg.audit.entries if e["action"].endswith(".denied")]))
print("chain intact:", reg.audit.verify() is None)
```

Expected output:

```text
seq  actor   action                 subject
  1  bob     register.denied        cancer-clf
  2  alice   register               cancer-clf:1
  3  alice   request.denied         cancer-clf:1
  4  alice   request                cancer-clf:1
  5  rita    approve                cancer-clf:1
  6  system  transition             cancer-clf:1
 43  alice   remove_consumer        cancer-clf:3
 44  alice   request.denied         cancer-clf:3
 45  alice   request                cancer-clf:3
 46  carol   approve                cancer-clf:3
 47  system  transition             cancer-clf:3
 48  alice   request.denied         cancer-clf:3
... 48 entries in total
denied actions recorded: 13
chain intact: True
```

The refusals are in the log too, and that matters: repeated denied attempts by one actor are a signal an auditor wants to see. Because the log records who registered and who approved, an audit can also check separation of duties independently of the registry's own rules (Exercise 5).

### Step 7: which raw columns does this feature depend on? Column-level lineage

Step 5 answered a dataset-level question: which models used this data. Governance also asks at column level, and for a privacy request or a source change you need both directions. **Backward:** which raw columns does this feature depend on (so what must I explain or keep)? **Forward:** which features break, or must be removed, if this raw column goes away (a customer asks for their email to be erased; a source stops sending a field)? [Treveil et al. 2020](#references) (chapter 8) list this among the lineage questions governance must answer. The code is in [`src/tracked_frame.py`](src/tracked_frame.py): a small wrapper that records, for each derived column, its source columns and the operation, and answers both questions by walking the graph.

```python
import pandas as pd
from tracked_frame import TrackedFrame

raw = pd.DataFrame({"email": ["a@shop.com", "b@mail.org", "c@shop.com"], "price": [10.0, 24.0, 8.0],
                    "usage": [5, 4, 2], "last_login": [3, 40, 12], "signup_day": [100, 400, 250]})
tf = TrackedFrame(raw)
tf.derive("email_domain", ["email"], "text_after_at", lambda e: e.str.split("@").str[1])
tf.derive("price_per_use", ["price", "usage"], "divide", lambda p, u: p / u)
tf.derive("account_age", ["signup_day"], "days_since", lambda d: 500 - d)
tf.derive("churn_risk", ["price_per_use", "last_login", "account_age"], "weighted_sum",
          lambda a, b, c: 0.3 * a + 0.02 * b - 0.001 * c)

print(tf.explain("churn_risk"))
print("churn_risk depends on raw columns:", sorted(tf.depends_on("churn_risk")))
print("email is used by:", sorted(tf.used_by("email")))
print("price is used by:", sorted(tf.used_by("price")))
print("last_login is used by:", sorted(tf.used_by("last_login")))
```

Expected output:

```text
churn_risk = weighted_sum(price_per_use, last_login, account_age)
churn_risk depends on raw columns: ['last_login', 'price', 'signup_day', 'usage']
email is used by: ['email_domain']
price is used by: ['churn_risk', 'price_per_use']
last_login is used by: ['churn_risk']
```

Deleting `email` removes `email_domain` and nothing else, so the model that uses `churn_risk` is unaffected; deleting `price` removes `price_per_use` and, through it, `churn_risk`, which is the one a registered model would consume, so the registry's `trained_on` lookup (Step 5) tells you which versions to retrain. A real feature store or data catalogue keeps the same graph at scale and extracts it from SQL or from the pipeline definition ([Use it](#use-it)); the principle does not change.

**Data integrity: ALCOA.** Regulated industries (pharmaceutical manufacturing is the classic one) describe trustworthy records with the acronym **ALCOA**: Attributable, Legible, Contemporaneous, Original and Accurate. Each property has a counterpart in the audit log of Step 2, and the table shows which field provides it.

| Property | Meaning | Where it lives in this chapter |
| --- | --- | --- |
| Attributable | Every record says who did it | the `actor` field of each log entry; denied attempts are logged too (Step 6) |
| Legible | A person can read it, now and later | one JSON object per line with sorted keys; plain-text model cards (Step 1) |
| Contemporaneous | Written when the event happened | `time` is set by the log's clock at the moment of `append`, never supplied by the caller |
| Original | The first record is kept, corrections are new records | the hash chain: changing an old entry breaks `verify`; the log has no edit operation, so a correction is appended as a new entry |
| Accurate | The record is checked and true | `validate_card` checks a card against measured metrics (Step 1); `verify` checks the chain; the governed registry refuses a promotion whose policy is not met (Step 3) |

Later extensions of the idea add complete, consistent, enduring and available. The audit log alone does not make a process compliant: the table shows which properties the code supports, and an auditor will also ask for the procedures around it.

## Use it

The same workflow exists in standard tools; here is how the concepts map, in code that is not run because MLflow is not installed (as of its 2.x and 3.x releases; names change, so check the current documentation). MLflow's registry keeps model versions, aliases and tags, and a client can set a tag such as `approved_by` or `card_url`:

```python
# no-run
from mlflow import MlflowClient

client = MlflowClient()
mv = client.create_model_version(name="cancer-clf", source="runs:/<run_id>/model", run_id="<run_id>")
client.set_model_version_tag("cancer-clf", mv.version, "data_digest", "7acb5ec729995cb8")
client.set_model_version_tag("cancer-clf", mv.version, "reviewed_by", "rita")
client.set_registered_model_alias("cancer-clf", "champion", mv.version)     # the "production" pointer
```

What a general registry does not give you: your organisation's policy (who may approve what, which gates apply), separation of duties, or a tamper-evident log. Those come from the surrounding platform (access control, CI/CD checks as in [14.9](../09-mlops-pipelines-and-ci-cd/README.md), an audit store) or from code like the module in this chapter. Cards can be published through the Hugging Face Hub's model-card format (a README with a YAML header), which uses the same ideas as the sections above.

A useful habit: keep the card, the policy and the approval records in version control next to the code, so that a review of a model is a review of a pull request.

## Common mistakes

- **Writing the card after the fact, by hand.** Numbers drift from the real evaluation and limitations are forgotten. Generate the card from evaluation outputs, validate its structure in CI, and compare its numbers with the registry.
- **Gating on tiny groups.** A group metric based on six positives moves by 17 points per mistake. Report counts, use confidence intervals, and set gates that account for the noise.
- **Letting the builder approve.** If the author or requester can approve, review is theatre. Enforce distinct people in the tooling, and scan the audit log for violations.
- **An audit log you can edit without anyone noticing.** A plain database table or text file proves nothing. Chain the entries and keep the head hash elsewhere.
- **Retiring by deleting.** Removing the artifact and record makes past decisions unexplainable and may break retention rules. Retire the version, keep its record.
- **Same process for every model.** A uniform heavy process gets bypassed; a uniform light one is dangerous. Tier by audience, lifetime and impact of the decisions, as [Treveil et al. (2020)](#references) suggest.

## Summary

- Governance makes four questions answerable: what is it for (model card), what produced it and what else used its data (lineage), who allowed it and on what evidence (gates and approvals), and can the record be trusted (audit chain).
- A model card has required sections (Mitchell et al. 2019), is validated by machine, and takes its numbers from the registry's metrics rather than from typing.
- Transitions are requests under a policy: metric gates, required checks, distinct people in the right roles, and a narrow, logged emergency path for rollback.
- A hash-chained log detects edits and deletions in the middle; a stored head hash is needed to detect a truncated or fully rewritten log.
- Retirement is staged: announce date and replacement, deprecate (no new consumers), move consumers, retire; the record stays.
- Index lineage by data digest so a recalled dataset maps to the model versions to pull, block or document. Match the weight of the process to the risk.
- Column-level lineage answers two questions in both directions: which raw columns a feature depends on, and which features use a column that must be erased or changes. ALCOA (attributable, legible, contemporaneous, original, accurate) maps onto the fields and checks of a hash-chained audit log.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Mitchell, M., Wu, S., Zaldivar, A., et al. (2019). Model cards for model reporting. *Proceedings of the Conference on Fairness, Accountability, and Transparency (FAT\*)*, 220-229. https://doi.org/10.1145/3287560.3287596
- Gebru, T., Morgenstern, J., Vecchione, B., et al. (2021). Datasheets for datasets. *Communications of the ACM*, 64(12), 86-92. https://doi.org/10.1145/3458723
- Raji, I. D., Smart, A., White, R. N., et al. (2020). Closing the AI accountability gap: defining an end-to-end framework for internal algorithmic auditing. *FAT\* 2020*. https://arxiv.org/abs/2001.00973
- Board of Governors of the Federal Reserve System (2011). SR 11-7: Supervisory guidance on model risk management (issued jointly with OCC Bulletin 2011-12).
- Treveil, M., et al. (2020). *Introducing MLOps*, O'Reilly. Chapter 3 (the Governance section) and chapter 8, "Model Governance".
- Haber, S., Stornetta, W. S. (1991). How to time-stamp a digital document. *Journal of Cryptology*, 3(2), 99-111.
- Merkle, R. C. (1987). A digital signature based on a conventional encryption function. *CRYPTO '87*, LNCS 293, 369-378.
- Regulation (EU) 2024/1689 (the EU Artificial Intelligence Act). Check the current text and application dates.
- NIST (2023). Artificial Intelligence Risk Management Framework (AI RMF 1.0), NIST AI 100-1.
- Treveil, M. et al. (2020). *Introducing MLOps*. O'Reilly. (lineage questions in governance; data integrity)
