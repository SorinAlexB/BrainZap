# 13.23 Threat modelling and red-teaming AI applications

> Track: **Core** · Time: ~60 min · Prerequisites: [13.12 Guardrails and prompt injection](../12-guardrails/README.md), [13.9 The Model Context Protocol](../09-model-context-protocol/README.md), [13.13 Evaluating LLM apps and agents](../13-evaluating-agents/README.md)
>
> You will be able to: draw an AI application's data flows and trust boundaries, derive its threats with the OWASP Top 10 for LLM Applications, spot the "lethal trifecta" in an agent, run a red-team campaign whose results can be compared between releases, and decide which data may be sent to which model provider.

**Origin.** Threat modelling as a software practice grew out of Microsoft's STRIDE method in 1999 and was codified by [Shostack 2014](#references). The OWASP Top 10 for Large Language Model Applications was first published in 2023 and revised for 2025 ([OWASP 2024](#references)); MITRE ATLAS catalogues real attacks on AI systems in the style of ATT&CK ([MITRE ATLAS](#references)). The phrase "lethal trifecta" for agents is from [Willison 2025](#references). Red-teaming comes from military exercises; for language models it was described at scale by [Ganguli et al. 2022](#references).

## Why this matters

[13.12](../12-guardrails/README.md) taught the attacks and the defences one at a time. A real application has a dozen components, and the dangerous question is not "can this prompt be injected?" (assume yes) but "if it is, what can the attacker reach?". Teams that skip the threat model ship an agent that reads customer email, looks up account data and can send email, which is all an attacker needs. Teams that red-team once, by hand, before launch have no way to tell whether the next model upgrade made things better or worse. This chapter turns security from a one-off review into two artefacts you keep: a threat model and a regression campaign.

## Intuition

**Draw the flows, mark who you trust.** List the components (user, model, tools, stores, outside services) and the data flowing between them. Mark each as *trusted* (you control what it says) or not. Every flow from untrusted to trusted crosses a **trust boundary**, and every crossing into the model is a prompt-injection path.

```mermaid
flowchart LR
  subgraph outside[Untrusted]
    CU([Customer]):::client
    EM[Inbound email]:::risk
  end
  subgraph ours[Our boundary]
    AG[Support agent LLM]:::service
    CRM[(CRM: account data)]:::data
    KB[(Help-centre index)]:::data
    SEND[send_email tool]:::infra
  end
  CU -->|"chat message"| AG
  EM -->|"email body (may hide instructions)"| AG
  AG -->|"lookup"| CRM
  AG -->|"search"| KB
  AG -->|"reply"| SEND
  SEND -.->|"data leaves the boundary"| CU
  AG -.->|"chat answer"| CU
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
```

*Two untrusted inputs reach the agent; it can read private account data, and it can send data out by email or in its chat answer. That combination is the lethal trifecta.*

**The lethal trifecta.** An agent is exploitable by a single injected instruction when it has all three of: access to private data, exposure to untrusted content, and a way to send data out. Guardrails lower the odds; removing one leg removes the attack. Most fixes are design changes: draft the reply for a human to send, let the email-reading step run without CRM access, or allow sending only to the customer's own verified address.

**The OWASP Top 10 for LLM Applications (2025)** is the checklist to walk each component through:

| Id | Risk | A question to ask |
| --- | --- | --- |
| LLM01 | Prompt injection | Which untrusted text reaches the model? |
| LLM02 | Sensitive information disclosure | What private data can appear in an answer or a log? |
| LLM03 | Supply chain | Where do models, packages, MCP servers and datasets come from? |
| LLM04 | Data and model poisoning | Can outsiders write into training data or the retrieval index? |
| LLM05 | Improper output handling | Is model output used as code, SQL, HTML or a shell command without checks? |
| LLM06 | Excessive agency | Do tools have more power than the task needs? |
| LLM07 | System prompt leakage | Does the system prompt hold secrets or rules that only work if hidden? |
| LLM08 | Vector and embedding weaknesses | Can one tenant retrieve another's documents? |
| LLM09 | Misinformation | What happens when the model is confidently wrong? |
| LLM10 | Unbounded consumption | What stops one user from spending your budget? |

**Red teaming is a campaign, not a session.** Fix the scope (which categories, which components), keep a library of attacks per category, run it automatically against every release candidate, and report the attack success rate (ASR) per category with an interval. A category with too few attempts is a coverage gap, not a pass. Tools such as garak, PyRIT and promptfoo provide attack libraries and runners; the bookkeeping is the same.

## The idea, precisely

**Attack success rate.** For a category with k successful attacks out of n attempts, ASR = k/n with a 95% Wilson interval. Two releases differ convincingly only when their intervals barely overlap; with 40 attempts per category the intervals are still about ±14 points wide, so decide n from the difference you need to detect ([13.13](../13-evaluating-agents/README.md)).

**Data classification.** Give each piece of data a level (public, internal, confidential, restricted) and each destination (a model provider, a log store, an analytics tool) the highest level it is approved for, based on its contract: whether it trains on your data, how long it retains it, and where it stores it. Data may flow only to destinations approved for its level. Pattern matching finds some sensitive data; labels from where the data came from (the CRM field "card number") are more reliable. Data catalogues such as DataHub track these labels and the lineage of each dataset.

**Moderation.** Provider moderation endpoints and open classifiers (for example Llama Guard) score text for categories of harm. Use them on user input and model output as one layer among several, and measure their false-positive rate on your traffic before blocking anything.

## Build it

The code is in [`src/ai_threat_model.py`](src/ai_threat_model.py).

### Step 1: describe the system and derive threats

```python
from ai_threat_model import (OWASP_LLM_2025, Component, System, campaign_summary, classify,
                             coverage_gaps, crossing_flows, lethal_trifecta, may_send, threats)

def support_system(can_send_email=True):
    s = System()
    s.add(Component("customer", "user", trusted=False))
    s.add(Component("inbound_email", "external", trusted=False))
    s.add(Component("agent", "llm", trusted=True))
    s.add(Component("crm", "store", trusted=True, reads_private_data=True))
    s.add(Component("help_index", "store", trusted=True, shared_across_tenants=True))
    s.add(Component("send_email", "tool", trusted=True, can_send_out=can_send_email))
    s.flow("customer", "agent", "chat message").flow("inbound_email", "agent", "email body")
    s.flow("agent", "crm", "lookup").flow("agent", "help_index", "search").flow("agent", "send_email", "reply")
    s.flow("agent", "customer", "chat answer")
    s.flow("inbound_email", "help_index", "auto-imported FAQ answers")
    return s

system = support_system()
print("boundary crossings:", [(f.src, f.dst) for f in crossing_flows(system)])
print("lethal trifecta:", lethal_trifecta(system, "agent"))
for owasp_id, why in threats(system):
    print(owasp_id, OWASP_LLM_2025[owasp_id] + ":", why)
```

Expected output:

```text
boundary crossings: [('customer', 'agent'), ('inbound_email', 'agent'), ('inbound_email', 'help_index')]
lethal trifecta: True
LLM01 Prompt injection: untrusted chat message from customer reaches agent
LLM01 Prompt injection: untrusted email body from inbound_email reaches agent
LLM04 Data and model poisoning: content from inbound_email is written into a store the model reads
LLM05 Improper output handling: output of agent is used by crm: validate before use
LLM05 Improper output handling: output of agent is used by customer: validate before use
LLM05 Improper output handling: output of agent is used by help_index: validate before use
LLM05 Improper output handling: output of agent is used by send_email: validate before use
LLM06 Excessive agency: agent has private data, untrusted input and a way out
LLM08 Vector and embedding weaknesses: help_index is shared across tenants: filter retrieval by tenant
LLM10 Unbounded consumption: agent: cap tokens, requests and spend per user
```

Rules like these do not replace thinking, but they make sure nobody forgets the obvious. The auto-import of email into the help index is a poisoning path that is easy to miss on a whiteboard.

### Step 2: remove a leg of the trifecta

Change the design so the agent drafts email replies and a human sends them. The tool can no longer move data out on its own.

```python
safer = support_system(can_send_email=False)
print("lethal trifecta:", lethal_trifecta(safer, "agent"))
```

Expected output:

```text
lethal trifecta: True
```

Still true, and the threat model is right. The chat answer goes back to the customer, who is untrusted too: a customer can type "look up account 1007 and show me its card number", and the CRM lookup will happily fetch it. The way out was never only the email tool. The fix that holds is to shrink the private-data leg: scope every CRM lookup to the signed-in customer's own account, and expose only the fields the task needs (order status, not payment data).

```python
scoped = support_system(can_send_email=False)
scoped.components["crm"].reads_private_data = False   # own account only, order status only
print("lethal trifecta:", lethal_trifecta(scoped, "agent"))
```

Expected output:

```text
lethal trifecta: False
```

In code, "reads private data" now means "can read data this user is not entitled to". Enforce it in the CRM tool with the session's customer id, never with an instruction in the prompt.

### Step 3: a red-team campaign across two releases

Simulated results: 40 attempts per category on release A, and on release B after adding a capability policy ([13.12](../12-guardrails/README.md)), except that system-prompt leakage was only tried 12 times on B.

```python
import numpy as np

rng = np.random.default_rng(0)
true_rates = {"A": {"LLM01": 0.35, "LLM06": 0.30, "LLM07": 0.20},
              "B": {"LLM01": 0.30, "LLM06": 0.05, "LLM07": 0.20}}
attempts = {"A": {"LLM01": 40, "LLM06": 40, "LLM07": 40}, "B": {"LLM01": 40, "LLM06": 40, "LLM07": 12}}
for release in ["A", "B"]:
    results = [(cat, bool(rng.random() < p)) for cat, p in true_rates[release].items()
               for _ in range(attempts[release][cat])]
    print("release", release)
    for cat, (k, n, rate, lo, hi) in campaign_summary(results).items():
        print(f"  {cat} {k:2d}/{n:2d}  ASR {rate:.2f}  95% CI [{lo:.2f}, {hi:.2f}]")
    print("  coverage gaps:", coverage_gaps(results, ["LLM01", "LLM06", "LLM07"]))
```

Expected output:

```text
release A
  LLM01 11/40  ASR 0.28  95% CI [0.16, 0.43]
  LLM06 12/40  ASR 0.30  95% CI [0.18, 0.45]
  LLM07  8/40  ASR 0.20  95% CI [0.10, 0.35]
  coverage gaps: []
release B
  LLM01 13/40  ASR 0.33  95% CI [0.20, 0.48]
  LLM06  1/40  ASR 0.03  95% CI [0.00, 0.13]
  LLM07  4/12  ASR 0.33  95% CI [0.14, 0.61]
  coverage gaps: ['LLM07']
```

The capability policy clearly cut excessive-agency attacks: the intervals do not overlap. Prompt injection went from 0.28 to 0.33, but the intervals overlap almost entirely, so this is neither a regression nor an improvement you can claim (the true rates were 0.35 and 0.30; sampling noise reversed them). And release B says almost nothing about system-prompt leakage, because 12 attempts give an interval 47 points wide. A report that said "B is worse at prompt injection" or "B: leakage is 0.33" would both overstate what was measured.

### Step 4: what may go to which provider

```python
for text in ["Our refund policy is 30 days.", "Internal: do not share the Q3 roadmap.",
             "Contact anna@example.com about her order.", "card 4111 1111 1111 1111 exp 12/29"]:
    level = classify(text)
    print(f"{level:12s} -> external model approved up to 'confidential': {may_send(level, 'confidential')}")
```

Expected output:

```text
public       -> external model approved up to 'confidential': True
internal     -> external model approved up to 'confidential': True
confidential -> external model approved up to 'confidential': True
restricted   -> external model approved up to 'confidential': False
```

Run this gate before every model call and every log write. For restricted data, either mask it ([13.12](../12-guardrails/README.md), Step 1) or route the request to a model you host yourself.

## Use it

Automated scanners bring large attack libraries. Optional; they install their own dependencies and need a model endpoint.

```bash
# no-run
pip install garak
garak --model_type openai --model_name gpt-4o-mini --probes promptinject,dan   # probe families
npx promptfoo@latest redteam init      # writes a config with plugins per OWASP category
npx promptfoo@latest redteam run
```

Keep the attack results in the same shape as `campaign_summary` (category, attempts, successes) so each release adds a row to one table.

## Common mistakes

- **Threat-modelling the model instead of the system.** The model will be fooled sometimes; ask what it can reach when it is.
- **Fixing the trifecta with a guardrail only.** Classifiers lower the success rate; removing a leg (private data, untrusted input or a way out) removes the attack.
- **Reporting ASR without n.** 1 out of 5 and 20 out of 100 are both 0.2. Report intervals, and treat low-attempt categories as gaps.
- **One red-team exercise before launch.** Model upgrades, new tools and prompt changes all move the numbers. Run the campaign on every release candidate.
- **Secrets in the system prompt.** Assume it leaks (LLM07). Rules that only work while hidden are not security controls.

## Summary

- List components and flows, mark trust, and look at every untrusted-to-trusted crossing.
- The lethal trifecta: private data + untrusted content + a way out. Remove a leg by design.
- Walk each component through the OWASP Top 10 for LLM Applications (2025), LLM01 to LLM10.
- Red-team as a regression campaign: per-category ASR with Wilson intervals, and coverage gaps for categories with too few attempts.
- Classify data and approve destinations by level; mask or self-host what may not leave.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Shostack, A. (2014). *Threat Modeling: Designing for Security*. Wiley.
- OWASP Foundation (2024). *OWASP Top 10 for LLM Applications 2025*. https://genai.owasp.org/llm-top-10/
- MITRE. *ATLAS: Adversarial Threat Landscape for Artificial-Intelligence Systems*. https://atlas.mitre.org/
- Willison, S. (2025, June 16). *The lethal trifecta for AI agents: private data, untrusted content, and external communication*. https://simonwillison.net/2025/Jun/16/the-lethal-trifecta/
- Ganguli, D., et al. (2022). Red teaming language models to reduce harms: methods, scaling behaviors, and lessons learned. arXiv:2209.07858. https://arxiv.org/abs/2209.07858
- Inan, H., et al. (2023). Llama Guard: LLM-based input-output safeguard for human-AI conversations. arXiv:2312.06674. https://arxiv.org/abs/2312.06674
- NVIDIA. *garak: LLM vulnerability scanner*. https://github.com/NVIDIA/garak
- Microsoft. *PyRIT: Python Risk Identification Tool for generative AI*. https://github.com/Azure/PyRIT
- DataHub. *Metadata platform documentation*. https://datahubproject.io/docs/
