# 13.10 Multi-agent systems

> Track: **Deep** · Time: ~75 min · Prerequisites: [13.7 The agent loop](../07-the-agent-loop/README.md), [3.5 Common distributions](../../03-probability-and-statistics/05-common-distributions/README.md) (the binomial)
>
> You will be able to: build orchestrator-workers, debate and handoff systems, predict when several agents beat one with a voting model, and name and guard against the common ways multi-agent systems fail.

**Origin.** Systems of cooperating software agents are old (the blackboard architectures of the 1970s and 1980s), but LLM-based multi-agent work took off in 2023. Du et al. showed that several model instances that read and critique each other's answers over a few rounds ("debate") answered arithmetic and reasoning questions more accurately than one instance ([Du et al. 2023](#references)). Anthropic's "Building effective agents" named the orchestrator-workers pattern ([Schluntz and Zhang 2024](#references)), and OpenAI's Swarm library popularized handoffs between agents ([OpenAI 2024](#references)).

## Why this matters

A team builds a research assistant. One agent with twenty tools works on easy questions, but on "compare these 30 companies" it fills its context window with search results halfway through and starts forgetting the first companies. Splitting the job across workers, each with a fresh context, fixes that. The same team then splits a simple FAQ bot into five agents "for modularity" and finds it costs several times more, answers more slowly, and sometimes bounces a user between two agents forever. Multi-agent design is a tool with a price. This chapter gives you the patterns, a quantitative model of when they help, and the failure modes to test for.

## Intuition

An **agent** here is one LLM in a loop with its own instructions, tools and context ([13.7](../07-the-agent-loop/README.md)). A multi-agent system is several of these passing messages. Three patterns cover most real systems:

| Pattern | Shape | Good for | Main risk |
| --- | --- | --- | --- |
| **Orchestrator-workers** | A lead agent splits the task, workers do parts in parallel, the lead combines | Broad tasks that split into independent parts (research, per-file code changes) | Vague sub-tasks, duplicated work, nobody checks the workers |
| **Debate / voting** | Several agents answer the same question, see each other's answers, revise, then aggregate | Questions with one checkable answer where errors are not all the same | Agents share the same blind spots; the right minority gets talked out of it |
| **Handoffs** | One agent owns the conversation at a time and passes it to a specialist | Customer support, triage, multi-domain assistants | Lost context, loops, the wrong specialist |

```mermaid
flowchart TB
  subgraph OW[Orchestrator-workers]
    O[Lead] --> W1[Worker 1]
    O --> W2[Worker 2]
    O --> W3[Worker 3]
    W1 --> O2[Lead: check and combine]
    W2 --> O2
    W3 --> O2
  end
  subgraph HO[Handoffs]
    T[Triage] -->|refund| B[Billing]
    T -->|crash| TE[Tech]
  end
```

Two facts drive every design decision:

1. **More agents means more tokens.** Every agent re-reads instructions and context. Anthropic reported that in their research product, agents used about 4 times the tokens of a chat interaction and multi-agent systems about 15 times ([Anthropic 2025](#references)). The work has to be worth it.
2. **Aggregating agents helps only as much as their errors are independent.** Five copies of the same model with the same prompt tend to make the same mistake. We make this precise below.

## The idea, precisely

### Errors compound along a chain

If a task needs n steps (or n agents in a pipeline) and each succeeds independently with probability p, the whole task succeeds with probability

```text
P(all n succeed) = p^n
```

At p = 0.95 and n = 10 that is 0.95¹⁰ ≈ 0.599: a system of good parts fails 40% of the time. Splitting work across agents adds steps (planning, handing over, combining), so it must buy something back, usually through checks that catch failures.

### Voting: the Condorcet jury theorem

Suppose n agents (n odd) each answer a yes/no question correctly with probability p, independently. The number correct, K, is binomial: K ~ Binomial(n, p). A strict majority is right when K > n/2:

```text
P(majority right) = Σ_{k = (n+1)/2}^{n}  C(n, k) · p^k · (1 − p)^(n−k)
```

For n = 5 and p = 0.7:

```text
k = 3:  C(5,3) · 0.7³ · 0.3² = 10 · 0.343 · 0.09  = 0.30870
k = 4:  C(5,4) · 0.7⁴ · 0.3  =  5 · 0.2401 · 0.3 = 0.36015
k = 5:  C(5,5) · 0.7⁵        =  1 · 0.16807      = 0.16807
total                                             = 0.83692
```

Five independent 70% agents give an 84% majority. Condorcet (1785) stated the general result: if p > 0.5 and votes are independent, majority accuracy rises toward 1 as n grows; if p < 0.5 it falls toward 0. This is also why self-consistency, sampling one model several times and taking the most common answer, improves accuracy on reasoning tasks ([Wang et al. 2023](#references)).

**Correlation breaks it.** Let each agent, with probability ρ, copy one shared per-question answer instead of thinking independently. Each agent is still right 70% of the time, but at ρ = 1 the five agents are one agent and the majority is right exactly 70% of the time. In between, the gain shrinks. In practice ρ is high when agents share a model, a prompt and retrieved documents, which is the default.

### Debate as a dynamic

In a debate round each agent reads the others' answers and may revise. If agents mostly move toward the majority, a debate converges to the majority vote: it reaches consensus without changing which side wins. The gain over voting, when there is one, has to come from arguments that let a correct minority persuade the rest, which happens on tasks where a right answer can be checked (an arithmetic error is visible once pointed out). On tasks where it cannot, debate mostly adds conformity.

### Failure modes

Cemri et al. analysed traces from several open multi-agent frameworks and grouped failures into three families ([Cemri et al. 2025](#references)). In practice:

| Family | Examples | Guard |
| --- | --- | --- |
| Specification and design | Vague sub-task ("research the market"), two workers do the same job, an agent ignores its role | Structured sub-task specs: goal, output format, sources, what not to do |
| Inter-agent misalignment | A handoff drops the order number; agents bounce a user back and forth; an agent withholds a finding | Pass the full history or a checked summary; cap handoffs; log every message |
| Verification and termination | The lead accepts a worker's "done" without checking; the run stops too early or never | Verify worker output (tests, schema, citations); explicit stop conditions and budgets |

## Build it

All code is in [`src/multi_agent.py`](src/multi_agent.py). The "LLMs" are small deterministic functions, clearly not real models, so the control flow can run offline. Token counts use a crude proxy (words plus punctuation), good enough to compare designs.

### Step 1: orchestrator-workers

The task: compare the populations of four fictional cities. Each city's facts live in a separate document, and one document lacks the number.

```python
from multi_agent import DOCUMENTS, orchestrate, single_agent

task = "Compare the population of Avalon, Brightwater, Cobalt Bay and Dunmore."
final, usage, answers = orchestrate(task, DOCUMENTS)
print(answers)
print(final)
print(f"multi-agent: {usage.calls} calls, {usage.total} tokens, largest call {usage.max_call_tokens}")

final1, usage1 = single_agent(task, DOCUMENTS)
print(f"single agent: {usage1.calls} call, {usage1.total} tokens, largest call {usage1.max_call_tokens}")
print("same answer:", final == final1)
```

Expected output:

```text
['Avalon: 1.20 million', 'Brightwater: 0.85 million', 'Cobalt Bay: 0.31 million', 'Dunmore: unknown']
Largest to smallest: Avalon (1.20M), Brightwater (0.85M), Cobalt Bay (0.31M). No population found for: Dunmore.
multi-agent: 6 calls, 203 tokens, largest call 55
single agent: 1 call, 101 tokens, largest call 101
same answer: True
```

The orchestrator used twice the tokens of one agent for the same answer. What it bought: each worker call held one document, and the largest call (55 tokens) was the planner's, which holds no documents at all. With four short documents that is pointless; with forty long ones the single agent's context grows with every document while each worker still reads one. Also note the workers ran in a thread pool: their wall-clock time is the slowest worker, not the sum.

### Step 2: verification at the orchestrator

A worker that finds no number should say so. Here is a worker that "helpfully" invents one, and the orchestrator check that catches it:

```python
import multi_agent as ma

honest_worker = ma.fake_worker

def sloppy_worker(question, document):
    ans = honest_worker(question, document)
    return ans.replace("unknown", "about a million, probably")   # a confident guess

ma.fake_worker = sloppy_worker
print(ma.orchestrate(task, DOCUMENTS, verify=False)[0])
print(ma.orchestrate(task, DOCUMENTS, verify=True)[0])
ma.fake_worker = honest_worker
```

Expected output:

```text
Largest to smallest: Avalon (1.20M), Brightwater (0.85M), Cobalt Bay (0.31M). Also reported: Dunmore (about a million, probably).
Largest to smallest: Avalon (1.20M), Brightwater (0.85M), Cobalt Bay (0.31M). No population found for: Dunmore.
```

Without verification the made-up claim flows straight into the final report, just as a real LLM synthesizer would repeat a worker's confident guess. Checking worker output against a contract (here: "contains a number") is the cheapest guard in multi-agent systems.

### Step 3: voting, exactly and by simulation

```python
from multi_agent import chain_success, majority_accuracy_exact, majority_accuracy_sim, simulate_votes

print(f"chain of 10 steps at 0.95: {chain_success(0.95, 10):.4f}")
for n in [1, 3, 5, 11]:
    print(f"n={n:>2}: majority of independent 0.7 agents is right {majority_accuracy_exact(n, 0.7):.4f}")
```

Expected output:

```text
chain of 10 steps at 0.95: 0.5987
n= 1: majority of independent 0.7 agents is right 0.7000
n= 3: majority of independent 0.7 agents is right 0.7840
n= 5: majority of independent 0.7 agents is right 0.8369
n=11: majority of independent 0.7 agents is right 0.9218
```

Now add correlation. `simulate_votes` draws, for 20,000 questions, which of 5 agents is right; with probability ρ an agent copies a shared draw.

```python
print(" rho  agent acc  majority acc")
for rho in [0.0, 0.3, 0.6, 1.0]:
    correct = simulate_votes(n_agents=5, p=0.7, rho=rho, n_questions=20_000, seed=0)
    print(f"{rho:4.1f}  {correct.mean():9.3f}  {majority_accuracy_sim(correct):12.3f}")
```

Expected output:

```text
 rho  agent acc  majority acc
 0.0      0.701         0.836
 0.3      0.700         0.795
 0.6      0.699         0.730
 1.0      0.698         0.698
```

Every row has the same individual accuracy. Only independence moves the majority. At ρ = 0 the simulation (0.836) matches the exact 0.8369 to within sampling noise.

### Step 4: debate converges to the majority

Run five conformity rounds: each agent, with probability 0.5 per round, adopts the current majority.

```python
from multi_agent import debate

for rho in [0.0, 0.6]:
    correct = simulate_votes(5, 0.7, rho, 20_000, seed=0)
    history, final_state = debate(correct, rounds=5, conform=0.5, seed=1)
    talked_out = (correct.any(axis=1) & ~final_state.any(axis=1)).mean()
    print(f"rho={rho}: agent accuracy by round {[round(h, 3) for h in history]}")
    print(f"        majority before {majority_accuracy_sim(correct):.3f}, after {majority_accuracy_sim(final_state):.3f}; "
          f"questions where a right agent was talked out of it: {talked_out:.1%}")
```

Expected output:

```text
rho=0.0: agent accuracy by round [0.701, 0.769, 0.801, 0.818, 0.827, 0.831]
        majority before 0.836, after 0.836; questions where a right agent was talked out of it: 15.4%
rho=0.6: agent accuracy by round [0.699, 0.715, 0.721, 0.725, 0.728, 0.729]
        majority before 0.730, after 0.730; questions where a right agent was talked out of it: 20.2%
```

Individual accuracy climbs toward the majority accuracy and stops there; the majority itself never changes, because every move is toward it. On 15% of questions at least one agent started right and every agent ended wrong. A useful debate needs something this model leaves out: arguments that can make a correct minority win. Ask each agent for its reasoning, give the minority the floor, or use a judge with a checker (run the code, check the citation) rather than a vote.

### Step 5: handoffs and the loop guard

In a handoff system one agent owns the conversation at a time. The full message history moves with it, so the billing agent sees the order number the user told triage.

```python
from multi_agent import HandoffLoopError, make_pingpong_agents, make_support_agents, run_handoffs

agents = make_support_agents()
for msg in ["I want a refund for order 1234", "The app shows an error on start", "hello"]:
    answer, visited, _ = run_handoffs(agents, "triage", msg)
    print(f"{' -> '.join(visited):16} {answer}")

try:
    run_handoffs(make_pingpong_agents(), "billing", "I need a refund after the app crash", max_handoffs=4)
except HandoffLoopError as e:
    print("stopped:", e)
```

Expected output:

```text
triage -> billing Refund started for order 1234.
triage -> tech   Please send the error message and your app version.
triage           Could you tell me whether this is about billing or a technical problem?
stopped: no answer after 4 handoffs: billing -> tech -> billing -> tech -> billing (next: tech)
```

The second pair of agents each believe a mixed request belongs to the other. Without `max_handoffs`, that conversation never ends and burns tokens on every hop. `run_handoffs` also rejects a handoff to an agent not in the caller's `handoffs` list, which keeps the routing graph something you designed rather than something the model invents.

## Use it

Check the voting formula against SciPy's binomial distribution. P(K > n/2) for odd n is the survival function at ⌊n/2⌋:

```python
from scipy.stats import binom

for n in [1, 3, 5, 11, 51]:
    mine, ref = majority_accuracy_exact(n, 0.7), binom.sf(n // 2, n, 0.7)
    assert abs(mine - ref) < 1e-12
    print(f"n={n:>2}: {mine:.6f}  scipy {ref:.6f}")
```

Expected output:

```text
n= 1: 0.700000  scipy 0.700000
n= 3: 0.784000  scipy 0.784000
n= 5: 0.836920  scipy 0.836920
n=11: 0.921775  scipy 0.921775
n=51: 0.998636  scipy 0.998636
```

Frameworks implement these patterns for real models. The OpenAI Agents SDK (the successor of Swarm) expresses handoffs as a list on each agent; it needs the optional `openai-agents` package and an API key, so this block does not run:

```python
# no-run
# pip install openai-agents   (optional; needs an API key)
from agents import Agent, Runner

billing = Agent(name="Billing", instructions="Handle refunds and invoices.")
tech = Agent(name="Tech", instructions="Handle errors and crashes.")
triage = Agent(name="Triage", instructions="Route the user to the right specialist.",
               handoffs=[billing, tech])

result = Runner.run_sync(triage, "I want a refund for order 1234")
print(result.final_output)
```

LangGraph, AutoGen and CrewAI offer the same building blocks with different vocabularies. Whatever you use, keep the three guards from this chapter: verify worker output, cap handoffs and rounds, and log every inter-agent message so you can read a failed run.

## Common mistakes

- **Going multi-agent first.** Start with one agent and good tools. Split only when you can name the gain: context that no longer fits, parallel speed-up, or a real specialist (different tools or model).
- **Counting agents as independent votes.** Five instances of one model with one prompt are highly correlated. Diversity (different models, prompts, retrieved evidence) is what makes voting pay.
- **Sub-tasks without a contract.** "Look into competitors" produces overlapping, unparseable work. Give each worker a goal, an output format and boundaries, and check the output.
- **Handoffs that drop context.** Passing only a one-line summary loses details like order numbers. Pass the history, or a summary you validate for required fields.
- **No stop condition.** Debate rounds, handoffs and orchestrator retries all need caps and a budget, or a disagreement turns into an infinite, expensive loop.

## Summary

- Orchestrator-workers splits a broad task across workers with isolated contexts; debate aggregates several answers; handoffs pass ownership of a conversation to a specialist.
- Multi-agent systems use many more tokens than a single agent (about 15× a chat in one published report); justify that with context isolation, parallelism or specialization.
- A chain of n steps that each succeed with probability p succeeds with probability pⁿ, so add verification, not just agents.
- Majority voting over n independent agents with accuracy p > 0.5 beats one agent (Condorcet); correlation between agents erases the gain.
- Debate that only moves agents toward the majority converges to the majority vote and can silence a correct minority; guard with checkable evidence, caps and full logs.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Du, Y., Li, S., Torralba, A., Tenenbaum, J. B., Mordatch, I. (2023). Improving Factuality and Reasoning in Language Models through Multiagent Debate. *ICML 2024*. arXiv:2305.14325. https://arxiv.org/abs/2305.14325
- Schluntz, E., Zhang, B. (2024, December). Building effective agents. Anthropic. https://www.anthropic.com/engineering/building-effective-agents
- Anthropic (2025, June). How we built our multi-agent research system. https://www.anthropic.com/engineering/multi-agent-research-system
- OpenAI (2024). Swarm: an educational framework for multi-agent orchestration. https://github.com/openai/swarm ; OpenAI Agents SDK documentation, https://openai.github.io/openai-agents-python/
- Cemri, M., Pan, M. Z., Yang, S., et al. (2025). Why Do Multi-Agent LLM Systems Fail? arXiv:2503.13657. https://arxiv.org/abs/2503.13657
- Wang, X., Wei, J., Schuurmans, D., et al. (2023). Self-Consistency Improves Chain of Thought Reasoning in Language Models. ICLR 2023. arXiv:2203.11171. https://arxiv.org/abs/2203.11171
- Nitzan, S., Paroush, J. (1982). Optimal decision rules in uncertain dichotomous choice situations. *International Economic Review*, 23(2), 289–297. (Log-odds weights, used in the exercises.)
- Condorcet, Marquis de (1785). *Essai sur l'application de l'analyse à la probabilité des décisions rendues à la pluralité des voix*. Paris.
- Huyen, C. (2025). *AI Engineering*. O'Reilly. Chapter 6, "Agents" (planning, failure modes and evaluation of agents).
