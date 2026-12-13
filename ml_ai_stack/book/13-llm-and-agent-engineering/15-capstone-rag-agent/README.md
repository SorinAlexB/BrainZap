# 13.15 Capstone: a RAG agent with evals

> Track: **Core** · Time: ~75 min · Prerequisites: [13.4 Retrieval-augmented generation](../04-retrieval-augmented-generation/README.md), [13.6 Tool use](../06-tool-use/README.md), [13.7 The agent loop](../07-the-agent-loop/README.md), [13.8 Memory and context engineering](../08-memory-and-context-engineering/README.md), [13.13 Evaluating LLM apps and agents](../13-evaluating-agents/README.md)
>
> You will be able to: assemble a retrieval-augmented agent with a search tool and a calculator, measure retrieval recall and answer accuracy on a labelled set with confidence intervals, compare it fairly against a one-shot RAG baseline, and use the eval suite to catch a regression that a component metric misses.

**Origin.** Retrieval-augmented generation was named and evaluated by Lewis et al. at NeurIPS 2020 ([Lewis et al. 2020](#references)); the loop that interleaves reasoning with tool calls is ReAct ([Yao et al. 2023](#references)). This chapter combines the Part 13 chapters, following the general advice of AI-engineering texts to evaluate the whole application, not only its parts ([Huyen 2025](#references)).

## Why this matters

Each earlier chapter in this part has a metric of its own: recall@k for the retriever, exact match for answers, step counts for the agent. A real system fails between the parts. The retriever can score well while a change in chunking breaks the answers; an agent can look clever in a demo and cost three times as many tokens as a single call for no gain. The only defence is an eval suite that runs the whole system on a fixed labelled set and tells you, with an uncertainty estimate, whether a change helped. This chapter builds one small end-to-end application and its suite, so that you have a template for your own.

## Intuition

The application is a help-center assistant for a fictional note-taking product, "Quillpad". It answers three kinds of question.

| Kind | Example | What it needs |
| --- | --- | --- |
| fact | "How long do deleted notes stay in the trash?" | one search, then read the right sentence |
| calc | "What do 10 seats on the Team plan cost for a year with annual billing?" | one or two facts from one or two documents (price, discount), then arithmetic |
| unanswerable | "Who is the CEO of Quillpad?" | recognise that the help center does not say, and decline |

A one-shot RAG pipeline ([13.4](../04-retrieval-augmented-generation/README.md)) retrieves once with the question and reads once. It can handle facts and should decline the third kind, but a calc question needs a search for each number and a tool for the arithmetic: that is what the agent adds.

```mermaid
flowchart LR
  Q[question] --> A{agent loop}
  A -->|search_docs| R[TF-IDF retriever over paragraphs]
  R -->|top-3 paragraphs| A
  A -->|calculate| C[calculator]
  C -->|number| A
  A -->|Final Answer with citations| O[answer]
  A -.->|guards| G[step limit, repeated-action stop, format-error budget]
```

The eval suite measures five things, each answering a different question about a failure:

| Metric | Question it answers |
| --- | --- |
| retrieval recall | did the needed documents reach the model? |
| answer accuracy | was the final answer right (the gold phrase, or the right number)? |
| abstention rate | on unanswerable questions, did it decline instead of inventing? |
| citation validity | does every cited document appear among those retrieved? |
| steps and tokens | what did the answer cost? |

## The idea, precisely

**Retrieval recall.** For a question with a set G of gold documents and a top-k list of chunks that came from the set T of documents,

```text
recall@k = |G ∩ T| / |G|
```

averaged over the answerable questions. Four of the eight calc questions need two documents (a price and a discount, |G| = 2), so a single query has to bring in both; the other four need one document and arithmetic (|G| = 1). We measure recall at document level because a chunk is an implementation choice that we will change in Step 7.

**Answer accuracy.** Over all N questions, accuracy is the share answered correctly, where correct means: for a fact, the normalised gold phrase appears in the answer; for a calc, some number in the answer equals the gold value to the cent; for an unanswerable question, the system abstained. We also report each kind separately, because an average over three kinds hides which one broke.

**Uncertainty.** With 36 questions, 0.92 may really be 0.80 or 1.00. We use the 95 percent percentile bootstrap of [13.13](../13-evaluating-agents/README.md) ([Efron and Tibshirani 1993](#references)): resample the questions with replacement many times and take the middle 95 percent of the resampled means. To compare two systems on the same questions we bootstrap the per-question difference (paired), which is much tighter than comparing two separate intervals.

**Regression gate.** A change is blocked if the lower end of the interval of the change is below zero, or if more than a stated number of questions that used to pass now fail ([13.13](../13-evaluating-agents/README.md)).

**What is real and what is a stand-in.** `FakeRagAgentModel` is a deterministic stand-in for an LLM: a hand-written policy that knows five question shapes and the exact phrasing of this corpus, so that the whole chapter runs offline and gives the same numbers every time. It is not a language model, and its accuracy tells you nothing about how a real model would do. Everything around it (the corpus, retriever, tools, loop, scoring, intervals, gate) is the real machinery, and is what you would keep when you swap in a real model.

The eval set is in [`data/evalset.json`](data/evalset.json) with a `split` field: `dev` (12 questions) for debugging and tuning, `test` (24) for the number you report once the system is frozen. The stand-in's policy was written with all 36 questions in view, so the numbers below are optimistic and we report both splits; with your own extension you should look only at `dev` until you are done.

## Build it

Code: [`src/rag_agent.py`](src/rag_agent.py). It imports the retriever and reader from 13.4, the agent loop from 13.7 and the statistics from 13.13 rather than copying them.

### Step 1: the corpus and the eval set

The help center is [`data/handbook.md`](data/handbook.md): 12 short documents (about 760 words, fictional). Each paragraph is one chunk.

```python
from collections import Counter

from rag_agent import (FakeRagAgentModel, by_kind, cited_ok, compare, load_corpus, load_evalset,
                       make_tools, run_agent_system, run_one_shot_system, short_trace,
                       single_query_recall, summarize, TfidfRetriever)
from agent_loop import run_agent          # importing rag_agent put the 13.7 source on the path

chunks = load_corpus()
items = load_evalset()
print(len(chunks), "chunks from", len({c.doc_id for c in chunks}), "documents")
print(Counter(it["kind"] for it in items), Counter(it["split"] for it in items))
for kind in ("fact", "calc", "unanswerable"):
    ex = next(it for it in items if it["kind"] == kind)
    print(ex["id"], kind, "|", ex["q"], "| gold:", ex["answer"] or ex["value"], "| docs:", ex["docs"])
```

Expected output:

```text
28 chunks from 12 documents
Counter({'fact': 20, 'unanswerable': 8, 'calc': 8}) Counter({'test': 24, 'dev': 12})
q03 fact | Which encryption protects notes at rest? | gold: AES-256 | docs: ['security']
q02 calc | What does one Plus seat cost per month for a verified student? | gold: 2.4 | docs: ['plans', 'students']
q01 unanswerable | Is there a lifetime license? | gold: None | docs: []
```

Each question lists the gold documents (the ones a correct answer needs), which is what lets us measure retrieval separately from the answer.

### Step 2: how good is retrieval alone?

Before any agent, measure the retriever with the question as the query. This is the ceiling for a one-shot pipeline.

```python
retriever = TfidfRetriever(chunks)
for k in (1, 3, 5):
    print(f"k={k}", {kind: round(v, 3) for kind, v in single_query_recall(retriever, items, k).items()})
```

Expected output:

```text
k=1 {'fact': 0.95, 'calc': 0.75}
k=3 {'fact': 1.0, 'calc': 0.938}
k=5 {'fact': 1.0, 'calc': 1.0}
```

On this set facts are always found at k = 3. Calc questions are harder: for the four two-document questions one query has to rank a price paragraph and a discount paragraph in the same top 3, and only at k = 5 does that always work. Raising k is not free: every extra paragraph is more text in the prompt ([13.8](../08-memory-and-context-engineering/README.md)). The agent's answer is to ask twice.

### Step 3: the agent, one trace

The agent has two tools: `search_docs(query)` returns the top 3 paragraphs, each prefixed by its document id; `calculate(expression)` is the safe calculator of [13.7](../07-the-agent-loop/README.md). The loop is the one from 13.7 with its guards. Here is the question about a student discount.

```python
item = next(it for it in items if it["id"] == "q02")
result = run_agent(FakeRagAgentModel(), item["q"], make_tools(retriever), max_observation_chars=1200)
print(item["q"])
print(short_trace(result))
print("stop reason:", result.stop_reason)
```

Expected output:

```text
What does one Plus seat cost per month for a verified student?
1 search_docs({"query": "Plus plan price per seat per month"}) -> [plans] Quillpad has four plans: Free, Plus, Team and Enterprise. The ...
2 search_docs({"query": "student discount Plus plan"}) -> [billing] Annual billing takes 20% off the monthly price on the Plus a...
3 search_docs({"query": "education discount for verified students"}) -> [students] Verified students get 40% off the Plus plan. You verify wit...
4 calculate({"expression": "4 * (1 - 40 / 100)"}) -> 2.4...
5 FINAL $2.40. [plans] [students]
stop reason: final_answer
```

Read it as a transcript. Step 1 finds the price. Step 2 searches for the discount, but the top 3 paragraphs are about annual billing and nonprofits, because TF-IDF has no stemming and "student" does not match "students". The policy notices the number is still missing, rephrases (step 3), finds it, calculates 4 × 0.6 = 2.40 and cites both documents it used. A one-shot pipeline cannot recover from a bad first query; an agent can. A question the corpus cannot answer ends differently:

```python
item = next(it for it in items if it["q"] == "Who is the CEO of Quillpad?")
result = run_agent(FakeRagAgentModel(), item["q"], make_tools(retriever), max_observation_chars=1200)
print(short_trace(result))
```

Expected output:

```text
1 search_docs({"query": "Who is the CEO of Quillpad?"}) -> [billing] Quillpad accepts credit cards and bank debit. Invoices are e...
2 FINAL I could not find this in the help center.
```

### Step 4: the eval suite, both systems

Run the agent and the one-shot baseline over all 36 questions and summarise. `accuracy` is over all questions; the interval is a 95 percent bootstrap.

```python
agent_rows = [run_agent_system(it, retriever) for it in items]
shot_rows = [run_one_shot_system(it, retriever) for it in items]

def show(name, rows, citations):
    s = summarize(rows)
    acc, lo, hi = s["accuracy"]
    rec = s["retrieval_recall"][0]
    kinds = {k: round(v, 2) for k, v in by_kind(rows).items()}
    print(f"{name:<9} accuracy {acc:.3f} [{lo:.3f}, {hi:.3f}]  recall {rec:.3f}  by kind {kinds}  "
          f"valid citations {citations(rows)}")

show("agent", agent_rows, lambda rows: f"{sum(cited_ok(r) for r in rows)}/{len(rows)}")
show("one-shot", shot_rows, lambda rows: "n/a")
for split in ("dev", "test"):
    print(split, "agent accuracy:", round(summarize([r for r in agent_rows if r["split"] == split])["accuracy"][0], 3))
```

Expected output:

```text
agent     accuracy 0.944 [0.861, 1.000]  recall 1.000  by kind {'fact': 0.9, 'calc': 1.0, 'unanswerable': 1.0}  valid citations 36/36
one-shot  accuracy 0.722 [0.583, 0.861]  recall 0.982  by kind {'fact': 0.9, 'calc': 0.0, 'unanswerable': 1.0}  valid citations n/a
dev agent accuracy: 1.0
test agent accuracy: 0.917
```

Retrieval recall is high for both (the agent's number counts every document it saw across all its searches), yet the one-shot baseline fails every calc question: the documents were retrieved but nothing in a single read computes a price from them. This is why recall alone is not the finish line. The valid-citation count checks that the agent cited no document it did not retrieve; the one-shot reader cites by source number, so the check does not apply to it.

### Step 5: is the difference real?

Compare the two systems question by question with a paired bootstrap.

```python
import numpy as np
from llm_evals import paired_bootstrap_diff

new = np.array([r["correct"] for r in agent_rows], dtype=float)
old = np.array([r["correct"] for r in shot_rows], dtype=float)
d, lo, hi = paired_bootstrap_diff(new, old)
print(f"agent minus one-shot: {d:+.3f}, 95% interval [{lo:+.3f}, {hi:+.3f}]")
print("questions the agent gets right and one-shot gets wrong:", int(((new == 1) & (old == 0)).sum()),
      "| the reverse:", int(((new == 0) & (old == 1)).sum()))
```

Expected output:

```text
agent minus one-shot: +0.222, 95% interval [+0.083, +0.361]
questions the agent gets right and one-shot gets wrong: 8 | the reverse: 0
```

The interval excludes zero, so the gain is not noise on this set. Nothing went the other way: no question regressed.

### Step 6: error analysis

An average tells you how much is wrong; the failures tell you what to fix. Print every question the agent got wrong.

```python
for it, row in zip(items, agent_rows):
    if not row["correct"]:
        print(it["id"], it["kind"], "|", it["q"])
        print("   gold:", it["answer"] or it["value"], "| answer:", row["answer"], "| docs seen:", row["docs"])
```

Expected output:

```text
q14 fact | How fast does Team support reply?
   gold: 8 business hours | answer: Plus customers get email support with a reply within 2 business days. [support] | docs seen: ['support', 'billing']
q30 fact | Which Android version is the oldest supported?
   gold: Android 10 | answer: I could not find this in the help center. | docs seen: ['sync', 'apps']
```

Two failures, two different causes, neither of which the headline number shows. For the Team support question the retrieved paragraph contains both the Plus and the Team reply times, and the stand-in picked the Plus sentence: the two sentences tie on shared words, a reading error that more retrieval cannot fix. For the Android question the right paragraph was retrieved ("apps" is in the docs seen) but the question and the sentence share only one content word ("Android"; "version", "oldest" and "supported" do not appear in the sentence about Android 10 and later), below the stand-in's two-word minimum, so it declined: an abstention threshold set too strict for this phrasing. A real model would read these differently; what matters is the habit of reading failures, and tagging each as a retrieval, reading or policy error.

### Step 7: a tempting change that the suite blocks

A common tweak is to replace paragraph chunks by fixed windows of 12 words, to make chunks small and precise. Retrieval recall barely moves. Let us see what happens to the answers.

```python
from rag_pipeline import chunk_by_words, load_handbook
from rag_agent import DATA

small = [c for d in load_handbook(DATA / "handbook.md") for c in chunk_by_words(d, 12)]
small_retriever = TfidfRetriever(small)
new_rows = [run_agent_system(it, small_retriever) for it in items]
print("chunks:", len(chunks), "->", len(small))
print("recall (agent, all searches):", round(summarize(agent_rows)["retrieval_recall"][0], 3), "->",
      round(summarize(new_rows)["retrieval_recall"][0], 3))
print("accuracy:", round(summarize(agent_rows)["accuracy"][0], 3), "->", round(summarize(new_rows)["accuracy"][0], 3),
      {k: round(v, 2) for k, v in by_kind(new_rows).items()})
gate = compare(new_rows, agent_rows)
print("gate passed:", gate.passed, "|", gate.reason)
print("regressed questions:", len(gate.regressions))
```

Expected output:

```text
chunks: 28 -> 63
recall (agent, all searches): 1.0 -> 0.964
accuracy: 0.944 -> 0.639 {'fact': 0.6, 'calc': 0.38, 'unanswerable': 1.0}
gate passed: False | possible drop: 95% CI of the change reaches -0.444
regressed questions: 11
```

Recall stays above 0.95 while accuracy falls by about 30 points: a 12-word window cuts sentences in half, so the facts the reader needs (a price and its unit, a limit and its plan) end up in different chunks. Only an end-to-end metric sees this. The gate blocks the change. It stops at the interval rule, and the 11 regressed questions would also trip the second rule (a limit of one regression).

### Step 8: cost

Every extra step re-sends the whole transcript. The trajectory metrics from 13.13, computed from the agent's traces, with tokens estimated at about 4 characters each:

```python
t = summarize(agent_rows)["trajectory"]
print({k: round(v, 3) for k, v in t.items()})
for kind in ("fact", "calc", "unanswerable"):
    rows = [r for r in agent_rows if r["kind"] == kind]
    print(f"{kind:<13} mean searches {np.mean([r['searches'] for r in rows]):.2f}  mean tokens {np.mean([r['tokens'] for r in rows]):.0f}")
```

Expected output:

```text
{'success_rate': 0.944, 'mean_steps': 1.333, 'invalid_tool_rate': 0.0, 'invalid_args_rate': 0.0, 'mean_cost': 665.389}
fact          mean searches 1.00  mean tokens 528
calc          mean searches 1.50  mean tokens 1173
unanswerable  mean searches 1.00  mean tokens 501
```

A calc question costs about twice a fact question in tokens, because each search adds three paragraphs to the next prompt. A router that sends fact questions to the one-shot path would cut most of the cost; that is an exercise.

## Use it

Two substitutions turn this into a real system. First, check our interval against SciPy's:

```python
from scipy.stats import bootstrap

acc, lo, hi = summarize(agent_rows)["accuracy"]
correct = np.array([r["correct"] for r in agent_rows], dtype=float)
res = bootstrap((correct,), np.mean, n_resamples=10_000, confidence_level=0.95, method="percentile", random_state=0)
print(f"ours  [{lo:.3f}, {hi:.3f}]")
print(f"scipy [{res.confidence_interval.low:.3f}, {res.confidence_interval.high:.3f}]")
```

Expected output:

```text
ours  [0.861, 1.000]
scipy [0.861, 1.000]
```

Both are percentile bootstraps of the same data with different random draws, so they can differ in the last digit; here they agree to the three digits printed.

Second, replace the stand-in with a real model, and the TF-IDF retriever with embeddings ([13.3](../03-embeddings-and-vector-search/README.md); [Alammar and Grootendorst 2024](#references) build this with a real embedding model). The loop of [13.7](../07-the-agent-loop/README.md) already takes any function from a list of messages to a string, so only the model function changes. The sketch is not run in this book because it needs a network and a paid key; model names change often, so use a current one from your provider's documentation.

```python
# no-run
# Optional. Needs `pip install anthropic` and an API key in ANTHROPIC_API_KEY.
import anthropic

client = anthropic.Anthropic()
MODEL = "<a current model id from the provider's docs>"      # names change; check the docs

def real_model(messages: list[dict]) -> str:
    system = messages[0]["content"].replace("shop orders", "the Quillpad help center")   # 13.7's prompt names shop orders
    turns = messages[1:]
    reply = client.messages.create(model=MODEL, max_tokens=300, system=system, messages=turns,
                                   stop_sequences=["\nObservation:"])
    return next(b.text for b in reply.content if b.type == "text")

# result = run_agent(real_model, item["q"], make_tools(retriever), max_observation_chars=1200)
```

The stop sequence matters: a ReAct model that is not stopped at `Observation:` will invent the tool's output itself. Expect the numbers to change: a real model will have different failure modes, which is the point of keeping the eval suite fixed.

## Rubric

Use this to grade your own extension (a different corpus, a third tool, a real model). Each line is worth the points shown; 80 or more is a solid capstone.

| Area | Points | Full marks when |
| --- | --- | --- |
| Corpus and eval set | 15 | at least 30 questions of at least three kinds, gold documents listed, an unanswerable group, a dev/test split frozen before tuning |
| Retrieval | 15 | recall@k reported per question kind, with a stated k and the reason for it |
| Agent | 20 | a search tool and at least one other tool, a step limit, repeated-action and format-error guards, a trace for every run |
| Accuracy | 15 | answer accuracy overall and per kind, abstention measured separately, citations checked |
| Statistics | 15 | 95 percent bootstrap intervals, a paired comparison against a baseline, a regression gate |
| Error analysis | 10 | every failure tagged as a retrieval, reading, tool or policy error, with one fix proposed |
| Reproducibility | 10 | seeded, offline by default, runs end to end with one command, tests for scoring and tools |

## Common mistakes

- **Reporting only retrieval recall.** Step 7 shows a change that leaves recall above 0.95 and removes a third of the correct answers. Always run the end-to-end metric.
- **Reading a single number from a small set.** On 36 questions the intervals in Step 4 are 0.14 and 0.28 wide. Report it, and treat differences smaller than the interval as unproven.
- **Tuning on the set you report.** The stand-in here was written with every question in view, so its accuracy is optimistic. Freeze the test split, look at it once.
- **Scoring answers by exact string match only.** Numbers, paraphrases and abstentions need their own rules (see `answer_correct`), otherwise the metric punishes correct answers and rewards lucky ones. For open-ended answers use a judge, and measure the judge ([13.13](../13-evaluating-agents/README.md)).
- **No unanswerable questions.** A system that always answers scores perfectly on a set where every question has an answer, and hallucinates in production.
- **Letting the model write the observation.** If the loop does not stop generation at `Observation:`, the model can invent tool results. Stop on it and let the executor supply the text.
- **Counting only the final call's tokens.** Each step re-sends the transcript; sum over all steps ([13.14](../14-cost-and-latency/README.md)).

## Summary

- An agentic RAG system is a retriever, tools, a loop with guards and a scoring suite; the suite is the part that lets you change the rest safely.
- Measure retrieval (document recall@k), answers (per kind), abstention, citation validity, and cost, each separately: they fail for different reasons.
- Put bootstrap intervals on everything, compare systems with a paired bootstrap, and gate changes on the interval.
- A component metric can stay flat while the end-to-end metric collapses (chunking, Step 7); only the whole-system eval sees it.
- Error analysis beats averages: tag each failure as a retrieval, reading, tool or policy error and fix the commonest first.
- The stand-in model makes the numbers reproducible but not realistic; the harness is what carries over to a real model.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Lewis, P. et al. (2020). Retrieval-augmented generation for knowledge-intensive NLP tasks. *NeurIPS 2020*. https://arxiv.org/abs/2005.11401
- Yao, S. et al. (2023). ReAct: synergizing reasoning and acting in language models. *ICLR 2023*. https://arxiv.org/abs/2210.03629
- Huyen, C. (2025). *AI Engineering*. O'Reilly. (RAG, agents and evaluation)
- Alammar, J. and Grootendorst, M. (2024). *Hands-On Large Language Models*. O'Reilly. (semantic search and RAG)
- Efron, B. and Tibshirani, R. (1993). *An Introduction to the Bootstrap*. Chapman and Hall.
- The earlier chapters of this part: [13.4](../04-retrieval-augmented-generation/README.md), [13.7](../07-the-agent-loop/README.md), [13.13](../13-evaluating-agents/README.md).
