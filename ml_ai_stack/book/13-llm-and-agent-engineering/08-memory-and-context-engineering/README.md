# 13.8 Memory and context engineering

> Track: **Core** · Time: ~75 min · Prerequisites: [13.4 Retrieval-augmented generation](../04-retrieval-augmented-generation/README.md), [13.7 The agent loop](../07-the-agent-loop/README.md)
>
> You will be able to: split a context window into fixed, reserved and usable tokens; compare truncation, rolling summaries and retrieval memory on the same conversation and explain why each fails where it does; score memories by relevance, recency and importance; and keep an agent's long tool outputs and working notes out of the way without losing them.

**Origin.** A model has no memory between calls: everything it "remembers" is text in the prompt. Retrieval-augmented generation ([Lewis et al. 2020](#references)) moved facts from the weights into a store searched per question. Park et al. ([2023](#references), "Generative Agents") gave simulated characters a memory stream scored by recency, importance and relevance, the scheme implemented below. MemGPT ([Packer et al. 2023](#references)) framed the same problem as an operating system moving data between a small fast memory (the context) and a large slow one (external storage). Liu et al. ([2024](#references)) showed that models use information in the middle of a long context less reliably than at its start or end.

## Why this matters

Every call to a model has a hard limit on how much text it can read, and cost and latency grow with every token you send. A chat that runs for an hour, or an agent that makes forty tool calls, outgrows any window. Something has to decide what the model sees. If you decide badly, the assistant forgets the user's allergy, the agent repeats a step it already did, or a 30,000-character web page crowds out the task. This chapter is about making that decision on purpose: a budget, a policy for what to drop, and a store for what must not be lost.

A note on the code. The retrieval and budgeting logic here is real and tested. Two components are **stand-ins** for a language model, defined in [`src/context_memory.py`](src/context_memory.py) and labelled there: `ExtractiveSummarizer` (writes the summary) and `FakeMemoryReader` (answers from the context). They are deterministic rules, so the comparisons below are exactly repeatable. They follow the same interface as the fake models of [13.1](../01-prompting/README.md) to [13.7](../07-the-agent-loop/README.md): a callable from a list of messages to a string. A real model is more flexible and less predictable, so treat the accuracy numbers as a demonstration of mechanisms, not a benchmark.

## Intuition

Think of the context window as a desk of fixed size. Some of it is always taken: the instructions you pinned there (the system prompt and tool definitions) and a clear patch kept free for the reply. What is left holds the conversation. When the conversation no longer fits, you have three moves:

| Move | What you keep | What you lose |
| --- | --- | --- |
| **Truncate** (sliding window) | the newest turns, verbatim | everything older, including facts stated once at the start |
| **Summarise** | a short text of what mattered | exact wording, and anything the summariser judged unimportant |
| **Retrieve** | the stored turns most relevant to the current question | anything the search fails to find, plus a search cost per question |

A fourth move changes what goes onto the desk in the first place: **offload** big tool outputs to a file and put only a handle and a preview in the context, and keep a **scratchpad** of short notes that is re-inserted on every step and so cannot be trimmed away with the history.

```mermaid
flowchart LR
  H[Full history] --> T[Truncate or summarise]
  S[(Memory store)] --> R[Retrieve top-k for the question]
  P[Scratchpad notes] --> C
  T --> C[Context: system + notes + summary + memories + recent turns + question]
  R --> C
  C --> M[Model call]
  M --> A[Reply or tool call]
  A -->|new facts, big outputs| S
```

## The idea, precisely

**Budget.** For a window of W tokens, a reserve R for the reply and a fixed part F (system prompt plus tool definitions, resent on every call), the space left for everything else is

```text
available = W - R - F
```

Tool definitions count against F on every call: twelve tools of 150 tokens each cost 1,800 tokens before the conversation starts. If `available` is zero or negative, the configuration is invalid, and the code raises an error rather than silently sending a request the provider will reject.

**Counting tokens.** We use the rule of thumb of about 4 characters per token for English, plus 4 tokens of overhead per message. Both are assumptions of this chapter. A real tokenizer ([12.2](../../12-llms/02-tokenization/README.md)) gives exact counts and differs by model; for any limit that matters, count with the provider's own tokenizer.

**Truncation** keeps the longest suffix of the history that fits. It is the simplest policy and fails predictably: whatever was said first is forgotten first, and the first message is often the one stating the goal.

**Summary memory** keeps recent turns verbatim and, when they outgrow their budget, folds the oldest half into a running summary: `summary_new = summarise(summary_old, old_turns)`. It costs one model call per fold (the stand-in counts them) and is lossy by construction. Two failure modes matter. *Dropped details*: whatever the summariser does not consider a fact is gone. *Stale facts*: if the summary says "budget 500" and a later turn says "budget 300", the summariser must replace the first, not append the second.

**Retrieval memory** stores each user statement outside the context and, per question, puts the best k into the prompt. Following Park et al. (2023), a memory's score combines three parts, each min-max scaled to [0, 1] across the stored items:

```text
score = w_rel · relevance + w_rec · recency + w_imp · importance
relevance  = cosine(tfidf(memory), tfidf(question))
recency    = decay ** (now - step)
importance = a rating of how much the memory matters, from 0 to 1
```

The half-life of recency is ln(0.5) / ln(decay) turns: `decay = 0.99` halves it every 69 turns ([exercise 4](exercises.md)). Relevance alone cannot tell "my budget is 500" from "my budget is now 300", since both match the question equally well; recency is what separates them, and that is why the three parts are combined.

**Placement.** Liu et al. (2024) found that accuracy on multi-document question answering was highest when the relevant document was first or last in the context and dropped when it was in the middle. Their tests used particular models and tasks, so treat it as a tendency, not a law. `order_for_attention` puts the best items at the two ends.

**Offloading and scratchpads.** A tool result can be far larger than anything the model needs to read in full. Store it, show a preview and a handle, and give the model a `read_artifact(handle, start, length)` tool to read more on demand. A scratchpad is the converse: short notes the agent writes for itself ("order id: 4412, refund approved"), kept outside the message list and re-inserted into every prompt, so that trimming the history cannot delete them.

## Build it

### Step 1: the budget

```python
from context_memory import ContextBudget, count_tokens

budget = ContextBudget(window=4096, reserve_output=500, fixed=200 + 12 * 150)
print("fixed part:", budget.fixed, "tokens")
print("available for conversation:", budget.available, f"({budget.available / budget.window:.0%} of the window)")
print("history / retrieved if a quarter is kept for retrieval:", budget.split(0.25))
print(count_tokens("a" * 400), "tokens for 400 characters")
```

Expected output:

```text
fixed part: 2000 tokens
available for conversation: 1596 (39% of the window)
history / retrieved if a quarter is kept for retrieval: (1197, 399)
100 tokens for 400 characters
```

### Step 2: a conversation with facts to remember

`make_conversation` builds 40 exchanges. Five facts arrive in the first five (a budget, an allergy, a past trip, a sister's name, a seat preference), then filler chat, and at exchange 20 the user changes their budget. At the end we ask five questions, each with a known answer.

```python
from context_memory import QUESTIONS, make_conversation, messages_tokens, sliding_window

turns = make_conversation()
print(len(turns), "turns,", sum(t.tokens for t in turns), "tokens in total")
for q, gold in QUESTIONS:
    print(f"{q:36} -> must contain {gold!r}")
```

Expected output:

```text
80 turns, 792 tokens in total
What is my budget?                   -> must contain '300'
What am I allergic to?               -> must contain 'peanuts'
Where did I take a trip last May?    -> must contain 'Lisbon'
What is my sister's name?            -> must contain 'Marta'
Which seats do I prefer on flights?  -> must contain 'window'
```

### Step 3: truncation

Give the history a budget of 300 tokens (far less than the 792 it needs) and keep the newest turns that fit.

```python
window = sliding_window(turns, 300)
print("kept", len(window), "turns, indices", window[0].index, "to", window[-1].index,
      f"({sum(t.tokens for t in window)} tokens)")
print("oldest kept turn:", window[0].text)
```

Expected output:

```text
kept 29 turns, indices 51 to 79 (288 tokens)
oldest kept turn: Got it.
```

Every fact lives in the first ten turns or at turn 40, so none of them is inside the window. Section "Compare the strategies" measures what that costs.

### Step 4: rolling summary

```python
from context_memory import ExtractiveSummarizer, RollingSummaryMemory

summarizer = ExtractiveSummarizer(max_tokens=100)
memory = RollingSummaryMemory(summarizer, recent_tokens=220)
for turn in turns:
    memory.add(turn)
print("summariser calls:", summarizer.calls, "| turns kept verbatim:", len(memory.recent))
print(memory.summary)
```

Expected output:

```text
summariser calls: 6 | turns kept verbatim: 12
Summary of the earlier conversation:
- I am allergic to peanuts.
- My sister's name is Marta.
- I prefer window seats on flights.
- Actually, my budget is now 300 dollars.
```

Look at what the summary holds and what it does not. It holds the newer budget (300) and not the old one, because both statements fill the same slot ("budget") and the stand-in keeps the latest. The trip to Lisbon is gone, because "Last May I took a trip to Lisbon." matches none of the patterns the stand-in treats as a fact. A real summariser fails in the same shape with different details, and you only find out by testing it on questions, as below.

### Step 5: retrieval memory

Store every user turn, then search with and without the recency and importance terms.

```python
from context_memory import MemoryStore

store = MemoryStore(decay=0.99)
for t in turns:
    if t.role == "user":
        store.add(t.text, t.index)
question = "What is my budget?"
print("relevance only:")
for item, score in store.search(question, 3, now=80, w_rec=0, w_imp=0):
    print(f"  {score:.2f}  step {item.step:2d}  {item.text}")
print("relevance + recency + importance:")
for item, score in store.search(question, 3, now=80):
    print(f"  {score:.2f}  step {item.step:2d}  {item.text}")
```

Expected output:

```text
relevance only:
  1.00  step  0  My budget is 500 dollars.
  0.79  step 40  Actually, my budget is now 300 dollars.
  0.47  step  6  My sister's name is Marta.
relevance + recency + importance:
  2.21  step 40  Actually, my budget is now 300 dollars.
  2.00  step  0  My budget is 500 dollars.
  1.52  step  6  My sister's name is Marta.
```

With relevance alone, the old budget (step 0) and the new one (step 40) both score high, and the old one is ranked first only because its sentence is shorter, so the word "budget" carries a larger share of its normalised vector. Adding recency moves the new statement to the top. Importance does little here: the stand-in rates anything that looks like a stated fact at 0.9 and everything else at 0.2. In a real system a model rates importance, which costs a call per stored memory.

### Step 6: compare the strategies

`context_for` builds the messages a model would see under each strategy with the same 300-token history budget, and `evaluate_strategy` asks the five questions.

```python
from context_memory import evaluate_strategy

print(f"{'strategy':10} accuracy  mean context tokens")
for strategy in ("last_n", "summary", "retrieval", "hybrid"):
    acc, tokens = evaluate_strategy(strategy, turns, history_tokens=300)
    print(f"{strategy:10} {acc:8.0%}  {tokens:8.0f}")
acc, tokens = evaluate_strategy("last_n", turns, history_tokens=1000)
print(f"last_n with everything fitting (1000 tokens): {acc:.0%}, {tokens:.0f} tokens")
```

Expected output:

```text
strategy   accuracy  mean context tokens
last_n           0%       319
summary         80%       267
retrieval      100%       266
hybrid         100%       163
last_n with everything fitting (1000 tokens): 100%, 823 tokens
```

- **Truncation** answers nothing right at this budget; it only works when the whole conversation fits, and then it costs the most tokens.
- **Summary** gets four of five: it loses the trip.
- **Retrieval** gets all five, but look at its context: it holds both budget statements ("500" and "300"). The answer is right because our reader breaks ties in favour of the later sentence. A real model has to resolve the conflict itself and may not; storing facts by slot and overwriting them avoids the conflict ([exercise 3](exercises.md) shows why "newest wins" is itself a rule that can be wrong).
- **Hybrid** (a short summary, a few retrieved memories, recent turns) gets all five with the fewest tokens.

Here is the context the hybrid strategy builds for "What is my budget?":

```python
from context_memory import context_for, FakeMemoryReader
messages = context_for("hybrid", turns, "What is my budget?", history_tokens=300)
print(messages[0]["content"])
print("... plus", len(messages) - 2, "recent turns, then the question")
print("reply:", FakeMemoryReader()(messages))
```

Expected output:

```text
You are a helpful assistant. Use what the user told you earlier.

Summary of the earlier conversation:
- I am allergic to peanuts.
- My sister's name is Marta.
- I prefer window seats on flights.
- Actually, my budget is now 300 dollars.
... plus 8 recent turns, then the question
reply: Actually, my budget is now 300 dollars.
```

### Step 7: offloading and a scratchpad

```python
from context_memory import ArtifactStore, Scratchpad, offload

store = ArtifactStore()
page = "Refund policy. " + "Items can be returned within 30 days of delivery. " * 40
shown = offload(page, store)
print(len(page), "characters ->", len(shown), "in the context")
print(shown)
print("read back:", store.read("art_1", start=15, length=50))

pad = Scratchpad(max_tokens=60)
pad.write("order id", "4412")
pad.write("refund", "approved, 30 dollars")
evicted = pad.write("order id", "4413")
print(pad.render())
print("evicted:", evicted)
```

Expected output:

```text
2015 characters -> 210 in the context
Refund policy. Items can be returned within 30 days of delivery. Items can be returned within 30 days of delivery. Items ...[2015 characters stored as art_1; read more with read_artifact(handle, start, length)]
read back: Items can be returned within 30 days of delivery. 
Notes so far:
- refund: approved, 30 dollars
- order id: 4413
evicted: []
```

The 2,015-character page costs the context about 53 tokens (210 characters) instead of about 504, and the model can still page through the original with `read_artifact`. The scratchpad holds the note even after the history that produced it is trimmed; its own size is capped, and the oldest note is evicted first (nothing was evicted here, and rewriting `order id` moved it to the end).

### Step 8: when two memories disagree

Memories pile up over weeks, and some contradict each other: "moved to Lyon" after "lives in Paris". A store that returns both without saying which is newer leaves the model to guess. [`src/memory_conflicts.py`](src/memory_conflicts.py) builds a probe set of 60 people with three facts each (city, employer, pet), a later contradicting fact for about half of them, and questions about the current value and the one before. Seventy percent of the later facts are real changes; thirty percent are temporary ("is visiting Lyon for a week"), where the older value is still the current one. Four ways to handle it:

- **No conflict handling:** keep everything, undated; the reader sees the facts in whatever order retrieval returns them.
- **Newest wins:** one fact per slot, the latest replaces the earlier ones.
- **Keep both with dates:** store every fact with its date and let the reader decide.
- **Ask the user:** when the stored facts for a slot disagree and the question is about the present, ask a clarifying question instead of guessing.

```python
from memory_conflicts import STRATEGIES, evaluate, make_probe_set

people, questions = make_probe_set(60, seed=0)
n_current = sum(q["kind"] == "current" for q in questions)
n_before = len(questions) - n_current
conflicted = sum(q["kind"] == "current" and q["conflict"] for q in questions)
print(f"{len(questions)} questions: {n_current} about the present ({conflicted} on a slot with a contradiction), {n_before} about the earlier value")
print(f"{'strategy':22s} {'current':>8s} {'before':>8s} {'asks per 100 questions':>24s}")
for name in STRATEGIES:
    r = evaluate(name, people, questions)
    print(f"{name:22s} {r['current']:>8.2f} {r['before']:>8.2f} {r['asked_per_100']:>24.1f}")
```

Expected output:

```text
242 questions: 180 about the present (89 on a slot with a contradiction), 62 about the earlier value
strategy                current   before   asks per 100 questions
no conflict handling       0.77     0.47                      0.0
newest wins                0.85     0.00                      0.0
keep both with dates       1.00     1.00                      0.0
ask the user               1.00     1.00                     36.8
```

Without handling, the reader is right about the present in about three quarters of the cases and on the earlier value about half the time: with the facts in arbitrary order and no dates it is guessing whenever they disagree. Newest-wins fixes most of the present but gets every temporary change wrong (a week's visit overwrote the home city), and it cannot answer a question about the past at all, because the old value was thrown away. Keeping both with dates answers both kinds, here because the reader is built to read the dates and the wording; a real model is less reliable at that, so measure it. Asking the user is exact for the present, at the price of an interruption in about a third of the questions, which is more than a person will tolerate if the same question keeps coming back: ask once, then store the answer as a dated fact.

The right policy depends on the slot. A residence, a job and a diet change for good and a newest-wins rule is cheap; an allergy or a deadline should be kept with its history and confirmed when it changes; a preference stated "for this trip" should not overwrite the standing one at all. Whatever you choose, store the date and the source with every fact ([13.18](../18-ai-application-architecture-and-observability/README.md) logs the same kind of provenance for prompts) so that a wrong answer can be traced back to the fact that caused it.

## Use it

The relevance score is plain TF-IDF cosine similarity, so scikit-learn's `TfidfVectorizer` should give the same numbers. Check ours against it:

```python
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from context_memory import tfidf_vectors

texts = [t.text for t in turns if t.role == "user"]
mine_docs, mine_q = tfidf_vectors(texts, "What is my budget?")
vec = TfidfVectorizer()
ref_docs = vec.fit_transform(texts)
ref_q = vec.transform(["What is my budget?"])
print("same relevance scores:", np.allclose(mine_docs @ mine_q, (ref_docs @ ref_q.T).toarray().ravel()))
```

Expected output:

```text
same relevance scores: True
```

In production the pieces are swapped for real components, with the same structure. Provider names and parameters change quickly; the sketch below is the shape as of 2026 and is optional (it needs an API key and is not run here):

```python
# no-run
# 1. Count tokens exactly with the provider's tokenizer or token-counting endpoint, not len(text) / 4.
# 2. When history_tokens > budget: ask a model to write the summary.
summary_reply = client.messages.create(
    model=MODEL,
    max_tokens=300,
    system="Summarise the conversation so far. Keep every stated fact, name, number and open task. "
           "If a fact changed, keep only the newest value.",
    messages=old_turns,
)
summary = next(b.text for b in summary_reply.content if b.type == "text")
# 3. Long-term memory: embed each fact (13.3) and search a vector store per question; combine the
#    cosine score with recency and importance as above.
# 4. Some providers also offer prompt caching: a long, unchanging prefix (system prompt, tools,
#    early history) is billed at a lower rate on repeated calls. Keep the stable part first
#    and the changing part last so the prefix stays identical (see 13.14).
```

**Compaction in long-running agents.** The rolling summary of Step 4 is what agent harnesses call *compaction*: when the context nears its limit, the harness asks the model to summarise the conversation so far (decisions, open tasks, file paths, errors still unresolved), replaces the old turns with that summary, and continues. Two rules make it safe: keep the most recent turns and every tool result the next step depends on verbatim, and write important state to files or a memory store (Step 7) before compacting, so nothing that matters lives only in the summary. Several providers now offer server-side compaction and "context editing" that clears old tool results automatically; check what yours does before building your own.

**Sharing context between agents.** In a multi-agent system ([13.10](../10-multi-agent-systems/README.md)) each sub-agent should get a short brief written for it (the goal, the constraints, what to return), not the orchestrator's whole history. The orchestrator keeps the full context; sub-agents return condensed results; shared facts go into a store that every agent reads, with the source and time of each entry, so that two agents do not act on different versions of the same fact (Step 8).

## Common mistakes

- **Dropping the start of the conversation.** A plain sliding window forgets the first message, which often states the goal or a constraint. Pin it, or make sure the summary or notes carry it ([exercise 2](exercises.md)).
- **Forgetting the fixed cost.** System prompt and tool definitions are resent on every call. Twelve tools can take almost half of a 4k window; measure `fixed` before you design the history policy.
- **Treating the summary as a faithful copy.** Summaries drop details and can keep outdated facts. Evaluate any summariser on questions whose answers you know, before and after a fact changes, as Step 6 does.
- **Retrieving by relevance only.** Two statements about the same thing, one old and one new, score the same. Add recency, or store facts by slot and overwrite ([exercise 3](exercises.md)).
- **Pasting whole tool outputs into the history.** One large web page can fill the window and be resent on every later step. Offload it and give the agent a way to read parts back ([exercise 5](exercises.md)).
- **Letting contradictions pile up unlabelled.** Two undated facts about the same slot make the model guess. Date every fact; decide per slot whether the newest wins, both are kept or the user is asked; and do not let a temporary statement overwrite a standing one.
- **Trusting a long window to be used well.** A larger limit does not mean the model uses every token equally; put what matters at the start or end and keep the context short.

## Summary

- The window is a budget: `available = window - reserve_output - fixed`. System prompt and tools are paid on every call.
- Truncation forgets the oldest content first; summaries are lossy and can be stale; retrieval needs a good score and can miss.
- A memory's score combines relevance, recency (`decay ** age`) and importance, each scaled to [0, 1] (Park et al. 2023). Recency separates an old fact from its replacement.
- Strong designs combine moves: a short summary, retrieved memories and recent turns, with a token cap on each part.
- Offload large tool outputs behind a handle, keep a capped scratchpad for notes, and put key items at the start or end of the context.
- Evaluate memory with questions whose answers you know, including facts that changed.
- Facts that contradict each other need a policy: newest-wins is cheap but loses history and mishandles temporary statements; keeping both with dates answers both kinds of question; asking the user is exact but interrupts.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Lewis, P., et al. (2020). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. *NeurIPS 2020*. https://arxiv.org/abs/2005.11401
- Park, J. S., O'Brien, J. C., Cai, C. J., Morris, M. R., Liang, P., Bernstein, M. S. (2023). Generative Agents: Interactive Simulacra of Human Behavior. *UIST 2023*. https://arxiv.org/abs/2304.03442
- Packer, C., et al. (2023). MemGPT: Towards LLMs as Operating Systems. https://arxiv.org/abs/2310.08560
- Liu, N. F., et al. (2024). Lost in the Middle: How Language Models Use Long Contexts. *Transactions of the ACL, 12*. https://arxiv.org/abs/2307.03172
- Huyen, C. (2025). *AI Engineering*. O'Reilly. (Chapters on RAG, agents and memory, and context construction.)
