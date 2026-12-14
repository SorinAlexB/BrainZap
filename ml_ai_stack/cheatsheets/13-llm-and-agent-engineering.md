# Cheatsheet: Part 13, LLM and agent engineering

## Formulas
- **Accuracy SE**: √(p(1−p)/n) for accuracy p on n items; Wilson interval for small n, centre (p + z²/2n)/(1 + z²/n) with z = 1.96 for 95%; compare prompts on the same items with McNemar's test (only the items where they disagree).
- **Embeddings**: for unit vectors a, b: ‖a − b‖² = 2 − 2cos(a, b), so cosine, dot product and Euclidean distance rank identically. IVF cost ≈ nlist + nprobe·N/nlist, with N stored vectors, nlist k-means lists and nprobe lists scanned per query; check recall@k (share of the true top k found) against brute force.
- **RRF**: score(d) = Σ over retrievers of 1/(60 + rank of d in that retriever's list). **nDCG@k** discounts relevance by log₂(rank + 1) and normalises by the ideal ordering. BM25 uses term-frequency saturation (k1) and length normalisation (b).
- **Agent loop**: input tokens of an n-step run grow like n²; reliability of an n-step run decays like pⁿ when each step succeeds with probability p.
- **Memory score**: relevance + recency (`decay ** age`) + importance, each in [0, 1] (Park et al. 2023). Window budget: `available = window - reserve_output - fixed`.
- **MCP**: JSON-RPC 2.0; N + M integrations instead of N × M (N host apps, M servers); error codes −32700 to −32603; `initialize` then `notifications/initialized`.
- **Majority voting** over n independent agents, each correct with probability p > 0.5, beats one agent (Condorcet).
- **pass@k and pass^k**, per task run n times with c successes: pass@k = 1 − C(n−c, k)/C(n, k) (at least one of k succeeds; capability); pass^k = C(c, k)/C(n, k) (all k succeed; reliability, Yao et al. 2024). Average each over tasks; do not plug the pooled rate into pᵏ.
- **Evals**: a 0/1 metric near 90% on 200 examples has a bootstrap CI of about ±4 points; use a paired bootstrap to compare versions. Cohen's κ = (p_o − p_e)/(1 − p_e), observed agreement p_o against chance agreement p_e, checks a judge against human labels.
- **Cost**: (input · p_in + output · p_out)/10⁶, with token counts and prices p_in, p_out per million tokens. An agent resending its history over n steps sends n·S + s·n(n+1)/2 + o·n(n−1)/2 input tokens (S system-prompt tokens, s new input tokens such as a tool result and o output tokens added per step). Latency = TTFT (time to first token) + TPOT (time per output token) × (output tokens − 1); Little's law L = λW (requests in flight = arrival rate × time in system).

## Use X when
- Prompting: system rules, task, allowed outputs, format, examples, delimited input; iterate on dev, score once on test.
- Structured output: a JSON Schema contract plus validation with error paths and a capped repair loop; constrained decoding when the format must be guaranteed (content is still unchecked).
- Vector search: brute force as ground truth and for small N; IVF/approximate indexes at scale.
- Retrieval: dense embeddings for synonyms, BM25 for exact identifiers; hybrid with RRF when retrievers fail on different queries; rerank a shortlist.
- Tools: the executor validates every call and returns errors as results; side-effect tools need an approval or policy gate outside the model.
- Agents: several exits (final answer, step budget, token budget, repeated-action detection, unparseable-reply limit); retry only transient errors with exponential backoff.
- Multi-agent only for context isolation, parallelism or specialization.
- Coding agents: run in a sandbox with hidden tests (FAIL_TO_PASS plus PASS_TO_PASS).
- Cost: prompt caching for repeated prefixes; exact caches are safe; routing and cascades only if checked on an eval set.

## Pitfalls
- Wording and example order alone move accuracy; treat a gain smaller than that spread as noise.
- A wrong answer with no relevant chunk in the prompt is a retrieval error; with one present, a generation error. Faithfulness is not correctness; include unanswerable questions.
- Prompt injection exists because instructions and data share one channel. Filters are evaded by paraphrase, translation, encoding and typos. Defense that holds: limit capabilities; break the trifecta of private data, untrusted content and external communication.
- Multi-agent systems use many more tokens (about 15× a chat in one published report); correlated agents erase the voting gain; debate toward the majority can silence a correct minority.
- LLM judges have position, verbosity and self-preference biases: check swap consistency and Cohen's κ.
- Visible tests can be gamed (reward hacking). Pure-Python limits are damage control, not security.
- MCP standardizes the plumbing, not the safety of what flows through it.
- A component metric can stay flat while the end-to-end metric collapses.

## Chapters

| Chapter | Title | Track |
|---|---|---|
| [13.1](../book/13-llm-and-agent-engineering/01-prompting/README.md) | Prompting | Core |
| [13.2](../book/13-llm-and-agent-engineering/02-structured-output/README.md) | Structured output | Core |
| [13.3](../book/13-llm-and-agent-engineering/03-embeddings-and-vector-search/README.md) | Embeddings and vector search | Core |
| [13.4](../book/13-llm-and-agent-engineering/04-retrieval-augmented-generation/README.md) | Retrieval-augmented generation | Core |
| [13.5](../book/13-llm-and-agent-engineering/05-advanced-rag/README.md) | Advanced RAG: reranking, hybrid search, chunking | Deep |
| [13.6](../book/13-llm-and-agent-engineering/06-tool-use/README.md) | Tool use and function calling | Core |
| [13.7](../book/13-llm-and-agent-engineering/07-the-agent-loop/README.md) | The agent loop | Core |
| [13.8](../book/13-llm-and-agent-engineering/08-memory-and-context-engineering/README.md) | Memory and context engineering | Core |
| [13.9](../book/13-llm-and-agent-engineering/09-model-context-protocol/README.md) | The Model Context Protocol | Core |
| [13.10](../book/13-llm-and-agent-engineering/10-multi-agent-systems/README.md) | Multi-agent systems | Deep |
| [13.11](../book/13-llm-and-agent-engineering/11-coding-and-computer-use-agents/README.md) | Coding and computer-use agents | Deep |
| [13.12](../book/13-llm-and-agent-engineering/12-guardrails/README.md) | Guardrails and prompt injection | Core |
| [13.13](../book/13-llm-and-agent-engineering/13-evaluating-agents/README.md) | Evaluating LLM apps and agents | Core |
| [13.14](../book/13-llm-and-agent-engineering/14-cost-and-latency/README.md) | Cost and latency | Deep |
| [13.15](../book/13-llm-and-agent-engineering/15-capstone-rag-agent/README.md) | Capstone: a RAG agent with evals | Core |

[Part README](../book/13-llm-and-agent-engineering/README.md). Core = Fast track; Deep = Full track only.

