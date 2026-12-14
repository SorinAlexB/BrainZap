# 17.4 The frontier as of 2026

> Track: **Core** · Time: ~75 min · Prerequisites: [17.1 A history of AI](../01-history-of-ai/README.md), [17.2 How to read a paper](../02-reading-papers/README.md), [12.8 Pretraining and scaling laws](../../12-llms/08-pretraining-and-scaling-laws/README.md), [12.16 Reasoning models and test-time compute](../../12-llms/16-reasoning-models/README.md), [12.18 Inference](../../12-llms/18-inference-optimization/README.md)
>
> You will be able to: describe where large-scale AI stood in November 2026, with a source for each named claim, separate what is well established from what is contested or unknown, do the arithmetic behind training-compute, memory and sampling claims, and set up a sustainable way to keep up.

**Origin.** This is a dated snapshot, not a settled history. It was written in November 2026. Named systems and dated events stop at the end of 2025, because those could be checked against primary sources; for 2026 the chapter gives the EU regulatory dates and a few figures from the Stanford AI Index 2026, each with its source, and tells you how to check anything newer yourself. Every recent fact carries an "as of November 2026" note. Anything you read here about a "current" model or leaderboard is out of date the day you read it, and the chapter is built so that this matters less than the method.

## Why this matters

The frontier is where hype is thickest and evidence thinnest. A practitioner needs a calibrated picture: which capabilities have been demonstrated by several independent groups, which rest on one lab's announcement, and which are forecasts. The arithmetic in this chapter, such as how much compute a training run costs or how much memory a long context takes, lets you check a claim in a few lines instead of trusting a press release. Combined with the paper-reading skills of [17.2](../02-reading-papers/README.md), it is the difference between following the field and being carried along by it.

## Intuition

Sort every frontier claim into one of three bins before you form an opinion.

| Bin | What it means | Example from this chapter |
|---|---|---|
| Established | Shown by several independent groups, with a mechanism or a consistent empirical pattern | Language-model loss falls smoothly as a power law with scale, in the ranges studied |
| Contested | Evidence exists but depends on setup, benchmark or measurement | How much of a benchmark gain reflects reasoning rather than memorised test data |
| Unknown | No evidence yet, or only forecasts | Any statement about what a system not yet built will do |

Most disagreement in public discussion comes from mixing the bins: quoting a forecast as if it were a measurement, or dismissing an established result because a nearby claim is contested.

## The idea, precisely

### Scale, and the arithmetic of it

Kaplan et al. (2020) found that the loss of a transformer language model falls as a power law in model size, dataset size and training compute over several orders of magnitude, and Hoffmann et al. (2022) re-examined how to split a fixed compute budget between parameters and tokens. They trained a 70-billion-parameter model, Chinchilla, on 1.4 trillion tokens, and reported that it outperformed the 280-billion-parameter Gopher, which was trained on 300 billion tokens with a similar compute budget. A rule of thumb often read from their results is about 20 training tokens per parameter for compute-optimal training, though it is an approximation and later work refines it. Sutton's essay "The Bitter Lesson" (2019) argued that, over the history of AI, general methods that scale with computation have repeatedly beaten methods that build in human knowledge; it is an opinion essay, and a useful lens rather than a theorem.

Training compute for a dense transformer is approximated by C ≈ 6·N·D floating-point operations, with N parameters and D training tokens: about 2 operations per parameter per token forward and 4 backward. Combining it with D = r·N for r tokens per parameter gives N = √(C / (6r)). You will check this in Build it.

Two limits are discussed in the literature: the supply of human-written text, which Villalobos et al. (2024) projected would be fully used between about 2026 and 2032 if training trends continued (a projection, hence contested), and the cost of compute and energy. Both are reasons many labs turned to the techniques below.

### Post-training and reasoning

A pretrained model predicts text; a useful assistant is shaped afterwards. Ouyang et al. (2022) fine-tuned GPT-3 with human feedback ([12.14](../../12-llms/14-rlhf/README.md)), and Rafailov et al. (2023) showed that a simpler loss, direct preference optimization, can replace the reinforcement-learning step in preference training.

Wei et al. (2022) showed that prompting a model to write intermediate reasoning steps (chain of thought) improved performance on multi-step problems. OpenAI announced its o1 model on 12 September 2024 as a model trained with reinforcement learning to reason before answering, and DeepSeek published DeepSeek-R1 in January 2025 with a technical report describing reinforcement learning against rule-based, checkable rewards on problems with verifiable answers. Snell et al. (2024) studied how performance on hard prompts changes with extra computation at inference time, and argued that it can be more effective than scaling parameters for some problems. Two public landmarks from 2025 show the same thread. OpenAI released GPT-5 on 7 August 2025, which it described as a system that unifies fast replies with reasoning (TechCrunch, 7 August 2025). On 21 July 2025 Google DeepMind reported that an advanced version of Gemini with Deep Think solved five of the six problems of the 2025 International Mathematical Olympiad for 35 of 42 points, a gold-medal standard, with solutions graded and certified by the IMO coordinators using the same criteria as for students (DeepMind blog, 21 July 2025); OpenAI announced an experimental model with a gold-medal-standard result the same week, which we do not rely on here because we did not check its primary source. Two labs reaching olympiad-level mathematics with reinforcement-learned reasoning is the best 2025 example of an established result in the first bin. The common thread, now widely adopted, is that capability can be bought at inference time with longer reasoning and repeated sampling, not only at training time. The cost is latency and money per query.

What is established: training on verifiable rewards and spending more inference compute improves accuracy on mathematics, programming and similar checkable tasks, in results from multiple labs. What is contested is how far this transfers to tasks without a checkable answer, and how the gains split between genuinely new skill and better use of what the base model already had.

### Open weights, sparsity and efficient serving

Alongside closed systems, models with downloadable weights became a major part of the field: LLaMA (Touvron et al., 2023), Mistral 7B (Jiang et al., 2023) and DeepSeek-V3 (DeepSeek-AI, December 2024), among others. Several recent large models use mixture-of-experts layers (Shazeer et al., 2017; Jiang et al., 2024), which route each token to a few of many expert sub-networks, so the parameters used per token are a fraction of the total ([12.9](../../12-llms/09-mixture-of-experts/README.md)).

Serving cost drove a family of efficiency techniques: FlashAttention (Dao et al., 2022), grouped-query attention (Ainslie et al., 2023), quantisation, and speculative decoding (Leviathan et al., 2023); see [12.18](../../12-llms/18-inference-optimization/README.md). The key cost for long contexts is the key-value cache, which stores a key and a value vector for each key-value head, in every layer, for every token, and grows linearly with context length and batch size.

### Multimodality, tools and agents

GPT-4 (2023) accepted image and text inputs, and contrastive image-text training (CLIP, Radford et al., 2021) had earlier shown that images and text can share an embedding space. Language models were also given tools: Yao et al. (2022) proposed interleaving reasoning with actions (ReAct), and Schick et al. (2023) trained a model to decide when to call external APIs. Anthropic released the Model Context Protocol in November 2024 as an open standard for connecting models to tools and data ([13.9](../../13-llm-and-agent-engineering/09-model-context-protocol/README.md)). Software-engineering agents are evaluated on benchmarks such as SWE-bench (Jimenez et al., 2023), built from real repository issues; scores on it rose quickly, and the questions of [17.2](../02-reading-papers/README.md) apply in full: what budget, how many runs, which baseline, whether the benchmark leaked.

Reliability over long sequences of actions remains a recognised weakness, because per-step errors compound, and so does security: Greshake et al. (2023) described indirect prompt injection, where instructions hidden in retrieved content hijack an application ([13.12](../../13-llm-and-agent-engineering/12-guardrails/README.md)).

### Science

The line of work behind AlphaFold 2 (see [17.1](../01-history-of-ai/README.md)) continued with AlphaFold 3 (Abramson et al., 2024), which predicts the structures of complexes of proteins with other molecules. GraphCast (Lam et al., 2023) is a learned weather-forecasting model that the authors report outperforms the leading operational deterministic system on most of the verification targets they tested. Both are examples where a learned model matched or exceeded an established scientific pipeline on a defined benchmark; each paper states its scope.

### Interpretability, safety and governance

Mechanistic interpretability ([16.4](../../16-safety-ethics-law/04-mechanistic-interpretability/README.md)) made progress by decomposing activations with sparse autoencoders into more interpretable features, first on small models (Bricken et al., 2023) and then on a production-scale model (Templeton et al., 2024). Whether this will give reliable explanations of model behaviour is an open question. Alignment methods are covered in [16.5](../../16-safety-ethics-law/05-alignment/README.md).

On regulation, the EU AI Act entered into force on 1 August 2024. Its prohibitions and AI-literacy duties applied from 2 February 2025, and obligations for providers of general-purpose AI models from 2 August 2025. The Digital Omnibus on AI, Regulation (EU) 2026/1744, was published in the Official Journal on 24 July 2026 and has been in force since 27 July 2026. It moves the high-risk obligations to 2 December 2027 (stand-alone Annex III systems) and 2 August 2028 (systems that are safety components of Annex I products). The Article 50 transparency duties still apply from 2 August 2026, and marking of synthetic content for generative systems already on the market before that date is due by 2 December 2026 (as of November 2026; White & Case summary and the Regulation, listed in the references). [16.6](../../16-safety-ethics-law/06-ai-regulation/README.md) gives the full timeline; check the Official Journal for any later amendment.

### Reported in 2026

The Stanford AI Index 2026 report (Stanford HAI, 2026) collects measurements of the previous year. Its web page reports, in chart captions that we read on 29 November 2026 (as of November 2026), that US AI investment reached $285.88 billion in 2025 against $20.92 billion in Europe and $12.41 billion in China, that reported AI incidents reached a record 362 in 2025, and that accuracy on the OSWorld computer-use benchmark rose from about 5% in 2024 to 66.3% in 2025, still below the 72.35% human baseline. These are secondary summaries of the report's own data and definitions (what counts as "AI investment" or an "incident" is set by the report), so read the report before quoting them. Newer model releases and leaderboards of 2026 are not listed here because we did not confirm them against primary sources.

### What is not settled

- **Reliability.** Language models can state falsehoods fluently; Ji et al. (2023) survey hallucination in text generation. Mitigations reduce it; none removes it.
- **Evaluation.** Benchmarks saturate, can leak into training data, and measure narrow things ([12.19](../../12-llms/19-evaluating-llms/README.md), [13.13](../../13-llm-and-agent-engineering/13-evaluating-agents/README.md)).
- **Data and cost.** The data-supply and energy limits above.
- **Long-horizon autonomy.** How reliably systems can pursue multi-hour goals.
- **Understanding.** Why large networks generalise, and what they represent internally.
- **Forecasts.** Claims about timelines to any specific capability level are predictions. Treat them as such regardless of who makes them.

### How to keep up without drowning

1. **Pick a few sources and a time budget.** For example, the arXiv listings for cs.LG and cs.CL, the proceedings of NeurIPS, ICML, ICLR and ACL, and a small number of lab technical reports. Two papers a week read properly beat fifty skimmed.
2. **Use the three passes.** Most papers end at pass 1.
3. **Prefer measurements over announcements.** The AI Index report (Stanford HAI, published annually) and Epoch AI's data on training compute and model releases collect numbers with documented methods. A blog post is a claim; a paper with released code and a reproduction is evidence.
4. **Keep a dated notebook.** Write the claim, the source, its date, and which bin it belongs in. Revisit it after six months.
5. **Reproduce small things.** Chapters like this one give the arithmetic; a runnable reproduction teaches more than a summary ([17.3](../03-reproducing-a-paper/README.md)).
6. **Follow citations forward.** A paper's later citers say whether the result held.

## Build it

Code is in [`src/frontier.py`](src/frontier.py).

### Step 1: how much compute does a model cost, and what is compute-optimal?

```python
from frontier import compute_optimal, train_flops

print(f"Chinchilla (70B params, 1.4T tokens): {train_flops(70e9, 1.4e12):.3g} FLOPs")
print(f"Gopher (280B params, 300B tokens):    {train_flops(280e9, 300e9):.3g} FLOPs")
for budget in (1e21, 1e23, 1e25):
    n, d = compute_optimal(budget)
    print(f"budget {budget:.0e}: about {n / 1e9:.1f}B parameters, {d / 1e12:.2f}T tokens")
```

```text
Chinchilla (70B params, 1.4T tokens): 5.88e+23 FLOPs
Gopher (280B params, 300B tokens):    5.04e+23 FLOPs
budget 1e+21: about 2.9B parameters, 0.06T tokens
budget 1e+23: about 28.9B parameters, 0.58T tokens
budget 1e+25: about 288.7B parameters, 5.77T tokens
```

The two models used similar compute (Gopher's is about 14% lower by this approximation) split in very different ways, which was the point of the Chinchilla study. Because N grows only as the square root of C, a hundredfold increase in compute buys a tenfold larger compute-optimal model and a tenfold larger dataset.

### Step 2: why long contexts are a memory problem

For a decoder-only transformer, the KV cache holds a key and a value vector per layer per token. We use the shape of the 7-billion-parameter Llama 2 model (32 layers, 32 attention heads of dimension 128, 16-bit values).

```python
from frontier import kv_cache_bytes, weights_bytes

GiB = 2**30
print(f"weights, 7B at 2 bytes: {weights_bytes(7e9) / 1e9:.0f} GB")
print(f"KV cache, 4096 tokens, 1 sequence: {kv_cache_bytes(32, 32, 128, 4096) / GiB:.1f} GiB")
print(f"KV cache, 4096 tokens, batch of 16: {kv_cache_bytes(32, 32, 128, 4096, batch=16) / GiB:.1f} GiB")
print(f"with 8 key-value heads (grouped-query): {kv_cache_bytes(32, 8, 128, 4096) / GiB:.1f} GiB")
```

```text
weights, 7B at 2 bytes: 14 GB
KV cache, 4096 tokens, 1 sequence: 2.0 GiB
KV cache, 4096 tokens, batch of 16: 32.0 GiB
with 8 key-value heads (grouped-query): 0.5 GiB
```

A single 4,096-token sequence needs about a seventh of the weight memory, and a batch of 16 needs more than twice the weights. Sharing key-value heads, as grouped-query attention does, divides the cache by the sharing factor (here 4). This is arithmetic, not a measurement of any particular server: real systems add overheads.

### Step 3: why more samples help, and how to count it

Suppose a model attempts a coding problem 100 times and 20 attempts pass the tests. The chance that at least one of k attempts passes, estimated without bias from those samples, is pass@k = 1 − C(n−c, k) / C(n, k) (Chen et al., 2021).

```python
from frontier import pass_at_k

for k in (1, 5, 20, 100):
    print(f"pass@{k:<3} = {pass_at_k(100, 20, k):.3f}")
```

```text
pass@1   = 0.200
pass@5   = 0.681
pass@20  = 0.993
pass@100 = 1.000
```

The same model looks like a 20% system or a 99% system depending on k and on whether a checker exists to pick the good attempt. When a result says "solves X% of problems", ask how many samples were drawn and how the answer was chosen.

### Step 4: majority voting is not free accuracy

Self-consistency (Wang et al., 2022) samples several reasoning paths and takes the most common final answer. If samples were independent and each right with probability p > 0.5 on a two-answer question, voting would push accuracy toward 1. Real questions differ in difficulty:

```python
import numpy as np
from frontier import majority_vote_accuracy, majority_vote_mixed

print("p = 0.6, independent samples:", [round(majority_vote_accuracy(0.6, k), 3) for k in (1, 5, 21)])
mix = np.array([0.8] * 50 + [0.3] * 50)       # half easy questions, half hard
for k in (1, 5, 15, 51):
    print(f"k={k:<3} mixed accuracy = {majority_vote_mixed(mix, k):.3f}")
```

```text
p = 0.6, independent samples: [0.6, 0.683, 0.826]
k=1   mixed accuracy = 0.550
k=5   mixed accuracy = 0.553
k=15  mixed accuracy = 0.523
k=51  mixed accuracy = 0.501
```

Voting amplifies whichever answer is already more likely on each question: it lifts questions the model usually gets right and sinks those it usually gets wrong. In this toy mix the overall result is flat to slightly worse. Voting helps when, on most questions, the right answer is already the model's most likely answer; with a checker you can instead pick any verified sample (pass@k). That is why results should be reported by difficulty and not only as one average. The toy has two answers and fixed probabilities, so it shows the mechanism, not the size of the effect in any real model.

## Use it

SciPy's hypergeometric distribution gives pass@k directly: the chance that k draws without replacement from 100 samples, 20 of them correct, contain no correct one.

```python
from scipy.stats import hypergeom

print(f"pass@5 via hypergeom: {1 - hypergeom.pmf(0, 100, 20, 5):.3f}")
```

```text
pass@5 via hypergeom: 0.681
```

It matches Step 3. In practice, evaluation harnesses and model cards report pass@k, token counts and FLOPs in this form, and the checks of this chapter are the same functions applied to the numbers they report.

## Common mistakes

- **Quoting a forecast as a fact.** Sort every claim into established, contested or unknown before repeating it.
- **Reading a leaderboard without its conditions.** Check the number of samples, the inference budget, the prompt and the date; scores from different harnesses are not comparable.
- **Treating the compute-optimal rule as an exact law.** The 20 tokens per parameter figure is a rule of thumb for a training budget. Models meant for heavy use are often trained on far more tokens per parameter, because a smaller model is cheaper to serve.
- **Ignoring the cost side.** Reasoning and repeated sampling trade money and latency for accuracy; compare systems at equal cost, not only at equal task.
- **Using this chapter's names as current.** The named systems end in 2025 (GPT-5 is the latest). Check the sources in the references and the primary release notes for anything newer.

## Summary

- As of November 2026: GPT-5 (7 August 2025) and gold-medal-standard IMO 2025 results (21 July 2025) are the landmarks of 2025; the EU AI Act's high-risk dates moved to 2 December 2027 and 2 August 2028 by Regulation (EU) 2026/1744; the chapter's other dated facts end with 2025, and for newer ones you should check primary sources.
- Scaling laws (Kaplan 2020, Hoffmann 2022) are established empirically over the ranges studied; training compute is about 6·N·D, and compute-optimal N grows as the square root of compute.
- Reinforcement learning on checkable rewards and extra inference-time compute (o1, September 2024; DeepSeek-R1, January 2025) improve results on verifiable tasks; transfer beyond them is contested.
- Open-weight models, mixture-of-experts and efficient serving (KV cache, grouped-query attention, quantisation, speculative decoding) shape cost, and the KV cache scales with context and batch.
- Agents and tools are widely used; reliability over long tasks, security and evaluation validity are open problems.
- Keep up with a small set of sources, three-pass reading, dated notes, and measurements over announcements.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Sutton, R. (2019). The bitter lesson. Essay, 13 March 2019, incompleteideas.net.
- Shazeer, N. et al. (2017). Outrageously large neural networks: the sparsely-gated mixture-of-experts layer. arXiv:1701.06538.
- Radford, A. et al. (2021). Learning transferable visual models from natural language supervision. ICML 2021. arXiv:2103.00020.
- Chen, M. et al. (2021). Evaluating large language models trained on code. arXiv:2107.03374.
- Kaplan, J. et al. (2020). Scaling laws for neural language models. arXiv:2001.08361.
- Hoffmann, J. et al. (2022). Training compute-optimal large language models. arXiv:2203.15556.
- Dao, T. et al. (2022). FlashAttention: fast and memory-efficient exact attention with IO-awareness. arXiv:2205.14135.
- Wei, J. et al. (2022). Chain-of-thought prompting elicits reasoning in large language models. arXiv:2201.11903.
- Wang, X. et al. (2022). Self-consistency improves chain of thought reasoning in language models. arXiv:2203.11171.
- Yao, S. et al. (2022). ReAct: synergizing reasoning and acting in language models. arXiv:2210.03629.
- Villalobos, P. et al. (2024). Will we run out of data? Limits of LLM scaling based on human-generated data. ICML 2024. arXiv:2211.04325.
- Ouyang, L. et al. (2022). Training language models to follow instructions with human feedback. NeurIPS 2022.
- Leviathan, Y., Kalman, M., Matias, Y. (2023). Fast inference from transformers via speculative decoding. ICML 2023. arXiv:2211.17192.
- Schick, T. et al. (2023). Toolformer: language models can teach themselves to use tools. arXiv:2302.04761.
- Greshake, K. et al. (2023). Not what you've signed up for: compromising real-world LLM-integrated applications with indirect prompt injection. arXiv:2302.12173.
- Ainslie, J. et al. (2023). GQA: training generalized multi-query transformer models from multi-head checkpoints. arXiv:2305.13245.
- Rafailov, R. et al. (2023). Direct preference optimization: your language model is secretly a reward model. NeurIPS 2023. arXiv:2305.18290.
- Touvron, H. et al. (2023). LLaMA: open and efficient foundation language models. arXiv:2302.13971.
- Jiang, A. Q. et al. (2023). Mistral 7B. arXiv:2310.06825.
- Jiang, A. Q. et al. (2024). Mixtral of experts. arXiv:2401.04088.
- Jimenez, C. E. et al. (2023). SWE-bench: can language models resolve real-world GitHub issues? ICLR 2024. arXiv:2310.06770.
- OpenAI (2023). GPT-4 technical report. arXiv:2303.08774.
- Ji, Z. et al. (2023). Survey of hallucination in natural language generation. ACM Computing Surveys 55(12), article 248.
- Bricken, T. et al. (2023). Towards monosemanticity: decomposing language models with dictionary learning. Transformer Circuits Thread, Anthropic.
- Lam, R. et al. (2023). Learning skillful medium-range global weather forecasting. Science 382, 1416-1421.
- Snell, C. et al. (2024). Scaling LLM test-time compute optimally can be more effective than scaling model parameters. arXiv:2408.03314.
- Templeton, A. et al. (2024). Scaling monosemanticity: extracting interpretable features from Claude 3 Sonnet. Transformer Circuits Thread, Anthropic.
- Abramson, J. et al. (2024). Accurate structure prediction of biomolecular interactions with AlphaFold 3. Nature 630, 493-500.
- OpenAI (2024). Learning to reason with LLMs. Blog post, 12 September 2024.
- DeepSeek-AI (2024). DeepSeek-V3 technical report. arXiv:2412.19437.
- DeepSeek-AI (2025). DeepSeek-R1: incentivizing reasoning capability in LLMs via reinforcement learning. arXiv:2501.12948.
- Anthropic (2024). Introducing the Model Context Protocol. Announcement, November 2024.
- Regulation (EU) 2024/1689 (Artificial Intelligence Act), Article 113 (application dates).
- Stanford Institute for Human-Centered AI. The AI Index Report (annual). Epoch AI, epoch.ai (data on training compute and model releases).
- OpenAI (2025). GPT-5. Released 7 August 2025; TechCrunch, "OpenAI's GPT-5 is here", 7 August 2025 (release date and description confirmed there).
- Google DeepMind (2025). Advanced version of Gemini with Deep Think officially achieves gold-medal standard at the International Mathematical Olympiad. Blog post, 21 July 2025.
- Regulation (EU) 2026/1744 (Digital Omnibus on AI), amending Regulation (EU) 2024/1689. Official Journal, 24 July 2026; in force 27 July 2026. White & Case, "EU AI Omnibus enters into force, amending the AI Act" (dates checked there, as of November 2026).
- Stanford HAI (2026). The AI Index 2026 report. hai.stanford.edu/ai-index/2026-ai-index-report (figures from the page's chart captions, as of November 2026).
