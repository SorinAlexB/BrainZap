# Cheatsheet: Part 17, History, research, and careers

## Key ideas
- **Timeline**: McCulloch and Pitts (1943), Turing (1950), Dartmouth proposal (1955, workshop 1956), Rosenblatt's perceptron (1958; at most (R/γ)² mistakes on linearly separable data with margin γ; cannot represent XOR), backpropagation (Linnainmaa 1970, Werbos 1974, Rumelhart-Hinton-Williams 1986), statistical learning in the 1990s (SVMs, boosting, random forests), AlexNet (2012), the Transformer (2017), ChatGPT released 30 November 2022. For each milestone ask whether ideas, data and compute, or expectations drove it.
- **Reading papers** (Keshav 2007): three passes (5 to 10 minutes; up to an hour; hours to re-create). An ML paper is a claim plus evidence: find the contributions list, then the main table and the ablation.
- **Reproduction levels**: re-run, re-implement, generalise. Say which one you did.
- **Frontier**: scaling laws (Kaplan 2020, Hoffmann 2022); training compute about 6·N·D, compute-optimal N grows as the square root of compute; RL on checkable rewards and inference-time compute (o1, September 2024; DeepSeek-R1, January 2025). As of November 2026: GPT-5 (7 August 2025) and gold-medal-standard IMO 2025 results (21 July 2025); EU AI Act high-risk duties: 2 December 2027 (Annex III) and 2 August 2028 (Annex I), per Regulation (EU) 2026/1744; other dated facts end with 2025.

## Rules and decision rules
- Report improvements with an interval or a test: Wilson interval for a proportion, McNemar's exact test (given b + c disagreements, b is Binomial(b + c, 1/2)) and a paired bootstrap for two classifiers on the same test set. The same 0.6-point gain can be noise on 2,000 test examples and evidence on 10,000.
- Reproduction protocol: write hypotheses, metrics, protocol and success criterion first; same tuning budget for every method on validation data; disclose any protocol change made after seeing results; evaluate once on test with fresh seeds; report mean, standard deviation and interval over seeds; keep a deviation log.
- Interview classics: heap for top-k; Algorithm R for reservoir sampling (each item kept with probability k/n; drawing j from 0..k instead of 0..i over-represents late items); A/B sample size scales with 1/lift²; `DENSE_RANK` for "second highest".
- ML design template: goal, metric, data and labels, baseline, model, serving, evaluation, monitoring, failure modes. Interview problems: restate, give an example, brute force, improve, code, test, state complexity.
- Portfolio: two or three strong projects (question, baseline, variance, error analysis, one-command rerun, tests, honest limits).

## Pitfalls
- arXiv posts preprints without refereeing; peer review is a filter by a few readers, not a replication.
- Seeds, tuning budgets and reporting the best run add variation beyond test-set noise.
- A small real gain can be less than the noise you would see by changing the tuning protocol; say both.
- Check hiring facts and 2026 frontier claims against current primary sources; keep dated notes and prefer measurements over announcements.

## Chapters

| Chapter | Title | Track |
|---|---|---|
| [17.1](../book/17-history-research-careers/01-history-of-ai/README.md) | A history of AI, 1943 to 2026 | Core |
| [17.2](../book/17-history-research-careers/02-reading-papers/README.md) | How to read a paper | Core |
| [17.3](../book/17-history-research-careers/03-reproducing-a-paper/README.md) | Reproducing a paper | Deep |
| [17.4](../book/17-history-research-careers/04-the-frontier/README.md) | The frontier as of 2026 | Core |
| [17.5](../book/17-history-research-careers/05-careers-and-interviews/README.md) | Careers, portfolios, and interviews | Deep |

[Part README](../book/17-history-research-careers/README.md). Core = Fast track; Deep = Full track only.

