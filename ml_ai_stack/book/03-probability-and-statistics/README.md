# Part 3: Probability and statistics

This part teaches the language of uncertainty that every later part uses. You start from sample spaces and counting, build up random variables, expectations and the multivariate Gaussian, see why averages become predictable (the law of large numbers and the central limit theorem), and then learn to reason from data back to the world, which is called inferential statistics (as opposed to descriptive statistics, which only summarises the data you have): estimation, confidence intervals, hypothesis tests, Bayesian inference, information theory and causal inference. Every result is implemented from scratch, checked by Monte Carlo simulation with fixed seeds, and compared with `scipy.stats`. Prerequisites are [Part 0](../00-start-here/README.md) (Python and NumPy) and, from [Part 2](../02-math-foundations/02-vectors/README.md), vectors, matrices, eigenvalues, derivatives and integrals.

## What you will be able to do

- Compute probabilities exactly by counting and approximately by simulation with an error bar, and get the classic traps (birthday problem, base-rate fallacy, Monty Hall) right.
- Describe a random variable by its PMF, PDF or CDF, sample from any distribution by inverse transform, and compare data with a model through the empirical CDF.
- Compute expectations, variances, covariance matrices and correlations, and pick the right distribution family for a quantity.
- Sample from, evaluate, marginalise and condition a multivariate Gaussian using its Cholesky factor.
- Put a standard error or bootstrap confidence interval on any statistic, and say what the CLT does and does not promise.
- Fit models by maximum likelihood and MAP, build and check confidence intervals, run and interpret hypothesis tests, and update a Bayesian posterior.
- Use entropy, cross-entropy and KL divergence, and tell when an association can be read as a causal effect.
- Write common distributions in exponential-family form and derive conjugate updates as addition of sufficient statistics (Deep).
- Compare many groups with ANOVA, read chi-square tests through their residuals, run Fisher's exact test, and find outliers, leverage and influential cases in a regression (Deep).
- Solve expectation problems by conditioning and first-step analysis, use MGFs, transformations and order statistics, bound tails with Markov, Chebyshev, Chernoff and Hoeffding to size an evaluation set, and analyse Markov chains, PageRank and Poisson arrivals (Deep).

## Chapters

| # | Chapter | Track | Time |
| --- | --- | --- | --- |
| 3.1 | [Probability basics](01-probability-basics/README.md) | Core | ~60 min |
| 3.2 | [Conditional probability and Bayes' rule](02-conditional-probability-and-bayes/README.md) | Core | ~75 min |
| 3.3 | [Random variables and distributions](03-random-variables/README.md) | Core | ~75 min |
| 3.4 | [Expectation, variance, covariance](04-expectation-variance-covariance/README.md) | Core | ~75 min |
| 3.5 | [Common distributions](05-common-distributions/README.md) | Core | ~75 min |
| 3.6 | [The multivariate Gaussian](06-multivariate-gaussian/README.md) | Core | ~80 min |
| 3.7 | [Law of large numbers and the central limit theorem](07-lln-and-clt/README.md) | Core | ~75 min |
| 3.8 | [Sampling distributions and the bootstrap](08-sampling-and-bootstrap/README.md) | Core | ~80 min |
| 3.9 | [Estimation: MLE and MAP](09-mle-and-map/README.md) | Core | ~75 min |
| 3.10 | [Confidence intervals](10-confidence-intervals/README.md) | Core | ~70 min |
| 3.11 | [Hypothesis testing and p-values](11-hypothesis-testing/README.md) | Core | ~90 min |
| 3.12 | [Statistical inference for regression](12-regression-inference/README.md) | Deep | ~80 min |
| 3.13 | [Bayesian inference](13-bayesian-inference/README.md) | Core | ~75 min |
| 3.14 | [Information theory: entropy, cross-entropy, KL](14-information-theory/README.md) | Core | ~70 min |
| 3.15 | [Causal inference](15-causal-inference/README.md) | Deep | ~90 min |
| 3.16 | [The exponential family, sufficient statistics, and conjugate priors](16-exponential-family-and-conjugacy/README.md) | Deep | ~85 min |
| 3.17 | [Comparing many groups: ANOVA, chi-square by simulation, and Fisher's exact test](17-anova-and-count-tests/README.md) | Deep | ~85 min |
| 3.18 | [Regression diagnostics: outliers, leverage, influence, and residual plots](18-regression-diagnostics/README.md) | Deep | ~85 min |
| 3.19 | [Conditional expectation and first-step analysis](19-conditional-expectation/README.md) | Deep | ~75 min |
| 3.20 | [Moment generating functions, transformations and order statistics](20-mgfs-transformations-and-order-statistics/README.md) | Deep | ~75 min |
| 3.21 | [Tail bounds and concentration inequalities](21-tail-bounds-and-concentration/README.md) | Deep | ~75 min |
| 3.22 | [Markov chains and the Poisson process](22-markov-chains/README.md) | Deep | ~80 min |

Times are for a first careful read with the code; exercises take about as long again. The Fast track skips the nine Deep chapters (3.12 and 3.15 to 3.22); no Core chapter depends on them. Chapters 3.16 to 3.18 were appended after 3.15 so existing chapter numbers and links are unchanged: 3.16 generalizes the conjugate updates of 3.9 and 3.13, 3.17 extends the tests of 3.11 to many groups and to counts, and 3.18 adds the diagnostics that complete the regression inference of 3.12. Chapters 3.19 to 3.22 complete the probability theory of Blitzstein and Hwang's *Introduction to Probability*: conditional expectation, MGFs and order statistics, inequalities, and Markov chains.

```mermaid
flowchart LR
    A["3.1-3.2 events, Bayes"] --> B["3.3-3.5 random variables, moments, distributions"]
    B --> C["3.6 multivariate Gaussian"]
    B --> D["3.7-3.8 LLN, CLT, bootstrap"]
    D --> E["3.9-3.11 estimation, intervals, tests"]
    E --> F["3.12 regression inference (Deep)"]
    E --> G["3.13 Bayesian inference"]
    B --> H["3.14 information theory"]
    E --> H
    E --> I["3.15 causal inference (Deep)"]
    G --> J["3.16 exponential family (Deep)"]
    E --> K["3.17 ANOVA and count tests (Deep)"]
    F --> L["3.18 regression diagnostics (Deep)"]
    B --> M["3.19 conditional expectation (Deep)"]
    B --> N["3.20 MGFs and order statistics (Deep)"]
    D --> O["3.21 tail bounds (Deep)"]
    N --> O
    M --> P["3.22 Markov chains (Deep)"]
```

## Placement check

If you have taken a university course in probability and statistics, take [placement.yaml](placement.yaml) (14 questions, no preparation, answers are 0-based indexes) before reading:

- **12 or more right:** read the Summary of each chapter behind a question you missed, skim the "Common mistakes" sections, then take the checkpoint.
- **Fewer than 12:** read the part in order. The `why` of each question you missed names the chapter to focus on.

## Checkpoint

When you finish the part, take [checkpoint.yaml](checkpoint.yaml) (22 questions, one per chapter) from memory. Nine questions are marked *Deep track* because they test the Deep chapters 3.12 and 3.15 to 3.22. On the full path, 18 or more right of 22 means go on; on the Fast track, 10 or more right of the 13 unmarked questions means go on to [Part 4: Roots of AI](../04-roots-of-ai/01-agents-and-uninformed-search/README.md) or straight to [Part 6: Classical machine learning](../06-classical-ml/01-what-is-learning/README.md). Below that, reread the chapters named in the `why` of the questions you missed.

## Sources

The part follows the order and coverage of chapter 6 of Deisenroth, Faisal and Ong, *Mathematics for Machine Learning* (Cambridge University Press, 2020, https://mml-book.com) for probability, and of chapters 2 and 3 of Bruce and Bruce, *Practical Statistics for Data Scientists* (O'Reilly, 2017) for sampling, the bootstrap and testing. Each chapter lists its own references.
