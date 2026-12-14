# Cheatsheet: Part 5, Data science and data engineering

## Key ideas and formulas
- **pandas**: a DataFrame has named columns of one dtype sharing a row index; `.loc` selects by label (inclusive slices), `.iloc` by position (exclusive slices). `groupby(...).agg(...)` is split-apply-combine; `merge` is an SQL join whose row count multiplies on duplicate keys. `melt` makes tables long, `pivot_table` wide.
- **Cleaning order**: profile, parse, standardize, validate domain rules, deduplicate, handle missing values, then outliers. MCAR: unrelated to data; MAR: explained by observed columns; MNAR: depends on the missing value itself.
- **EDA**: mean and standard deviation are pulled by extremes; median, trimmed mean, IQR and MAD are robust. Pearson's r is linear fit; Spearman's ρ is monotone fit on ranks.
- **Feature engineering**: fit every statistic on training rows only, apply unchanged elsewhere. Cyclical values go on the unit circle as (sin, cos).
- **Experiment sample size**: n per group = (z₁₋α/₂ + z₁₋β)² (σ_A² + σ_B²)/δ². CUPED reduces variance by the factor 1 − ρ².
- **Kappa**: Cohen's κ = (p_o − p_e)/(1 − p_e). Majority vote of m independent annotators of accuracy p: Σ_{k>m/2} C(m,k) pᵏ(1−p)^(m−k).
- **Parquet**: footer stores schema and per-row-group min/max statistics, enabling column pruning and predicate pushdown. Decomposable aggregates (count, sum, min, max, mean, variance via count, mean and M2) merge from partial summaries; median and exact distinct counts do not.

## Use X when
- Logs for multiplicative relationships; standardization for penalties, distances and gradients.
- One-hot for low-cardinality categories, target encoding (m-estimate, cross-fitted) for high cardinality, hashing when the vocabulary is unbounded.
- Analytics: columnar Parquet; record-at-a-time exchange: CSV or JSON. Pipelines: atomic (temp file plus rename), idempotent, skippable when input hashes are unchanged.
- Data that does not fit memory: DuckDB (columnar, vectorised, out-of-core SQL, in-process) or Spark across machines. A distributed join: broadcast the small table; shrink a shuffle with a combiner.
- Honest charts: dot plots and bars over pies and bubbles; bars start at zero; bins by Freedman–Diaconis; monotone-lightness colormaps for sequential data.
- Test two variants: pooled two-proportion z-test or Welch's t-test with a confidence interval; check sample ratio mismatch first.

## Pitfalls
- Print what did not parse instead of coercing it away. Mean or median imputation shrinks variance by about the missing fraction; fit imputers on training data only.
- Anscombe's quartet and Simpson's paradox: plot, and check for a third variable.
- Peeking and stopping at the first p < 0.05 inflates false positives several-fold; use fixed horizons or planned sequential boundaries (Pocock, O'Brien–Fleming).
- Areas exaggerate by the square of the scale factor; label every error bar.
- pandas 3: copy-on-write is always on (assign with one `.loc` call).
- Label noise: reduces accuracy gradually under symmetric flips, more under structured noise; verify validation checks by injecting known faults.

## Chapters

| Chapter | Title | Track |
|---|---|---|
| [5.1](../book/05-data-science/01-pandas-essentials/README.md) | pandas essentials | Core |
| [5.2](../book/05-data-science/02-data-cleaning/README.md) | Data cleaning | Core |
| [5.3](../book/05-data-science/03-exploratory-data-analysis/README.md) | Exploratory data analysis | Core |
| [5.4](../book/05-data-science/04-visualization/README.md) | Visualization that tells the truth | Core |
| [5.5](../book/05-data-science/05-feature-engineering/README.md) | Feature engineering | Core |
| [5.6](../book/05-data-science/06-experiments-and-ab-testing/README.md) | Experiment design and A/B testing | Core |
| [5.7](../book/05-data-science/07-file-formats-and-pipelines/README.md) | File formats and data pipelines | Deep |
| [5.8](../book/05-data-science/08-big-data-tools/README.md) | Big data tools: DuckDB and Spark | Deep |
| [5.9](../book/05-data-science/09-data-quality-and-labeling/README.md) | Data quality and labeling | Deep |

[Part README](../book/05-data-science/README.md). Core = Fast track; Deep = Full track only.

