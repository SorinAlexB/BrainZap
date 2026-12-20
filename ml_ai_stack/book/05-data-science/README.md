# Part 5: Data science and data engineering

This part is about working with real data before any model sees it. You learn pandas, clean messy tables, explore them, plot them without misleading, engineer features, and run controlled experiments such as A/B tests. Deep chapters cover file formats and pipelines, big-data tools such as DuckDB and Spark, data quality and labeling, plots for large and many-variable data, and two data-engineering chapters: data modelling with idempotent, incremental pipelines, and feature pipelines with point-in-time training sets and feature stores. Six chapters are Core; six are Deep.

## What you will be able to do

- Load, filter, group, join and reshape tables with pandas, and avoid its common traps.
- Find and handle missing values, duplicates, outliers and inconsistent types without leaking test information.
- Explore a dataset systematically and draw charts that do not exaggerate or hide.
- Create and encode features (scaling, categorical, hashed, cyclic) inside a leakage-safe pipeline.
- Design and analyze an A/B test, including sample size, significance and the cost of peeking.
- Estimate densities, plot very large samples, and show many variables with violins, facets and heat maps (Deep).
- Build idempotent, incremental pipelines with MERGE, type-2 dimensions, late-data handling, backfills, data contracts and snapshot tables (Deep).
- Build point-in-time correct training sets, find leakage and training-serving skew, and serve features from an online store (Deep).

## Chapters

| # | Chapter | Track | Time |
| --- | --- | --- | --- |
| 5.1 | [pandas essentials](01-pandas-essentials/README.md) | Core | ~75 min |
| 5.2 | [Data cleaning](02-data-cleaning/README.md) | Core | ~80 min |
| 5.3 | [Exploratory data analysis](03-exploratory-data-analysis/README.md) | Core | ~75 min |
| 5.4 | [Visualization that tells the truth](04-visualization/README.md) | Core | ~60 min |
| 5.5 | [Feature engineering](05-feature-engineering/README.md) | Core | ~125 min |
| 5.6 | [Experiment design and A/B testing](06-experiments-and-ab-testing/README.md) | Core | ~90 min |
| 5.7 | [File formats and data pipelines](07-file-formats-and-pipelines/README.md) | Deep | ~75 min |
| 5.8 | [Big data tools: DuckDB and Spark](08-big-data-tools/README.md) | Deep | ~90 min |
| 5.9 | [Data quality and labeling](09-data-quality-and-labeling/README.md) | Deep | ~90 min |
| 5.10 | [Densities and plots for many points and many variables](10-density-and-multivariable-plots/README.md) | Deep | ~80 min |
| 5.11 | [Data modelling and incremental pipelines](11-data-modelling-and-incremental-pipelines/README.md) | Deep | ~80 min |
| 5.12 | [Feature pipelines and feature stores](12-feature-pipelines-and-feature-stores/README.md) | Deep | ~80 min |

Times are for a first careful read with the code; exercises take about as long again. On the Fast track, skip the Deep chapters (5.7 to 5.12); nothing in a Core chapter depends on them.

## Placement check

This part assumes Part 1 (data structures, SQL), Part 3 (basic statistics) and Part 0 (Python). If you use pandas daily and have analyzed an A/B test, take [placement.yaml](placement.yaml) (10 questions on the content of this part, no preparation, answers are 0-based indexes) before reading:

- **8 or more right:** skim the `why` of the questions you missed, then take the checkpoint.
- **Fewer than 8:** read the part. The `why` of each question you missed names the chapter to review first.

## Checkpoint

When you finish the part, take [checkpoint.yaml](checkpoint.yaml) (15 questions) from memory. Questions 1-9 cover the Core chapters and questions 10-15 cover one Deep chapter each, marked "(Deep track)". On the Fast track, 7 or more of questions 1-9 is a pass. If you read the whole part, 12 or more of 15 is a pass. Then go on to [Part 6: Classical machine learning](../06-classical-ml/01-what-is-learning/README.md). Otherwise, reread the chapters named in the `why` of the questions you missed.

## After this part

[Part 6: Classical machine learning](../06-classical-ml/01-what-is-learning/README.md) models the tables you prepared here. The pipelines and quality ideas return in [Part 14](../14-ml-production/01-reproducibility/README.md).
