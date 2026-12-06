# Part 6: Classical machine learning

This part builds machine learning on tabular data from first principles. You start with what it means to learn from data, fit linear and logistic regression, study bias, variance and regularization, learn to evaluate honestly with metrics and cross-validation, and meet nearest neighbors. Trees, random forests, gradient boosting, clustering, PCA and interpretability follow, and a capstone ties them together. Naive Bayes, SVMs, manifold learning, anomaly detection, recommenders and time series are Deep, as are three late additions: splines and additive models (6.22), discriminant analysis (6.23) and survival analysis for censored data (6.24). Fifteen chapters are Core (including the capstone); nine are Deep.

## What you will be able to do

- Frame a problem as supervised or unsupervised learning and pick a loss and metric.
- Fit linear and logistic regression by closed form and gradient descent and read their coefficients.
- Diagnose bias and variance and control them with regularization.
- Evaluate with the right metric and with cross-validation, and tune hyperparameters without leaking the test set.
- Implement k-nearest neighbors and say when distance-based methods fail.
- Build and tune trees, random forests and gradient boosting, and know when each wins.
- Cluster data and reduce dimension with k-means, DBSCAN and PCA, and say what each assumes.
- Explain a model with permutation importance, partial dependence and Shapley values.
- Fit bending relationships with splines and additive models, and classify with linear and quadratic discriminant analysis.
- Analyze time-to-event data with censoring: Kaplan-Meier curves, the log-rank test and Cox regression.
- Run an end-to-end tabular project with a sealed test set and a cost-based threshold.

## Chapters

| # | Chapter | Track | Time |
| --- | --- | --- | --- |
| 6.1 | [What learning from data means](01-what-is-learning/README.md) | Core | ~60 min |
| 6.2 | [Linear regression](02-linear-regression/README.md) | Core | ~90 min |
| 6.3 | [Bias, variance, and overfitting](03-bias-variance-and-overfitting/README.md) | Core | ~75 min |
| 6.4 | [Regularization: ridge, lasso, elastic net](04-regularization/README.md) | Core | ~90 min |
| 6.5 | [Logistic regression](05-logistic-regression/README.md) | Core | ~90 min |
| 6.6 | [Evaluation metrics](06-evaluation-metrics/README.md) | Core | ~115 min |
| 6.7 | [Cross-validation and hyperparameter tuning](07-cross-validation-and-tuning/README.md) | Core | ~90 min |
| 6.8 | [k-nearest neighbors](08-k-nearest-neighbors/README.md) | Core | ~70 min |
| 6.9 | [Naive Bayes](09-naive-bayes/README.md) | Deep | ~80 min |
| 6.10 | [Decision trees](10-decision-trees/README.md) | Core | ~90 min |
| 6.11 | [Bagging and random forests](11-random-forests/README.md) | Core | ~80 min |
| 6.12 | [Gradient boosting](12-gradient-boosting/README.md) | Core | ~105 min |
| 6.13 | [Support vector machines and kernels](13-support-vector-machines/README.md) | Deep | ~90 min |
| 6.14 | [Clustering: k-means, hierarchical, DBSCAN](14-clustering/README.md) | Core | ~90 min |
| 6.15 | [Principal component analysis](15-pca/README.md) | Core | ~75 min |
| 6.16 | [Manifold learning: t-SNE and UMAP](16-manifold-learning/README.md) | Deep | ~75 min |
| 6.17 | [Anomaly detection](17-anomaly-detection/README.md) | Deep | ~85 min |
| 6.18 | [Recommender systems](18-recommender-systems/README.md) | Deep | ~90 min |
| 6.19 | [Time series forecasting](19-time-series-forecasting/README.md) | Deep | ~120 min |
| 6.20 | [Interpretability: feature importance and SHAP](20-interpretability/README.md) | Core | ~80 min |
| 6.21 | [Capstone: an end-to-end tabular ML project](21-capstone-tabular-project/README.md) | Core | ~120 min |
| 6.22 | [Polynomial regression, splines, and generalized additive models](22-splines-and-gams/README.md) | Deep | ~100 min |
| 6.23 | [Linear and quadratic discriminant analysis](23-discriminant-analysis/README.md) | Deep | ~95 min |
| 6.24 | [Survival analysis and censored data](24-survival-analysis/README.md) | Deep | ~100 min |

Times are for a first careful read with the code; exercises take about as long again. On the Fast track, skip the Deep chapters (6.9, 6.13, 6.16, 6.17, 6.18, 6.19, 6.22, 6.23, 6.24); nothing in a Core chapter depends on them. Chapters 6.22, 6.23 and 6.24 sit at the end of the part, after the capstone, so no earlier chapter number changes; read them any time after 6.7 (6.22), after 6.5 and 6.9 (6.23), or after 6.4 to 6.6 (6.24).

## Placement check

This part assumes Part 2 (linear algebra, gradients), Part 3 (probability, MLE) and Part 5 (data preparation). If you have fit regression and classification models with scikit-learn, cross-validated them and chosen metrics for imbalanced data, take [placement.yaml](placement.yaml) (13 questions on the content of this part, no preparation, answers are 0-based indexes) before reading:

- **10 or more right:** skim the `why` of the questions you missed, then take the checkpoint.
- **Fewer than 10:** read the part. The `why` of each question you missed names the chapter to review first.

## Checkpoint

When you finish the part, take [checkpoint.yaml](checkpoint.yaml) (24 questions, one per chapter) from memory. Questions 1-15 cover the Core chapters and questions 16-24 cover the nine Deep chapters, each marked "(Deep track)". On the Fast track, 12 or more of questions 1-15 is a pass. If you read the whole part, 20 or more of 24 is a pass. Then go on: on the full track to [Part 7: Statistical learning theory and probabilistic models](../07-statistical-learning-theory/01-pac-learning/README.md) from 7.1 (PAC learning); on the Fast track to 7.5 (EM and Gaussian mixtures), then Part 8. Otherwise, reread the chapters named in the `why` of the questions you missed.

## After this part

[Part 7](../07-statistical-learning-theory/01-pac-learning/README.md) explains why generalization works, and [Part 8](../08-deep-learning-core/01-perceptron/README.md) generalizes logistic regression to neural networks.
