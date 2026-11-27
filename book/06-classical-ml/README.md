# Part 6: Classical machine learning

This part builds machine learning on tabular data from first principles. You start with what it means to learn from data, fit linear and logistic regression, study bias, variance and regularization, learn to evaluate honestly with metrics and cross-validation, and meet nearest neighbors. The Trees, random forests, gradient boosting, clustering, PCA and interpretability follow, and a capstone ties them together. Naive Bayes, SVMs, manifold learning, anomaly detection, recommenders and time series are Deep. Fifteen chapters are Core (including the capstone); six are Deep.

## What you will be able to do

- Frame a problem as supervised or unsupervised learning and pick a loss and metric.
- Fit linear and logistic regression by closed form and gradient descent and read their coefficients.
- Diagnose bias and variance and control them with regularization.
- Evaluate with the right metric and with cross-validation, and tune hyperparameters without leaking the test set.
- Implement k-nearest neighbors and say when distance-based methods fail.

## Chapters

| # | Chapter | Track | Time |
| --- | --- | --- | --- |
| 6.1 | [What learning from data means](01-what-is-learning/README.md) | Core | ~60 min |
| 6.2 | [Linear regression](02-linear-regression/README.md) | Core | ~90 min |
| 6.3 | [Bias, variance, and overfitting](03-bias-variance-and-overfitting/README.md) | Core | ~75 min |
| 6.4 | [Regularization: ridge, lasso, elastic net](04-regularization/README.md) | Core | ~90 min |
| 6.5 | [Logistic regression](05-logistic-regression/README.md) | Core | ~90 min |
| 6.6 | [Evaluation metrics](06-evaluation-metrics/README.md) | Core | ~90 min |
| 6.7 | [Cross-validation and hyperparameter tuning](07-cross-validation-and-tuning/README.md) | Core | ~90 min |
| 6.8 | [k-nearest neighbors](08-k-nearest-neighbors/README.md) | Core | ~70 min |
| 6.9 | [Naive Bayes](09-naive-bayes/README.md) | Deep | ~80 min |
| 6.10 | [Decision trees](10-decision-trees/README.md) | Core | ~90 min |
| 6.11 | [Bagging and random forests](11-random-forests/README.md) | Core | ~80 min |
| 6.12 | [Gradient boosting](12-gradient-boosting/README.md) | Core | ~90 min |
| 6.13 | [Support vector machines and kernels](13-support-vector-machines/README.md) | Deep | ~90 min |
| 6.14 | [Clustering: k-means, hierarchical, DBSCAN](14-clustering/README.md) | Core | ~90 min |
| 6.15 | [Principal component analysis](15-pca/README.md) | Core | ~75 min |
| 6.16 | [Manifold learning: t-SNE and UMAP](16-manifold-learning/README.md) | Deep | ~75 min |
| 6.17 | [Anomaly detection](17-anomaly-detection/README.md) | Deep | ~80 min |
| 6.18 | [Recommender systems](18-recommender-systems/README.md) | Deep | ~90 min |
| 6.19 | [Time series forecasting](19-time-series-forecasting/README.md) | Deep | ~80 min |
| 6.20 | [Interpretability: feature importance and SHAP](20-interpretability/README.md) | Core | ~80 min |
| 6.21 | [Capstone: an end-to-end tabular ML project](21-capstone-tabular-project/README.md) | Core | ~75 min |

Times are for a first careful read with the code; exercises take about as long again. On the Fast track, skip the Deep chapters (6.9, 6.13, 6.16, 6.17, 6.18, 6.19); nothing in a Core chapter depends on them.

## Placement check

This part assumes Part 2 (linear algebra, gradients), Part 3 (probability, MLE) and Part 5 (data preparation). If you have fit regression and classification models with scikit-learn, cross-validated them and chosen metrics for imbalanced data, take [placement.yaml](placement.yaml) (10 questions, no preparation, answers are 0-based indexes) before reading:

- **8 or more right:** read 6.3 and 6.6 anyway if the bias-variance decomposition or precision-recall trade-offs are new, then take the checkpoint. The `why` of a missed question names the chapter that covers it.
- **Fewer than 8:** read the part. The `why` of each question you missed names the chapter to review first.

## Checkpoint

When you finish the part, take [checkpoint.yaml](checkpoint.yaml) (12 questions covering the Core chapters) from memory. With 10 or more right, go on to [Part 7: Statistical learning theory and probabilistic models](../07-statistical-learning-theory/01-pac-learning/README.md). Otherwise, reread the chapters named in the `why` of the questions you missed.

## After this part

[Part 7](../07-statistical-learning-theory/01-pac-learning/README.md) explains why generalization works, and [Part 8](../08-deep-learning-core/01-perceptron/README.md) generalizes logistic regression to neural networks.
