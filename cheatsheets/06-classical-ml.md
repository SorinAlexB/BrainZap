# Cheatsheet: Part 6, Classical machine learning

## Formulas (all symbols defined)
- **Risk**: R(h) = E[ℓ(h(x), y)] under the unknown distribution; ERM minimizes the training average. Irreducible error for y = f(x) + ε is Var(ε); test-set standard error is about s/√m.
- **Bias-variance**: expected squared test error = σ² (noise) + bias² + variance.
- **Linear regression** (design matrix X, n × (d+1) with a ones column): L(w) = (1/n)‖y − Xw‖²; ∇L = (2/n)Xᵀ(Xw − y); normal equations XᵀXw = Xᵀy; R² = 1 − SS_res/SS_tot. Gradient descent needs 0 < η < 2/λ_max, where λ_max is the largest eigenvalue of the Hessian (2/n)XᵀX.
- **Ridge**: minimize ‖y − Xw‖² + α‖w‖², solution (XᵀX + αI)⁻¹Xᵀy; shrinks each principal direction by dⱼ²/(dⱼ² + α), with dⱼ the singular values of X. **Lasso**: (1/2n)‖y − Xw‖² + α‖w‖₁, soft-thresholding wⱼ = S(ρⱼ, α)/zⱼ, with ρⱼ = (1/n)xⱼᵀ(y − X₋ⱼw₋ⱼ) and zⱼ = (1/n)‖xⱼ‖²; all weights are zero for α ≥ α_max = max|xⱼᵀy|/n.
- **Logistic regression**: P(y = 1 | x) = σ(wᵀx + b); log-loss ℓ = log(1 + e^z) − yz; gradient Xᵀ(p − y); Hessian XᵀSX, S = diag(p(1 − p)). scikit-learn minimizes ½‖w‖² + C·Σℓᵢ (C is inverse strength).
- **Metrics**: precision = TP/(TP+FP); recall = TP/(TP+FN); F1 is their harmonic mean; cost-optimal threshold p > c_FP/(c_FP + c_FN) for calibrated probabilities. ROC-AUC = P(random positive outscores random negative); random AP ≈ prevalence.
- **LOOCV** for least squares = mean(((yᵢ − ŷᵢ)/(1 − hᵢ))²), with hᵢ the i-th diagonal entry of the hat matrix X(XᵀX)⁻¹Xᵀ.
- **Naive Bayes**: argmax_c [log P(c) + Σⱼ log P(xⱼ | c)]; multinomial θ_cj = (n_cj + α)/(N_c + αV), with n_cj the count of word j in class c, N_c the total word count in class c, and V the vocabulary size.
- **Trees**: impurity decrease I(parent) − (n_L/n)I(L) − (n_R/n)I(R); Gini 1 − Σp_k², entropy −Σp_k log₂ p_k; cost-complexity R(T) + α|leaves(T)|.
- **Forests**: variance of an average of B trees with correlation ρ is ρσ² + (1 − ρ)σ²/B; about 63.2% distinct rows per bootstrap, about 36.8% of trees have a row out of bag.
- **Boosting**: F_M = F₀ + ν·Σ hₘ, hₘ fit to pseudo-residuals rᵢ = −∂L/∂F; log-loss leaf value = Σ(y − p)/Σ p(1 − p).
- **SVM**: margin width 2/‖w‖; soft margin ½‖w‖² + C Σ max(0, 1 − yᵢf(xᵢ)); f(x) = Σ αᵢyᵢK(xᵢ, x) + b.
- **Clustering**: inertia Σ‖xᵢ − μ_c(i)‖²; silhouette s = (b − a)/max(a, b).
- **PCA**: X = USVᵀ (centered), λⱼ = sⱼ²/(n − 1), scores US.
- **t-SNE**: minimize KL(P‖Q), gradient 4Σ(p_ij − q_ij)(yᵢ − yⱼ)/(1 + ‖yᵢ − yⱼ‖²). **Isolation forest**: s = 2^(−E[h]/c(ψ)), with E[h] the mean path length and c(ψ) the expected path length for a subsample of ψ points.
- **Time series**: ARIMA(p, d, q) is ARMA on the d-times differenced series; forecast error variance σ² Σ ψⱼ², with ψⱼ the MA(∞) weights.

## Use X when
- Always: a baseline first; split once; every data-dependent step inside a `Pipeline`; choose the threshold by minimizing cost on out-of-fold predictions.
- Solve least squares with QR or SVD, not (XᵀX)⁻¹. Lasso when the truth is sparse, ridge when it is dense, elastic net for correlated groups.
- Class imbalance or rare anomalies: precision-recall and average precision; ROC-AUC ignores the base rate. Probabilities matter: log-loss, Brier, ECE.
- CV: k = 5 or 10, stratified for classification; grid search for one or two knobs, random search for more; simplest setting within one SE.
- kNN with standardized features and k from CV; Naive Bayes when data is small; trees for rule-like readable models; random forests for little tuning; gradient boosting (small ν, early stopping) for best tabular accuracy.
- Large linear SVM problems: `LinearSVC` or SGD. Clustering: k-means (round blobs), DBSCAN (arbitrary shapes, noise), agglomerative (hierarchy).
- Anomalies: isolation forest as tabular default; LOF near dense regions; median/MAD over z-scores.
- Recommender: start with μ + b_u + b_i, ALS or SGD factorization, report a popularity baseline.
- Time series: split by time, rolling-origin backtests, beat seasonal naive, report MASE.
- Importance: permutation importance on held-out data (not MDI, which favors high-cardinality features); group correlated features; SHAP via a tree-specific algorithm for large d.

## Pitfalls
- More data reduces variance, not bias. Both errors high and close means bias; a large gap means variance.
- Never report the best CV score; leakage can turn coin flips into a perfect score.
- Standardize features, never penalize the intercept. kNN neighbourhoods stop being local in high dimensions.
- On separable data unpenalized logistic weights diverge. Unpruned trees overfit and are unstable.
- k-means finds local minima: seed with k-means++ and restart. PCA components are defined only up to sign.
- t-SNE/UMAP: do not trust cluster sizes, between-cluster distances, or a single run.
- Correlated features make Naive Bayes overconfident. Forests cannot extrapolate. Avoid MAPE near zero.
- Importances and SHAP describe the model, not the world.

## Chapters

| Chapter | Title | Track |
|---|---|---|
| [6.1](../book/06-classical-ml/01-what-is-learning/README.md) | What learning from data means | Core |
| [6.2](../book/06-classical-ml/02-linear-regression/README.md) | Linear regression | Core |
| [6.3](../book/06-classical-ml/03-bias-variance-and-overfitting/README.md) | Bias, variance, and overfitting | Core |
| [6.4](../book/06-classical-ml/04-regularization/README.md) | Regularization: ridge, lasso, elastic net | Core |
| [6.5](../book/06-classical-ml/05-logistic-regression/README.md) | Logistic regression | Core |
| [6.6](../book/06-classical-ml/06-evaluation-metrics/README.md) | Evaluation metrics | Core |
| [6.7](../book/06-classical-ml/07-cross-validation-and-tuning/README.md) | Cross-validation and hyperparameter tuning | Core |
| [6.8](../book/06-classical-ml/08-k-nearest-neighbors/README.md) | k-nearest neighbors | Core |
| [6.9](../book/06-classical-ml/09-naive-bayes/README.md) | Naive Bayes | Deep |
| [6.10](../book/06-classical-ml/10-decision-trees/README.md) | Decision trees | Core |
| [6.11](../book/06-classical-ml/11-random-forests/README.md) | Bagging and random forests | Core |
| [6.12](../book/06-classical-ml/12-gradient-boosting/README.md) | Gradient boosting | Core |
| [6.13](../book/06-classical-ml/13-support-vector-machines/README.md) | Support vector machines and kernels | Deep |
| [6.14](../book/06-classical-ml/14-clustering/README.md) | Clustering: k-means, hierarchical, DBSCAN | Core |
| [6.15](../book/06-classical-ml/15-pca/README.md) | Principal component analysis | Core |
| [6.16](../book/06-classical-ml/16-manifold-learning/README.md) | Manifold learning: t-SNE and UMAP | Deep |
| [6.17](../book/06-classical-ml/17-anomaly-detection/README.md) | Anomaly detection | Deep |
| [6.18](../book/06-classical-ml/18-recommender-systems/README.md) | Recommender systems | Deep |
| [6.19](../book/06-classical-ml/19-time-series-forecasting/README.md) | Time series forecasting | Deep |
| [6.20](../book/06-classical-ml/20-interpretability/README.md) | Interpretability: feature importance and SHAP | Core |
| [6.21](../book/06-classical-ml/21-capstone-tabular-project/README.md) | Capstone: an end-to-end tabular ML project | Core |

[Part README](../book/06-classical-ml/README.md). Core = Fast track; Deep = Full track only.

