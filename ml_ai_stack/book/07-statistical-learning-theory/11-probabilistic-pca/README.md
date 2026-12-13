# 7.11 Probabilistic PCA and factor analysis

> Track: **Deep** · Time: ~85 min · Prerequisites: [6.15 Principal component analysis](../../06-classical-ml/15-pca/README.md), [3.6 The multivariate Gaussian](../../03-probability-and-statistics/06-multivariate-gaussian/README.md), [7.5 EM and Gaussian mixture models](../05-em-and-gaussian-mixtures/README.md)
>
> You will be able to: write PCA as a latent-variable model, derive the marginal and posterior with the Gaussian rules, state the closed-form maximum likelihood solution and check it against scikit-learn, fit the model with EM, and say how factor analysis differs from probabilistic PCA.

**Origin.** Factor analysis goes back to Charles Spearman's 1904 study of intelligence tests ([Spearman 1904](#references)). Michael Tipping and Christopher Bishop, and independently Sam Roweis, turned PCA into a probabilistic model in 1997 to 1999 ([Tipping and Bishop 1999](#references)). This chapter follows [Deisenroth, Faisal and Ong (2020), Section 10.7](#references).

## Why this matters

PCA ([6.15](../../06-classical-ml/15-pca/README.md)) is an algorithm: project onto the top eigenvectors. Probabilistic PCA (PPCA) says what generative story that algorithm is the answer to, and the story buys three things. It gives a proper density, so you can compute the log-likelihood of new data, compare models with different numbers of components, and detect outliers. It gives EM updates that work with missing entries and never form the covariance matrix. And it is the simplest linear member of the family that contains variational autoencoders ([9.7](../../09-architectures/07-autoencoders-and-vaes/README.md)): a linear decoder with Gaussian noise and a Gaussian latent. Factor analysis, the older cousin, changes one assumption (the noise level may differ per feature) and thereby changes what the model finds.

## Intuition

Imagine that each data point is made by first picking a short code z (say 2 numbers), blowing it up into the high-dimensional space with a fixed matrix B, shifting by a mean μ and adding a little independent noise. All points then lie close to a flat sheet through μ spanned by the columns of B, thickened by the noise. Fitting the model means finding the sheet and the thickness. Given a point, the code that probably made it is a Gaussian guess: its centre is a shrunken version of the projection of the point onto the sheet, and its width is set by the noise.

```mermaid
flowchart LR
    Z["z ~ N(0, I) (M numbers)"] -->|"x = Bz + mu"| X0["point on the sheet"]
    X0 -->|"+ noise N(0, sigma2 I)"| X["observed x (D numbers)"]
    X -->|"posterior N(M^-1 B^T (x - mu), sigma2 M^-1)"| Z
```

## The idea, precisely

### The generative model

```text
z ~ N(0, I_M),        x | z ~ N(Bz + μ, σ²I_D),        i.e.   x = Bz + μ + ε.
```

B is a D × M **loading matrix** and M < D. Because x is a linear function of the independent Gaussians z and ε, the pair (x, z) is jointly Gaussian, and everything below follows from the rules of [3.6](../../03-probability-and-statistics/06-multivariate-gaussian/README.md).

### The marginal

E[x] = μ, and with Cov[z] = I, Cov[ε] = σ²I and z independent of ε,

```text
p(x) = N(μ, C),        C = BBᵀ + σ²I,        Cov[x, z] = B.
```

The covariance is "low rank plus a multiple of the identity": M directions of large variance, and σ² in all others. The covariance has DM − M(M − 1)/2 + 1 free parameters (B up to rotation, plus σ²), against D(D + 1)/2 for a full covariance, which is the point of the model for large D. B is only identified up to a rotation: B and BR with RRᵀ = I give the same C.

### The posterior of the code

Conditioning the joint Gaussian of (x, z) (the rule of [3.6](../../03-probability-and-statistics/06-multivariate-gaussian/README.md)) gives

```text
p(z | x) = N( BᵀC⁻¹(x − μ),  I − BᵀC⁻¹B ) = N( M⁻¹Bᵀ(x − μ),  σ²M⁻¹ ),      M = BᵀB + σ²I_M,
```

where the second form follows from the Woodbury identity and needs only an M × M inverse. The posterior mean M⁻¹Bᵀ(x − μ) is the projection coefficients, shrunk toward 0 by the σ²I in M. As σ² → 0, M → BᵀB, the posterior covariance goes to 0, and B times the posterior mean tends to B(BᵀB)⁻¹Bᵀ(x − μ): the **orthogonal projection** onto the span of B, which is the PCA reconstruction.

### Maximum likelihood

Let S = (1/N) Σ (xₙ − μ̂)(xₙ − μ̂)ᵀ with eigenvalues λ₁ ≥ ⋯ ≥ λ_D and eigenvectors u₁, …, u_D, and μ̂ the sample mean (which maximizes the likelihood for μ). The average log-likelihood is −½ [D log 2π + log |C| + tr(C⁻¹S)]. [Tipping and Bishop (1999)](#references) showed that its maximizers over (B, σ²) are

```text
B_ML = U_M (Λ_M − σ²_ML I)^{1/2} R,        σ²_ML = (1/(D − M)) Σ_{i > M} λᵢ,
```

with U_M the eigenvectors of the M largest eigenvalues, Λ_M their eigenvalues and R any orthogonal matrix. *Sketch.* A stationary B must span M eigenvectors of S; for those choices log |C| = Σ_{i ≤ M} log λᵢ + (D − M) log σ² and tr(C⁻¹S) = M + σ⁻² Σ_{i > M} λᵢ, so the best σ² is the mean of the discarded eigenvalues, and the likelihood is largest when the kept eigenvalues are the largest. The span of B_ML is exactly the PCA subspace, and the noise variance is the average variance PCA throws away.

### EM

Treat z as missing data ([7.5](../05-em-and-gaussian-mixtures/README.md)). With Mₜ = BᵀB + σ²I, centred data x̃ₙ = xₙ − μ:

```text
E-step:   E[zₙ] = Mₜ⁻¹ Bᵀ x̃ₙ,        Σₙ E[zₙzₙᵀ] = N σ² Mₜ⁻¹ + Σₙ E[zₙ]E[zₙ]ᵀ
M-step:   B_new = (Σₙ x̃ₙ E[zₙ]ᵀ)(Σₙ E[zₙzₙᵀ])⁻¹
          σ²_new = (1/(ND)) Σₙ [ ‖x̃ₙ‖² − 2 E[zₙ]ᵀ B_newᵀ x̃ₙ + tr(E[zₙzₙᵀ] B_newᵀB_new) ]
```

Each iteration costs O(NDM) and never forms the D × D covariance, and the log-likelihood never decreases. EM converges to a B with the same column space as B_ML (up to the rotation R). Because each data point enters the E-step separately, the same updates extend to data with missing entries by using only the observed coordinates in the E-step.

### Factor analysis

**Factor analysis** replaces σ²I with a diagonal matrix Ψ = diag(ψ₁, …, ψ_D): x = Bz + μ + ε, ε ~ N(0, Ψ), so p(x) = N(μ, BBᵀ + Ψ). Every feature gets its own noise level, which makes the model invariant to rescaling the features (PPCA is not) and explains correlations between features as the work of shared factors, with each feature's own variance left to Ψ. There is no closed-form maximum likelihood, but EM is as simple as above, with E[z | x] = Bᵀ(BBᵀ + Ψ)⁻¹(x − μ) and a per-coordinate noise update. PPCA is the special case ψᵢ = σ² for all i.

## Build it

The code is in [`src/ppca.py`](src/ppca.py).

### Step 1: sample from the model and check the marginal and the posterior

```python
import numpy as np
from scipy.stats import multivariate_normal
from ppca import factor_analysis_em, ppca_covariance, ppca_em, ppca_loglik, ppca_ml, ppca_posterior, sample_ppca, subspace_distance

B_true = np.array([[2.0, 0.0], [1.0, 1.5], [0.0, 1.0], [1.0, -1.0], [0.5, 0.5]])
mu_true = np.array([1.0, 0.0, -1.0, 2.0, 0.0])
sigma2_true = 0.25
X, Z = sample_ppca(20000, B_true, mu_true, sigma2_true, seed=1)

C = ppca_covariance(B_true, sigma2_true)
print("max |sample covariance - (B B^T + sigma2 I)|:", round(float(np.abs(np.cov(X, rowvar=False) - C).max()), 3))

# Posterior from the joint Gaussian of (x, z) with the conditioning rule, versus M^-1 B^T and sigma2 M^-1.
x0 = X[0]
post_mean_joint = B_true.T @ np.linalg.solve(C, x0 - mu_true)
post_cov_joint = np.eye(2) - B_true.T @ np.linalg.solve(C, B_true)
m_post, S_post = ppca_posterior(x0, mu_true, B_true, sigma2_true)
print("posterior from the joint equals M^-1 B^T (x - mu), sigma2 M^-1:", np.allclose(post_mean_joint, m_post), np.allclose(post_cov_joint, S_post))
for D_, M_ in [(5, 2), (100, 5)]:
    print(f"D = {D_:3d}, M = {M_}: PPCA covariance parameters {D_ * M_ - M_ * (M_ - 1) // 2 + 1}, full covariance {D_ * (D_ + 1) // 2}")
```

Expected output:

```text
max |sample covariance - (B B^T + sigma2 I)|: 0.092
posterior from the joint equals M^-1 B^T (x - mu), sigma2 M^-1: True True
D =   5, M = 2: PPCA covariance parameters 10, full covariance 15
D = 100, M = 5: PPCA covariance parameters 491, full covariance 5050
```

### Step 2: the closed-form maximum likelihood solution

```python
mu_hat, B_hat, s2_hat = ppca_ml(X, 2)
print("estimated sigma2:", round(s2_hat, 3), " (true", sigma2_true, ")")
print("subspace angle between B_hat and B_true (sine, 0 = same):", round(subspace_distance(B_true, B_hat), 4))
print("covariance of the fitted model vs the sample covariance, largest entry gap:", round(float(np.abs(ppca_covariance(B_hat, s2_hat) - np.cov(X, rowvar=False, bias=True)).max()), 4))

ll_ml = ppca_loglik(X, mu_hat, B_hat, s2_hat)
rng = np.random.default_rng(0)
worse = [ppca_loglik(X, mu_hat, B_hat + 0.3 * rng.normal(size=B_hat.shape), s2_hat) for _ in range(5)]
print("mean log-likelihood at the ML solution:", round(ll_ml, 4), " random perturbations all lower:", all(w < ll_ml for w in worse))
R = np.linalg.qr(rng.normal(size=(2, 2)))[0]
print("rotating B by an orthogonal R leaves the likelihood unchanged:", np.isclose(ppca_loglik(X, mu_hat, B_hat @ R, s2_hat), ll_ml))
```

Expected output:

```text
estimated sigma2: 0.249  (true 0.25 )
subspace angle between B_hat and B_true (sine, 0 = same): 0.0037
covariance of the fitted model vs the sample covariance, largest entry gap: 0.0025
mean log-likelihood at the ML solution: -6.7015  random perturbations all lower: True
rotating B by an orthogonal R leaves the likelihood unchanged: True
```

### Step 3: the same number as scikit-learn

`PCA.score_samples` evaluates the log-likelihood of exactly this model, with the unbiased covariance (ddof = 1) and the mean of the discarded eigenvalues as the noise.

```python
from sklearn.decomposition import PCA

pca = PCA(n_components=2).fit(X)
mu1, B1, s21 = ppca_ml(X, 2, ddof=1)
ours = multivariate_normal(mu1, ppca_covariance(B1, s21)).logpdf(X)
print("score_samples equals our log-likelihood to 1e-8:", bool(np.abs(pca.score_samples(X) - ours).max() < 1e-8))
print("noise variance: sklearn", round(pca.noise_variance_, 5), " ours", round(s21, 5))
print("model covariance: sklearn get_covariance equals B B^T + sigma2 I:", np.allclose(pca.get_covariance(), ppca_covariance(B1, s21)))
```

Expected output:

```text
score_samples equals our log-likelihood to 1e-8: True
noise variance: sklearn 0.24885  ours 0.24885
model covariance: sklearn get_covariance equals B B^T + sigma2 I: True
```

Choosing M by log-likelihood is possible because PPCA has a density:

```python
Xtr, Xte = X[:15000], X[15000:]
for M in range(0, 5):
    if M == 0:
        s2 = np.mean(np.var(Xtr, axis=0))
        ll = multivariate_normal(Xtr.mean(axis=0), s2 * np.eye(5)).logpdf(Xte).mean()
    else:
        m_, B_, s_ = ppca_ml(Xtr, M)
        ll = ppca_loglik(Xte, m_, B_, s_)
    print(f"M = {M}: held-out mean log-likelihood {ll:8.4f}")
```

Expected output:

```text
M = 0: held-out mean log-likelihood  -9.2728
M = 1: held-out mean log-likelihood  -8.5897
M = 2: held-out mean log-likelihood  -6.7133
M = 3: held-out mean log-likelihood  -6.7134
M = 4: held-out mean log-likelihood  -6.7138
```

The held-out likelihood jumps up until M reaches the true 2 and then barely improves.

### Step 4: the small-noise limit is PCA

```python
for sg in [1.0, 0.1, 0.001]:
    Xs, _ = sample_ppca(500, B_true, mu_true, sg**2, seed=2)
    ms, Bs, ss = ppca_ml(Xs, 2)
    codes, _ = ppca_posterior(Xs, ms, Bs, ss)
    recon = ms + codes @ Bs.T
    pc = PCA(2).fit(Xs)
    gap = np.abs(recon - pc.inverse_transform(pc.transform(Xs))).max()
    print(f"sigma = {sg:5.3f}: ML sigma2 = {ss:.2e}, max gap between PPCA reconstruction and PCA projection = {gap:.2e}")
```

Expected output:

```text
sigma = 1.000: ML sigma2 = 1.01e+00, max gap between PPCA reconstruction and PCA projection = 1.04e+00
sigma = 0.100: ML sigma2 = 1.01e-02, max gap between PPCA reconstruction and PCA projection = 1.12e-02
sigma = 0.001: ML sigma2 = 1.01e-06, max gap between PPCA reconstruction and PCA projection = 1.11e-06
```

The reconstruction from the posterior mean differs from PCA's orthogonal projection by an amount of the order of σ²: the posterior mean shrinks toward μ, and the shrinkage disappears with the noise.

### Step 5: EM climbs to the closed form

```python
mu_em, B_em, s2_em, hist = ppca_em(X, 2, iters=300, seed=0)
print("log-likelihood never decreases:", bool(np.all(np.diff(hist) > -1e-10)), " first, last:", round(hist[0], 3), round(hist[-1], 4))
print("EM sigma2:", round(s2_em, 4), " closed form:", round(s2_hat, 4))
print("same column space as the closed form:", subspace_distance(B_hat, B_em) < 1e-6)
print("same covariance B B^T + sigma2 I:", np.allclose(ppca_covariance(B_em, s2_em), ppca_covariance(B_hat, s2_hat), atol=1e-6))
```

Expected output:

```text
log-likelihood never decreases: True  first, last: -8.374 -6.7015
EM sigma2: 0.2488  closed form: 0.2488
same column space as the closed form: True
same covariance B B^T + sigma2 I: True
```

### Step 6: factor analysis when the noise is not the same everywhere

Add feature-specific noise of very different sizes to the same data. PPCA must explain the noisy coordinates as variance along its principal directions; factor analysis assigns them to Ψ.

```python
from sklearn.decomposition import FactorAnalysis

noise_sd = np.array([0.1, 0.8, 0.2, 0.5, 0.3])
Xf = X + np.random.default_rng(3).normal(size=X.shape) * noise_sd
mu_f, B_f, psi, hist_f = factor_analysis_em(Xf, 2, iters=2000)
fa = FactorAnalysis(n_components=2, tol=1e-8, max_iter=5000, svd_method="lapack").fit(Xf)
print("our noise variances :", np.round(psi, 3))
print("sklearn FactorAnalysis:", np.round(fa.noise_variance_, 3))
print("true added noise var + 0.25:", np.round(noise_sd**2 + sigma2_true, 3))
print("log-likelihood: ours", round(hist_f[-1], 4), " sklearn", round(fa.score(Xf), 4), " monotone:", bool(np.all(np.diff(hist_f) > -1e-9)))
mf, Bm, sm = ppca_ml(Xf, 2)
print("mean log-likelihood on these data, PPCA vs FA:", round(ppca_loglik(Xf, mf, Bm, sm), 4), "vs", round(hist_f[-1], 4))
```

Expected output:

```text
our noise variances : [0.259 0.877 0.296 0.491 0.341]
sklearn FactorAnalysis: [0.259 0.877 0.296 0.491 0.341]
true added noise var + 0.25: [0.26 0.89 0.29 0.5  0.34]
log-likelihood: ours -7.4841  sklearn -7.4841  monotone: True
mean log-likelihood on these data, PPCA vs FA: -7.5209 vs -7.4841
```

Factor analysis fits a higher likelihood because it spends its D extra noise parameters on the noise that differs by feature, and it recovers those variances. The "true added noise var + 0.25" line is the target: each feature's own noise plus the 0.25 of the generating model.

## Use it

scikit-learn offers both models directly, and `PCA` doubles as the PPCA likelihood.

```python
fa2 = FactorAnalysis(n_components=2).fit(X)
print("FactorAnalysis loadings span the same plane as B_true:", round(subspace_distance(B_true, fa2.components_.T), 3) < 0.05)
print("PPCA anomaly score: log-likelihood of a typical point and of a far outlier:",
      round(float(pca.score_samples(X[:1])[0]), 2), round(float(pca.score_samples(X[:1] + 20)[0]), 2))
```

Expected output:

```text
FactorAnalysis loadings span the same plane as B_true: True
PPCA anomaly score: log-likelihood of a typical point and of a far outlier: -6.54 -1125.33
```

## Common mistakes

- **Reading B as the eigenvectors.** B_ML has the eigenvectors in its columns scaled by (λᵢ − σ²)^{1/2}, and only up to an arbitrary rotation R. Compare subspaces, not columns.
- **Mixing up ddof.** The maximum likelihood covariance divides by N; scikit-learn's PCA uses N − 1. The two differ in the third digit for modest N.
- **Expecting PPCA codes to equal PCA scores.** The posterior mean M⁻¹Bᵀ(x − μ) is shrunk and is on a different scale from PCA's coordinates. It is B times the code that approaches PCA's orthogonal projection, and only as σ² → 0.
- **Choosing M by training likelihood.** It always rises with M. Use held-out likelihood or the evidence.
- **Using PPCA on features with very different noise.** Rescaling a feature changes PPCA's answer; factor analysis does not have that problem.

## Summary

- PPCA: z ~ N(0, I), x = Bz + μ + ε, ε ~ N(0, σ²I); marginal N(μ, BBᵀ + σ²I); posterior N(M⁻¹Bᵀ(x − μ), σ²M⁻¹) with M = BᵀB + σ²I.
- Maximum likelihood: B = U_M(Λ_M − σ²I)^{1/2}R and σ² = the mean of the D − M discarded eigenvalues. The subspace is PCA's, and `PCA.score_samples` computes this model's log-likelihood.
- As σ² → 0 the posterior mean maps to PCA's orthogonal projection.
- EM for PPCA is O(NDM) per sweep, handles missing entries, and converges to the same covariance.
- Factor analysis uses diagonal Ψ in place of σ²I; it is scale invariant and has no closed form.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Spearman, C. (1904). "General intelligence", objectively determined and measured. *American Journal of Psychology*, 15(2), 201–292. https://doi.org/10.2307/1412107
- Tipping, M. E., Bishop, C. M. (1999). Probabilistic principal component analysis. *Journal of the Royal Statistical Society B*, 61(3), 611–622. https://doi.org/10.1111/1467-9868.00196
- Roweis, S. (1998). EM algorithms for PCA and SPCA. *Advances in Neural Information Processing Systems 10*. https://papers.nips.cc/paper/1997/hash/d9731321ef4e063ebbee79298fa36f56-Abstract.html
- Deisenroth, M. P., Faisal, A. A., Ong, C. S. (2020). *Mathematics for Machine Learning*. Cambridge University Press. https://mml-book.com. Sections 10.7.1 to 10.7.3 (probabilistic PCA, latent-variable perspective).
- Bishop, C. M. (2006). *Pattern Recognition and Machine Learning*. Springer. Section 12.2 (probabilistic PCA) and Section 12.2.4 (factor analysis).
