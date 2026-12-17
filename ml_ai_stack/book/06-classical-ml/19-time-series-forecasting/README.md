# 6.19 Time series forecasting

> Track: **Deep** · Time: ~150 min · Prerequisites: [6.2 Linear regression](../02-linear-regression/README.md), [6.7 Cross-validation and hyperparameter tuning](../07-cross-validation-and-tuning/README.md), [3.4 Expectation, variance, covariance](../../03-probability-and-statistics/04-expectation-variance-covariance/README.md), [3.9 Estimation: MLE and MAP](../../03-probability-and-statistics/09-mle-and-map/README.md)
>
> You will be able to: check a series for stationarity and difference it, read ACF and PACF plots, build seasonal baselines, exponential smoothing and AR/ARIMA models from scratch and check them against statsmodels, evaluate forecasts honestly with rolling-origin backtests, train one gradient-boosting model across many series with past-only features, spot leakage, and build calibrated forecast intervals with quantile loss and conformal prediction.

**Origin.** Yule (1927) introduced autoregressive models to study sunspot numbers. Holt (1957) and Winters (1960) developed exponential smoothing with a trend and with seasonal terms. Box and Jenkins (1970) turned ARIMA modelling into a complete workflow (identify, estimate, check, forecast). Dickey and Fuller (1979) gave the unit-root test that bears their names, Hyndman and Koehler (2006) proposed the scaled error MASE, and Tashman (2000) reviewed out-of-sample ("rolling origin") evaluation ([references](#references)).

## Why this matters

Demand, traffic, energy load, server capacity and CO2 are all series where the next values depend on the previous ones. Two things make forecasting different from the regression of [6.2](../02-linear-regression/README.md). First, the rows are not exchangeable: shuffling them in cross-validation lets the model peek at the future and reports an error far too good to be true. Second, the strongest competitor is often not a clever model but a one-line baseline ("same as last year"), and a model that cannot beat it is not worth deploying. This chapter builds the standard tools and, above all, the habit of testing every forecast against baselines on data it has not seen, in time order.

## Intuition

Look at monthly CO2 measured at Mauna Loa: a steady upward **trend** (about 1.3 ppm per year in this period) plus a regular yearly **seasonal** cycle (plants take up CO2 in northern summer) plus small irregular **noise**. Forecasting means extending all three.

Three ways to do it, in rising order of machinery:

1. **Baselines.** Repeat the last value (naive). Repeat the value from the same month last year (seasonal naive). Repeat last year's value and add the average yearly growth (seasonal naive with drift).
2. **Smoothing.** Keep running estimates of the level, the trend and each month's seasonal offset, and nudge each estimate toward the newest observation by a fixed fraction (exponential smoothing, Holt-Winters).
3. **Regression on the past.** Predict the next value as a weighted sum of recent values and recent forecast errors (autoregressive and moving-average terms, ARIMA).

The one idea that makes the third family work is **stationarity**: the statistical behaviour of the series must not depend on when you look. A trending or seasonal series is not stationary, so we remove the trend and season first (by differencing), model what is left, and add them back.

## The idea, precisely

### Series, stationarity, differencing

A time series is an ordered sequence y₁, ..., yₙ at equal spacing. It is **(weakly) stationary** if its mean E[y_t] and variance are constant and the covariance between y_t and y_{t−k} depends only on the lag k. White noise (independent draws with constant mean and variance) is stationary; a random walk y_t = y_{t−1} + e_t is not, since its variance grows like t. The random walk is the simplest example of a series with a **unit root**: it has no tendency to return to a mean.

**Differencing** replaces y_t by y_t − y_{t−1} (lag 1, removes a trend or a random-walk component) or by y_t − y_{t−m} (seasonal lag m, removes a repeating pattern of period m). In backshift notation, with B y_t = y_{t−1}, the first difference is (1 − B) y_t and the seasonal difference is (1 − B^m) y_t. A random walk differenced once is white noise.

The **augmented Dickey-Fuller (ADF) test** asks whether a series has a unit root. It regresses

```text
Δy_t = a + γ y_{t−1} + Σ_{i=1..p} δ_i Δy_{t−i} + e_t,        Δy_t = y_t − y_{t−1}
```

and looks at the t-statistic of γ. The null hypothesis is a unit root (γ = 0); a very negative statistic rejects it. The statistic does not follow Student's t distribution, so its critical values come from tables (Dickey and Fuller 1979, MacKinnon): about −3.43, −2.86 and −2.57 at the 1%, 5% and 10% levels for large samples with a constant. A test that fails to reject is only weak evidence of a unit root; look at the plot and the ACF too.

### Autocorrelation and partial autocorrelation

The **sample autocorrelation** at lag k is

```text
r_k = Σ_{t=k+1..n} (y_t − ȳ)(y_{t−k} − ȳ) / Σ_{t=1..n} (y_t − ȳ)²
```

For white noise, r_k is about normal with standard deviation 1/√n, so values outside ±1.96/√n are "significant" at roughly the 5% level (expect one in twenty lags to cross by chance). The **partial autocorrelation** φ_kk at lag k is the correlation between y_t and y_{t−k} after removing the linear effect of the lags in between: it is the last coefficient of an AR(k) model fitted to the series. The Durbin-Levinson recursion computes all of them from the r_k.

The patterns of these two functions identify simple models:

| model | ACF | PACF |
| --- | --- | --- |
| AR(p): y_t = c + φ₁y_{t−1} + ... + φ_p y_{t−p} + e_t | decays (geometrically for AR(1): ρ_k = φᵏ) | cuts off after lag p |
| MA(q): y_t = μ + e_t + θ₁e_{t−1} + ... + θ_q e_{t−q} | cuts off after lag q | decays |
| ARMA(p, q) | decays | decays |

For an MA(1), ρ₁ = θ/(1 + θ²) and ρ_k = 0 for k ≥ 2; this never exceeds 1/2 in absolute value. For a stationary AR(p), the autocorrelations satisfy the **Yule-Walker equations** ρ_k = φ₁ρ_{k−1} + ... + φ_p ρ_{k−p} for k = 1..p, a linear system that gives the coefficients from the ACF.

A slowly decaying ACF that starts near 1 signals a trend or unit root; spikes at lags m, 2m, ... signal seasonality of period m.

### ARIMA

An **ARMA(p, q)** model combines both parts. With the AR polynomial φ(B) = 1 − φ₁B − ... − φ_p B^p and the MA polynomial θ(B) = 1 + θ₁B + ... + θ_q B^q,

```text
φ(B) (y_t − μ) = θ(B) e_t,         e_t ~ independent N(0, σ²)
```

It is stationary if the roots of φ(z) lie outside the unit circle and invertible (so that e_t can be recovered from the past of y) if the roots of θ(z) do. An **ARIMA(p, d, q)** model applies ARMA(p, q) to the d-times differenced series: φ(B)(1 − B)^d y_t = θ(B) e_t. A seasonal difference (1 − B^m) can be added in the same way (the "seasonal ARIMA" of Box and Jenkins has seasonal AR and MA terms too; we use only the seasonal difference).

**Estimation.** The exact likelihood of an ARMA model needs the Kalman filter, which is what statsmodels uses. A simpler objective, the **conditional sum of squares** (CSS), treats the first p observations as given and computes the residuals recursively,

```text
e_t = (y_t − μ) − Σ_i φ_i (y_{t−i} − μ) − Σ_j θ_j e_{t−j},         e_t = 0 for t ≤ p
```

then minimizes Σ_{t>p} e_t² numerically. For a pure AR(p) model the residuals are linear in the parameters and CSS is ordinary least squares ([6.2](../02-linear-regression/README.md)). With a few hundred observations the CSS and exact-likelihood estimates are close but not identical.

**Forecasting.** The h-step forecast replaces future shocks by their expected value, zero, and feeds each forecast back in as if it were observed: the recursion of `forecast_ar`/`forecast_arma`. The forecast error is a weighted sum of the future shocks, y_{n+h} − ŷ_{n+h} = Σ_{j=0..h−1} ψ_j e_{n+h−j}, where ψ₀ = 1 and ψ_j = θ_j + Σ_i a_i ψ_{j−i} are the weights of the model's MA(∞) form (a_i being the coefficients of the full AR polynomial, including the differencing factors). So

```text
Var(forecast error at horizon h) = σ² Σ_{j=0..h−1} ψ_j²
```

For a stationary AR(1), ψ_j = φʲ and the variance tends to σ²/(1 − φ²), the variance of the series itself: far ahead you can only say "somewhere in the usual range". For an integrated model the variance grows without bound, since the weights ψ_j do not decay. These standard errors treat the estimated parameters as exact and assume Gaussian errors, so real intervals are a little too narrow.

### Exponential smoothing

**Simple exponential smoothing (SES)** keeps a level ℓ_t that moves a fraction α toward each new observation:

```text
ℓ_t = α y_t + (1 − α) ℓ_{t−1} = ℓ_{t−1} + α e_t,       e_t = y_t − ℓ_{t−1},       forecast ŷ_{n+h} = ℓ_n
```

Unrolled, ℓ_t is a weighted average of all past observations with weights α(1 − α)^j that decay geometrically, hence the name. SES forecasts are exactly those of an ARIMA(0,1,1) model with θ = α − 1.

**Holt-Winters additive** adds a trend b_t and m seasonal offsets s_t, each with its own smoothing constant:

```text
ℓ_t = α (y_t − s_{t−m}) + (1 − α)(ℓ_{t−1} + b_{t−1})
b_t = β (ℓ_t − ℓ_{t−1}) + (1 − β) b_{t−1}
s_t = γ (y_t − ℓ_{t−1} − b_{t−1}) + (1 − γ) s_{t−m}
ŷ_{n+h} = ℓ_n + h b_n + s_{n+h−m(⌊(h−1)/m⌋+1)}
```

The smoothing constants α, β, γ ∈ [0, 1] are chosen by minimizing the one-step squared error.

### Decomposition

The classical additive decomposition y_t = trend_t + seasonal_t + remainder_t estimates the trend with a centred moving average over one full season, averages the detrended values by position in the season to get the seasonal indices (shifted to sum to zero), and calls the rest the remainder. It is a way of *looking* at a series; modern variants (STL) handle changing seasonality and outliers.

### Measuring forecast error

With actual values y_t and forecasts ŷ_t over a test window: MAE = mean|y − ŷ|, RMSE = √mean(y − ŷ)². **MAPE** (mean of |y − ŷ|/|y|, in percent) is undefined when y can be 0 and is lopsided: over-forecasts can cost more than 100% while under-forecasts cost at most 100%. **MASE** scales the MAE by the in-sample MAE of the naive (or seasonal naive) forecast on the training data:

```text
MASE = MAE_test / [ (1/(n − m)) Σ_{t=m+1..n} |y_t − y_{t−m}| ]
```

so it is comparable across series, is defined for zeros, and a value below 1 means the model beats the naive method's in-sample accuracy (Hyndman and Koehler 2006).

### Backtesting: rolling origin

Hold-out and k-fold validation must respect time. In **rolling-origin evaluation** (also "time-series cross-validation" or walk-forward validation) you pick a first forecast origin, train on everything before it, forecast the next H steps, score them, then move the origin forward and repeat:

```text
fold 1: train [1 .. T],        test [T+1 .. T+H]
fold 2: train [1 .. T+s],      test [T+s+1 .. T+s+H]       (expanding window; s = step)
fold 3: train [1 .. T+2s],     test [T+2s+1 .. T+2s+H]
```

Training windows may be expanding (as above) or sliding (a fixed length, which suits series whose behaviour drifts). Every test window must lie entirely after its training window, any feature must be computed only from the past, and the horizon H must match the decision you will make. Averaging over many origins gives a much more stable estimate than one split and shows how the error varies over time.

## Build it

The code is in [`src/forecast_scratch.py`](src/forecast_scratch.py) (decomposition, ACF, baselines, exponential smoothing, AR, metrics, backtesting) and [`src/arima_scratch.py`](src/arima_scratch.py) (simulation, PACF, Yule-Walker, ADF statistic, ARMA by conditional least squares, ARIMA with a seasonal difference, forecast standard errors). The data are the monthly CO2 series bundled with statsmodels: 504 months, January 1960 to December 2001.

### Step 1: look at the data and set the baselines

```python
import numpy as np
from forecast_scratch import (load_co2_monthly, classical_decompose, naive_forecast, seasonal_naive_forecast,
                              seasonal_naive_drift_forecast, drift_forecast, mae, mase)

co2 = load_co2_monthly()
y = co2.values
print(f"{len(y)} months, {co2.index[0]:%Y-%m} to {co2.index[-1]:%Y-%m}; first {y[0]:.2f}, last {y[-1]:.2f} ppm")
dec = classical_decompose(y, 12)
print("seasonal indices Jan..Dec:", dec["indices"].round(2).tolist())
trend = dec["trend"]
print(f"trend growth per year: first decade {(trend[120 - 6] - trend[6]) / 9.0:.2f}, last decade {(trend[-7] - trend[-127]) / 10.0:.2f} ppm")
print(f"remainder std {np.nanstd(dec['resid']):.3f} ppm")

train, test = y[:-24], y[-24:]
forecasts = {
    "naive": naive_forecast(train, 24),
    "drift": drift_forecast(train, 24),
    "seasonal naive": seasonal_naive_forecast(train, 24, 12),
    "seasonal naive + drift": seasonal_naive_drift_forecast(train, 24, 12),
}
print(f"{'method':<24}{'MAE':>7}{'MASE (m=12)':>13}")
for name, f in forecasts.items():
    print(f"{name:<24}{mae(test, f):7.3f}{mase(test, f, train, 12):13.3f}")
```

Expected output:

```text
504 months, 1960-01 to 2001-12; first 316.38, last 371.02 ppm
seasonal indices Jan..Dec: [-0.01, 0.63, 1.45, 2.52, 2.93, 2.28, 0.75, -1.32, -3.09, -3.18, -2.06, -0.91]
trend growth per year: first decade 0.86, last decade 1.53 ppm
remainder std 0.270 ppm
method                      MAE  MASE (m=12)
naive                     2.420        1.831
drift                     1.902        1.439
seasonal naive            1.882        1.424
seasonal naive + drift    0.366        0.277
```

The seasonal indices show the yearly cycle: CO2 peaks in May and bottoms out in September and October. The trend rises faster in the last decade than in the first. Of the baselines, those that ignore the season (naive, drift) are poor, the seasonal naive ignores the trend, and adding the average yearly growth to the seasonal naive gives a strong, simple reference (MASE 0.28 on this holdout). Any model you build must beat it.

### Step 2: stationarity

```python
from arima_scratch import random_walk, adf_statistic
from forecast_scratch import acf, difference
from statsmodels.tsa.stattools import adfuller

rw = random_walk(500, seed=0)
print("random walk: mean of first / second half", rw[:250].mean().round(1), rw[250:].mean().round(1))
for name, series in [("random walk", rw), ("its first difference", difference(rw))]:
    ours = adf_statistic(series, lags=2)
    ref = adfuller(series, maxlag=2, regression="c", autolag=None, result_object=False)
    print(f"{name:<22} ADF statistic {ours:7.3f} (statsmodels {ref[0]:7.3f}), p-value {ref[1]:.3f}")

print("CO2 ACF at lags 1, 6, 12, 24:", acf(y, 24)[[1, 6, 12, 24]].round(3).tolist())
steps = {"raw": y, "first difference": difference(y, 1), "seasonal difference (12)": difference(y, 12),
         "both": difference(difference(y, 12), 1)}
for name, series in steps.items():
    print(f"CO2 {name:<26} ADF statistic {adf_statistic(series, lags=13):7.3f}, ACF lag 12: {acf(series, 12)[12]:6.3f}")
```

Expected output:

```text
random walk: mean of first / second half 4.1 -10.4
random walk            ADF statistic  -1.060 (statsmodels  -1.060), p-value 0.731
its first difference   ADF statistic -13.726 (statsmodels -13.726), p-value 0.000
CO2 ACF at lags 1, 6, 12, 24: [0.992, 0.943, 0.933, 0.865]
CO2 raw                        ADF statistic   2.143, ACF lag 12:  0.933
CO2 first difference           ADF statistic  -4.556, ACF lag 12:  0.919
CO2 seasonal difference (12)   ADF statistic  -4.295, ACF lag 12:  0.026
CO2 both                       ADF statistic  -8.104, ACF lag 12: -0.429
```

The random walk's two halves have different means and its ADF statistic (−1.06) is above the 5% critical value of about −2.86, so a unit root cannot be rejected; after one difference the statistic is −13.7. The CO2 ACF starts near 1 and decays slowly, the signature of a trend. The raw series cannot reject a unit root (statistic +2.1). Its first difference rejects, but the ACF at lag 12 is still 0.92: the seasonal pattern survives. The seasonal difference removes the pattern (ACF at lag 12 about 0.03) and also rejects, and differencing both ways gives the most clearly stationary series (−8.1). The lag-12 ACF of −0.43 that remains is the usual sign that a seasonal moving-average term would help, which the SARIMA model in "Use it" adds.

### Step 3: reading ACF and PACF

Simulate an AR(2) series (φ = 0.6, −0.3) and an MA(1) series (θ = 0.7), 1,000 points each.

```python
from arima_scratch import simulate_arma, pacf_durbin_levinson
from statsmodels.tsa.stattools import pacf as sm_pacf

ar2 = simulate_arma([0.6, -0.3], [], 1000, seed=1)
ma1 = simulate_arma([], [0.7], 1000, seed=2)
band = 1.96 / np.sqrt(1000)
print(f"significance band for white noise: +-{band:.3f}")
for name, series in [("AR(2)", ar2), ("MA(1)", ma1)]:
    print(f"{name} ACF  lags 1-5:", acf(series, 5)[1:].round(2).tolist())
    print(f"{name} PACF lags 1-5:", pacf_durbin_levinson(series, 5)[1:].round(2).tolist())
print("theory MA(1) rho_1 = theta / (1 + theta^2) =", round(0.7 / (1 + 0.49), 3))
print("PACF matches statsmodels:", bool(np.allclose(pacf_durbin_levinson(ar2, 10), sm_pacf(ar2, nlags=10, method="ywm"))))
```

Expected output:

```text
significance band for white noise: +-0.062
AR(2) ACF  lags 1-5: [0.48, 0.01, -0.15, -0.13, -0.04]
AR(2) PACF lags 1-5: [0.48, -0.28, -0.03, -0.03, 0.01]
MA(1) ACF  lags 1-5: [0.47, 0.01, 0.01, -0.02, -0.02]
MA(1) PACF lags 1-5: [0.47, -0.26, 0.17, -0.14, 0.09]
theory MA(1) rho_1 = theta / (1 + theta^2) = 0.47
PACF matches statsmodels: True
```

The AR(2) series has a PACF of 0.48 and −0.28 at lags 1 and 2 (the second matches the true φ₂ = −0.3, as it must: φ₂₂ is the last coefficient of an AR(2) fit) and values inside the ±0.062 band from lag 3 on, while its ACF decays with a sign change. The MA(1) series has a single significant ACF spike at lag 1, close to the theoretical 0.47, and a PACF that decays with alternating signs. This is the Box-Jenkins identification step. In practice the picture is rarely this clean, and information criteria and backtests make the final choice.

### Step 4: autoregression by least squares and by Yule-Walker

```python
from forecast_scratch import fit_ar, forecast_ar
from arima_scratch import yule_walker
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.regression.linear_model import yule_walker as sm_yule_walker

phi_yw, s2 = yule_walker(ar2, 2)
phi_sm, sd_sm = sm_yule_walker(ar2 - ar2.mean(), 2, method="mle", result_object=False)
print("Yule-Walker ours:", phi_yw.round(4).tolist(), " statsmodels:", phi_sm.round(4).tolist(), " true: [0.6, -0.3]")
print("innovation variance ours / statsmodels:", round(s2, 4), round(float(sd_sm) ** 2, 4))

coef = fit_ar(ar2, 2)
sm_fit = AutoReg(ar2, lags=2, trend="c").fit()
print("OLS AR(2) [c, phi1, phi2]:", coef.round(4).tolist(), "| statsmodels AutoReg:", sm_fit.params.round(4).tolist())
print("5-step forecasts ours:", forecast_ar(ar2, coef, 5).round(3).tolist())
print("5-step forecasts statsmodels:", sm_fit.predict(start=len(ar2), end=len(ar2) + 4).round(3).tolist())
```

Expected output:

```text
Yule-Walker ours: [0.6094, -0.2823]  statsmodels: [0.6094, -0.2823]  true: [0.6, -0.3]
innovation variance ours / statsmodels: 1.0354 1.0354
OLS AR(2) [c, phi1, phi2]: [-0.0198, 0.6098, -0.2824] | statsmodels AutoReg: [-0.0198, 0.6098, -0.2824]
5-step forecasts ours: [0.363, -0.285, -0.296, -0.12, -0.009]
5-step forecasts statsmodels: [0.363, -0.285, -0.296, -0.12, -0.009]
```

Both estimators land near the truth, and the least-squares fit and statsmodels' `AutoReg` are the same computation, so they agree to every digit shown. Yule-Walker uses the sample autocorrelations instead of the lagged data, which gives slightly different (and always stationary) coefficients.

### Step 5: ARMA and ARIMA with conditional least squares

First a single ARMA(1,1) series with known parameters (φ = 0.5, θ = 0.4, mean 3), then the CO2 forecast with an ARIMA(1,1,1) model on the seasonally differenced series.

```python
import warnings
from statsmodels.tsa.arima.model import ARIMA as SmARIMA
from arima_scratch import fit_arma_css, forecast_arma, ARIMA

warnings.filterwarnings("ignore")                       # statsmodels convergence chatter
w = simulate_arma([0.5], [0.4], 2000, mu=3.0, seed=2)
ours = fit_arma_css(w, 1, 1)
sm = SmARIMA(w, order=(1, 0, 1), trend="c").fit()
print("true      mu 3.000, phi 0.500, theta 0.400, sigma2 1.000")
print(f"ours CSS  mu {ours['mu']:.3f}, phi {ours['phi'][0]:.3f}, theta {ours['theta'][0]:.3f}, sigma2 {ours['sigma2']:.3f}")
print("statsmodels MLE  mu {:.3f}, phi {:.3f}, theta {:.3f}, sigma2 {:.3f}".format(*sm.params))
print("max gap between the 5-step forecasts:", round(float(np.abs(forecast_arma(w, ours['mu'], ours['phi'], ours['theta'], 5) - sm.forecast(5)).max()), 4))

model = ARIMA(1, 1, 1, seasonal_d=1, period=12).fit(y)
fc, se = model.forecast(24), model.forecast_se(24)
sm_co2 = SmARIMA(y, order=(1, 1, 1), seasonal_order=(0, 1, 0, 12)).fit()
sm_fc = sm_co2.get_forecast(24)
print(f"CO2 ARIMA(1,1,1) + seasonal difference: phi {model.arma_['phi'][0]:.3f}, theta {model.arma_['theta'][0]:.3f} "
      f"(statsmodels {sm_co2.params[0]:.3f}, {sm_co2.params[1]:.3f})")
print("max forecast gap over 24 months (ppm):", round(float(np.abs(fc - sm_fc.predicted_mean).max()), 4))
print("forecast std errors at h = 1, 12, 24: ours", se[[0, 11, 23]].round(3).tolist(),
      "statsmodels", sm_fc.se_mean[[0, 11, 23]].round(3).tolist())
print("first three forecasts and 95% bounds:", [(round(float(f), 2), round(float(f - 1.96 * s), 2), round(float(f + 1.96 * s), 2)) for f, s in zip(fc[:3], se[:3])])
```

Expected output:

```text
true      mu 3.000, phi 0.500, theta 0.400, sigma2 1.000
ours CSS  mu 2.859, phi 0.468, theta 0.415, sigma2 0.992
statsmodels MLE  mu 2.861, phi 0.468, theta 0.415, sigma2 0.992
max gap between the 5-step forecasts: 0.0016
CO2 ARIMA(1,1,1) + seasonal difference: phi 0.138, theta -0.490 (statsmodels 0.140, -0.492)
max forecast gap over 24 months (ppm): 0.0004
forecast std errors at h = 1, 12, 24: ours [0.383, 0.85, 1.836] statsmodels [0.383, 0.849, 1.834]
first three forecasts and 95% bounds: [(371.66, 370.91, 372.41), (372.8, 371.9, 373.69), (373.53, 372.53, 374.53)]
```

CSS and exact maximum likelihood estimate nearly the same parameters; the 5-step forecasts differ by about 0.002 on the simulated series and the 24-month CO2 forecasts by less than 0.001 ppm. Standard errors grow with the horizon because the model is integrated (a trend and a seasonal level whose uncertainty accumulates).

### Step 6: Holt-Winters

```python
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from forecast_scratch import holt_winters_additive, holt_winters_initial, fit_holt_winters

l0, b0, s0 = holt_winters_initial(train[:120], 12)
fit_ours, fc_ours = holt_winters_additive(train[:120], 0.3, 0.05, 0.2, 12, l0, b0, s0, h=6)
hw = ExponentialSmoothing(train[:120], trend="add", seasonal="add", seasonal_periods=12, initialization_method="known",
                          initial_level=l0, initial_trend=b0, initial_seasonal=s0).fit(
    smoothing_level=0.3, smoothing_trend=0.05, smoothing_seasonal=0.2, optimized=False)
print("same fitted values as statsmodels:", bool(np.allclose(fit_ours, hw.fittedvalues, atol=1e-8)),
      "| same forecasts:", bool(np.allclose(fc_ours, hw.forecast(6), atol=1e-8)))

params, fitted, fc_hw = fit_holt_winters(train, 12, h=24)
print("fitted constants:", {k: round(v, 3) for k, v in params.items()})
print(f"Holt-Winters 24-month holdout: MAE {mae(test, fc_hw):.3f}, MASE {mase(test, fc_hw, train, 12):.3f}")
print(f"ARIMA(1,1,1)+seasonal diff:    MAE {mae(test, ARIMA(1, 1, 1, 1, 12).fit(train).forecast(24)):.3f}")
```

Expected output:

```text
same fitted values as statsmodels: True | same forecasts: True
fitted constants: {'alpha': 0.495, 'beta': 0.013, 'gamma': 0.247}
Holt-Winters 24-month holdout: MAE 0.300, MASE 0.227
ARIMA(1,1,1)+seasonal diff:    MAE 0.530
```

With the smoothing constants fixed and the same starting values, our recursion and statsmodels' agree to rounding error. The fitted α is moderate and β is small: the level follows the data while the trend changes slowly, which suits a series with steady growth.

### Step 7: backtest with a rolling origin

One 24-month holdout is one sample. Instead, use 22 forecast origins starting after 20 years of data, each forecasting 12 months, moving forward 12 months at a time.

```python
from forecast_scratch import backtest, rolling_origin_splits, holt_winters_forecaster
from arima_scratch import arima_forecaster

folds = list(rolling_origin_splits(len(y), initial=240, horizon=12, step=12))
print(f"{len(folds)} folds; first fold trains on {len(folds[0][0])} months, last on {len(folds[-1][0])}")
assert all(tr.max() < te.min() for tr, te in folds)       # every test window is after its training window

methods = {
    "naive": lambda tr, h: naive_forecast(tr, h),
    "drift": drift_forecast,
    "seasonal naive": lambda tr, h: seasonal_naive_forecast(tr, h, 12),
    "seasonal naive + drift": lambda tr, h: seasonal_naive_drift_forecast(tr, h, 12),
    "Holt-Winters": holt_winters_forecaster(12),
    "ARIMA(1,1,1) + seasonal diff": arima_forecaster(1, 1, 1, 1, 12),
}
print(f"{'method':<30}{'mean MAE':>9}{'worst fold':>11}{'mean MASE':>10}")
for name, f in methods.items():
    maes = backtest(y, f, 240, 12, 12, mae)
    mases = backtest(y, f, 240, 12, 12, lambda a, b: mase(a, b, y[:240], 12))
    print(f"{name:<30}{maes.mean():9.3f}{maes.max():11.3f}{mases.mean():10.3f}")
```

Expected output:

```text
22 folds; first fold trains on 240 months, last on 492
method                         mean MAE worst fold mean MASE
naive                             2.144      2.554     2.023
drift                             2.039      2.224     1.924
seasonal naive                    1.548      2.914     1.460
seasonal naive + drift            0.567      1.648     0.535
Holt-Winters                      0.406      1.063     0.383
ARIMA(1,1,1) + seasonal diff      0.517      1.355     0.488
```

(`mase` here is scaled by the first 240 months for every fold, a fixed scale that keeps the numbers comparable across methods.) Averaged over 22 origins, the methods that ignore the season are worst and the seasonal naive without growth comes next, since it misses about 1.3 ppm of yearly growth. Adding drift to the seasonal naive cuts the error by almost two thirds (MAE 0.57), and Holt-Winters improves on that by another 30% (0.41). Our ARIMA with a plain seasonal difference lies in between. The "worst fold" column shows how much a single split can mislead: the seasonal naive with drift has a mean MAE of 0.57 but a worst fold of 1.65.

### Step 8: why random cross-validation lies

Turn the problem into ordinary regression: predict y_{t+12} from the 13 most recent values, using a random forest, and estimate the error two ways. The honest way is rolling origin, with a gap of 12 rows between training and test so that no training target overlaps the test period.

```python
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

H, L = 12, 13
rows = np.arange(L - 1, len(y) - H)
Xf = np.column_stack([y[rows - j] for j in range(L)])        # y_t, y_{t-1}, ..., y_{t-12}
Tf = y[rows + H]                                             # the value 12 months later

def holdout_mae(make, train_idx, test_idx):
    model = make().fit(Xf[train_idx], Tf[train_idx])
    return float(np.mean(np.abs(model.predict(Xf[test_idx]) - Tf[test_idx])))

print(f"{'model':<18}{'shuffled 5-fold':>16}{'rolling origin':>16}")
for name, make in [("random forest", lambda: RandomForestRegressor(100, random_state=0, n_jobs=1)),
                   ("ridge regression", lambda: Ridge(alpha=1.0))]:
    shuffled = np.mean([holdout_mae(make, tr, te) for tr, te in KFold(5, shuffle=True, random_state=0).split(Xf)])
    honest = np.mean([holdout_mae(make, np.arange(o - H), np.arange(o, o + 12)) for o in range(200, len(rows) - 11, 12)])
    print(f"{name:<18}{shuffled:16.3f}{honest:16.3f}")
```

Expected output:

```text
model              shuffled 5-fold  rolling origin
random forest                0.544           1.537
ridge regression             0.502           0.594
```

Shuffled folds put the neighbours of every test month into the training set, so the model only has to interpolate. In shuffled folds the forest looks nearly as good as ridge regression (0.54 against 0.50), but on forward-in-time folds its error is 1.54 against 0.59 for ridge, and almost three times its own shuffled estimate: trees predict averages of values seen in training, so they cannot extrapolate a rising trend. Only the time-ordered estimate shows that.

### Step 9: seasonal ARIMA, with orders chosen by AIC

Step 7 handled the season by differencing at lag 12 and fitting a plain ARMA to the result. A **seasonal ARIMA**, SARIMA(p, d, q)(P, D, Q)ₛ, makes the season a full part of the model. With the backshift operator B (By_t = y_{t−1}) and season length s:

```text
Φ(Bˢ) φ(B) (1 − B)^d (1 − Bˢ)^D y_t  =  c + Θ(Bˢ) θ(B) e_t

φ(B)  = 1 − φ₁B − ... − φ_p B^p            ordinary AR       Φ(Bˢ) = 1 − Φ₁Bˢ − ... − Φ_P B^(Ps)    seasonal AR
θ(B)  = 1 + θ₁B + ... + θ_q B^q            ordinary MA       Θ(Bˢ) = 1 + Θ₁Bˢ + ... + Θ_Q B^(Qs)    seasonal MA
```

(1 − B)^d is ordinary differencing, and (1 − Bˢ)^D is **seasonal differencing**: y_t − y_{t−s}, the change since the same season last cycle. The two sides are *multiplied*, which matters. The best-known seasonal model, the "airline model" SARIMA(0,1,1)(0,1,1)₁₂, reads (1 − B)(1 − B¹²) y_t = (1 + θB)(1 + ΘB¹²) e_t. Multiply out the polynomials and you get shocks at lags 1 and 12 and also at lag 13, whose coefficient is forced to be the product θΘ. So with only two parameters the model links this month to last month, to the same month last year, and to the month just before that. Check the algebra with polynomial multiplication, and check seasonal differencing by hand against statsmodels, on the CO2 series and on a daily series with a weekly pattern (s = 7):

```python
from statsmodels.tsa.statespace.tools import diff as sm_diff
from forecast_scratch import difference, make_daily_sales

theta, Theta = 0.4, 0.6
ma = np.convolve([1, theta], [1] + [0] * 11 + [Theta])         # (1 + theta B)(1 + Theta B^12)
print("MA coefficients at lags 0, 1, 12, 13:", ma[[0, 1, 12, 13]].round(2), "(lag 13 = theta * Theta =", theta * Theta, ")")
dp = np.convolve([1, -1], [1] + [0] * 11 + [-1])               # (1 - B)(1 - B^12)
print("differencing polynomial, nonzero lags:", {int(i): int(v) for i, v in enumerate(dp) if v})

daily = make_daily_sales()
for name, series, s in (("CO2, s = 12", y, 12), ("daily sales, s = 7", daily, 7)):
    mine = difference(series, s)
    lib = sm_diff(series, k_diff=0, k_seasonal_diff=1, seasonal_periods=s)
    print(f"{name:18s} (1 - B^s) y by hand equals statsmodels: {np.allclose(mine, lib)}")
```

Expected output:

```text
MA coefficients at lags 0, 1, 12, 13: [1.   0.4  0.6  0.24] (lag 13 = theta * Theta = 0.24 )
differencing polynomial, nonzero lags: {0: 1, 1: -1, 12: -1, 13: 1}
CO2, s = 12        (1 - B^s) y by hand equals statsmodels: True
daily sales, s = 7 (1 - B^s) y by hand equals statsmodels: True
```

Now fit SARIMAX (state-space SARIMA, fitted by exact maximum likelihood) and pick orders by **AIC**, the criterion that rewards fit and penalizes parameters (AIC = 2·(parameters) − 2·log-likelihood; lower is better, and it is only comparable between models fitted to the same data with the same differencing). We search a small grid on the first 240 months, which is the training window of the first backtest fold, so the choice does not peek at the later folds:

```python
from forecast_scratch import aic_search, sarimax_forecaster

grid = aic_search(y[:240], [(0, 1, 1), (1, 1, 1), (2, 1, 1), (1, 1, 0)], [(0, 1, 1, 12), (1, 1, 1, 12), (1, 1, 0, 12)])
print("lowest AIC first:")
for aic, order, seasonal in grid[:4]:
    print(f"  SARIMA{order}x{seasonal}  AIC {aic:.1f}")
best_order, best_seasonal = grid[0][1], grid[0][2]
```

Expected output:

```text
lowest AIC first:
  SARIMA(0, 1, 1)x(0, 1, 1, 12)  AIC 102.8
  SARIMA(1, 1, 1)x(0, 1, 1, 12)  AIC 103.4
  SARIMA(2, 1, 1)x(0, 1, 1, 12)  AIC 104.4
  SARIMA(0, 1, 1)x(1, 1, 1, 12)  AIC 104.8
```

The airline model wins, and adding parameters does not pay: AIC rises when they are added. Now put it into the rolling-origin backtest of Step 7, with the same 22 folds (the order is fixed, the parameters are refitted on every fold):

```python
sarima = sarimax_forecaster(best_order, best_seasonal)
rows = {
    "seasonal naive": lambda tr, h: seasonal_naive_forecast(tr, h, 12),
    "Holt-Winters": holt_winters_forecaster(12),
    "ARIMA(1,1,1) + seasonal diff": arima_forecaster(1, 1, 1, 1, 12),
    f"SARIMAX{best_order}x{best_seasonal}": sarima,
}
print(f"{'method':<34}{'mean MAE':>9}{'worst fold':>11}")
for name, f in rows.items():
    maes = backtest(y, f, 240, 12, 12, mae)
    print(f"{name:<34}{maes.mean():9.3f}{maes.max():11.3f}")
```

Expected output:

```text
method                             mean MAE worst fold
seasonal naive                        1.548      2.914
Holt-Winters                          0.406      1.063
ARIMA(1,1,1) + seasonal diff          0.517      1.355
SARIMAX(0, 1, 1)x(0, 1, 1, 12)        0.404      0.934
```

SARIMAX with two parameters matches Holt-Winters (0.40 against 0.41 mean MAE) and clearly beats the plain ARMA fitted after differencing (0.52): the seasonal moving-average term does something differencing alone cannot, correcting each season for last season's shock. On the daily series the picture is different:

```python
daily_grid = aic_search(daily[:300], [(0, 0, 0), (1, 0, 0), (1, 0, 1), (2, 0, 0)], [(0, 1, 1, 7), (1, 1, 0, 7), (1, 1, 1, 7)])
print("daily series, lowest AIC:", daily_grid[0][1], daily_grid[0][2], f"AIC {daily_grid[0][0]:.1f}")
daily_methods = {
    "seasonal naive": lambda tr, h: seasonal_naive_forecast(tr, h, 7),
    "Holt-Winters": holt_winters_forecaster(7),
    "ARIMA(1,0,0) + seasonal diff": arima_forecaster(1, 0, 0, 1, 7),
    f"SARIMAX{daily_grid[0][1]}x{daily_grid[0][2]}": sarimax_forecaster(daily_grid[0][1], daily_grid[0][2]),
}
for name, f in daily_methods.items():
    maes = backtest(daily, f, 300, 14, 14, mae)
    print(f"{name:<34} mean MAE {maes.mean():.3f} over {len(maes)} folds")
```

Expected output:

```text
daily series, lowest AIC: (1, 0, 1) (0, 1, 1, 7) AIC 917.0
seasonal naive                     mean MAE 1.152 over 8 folds
Holt-Winters                       mean MAE 1.148 over 8 folds
ARIMA(1,0,0) + seasonal diff       mean MAE 1.136 over 8 folds
SARIMAX(1, 0, 1)x(0, 1, 1, 7)      mean MAE 1.245 over 8 folds
```

Here every method lands within about 10% of the same error: the weekly pattern is fixed and the leftover noise (an AR(1) process with standard deviation about 1.25) cannot be forecast beyond a day or two, so no model can do much better than the noise floor, and the extra flexibility of SARIMAX is spent on noise. On a series with a stable season, simple methods are hard to beat. Treat SARIMA as one more candidate to backtest against the simple methods, not as an automatic upgrade; it also gives model-based prediction intervals, which the baselines do not.

### Step 10: horizons, hierarchies and residual models

Forecasting demand for a business raises questions that a single series does not. The code is in [`src/forecast_levels.py`](src/forecast_levels.py); [Treveil et al. 2020](#references) (chapter 11) discuss these energy-forecasting issues, and [Hyndman and Athanasopoulos](#references) cover hierarchies in depth.

**Aggregation makes the total easier.** If every household's daily load is its mean plus independent noise, the relative error of the total of n households shrinks like 1/sqrt(n): the noise partly cancels. Forecasting a whole district is far easier than forecasting one home.

```python
from forecast_levels import total_relative_error

for n in (1, 100, 10_000):
    print(f"{n:>6} households: relative error of the total {total_relative_error(n):.4f}")
```

Expected output:

```text
     1 households: relative error of the total 0.3979
   100 households: relative error of the total 0.0408
 10000 households: relative error of the total 0.0041
```

One household is off by 40% on a typical day; 100 by 4%; 10,000 by 0.4%. A factor of 100 in size buys a factor of 10 in relative error. The cancellation relies on independence: if all households respond to the same heat wave, the shared part does not average away.

**Coherent forecasts in a hierarchy.** Demand for three regions and for their total are forecast separately, and they will not add up. Two standard repairs: **bottom-up** (keep the region forecasts, the total is their sum) and **top-down** (keep the total forecast, split it by each region's historical share; for a temporal split, e.g. from days into hours, use an average daily profile). We forecast the next 7 days of three regions with a simple method (the mean of the same weekday over the last 4 weeks for regions, over the last 12 weeks for the total), so the independent forecasts disagree.

```python
import numpy as np
from forecast_levels import bottom_up, incoherence, make_regions, split_by_profile, top_down, weekday_mean_forecast

Y = make_regions()
train_r, actual_r = Y[:-28], Y[-28:-21]
child_fc = np.column_stack([weekday_mean_forecast(train_r[:, j], 7, 4) for j in range(3)])
total_fc = weekday_mean_forecast(train_r.sum(axis=1), 7, 12)
print("total forecast minus sum of region forecasts, by day:", np.round(incoherence(child_fc, total_fc), 1))

for name, (kids, tot) in {"independent": (child_fc, total_fc), "bottom-up": bottom_up(child_fc), "top-down": top_down(total_fc, train_r)}.items():
    gap = np.abs(incoherence(kids, tot)).max()
    err_regions = np.abs(kids - actual_r).sum(axis=0).round(0).astype(int).tolist()
    err_total = round(float(np.abs(tot - actual_r.sum(axis=1)).sum()))
    print(f"{name:<12} max gap {gap:6.1f}   absolute error over 7 days: regions {err_regions}, total {err_total}")

hour_profile = np.array([2, 1, 1, 1, 2, 4, 8, 10, 9, 8, 7, 7, 7, 7, 8, 9, 11, 12, 11, 9, 7, 5, 4, 3.0])
print("one day split into hours:", np.round(split_by_profile(np.array([1000.0]), hour_profile)[0, [3, 8, 17]], 1), "(hours 3, 8, 17)")
```

Expected output:

```text
total forecast minus sum of region forecasts, by day: [13.   9.4  1.   5.3  7.3 -3.7  4.9]
independent  max gap   13.0   absolute error over 7 days: regions [133, 68, 57], total 210
bottom-up    max gap    0.0   absolute error over 7 days: regions [133, 68, 57], total 236
top-down     max gap    0.0   absolute error over 7 days: regions [100, 59, 64], total 210
one day split into hours: [ 6.5 58.8 78.4] (hours 3, 8, 17)
```

The independent forecasts disagree by up to 13 units a day. Both repairs give a gap of zero. Neither is better everywhere: bottom-up keeps the region detail but its total (236) is worse than the independent total forecast (210), and top-down keeps that total but the regions change (better for two of the three here, worse for the third). Which to use depends on which level the decisions are made at, and on which forecasts are more reliable. Reconciliation methods that combine both exist and are described in the book cited above.

**Two stages: a smooth model, then a model of its leftovers.** Daily load has a yearly cycle, a weekly pattern and a heating effect, plus noise that lasts a few days (an AR(1) process). Stage 1 is a ridge regression on smooth terms (day of year as sines and cosines, weekday dummies, the temperature in the heating range). It cannot know that today ran 3 units high; stage 2 is an ARIMA model on stage 1's residuals that carries that departure forward for a few days. We compare the mean absolute error by horizon over 215 forecast origins (we use the actual temperature of the next days, which a real system would replace by a weather forecast).

```python
from forecast_levels import make_load, two_stage_forecast

load_data = make_load(2400)
only_smooth, both = [], []
for start in range(800, 2300, 7):
    base, two_stage = two_stage_forecast(slice(0, start), slice(start, start + 7), load_data, 7)
    actual = load_data[3][start:start + 7]
    only_smooth.append(np.abs(base - actual)); both.append(np.abs(two_stage - actual))
print("horizon (days):         ", [1, 2, 3, 4, 5, 6, 7])
print("stage 1 only, MAE:      ", np.round(np.mean(only_smooth, axis=0), 2).tolist())
print("stage 1 + residual ARIMA:", np.round(np.mean(both, axis=0), 2).tolist())
```

Expected output:

```text
horizon (days):          [1, 2, 3, 4, 5, 6, 7]
stage 1 only, MAE:       [1.93, 1.87, 2.07, 2.02, 1.96, 1.92, 1.89]
stage 1 + residual ARIMA: [1.29, 1.64, 1.91, 1.94, 1.93, 1.9, 1.89]
```

The residual model cuts the next-day error from 1.93 to 1.29 and helps less each day until, by about day 4, the leftover has faded and the two are equal. This is the pattern to expect from any model that uses recent errors: it matters for the next few steps and disappears beyond the memory of the noise.

**Four practical points.** (1) When you aggregate over a window, decide whether the **mean** or a **high quantile** matters: energy cost depends on the mean, but a capacity limit depends on the peak, so a forecast of the 95th percentile of demand in the window is the right target for the peak. (2) Forecast what you do not control (demand), not what the system serves (served load), because served load depends on your own decisions and on supply limits; when another actor decides (a producer's schedule), ask for their plan as an input. (3) After a structural break (a new tariff, a plant closing; detect it as in [14.8](../../14-ml-production/08-monitoring-and-drift/README.md)), the model learned on the old regime is wrong; switch to a simple fallback built on the recent profile until enough new history exists to refit. (4) Backtest every stage with the rolling origin of Step 7, never with random splits (Step 8).

### Step 11: one gradient-boosting model for many series

Steps 1 to 10 fit one model per series. A retailer with 30,000 products in 1,000 stores cannot hand-tune 30 million ARIMA models, and most of those series are short, sparse or new. The approach that won the M5 competition on Walmart sales ([Makridakis et al. 2022](#references)) is different: turn forecasting into ordinary supervised learning, build a table of **past-only features** for every (series, forecast origin) pair, and train **one global model** on all series at once, usually gradient-boosted trees ([6.12](../12-gradient-boosting/README.md)). [Montero-Manso and Hyndman (2021)](#references) show why this works: a global model can be as expressive as a set of local ones, and it learns shared patterns (the weekend peak, the promotion lift) from far more data than any single series has.

The code is in [`src/ml_forecasting.py`](src/ml_forecasting.py). `make_store_panel` simulates two years of daily sales for 30 stores. Each store has its own size, a shared weekly shape, a yearly cycle, a few-day memory in its shocks, and promotions that the business plans in advance (so the promotion flag on the target day is a legal feature). The last six stores opened 84 days before the end of the data, so none of their days fall in the training window: the model has never seen them.

```mermaid
flowchart LR
    raw[("Daily sales<br/>30 stores x 560 days")]:::data
    origin["Forecast origin t<br/>(end of day t)"]:::note
    feat["Features from days <= t:<br/>lags, 7-day mean,<br/>same weekday last week,<br/>weekday + promo of day t+h"]:::service
    scale["Divide by the store's<br/>28-day mean"]:::service
    model["One model per horizon h<br/>trained on ALL stores"]:::infra
    fc["Forecast for day t+h<br/>x the store's scale"]:::client
    leak["Feature that reads day > t<br/>(centred mean, target-day sales)"]:::risk
    shuffle["Random split of rows<br/>across time"]:::risk
    raw -->|"slice up to t"| feat
    origin -->|"fixes the cut-off"| feat
    feat -->|"shape, not size"| scale
    scale -->|"training rows<br/>(origins before the test period)"| model
    model -->|"predict"| fc
    leak -.->|"backtest looks great,<br/>feature cannot exist in production"| feat
    shuffle -.->|"future rows train the model"| model
    classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
    classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
    classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
    classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
    classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
    classDef note fill:#F1F5F9,stroke:#64748B,color:#334155
```

*Every feature is cut at the forecast origin and scaled by the store's own level; the two red boxes are the ways the future leaks into the model.*

Three choices make the table work. **Scaling**: dividing every value by the store's mean over the last 28 days lets a store selling 50 a day and one selling 1,000 share a model (without it, trees split on store size). **Past-only features**: lags of 0, 1, 6 and 13 days before the origin, the 7-day mean, the most recent value with the same weekday as the target, plus the weekday and promotion flag of the target day, which are known in advance. **Direct strategy**: one model per horizon h = 1 ... 14, each trained to predict day t + h from features at t. We train on origins up to day 490 and forecast 14 days from three later origins. The score is the total absolute error divided by that of the seasonal naive forecast ("same weekday last week") on the same days, so below 1 beats the baseline, as with MASE.

```python
import numpy as np
from ml_forecasting import (fit_direct, fit_local, fit_recursive, make_store_panel, predict_direct,
                            predict_recursive, seasonal_naive)

panel = make_store_panel()
n_stores, n_days = panel.sales.shape
H, cut = 14, n_days - 56
train_origins = range(28, cut - H, 2)
test_origins = [cut, cut + 14, cut + 28]
old_stores, new_stores = list(range(n_stores - 6)), list(range(n_stores - 6, n_stores))

def relative_error(forecaster, stores):
    """Absolute error of the forecaster divided by that of seasonal naive, over all stores and origins."""
    err = base = 0.0
    for s in stores:
        for t in test_origins:
            actual = panel.sales[s, t + 1:t + 1 + H]
            err += np.abs(actual - forecaster(s, t)).sum()
            base += np.abs(actual - seasonal_naive(panel, s, t, H)).sum()
    return err / base

global_direct = fit_direct(panel, range(n_stores), train_origins, range(1, H + 1))
local = {s: fit_local(panel, s, train_origins, range(1, H + 1)) for s in old_stores[:6]}
print(f"global model, 24 known stores:   {relative_error(lambda s, t: predict_direct(global_direct, panel, s, t), old_stores):.3f}")
print(f"global model, 6 unseen stores:   {relative_error(lambda s, t: predict_direct(global_direct, panel, s, t), new_stores):.3f}")
print(f"stores 0-5, one model per store: {relative_error(lambda s, t: predict_direct(local[s], panel, s, t), old_stores[:6]):.3f}")
print(f"stores 0-5, global model:        {relative_error(lambda s, t: predict_direct(global_direct, panel, s, t), old_stores[:6]):.3f}")
```

Expected output:

```text
global model, 24 known stores:   0.650
global model, 6 unseen stores:   0.646
stores 0-5, one model per store: 0.883
stores 0-5, global model:        0.624
```

The global model removes about a third of the seasonal naive error, and it does as well on the six stores it never saw as on the stores it trained on: scaling turned "what does this store sell" into "what shape does a week have", which transfers. Training the same model on one store at a time is much worse (0.883 against 0.624 on the same stores), because each local model has about 230 rows to learn 14 horizons, weekday effects and a promotion lift that the global model learns from 30 times as many. This is the general finding: with many related series, pool them. Keep local statistical models (Steps 5 to 9) for a few long series with their own dynamics, and keep the seasonal naive score next to every result.

### Step 12: recursive or direct, and what leakage looks like

There are two standard ways to forecast H steps with a one-step learner ([Ben Taieb et al. 2012](#references)). **Recursive**: train one model for t + 1, then write each forecast into the history and use it as a lag for the next step; errors feed back, but there is only one model. **Direct**: train a separate model per horizon (Step 11); no feedback, but H models, and each sees only features available at the origin. **Multi-output** models (one network that emits all H values) sit between the two.

```python
recursive = fit_recursive(panel, range(n_stores), train_origins)
print(f"recursive, 24 known stores: {relative_error(lambda s, t: predict_recursive(recursive, panel, s, t, H), old_stores):.3f}")

leaky = fit_direct(panel, range(n_stores), train_origins, range(1, H + 1), leak=True)
print(f"direct with a leaked feature: {relative_error(lambda s, t: predict_direct(leaky, panel, s, t, leak=True), old_stores):.3f}")
```

Expected output:

```text
recursive, 24 known stores: 0.641
direct with a leaked feature: 0.461
```

Here the two strategies are close (0.641 against 0.650): the series have short memory and the recursive model's own forecasts are smooth, so feeding them back costs little. On series with long memory, or with a model that is biased at one step, recursive errors compound and direct usually wins at long horizons; try both in the backtest rather than arguing.

The second line is the trap. `leak=True` adds a single feature, a 7-day mean centred on the target day, which contains the value being predicted. The backtest error drops from 0.650 to 0.461, a 30% "improvement", and every number in the report is computed correctly. The feature simply cannot be computed at forecast time. Leaks in real pipelines are less obvious: a rolling mean whose window includes the current row, a "units returned" column filled in a week later, a store's annual total used to scale its daily values, a promotion flag that records promotions that actually ran instead of those planned on the origin date. The defence is mechanical: build every feature from a function that receives the origin t and nothing later, and test it by scrambling everything after t and checking the features do not change (exercise 6).

### Step 13: forecast intervals with quantile loss and conformal calibration

Stock, staff and capacity decisions need a range, not a point. Two ways to get one from any regressor:

- **Quantile regression.** Train with the **pinball loss** ρ_τ(y − q) = max(τ (y − q), (τ − 1)(y − q)) instead of squared error ([Koenker and Bassett 1978](#references)). Its minimiser is the τ-quantile of y given the features, so models with τ = 0.1 and τ = 0.9 give an 80% interval. Gradient boosting supports it directly (`loss="quantile"` in scikit-learn, LightGBM and XGBoost); the M5 uncertainty track was scored on exactly this loss.
- **Split conformal.** Keep the point model, set aside a calibration period after the training period, and record the errors there. The interval is the point forecast widened by the finite-sample quantile of the absolute (here relative) calibration errors, computed per horizon, because errors grow with h ([Angelopoulos and Bates 2023](#references)).

We refit on origins up to day 406, calibrate on 10 origins between days 420 and 483, and test on the same three origins as before, for all 30 stores.

```python
from ml_forecasting import conformal_interval, coverage, pinball_loss

fit_origins = range(28, cut - H - 84, 2)
calib_origins = range(cut - H - 70, cut - H, 7)
point = fit_direct(panel, range(n_stores), fit_origins, range(1, H + 1))
q10 = fit_direct(panel, range(n_stores), fit_origins, range(1, H + 1), loss="quantile", quantile=0.1)
q90 = fit_direct(panel, range(n_stores), fit_origins, range(1, H + 1), loss="quantile", quantile=0.9)

calib_errors = [[] for _ in range(H)]
for s in old_stores:
    for t in calib_origins:
        fc, actual = predict_direct(point, panel, s, t), panel.sales[s, t + 1:t + 1 + H]
        for h in range(H):
            calib_errors[h].append(actual[h] / fc[h] - 1)

rows = {k: [] for k in ("y", "f", "q_lo", "q_hi", "c_lo", "c_hi")}
for s in range(n_stores):
    for t in test_origins:
        fc = predict_direct(point, panel, s, t)
        bands = [conformal_interval(fc[h:h + 1], np.array(calib_errors[h]), level=0.8) for h in range(H)]
        rows["y"].append(panel.sales[s, t + 1:t + 1 + H]); rows["f"].append(fc)
        rows["q_lo"].append(predict_direct(q10, panel, s, t)); rows["q_hi"].append(predict_direct(q90, panel, s, t))
        rows["c_lo"].append([b[0][0] for b in bands]); rows["c_hi"].append([b[1][0] for b in bands])
ys, fs, q_lo, q_hi, c_lo, c_hi = (np.array(rows[k]) for k in rows)
print(f"pinball loss of the 10% and 90% models: {pinball_loss(ys, q_lo, 0.1):.2f}, {pinball_loss(ys, q_hi, 0.9):.2f}")
print(f"quantile models: coverage {coverage(ys, q_lo, q_hi):.3f}, mean width {np.mean((q_hi - q_lo) / fs):.1%} of the forecast")
print(f"conformal:       coverage {coverage(ys, c_lo, c_hi):.3f}, mean width {np.mean((c_hi - c_lo) / fs):.1%} of the forecast")
for h in (1, 7, 14):
    print(f"  h={h:>2}: quantile {coverage(ys[:, h - 1], q_lo[:, h - 1], q_hi[:, h - 1]):.2f}, "
          f"conformal {coverage(ys[:, h - 1], c_lo[:, h - 1], c_hi[:, h - 1]):.2f}")
```

Expected output:

```text
pinball loss of the 10% and 90% models: 3.73, 4.54
quantile models: coverage 0.725, mean width 24.6% of the forecast
conformal:       coverage 0.779, mean width 27.5% of the forecast
  h= 1: quantile 0.73, conformal 0.76
  h= 7: quantile 0.79, conformal 0.88
  h=14: quantile 0.63, conformal 0.77
```

Both aim at 80%. The quantile models cover 73%: tree models fitted to the 10% and 90% quantiles of the training rows are too confident on new days, and their coverage dips at the longest horizon. The conformal intervals are slightly wider and cover 78%, close to the target, because they are calibrated on errors the model actually made on held-out days. Conformal guarantees rely on exchangeability, which a time series breaks; in practice, recalibrate on a recent sliding window (adaptive conformal methods do this online), check coverage per horizon and per segment (promotion days, new stores) in every backtest, and remember that a level shift breaks every interval until the window catches up. The pinball loss is the number to compare quantile forecasts by, just as MAE compares points.

**Neural and foundation models.** Deep models pursue the same global idea with learned features. DeepAR ([Salinas et al. 2020](#references)) is a recurrent network trained on many related series that outputs the parameters of a distribution for each step, so it forecasts probabilistically and handles new series through scaling, as above. N-BEATS ([Oreshkin et al. 2020](#references)) stacks fully connected blocks that each forecast and subtract a part of the signal, and won against the M4 statistical winners on pure univariate data. The Temporal Fusion Transformer ([Lim et al. 2021](#references)) mixes known-future inputs (calendar, planned promotions), past inputs and static attributes with attention, and outputs quantiles for every horizon. Pretrained **foundation models** trained on huge collections of series forecast new ones zero-shot: Chronos ([Ansari et al. 2024](#references)) scales and quantises values into tokens and trains a T5-style language model on them; TimesFM ([Das et al. 2024](#references)) is a decoder-only transformer over patches of the series. In the M5 competition, the top accuracy entries were mostly LightGBM global models with lag features, and neural networks helped mainly in ensembles; foundation models are now a strong zero-shot baseline, especially for short histories. Whatever you try, the protocol does not change: past-only features, rolling-origin backtests, seasonal naive and a global boosted-tree model as the bars to clear, and coverage checks for every interval.

## Use it

statsmodels covers everything above and more. `statsmodels.tsa.arima.model.ARIMA` and `SARIMAX` handle seasonal AR and MA terms and exogenous regressors, `ExponentialSmoothing` fits the smoothing constants and initial states by least squares on the one-step errors, `ETSModel` by maximum likelihood, and `STL` does a robust decomposition.

```python
from statsmodels.tsa.holtwinters import ExponentialSmoothing as SmHW
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.seasonal import STL

sarima = SARIMAX(train, order=(0, 1, 1), seasonal_order=(0, 1, 1, 12)).fit(disp=False)
hw_sm = SmHW(train, trend="add", seasonal="add", seasonal_periods=12).fit()
stl = STL(y, period=12).fit()
print(f"SARIMA(0,1,1)(0,1,1)12 holdout MAE {mae(test, sarima.forecast(24)):.3f}")
print(f"statsmodels Holt-Winters (optimized) MAE {mae(test, hw_sm.forecast(24)):.3f}; ours {mae(test, fc_hw):.3f}")
print(f"STL seasonal amplitude (max - min of the seasonal component): {np.ptp(stl.seasonal[:12]):.2f} ppm, "
      f"classical decomposition: {np.ptp(dec['indices']):.2f} ppm")
```

Expected output:

```text
SARIMA(0,1,1)(0,1,1)12 holdout MAE 0.354
statsmodels Holt-Winters (optimized) MAE 0.217; ours 0.300
STL seasonal amplitude (max - min of the seasonal component): 6.06 ppm, classical decomposition: 6.11 ppm
```

The seasonal ARIMA has a seasonal moving-average term, which our version lacks; on this one 24-month window it lowers the MAE from 0.53 (ours) to 0.35. statsmodels' Holt-Winters beats ours (0.22 against 0.30) because it estimates the constants and the starting values jointly (by least squares) instead of fixing the starting values from the first two seasons. One window is weak evidence, though: judge any candidate with the rolling-origin protocol of Step 7 against the seasonal-naive-with-drift baseline, which in the Step 7 backtest is within a factor of 1.4 of the best model.

## Common mistakes

- **Shuffled cross-validation or a random train/test split.** It leaks the future into training and flatters models that interpolate (Step 8). Always split by time and keep a gap if your features or targets span several steps.
- **Fitting scalers, differencing constants or feature statistics on all the data.** Compute anything that depends on the data using the training window only.
- **Reporting one holdout number.** One window can be lucky or unlucky; use many origins and report the spread (Step 7).
- **Forgetting the baseline.** A model with MAE 0.6 means nothing until you know that seasonal naive with drift gets 0.57 (Step 7). Always include naive, seasonal naive and drift, and report MASE.
- **Differencing too much.** Each unnecessary difference adds noise (the ACF of an over-differenced series has a large negative spike at lag 1) and widens the intervals. Difference until the series looks stationary, no further.
- **MAPE on small or zero values.** It explodes or is undefined; use MAE, RMSE or MASE.
- **Reading the ACF as a verdict.** About 1 in 20 lags crosses the band by chance, and trending series have a misleading ACF. Combine plots, tests and a backtest.
- **Features that read the future.** A rolling mean that includes the current row, a column filled in after the fact, or a store total used for scaling makes the backtest look 30% better and cannot be computed at forecast time (Step 12). Build features from a function that only sees data up to the origin, and test it by scrambling the future.
- **One model per series when you have thousands.** Short and new series cannot support their own model; a scaled global model learns shared patterns from all of them (Step 11).
- **Quantile models without a coverage check.** An 80% interval from quantile trees covered 73% in Step 13. Check coverage per horizon and segment, and calibrate (conformal) on recent held-out errors.
- **Trusting the prediction intervals blindly.** They assume the model is right, the parameters exact and the errors Gaussian; in practice intervals are somewhat too narrow, and a regime change breaks them completely.

## Summary

- Forecasting data are ordered: split by time, never shuffle, and evaluate with rolling-origin backtests over many origins.
- Always compare against naive, seasonal naive and seasonal naive with drift; report MAE/RMSE and MASE, avoid MAPE near zero.
- Stationarity means constant mean, variance and lag-dependent covariance; difference (lag 1 for trend, lag m for season) until the series looks stationary, and check with the ACF and the ADF test.
- The ACF of an MA(q) cuts off after q and its PACF decays; the PACF of an AR(p) cuts off after p and its ACF decays. AR coefficients come from least squares or the Yule-Walker equations.
- ARIMA(p, d, q) is ARMA on the d-times differenced series; it is fitted by conditional least squares or exact likelihood, forecasts by feeding forecasts back with zero future shocks, and its forecast error variance is σ² Σ ψ_j².
- Simple exponential smoothing equals ARIMA(0,1,1); Holt-Winters adds trend and seasonal states with constants α, β, γ.
- A seasonal ARIMA(p,d,q)(P,D,Q)ₛ multiplies seasonal polynomials in Bˢ by the ordinary ones: seasonal differencing is (1 − Bˢ)^D, and the airline model (0,1,1)(0,1,1)₁₂ has MA terms at lags 1, 12 and 13 with the last forced to θΘ. Choose orders by AIC (lower is better, same data and differencing), then check with a rolling-origin backtest.
- The relative error of a total of n independent series falls like 1/sqrt(n). Forecasts for a hierarchy are made coherent bottom-up (sum the children) or top-down (split the total by historical shares or a daily profile); neither is better everywhere.
- A smooth first-stage model plus an ARIMA model on its residuals helps for the first few steps and then fades; forecast demand, not served load, choose mean or peak quantile to fit the constraint, and fall back to a simple recent-profile model after a structural break.

- Machine-learning forecasting turns each (series, origin) pair into a row of past-only features (lags, rolling means, calendar, known-future inputs such as planned promotions), scaled by the series' own level so that one global model fits all series, including ones it never saw. Direct (one model per horizon) and recursive (feed forecasts back) strategies are both worth backtesting.
- Leakage is any feature that uses data after the origin; it flatters every backtest number. Intervals come from quantile (pinball) loss or from split-conformal widening calibrated on held-out errors per horizon; always measure their coverage. DeepAR, N-BEATS, TFT and foundation models such as Chronos and TimesFM follow the same global idea and must clear the same baselines.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Yule, G. U. (1927). On a method of investigating periodicities in disturbed series, with special reference to Wolfer's sunspot numbers. *Philosophical Transactions of the Royal Society A*, 226, 267–298. https://doi.org/10.1098/rsta.1927.0007
- Holt, C. C. (2004). Forecasting seasonals and trends by exponentially weighted moving averages. *International Journal of Forecasting*, 20(1), 5–10. (Reprint of a 1957 Office of Naval Research memorandum.) https://doi.org/10.1016/j.ijforecast.2003.09.015
- Winters, P. R. (1960). Forecasting sales by exponentially weighted moving averages. *Management Science*, 6(3), 324–342. https://doi.org/10.1287/mnsc.6.3.324
- Box, G. E. P., Jenkins, G. M. (1970). *Time Series Analysis: Forecasting and Control*. Holden-Day.
- Dickey, D. A., Fuller, W. A. (1979). Distribution of the estimators for autoregressive time series with a unit root. *Journal of the American Statistical Association*, 74(366a), 427–431. https://doi.org/10.1080/01621459.1979.10482531
- Tashman, L. J. (2000). Out-of-sample tests of forecasting accuracy: an analysis and review. *International Journal of Forecasting*, 16(4), 437–450. https://doi.org/10.1016/S0169-2070(00)00065-0
- Hyndman, R. J., Koehler, A. B. (2006). Another look at measures of forecast accuracy. *International Journal of Forecasting*, 22(4), 679–688. https://doi.org/10.1016/j.ijforecast.2006.03.001
- Hyndman, R. J., Athanasopoulos, G. (2021). *Forecasting: Principles and Practice*, 3rd ed. OTexts. https://otexts.com/fpp3/
- Seabold, S., Perktold, J. (2010). statsmodels: econometric and statistical modeling with Python. *Proceedings of the 9th Python in Science Conference*. https://doi.org/10.25080/Majora-92bf1922-011
- Géron, A. (2025). *Hands-On Machine Learning with Scikit-Learn and PyTorch*. O'Reilly. Chapter 13, section "Forecasting a Time Series" (naive baselines, differencing, ARMA, ARIMA and SARIMA).
- Box, G. E. P., Jenkins, G. M. (1976). *Time Series Analysis: Forecasting and Control*, revised ed. Holden-Day. Chapter 9 (seasonal models).
- Akaike, H. (1974). A new look at the statistical model identification. *IEEE Transactions on Automatic Control*, 19(6), 716–723. https://doi.org/10.1109/TAC.1974.1100705
- Hyndman, R. J., Athanasopoulos, G. (2021). *Forecasting: Principles and Practice* (3rd ed.). OTexts. https://otexts.com/fpp3/ (the chapter on forecasting hierarchical and grouped series)
- Treveil, M. et al. (2020). *Introducing MLOps*. O'Reilly. (energy forecasting: horizons, aggregation, hierarchies, two-stage models)
- Makridakis, S., Spiliotis, E., Assimakopoulos, V. (2022). M5 accuracy competition: results, findings, and conclusions. *International Journal of Forecasting*, 38(4), 1346–1364. https://doi.org/10.1016/j.ijforecast.2021.11.013
- Montero-Manso, P., Hyndman, R. J. (2021). Principles and algorithms for forecasting groups of time series: locality and globality. *International Journal of Forecasting*, 37(4), 1632–1653. https://arxiv.org/abs/2008.00444
- Ben Taieb, S., Bontempi, G., Atiya, A. F., Sorjamaa, A. (2012). A review and comparison of strategies for multi-step ahead time series forecasting based on the NN5 forecasting competition. *Expert Systems with Applications*, 39(8), 7067–7083. https://arxiv.org/abs/1108.3259
- Koenker, R., Bassett, G. (1978). Regression quantiles. *Econometrica*, 46(1), 33–50. https://doi.org/10.2307/1913643
- Angelopoulos, A. N., Bates, S. (2023). A gentle introduction to conformal prediction and distribution-free uncertainty quantification. *Foundations and Trends in Machine Learning*, 16(4), 494–591. https://arxiv.org/abs/2107.07511
- Salinas, D., Flunkert, V., Gasthaus, J., Januschowski, T. (2020). DeepAR: probabilistic forecasting with autoregressive recurrent networks. *International Journal of Forecasting*, 36(3), 1181–1191. https://arxiv.org/abs/1704.04110
- Oreshkin, B. N., Carpov, D., Chapados, N., Bengio, Y. (2020). N-BEATS: neural basis expansion analysis for interpretable time series forecasting. *ICLR 2020*. https://arxiv.org/abs/1905.10437
- Lim, B., Arık, S. Ö., Loeff, N., Pfister, T. (2021). Temporal Fusion Transformers for interpretable multi-horizon time series forecasting. *International Journal of Forecasting*, 37(4), 1748–1764. https://arxiv.org/abs/1912.09363
- Ansari, A. F. et al. (2024). Chronos: learning the language of time series. *Transactions on Machine Learning Research*. https://arxiv.org/abs/2403.07815
- Das, A., Kong, W., Sen, R., Zhou, Y. (2024). A decoder-only foundation model for time-series forecasting. *ICML 2024*. https://arxiv.org/abs/2310.10688
