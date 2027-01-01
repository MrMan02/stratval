# stratval

**Statistical validation of quantitative trading strategies.**

`stratval` takes the results of a backtest that has already been run, assumed free of look-ahead and survivorship bias, and asks whether those results are statistically credible. It is **not** a backtester: it never generates signals or simulates trades. Its inputs are:

- the return series of the selected strategy, with metadata (sampling frequency, return type, risk-free rate);
- optionally, a benchmark return series;
- optionally, the returns of all the configurations tried during optimization (the "trial matrix"), or walk-forward out-of-sample returns.

It is designed to be generic across asset classes and frequencies, and it validates one strategy at a time.

The tests are grouped into **families**. Each family answers one question about the strategy and lives in its own subpackage. Section *n* of this README describes family *n*: for each test, the idea, the formula and the literature it comes from.

| # | Family | Question | Subpackage | Status |
|---|---|---|---|---|
| 1 | Sharpe ratio inference | Is the Sharpe ratio significantly different from a threshold or from a benchmark's, and what is it on an annual basis? | `stratval.sharpe` | in progress |

## Installation (Windows)

Requires Python ≥ 3.10.

```powershell
git clone https://github.com/MrMan02/stratval.git
cd stratval
py -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
```

`-e` (editable) installs the package as a link to your clone, so edits to the code take effect without reinstalling. `[dev]` adds `pytest` and `ipykernel`. `pip install -r requirements.txt` does the same thing.

To use the library from another project, without cloning, install it straight from GitHub (you need access to the repository):

```powershell
pip install git+https://github.com/MrMan02/stratval.git
```

Then `from stratval.sharpe.sharpe import sharpe_test` works from any directory.

Run the tests with `pytest`. The usage notebooks in `notebooks/` need `ipykernel` (included in `requirements.txt`) to run in VSCode or Jupyter.

## Package layout

```
stratval/
├── utils.py            # helpers shared by all families (ReturnSeries, Newey-West, autocorrelations, Ljung-Box)
└── sharpe/
    └── sharpe.py       # family 1: Sharpe ratio inference
tests/
├── test_utils.py
└── test_sharpe.py
notebooks/
└── 01_sharpe_ratio_inference.ipynb   # usage examples for family 1
```

---

## 1. Sharpe ratio inference

The Sharpe ratio computed on a backtest is an **estimate**, so it has a sampling distribution. This family gives its standard error under increasingly general assumptions on returns, tests $H_0: SR = SR_0$, reports the evidence as a Probabilistic Sharpe Ratio with the track record length needed for significance, tests whether the strategy's Sharpe ratio differs from a benchmark's, and annualizes the Sharpe ratio correctly when returns are serially correlated. The main references are Lo (2002), Bailey and López de Prado (2012) and Ledoit and Wolf (2008).

### Notation

| Symbol | Meaning |
|---|---|
| $R_t$, $t = 1, \dots, T$ | per-period returns of the strategy |
| $R_f$ | per-period risk-free rate |
| $\mu = E[R_t]$, $\sigma^2 = \textnormal{Var}(R_t)$ | mean and variance of returns |
| $SR = (\mu - R_f)/\sigma$ | true per-period Sharpe ratio |
| $\hat\mu$, $\hat\sigma^2$ | sample mean and sample variance (divisor $T$) |
| $\widehat{SR} = (\hat\mu - R_f)/\hat\sigma$ | estimated Sharpe ratio |
| $\gamma_3 = E[(R_t - \mu)^3]/\sigma^3$, $\gamma_4 = E[(R_t - \mu)^4]/\sigma^4$ | skewness and kurtosis |
| $\rho_k = \textnormal{Corr}(R_t, R_{t-k})$ | autocorrelation of returns at lag $k$ |
| $q$ | number of periods per year (12 for monthly, 252 for daily, ...) |

All results below are asymptotic: as $T \to \infty$,

$$\sqrt{T} \big(\widehat{SR} - SR\big) \xrightarrow{d} N(0, V),$$

and the tests differ only in the assumptions on returns and therefore in $V$. In practice, $\widehat{SR} \approx N(SR, \hat V/T)$ and $SE(\widehat{SR}) = \sqrt{\frac{\hat V}{T}}$.

### 1.1 Standard error under IID normal returns

**Assumption.** Returns are IID and normally distributed.

**Result.** By the delta method applied to $g(\mu, \sigma^2) = (\mu - R_f)/\sigma$ (Lo, 2002, eq. 9 and A4):

$$V_{\text{IID-N}} = 1 + \tfrac{1}{2} SR^2 .$$

The formula is a benchmark, but normality is rarely plausible for strategy returns, so it tends to understate the uncertainty.

### 1.2 Standard error under IID returns (non-normal)

**Assumption.** Returns are IID with finite fourth moment.

**Result.** Keeping the general covariance of $(\hat\mu, \hat\sigma^2)$ in the delta method (Mertens, 2002):

$$V_{\text{IID}} = 1 - \gamma_3 SR + \frac{\gamma_4 - 1}{4} SR^2 .$$

Negative skewness and fat tails increase the standard error. It reduces to 1.1 when $\gamma_3 = 0$ and $\gamma_4 = 3$.

### 1.3 Standard error under stationary, serially dependent returns (HAC estimator)

**Assumption.** Returns are stationary and ergodic, with finite fourth moment and dependence that dies out fast enough for a central limit theorem to hold (Lo, 2002, Appendix A, H1–H6). This allows serial correlation and volatility clustering.

**Result.** Define $\varphi_t = \big(R_t - \mu,\ (R_t - \mu)^2 - \sigma^2\big)'$. Then

$$V_{\text{HAC}} = \nabla g' \Sigma \nabla g, \qquad \nabla g = \Big(\frac{1}{\sigma},\ -\frac{SR}{2\sigma^2}\Big)', \qquad \Sigma = \sum_{j=-\infty}^{\infty} E[\varphi_t \varphi_{t-j}'] ,$$

where $\Sigma$ is the long-run covariance matrix of $\varphi_t$. It is estimated with the Newey and West (1987) estimator:

$$\hat\Sigma = \hat\Gamma_0 + \sum_{j=1}^{m} \Big(1 - \frac{j}{m+1}\Big)\big(\hat\Gamma_j + \hat\Gamma_j'\big), \qquad \hat\Gamma_j = \frac{1}{T} \sum_{t=j+1}^{T} \hat\varphi_t\, \hat\varphi_{t-j}' ,$$

with truncation lag $m \to \infty$, $m/T \to 0$. The default is $m = \lfloor 4\,(T/100)^{2/9} \rfloor$ (Newey and West, 1994). With $m = 0$ the estimator gives back 1.2. This is the most robust of the three and the library's default.

**Small-sample caveat.** With a short track record, HAC tests reject a true $H_0$ more often than the nominal level $\alpha$ (Ledoit and Wolf, 2008).

### 1.4 Hypothesis test and confidence interval

Given any of the variances above, the test of $H_0: SR = SR_0$ uses

$$z = \frac{\widehat{SR} - SR_0}{\sqrt{\hat V / T}} \ \overset{a}{\sim}\ N(0, 1),$$

with a one-sided ($SR > SR_0$, the default, or $SR < SR_0$) or two-sided alternative. The $(1 - \alpha)$ confidence interval matches the alternative, so that $H_0$ is rejected at level $\alpha$ exactly when $SR_0$ lies outside it: $\widehat{SR} \pm z_{1-\alpha/2}\sqrt{\hat V/T}$ for the two-sided test, $\big[\widehat{SR} - z_{1-\alpha}\sqrt{\hat V/T},\ +\infty\big)$ for $SR > SR_0$, and $\big(-\infty,\ \widehat{SR} + z_{1-\alpha}\sqrt{\hat V/T}\big]$ for $SR < SR_0$. These are large-sample approximations, unreliable with only a few years of monthly data.

### 1.5 Annualization

**IID returns.** The $q$-period return has mean $q\mu$ and variance $q\sigma^2$, so $SR(q) = \sqrt{q} SR$ and $V(q) = q V$ (Lo, 2002, eq. 17–18).

**Serially correlated returns.** The $q$-period variance includes the autocovariances, and (Lo, 2002, eq. 20)

$$SR(q) = \eta(q) SR, \qquad \eta(q) = \frac{q}{\sqrt{q + 2 \sum_{k=1}^{q-1} (q - k) \rho_k}} .$$

Positive autocorrelation makes $\sqrt q$ **overstate** the annual Sharpe ratio; Lo reports overstatements above 65% for some hedge funds. Negative autocorrelation makes it understate. The formula is exact for log returns and approximate for simple returns.

Estimating all $q - 1$ autocorrelations is noisy, so the library offers two estimators, reported side by side:

- **`sqrt`**: $\sqrt q \widehat{SR}$.
- **`lo`**: $\eta(q)$ with sample autocorrelations up to lag $K$ and $\rho_k = 0$ beyond. The default $K$ is the Newey–West lag, capped at $q - 1$.

**Standard errors.** For `sqrt`, $V(q) = q V$ with any of the variances in 1.1–1.3. For `lo`, write $SR(q)$ in terms of the autocovariances $\gamma_k = \sigma^2 \rho_k$,

$$SR(q) = g(\theta) = \frac{q(\mu - R_f)}{\sqrt{q\sigma^2 + 2\sum_{k=1}^{K} (q - k)\gamma_k}}, \qquad \theta = (\mu, \sigma^2, \gamma_1, \dots, \gamma_K)' ,$$

estimate $\theta$ by GMM with the moment conditions $E[R_t - \mu] = 0$, $E[(R_t - \mu)^2 - \sigma^2] = 0$ and $E[(R_t - \mu)(R_{t-k} - \mu) - \gamma_k] = 0$, and apply the delta method as in 1.3: $V(q) = \nabla g' \Sigma \nabla g$, with $\Sigma$ the Newey–West long-run covariance of the $K + 2$ moment conditions (Lo, 2002, Appendix A, A16–A26). Under IID returns this costs some variance compared with `sqrt`, the price of estimating autocorrelations that are really zero.

Sample autocorrelations and the Ljung and Box (1978) statistic,

$$Q = T(T+2)\sum_{k=1}^{h} \frac{\hat\rho_k^2}{T - k} \ \overset{a}{\sim}\ \chi^2_h \quad \text{under } H_0: \rho_1 = \dots = \rho_h = 0,$$

are reported as **diagnostics** (`stratval.utils.ljung_box`), not used to choose between `sqrt` and `lo`. For annualization the relevant lags are $h = q - 1$.

### 1.6 Probabilistic Sharpe Ratio

**Idea.** Report the evidence that the Sharpe ratio exceeds a threshold $SR^{\ast}$ on a single $[0, 1]$ scale that already accounts for the track record length, skewness and kurtosis (Bailey and López de Prado, 2012).

**Result.** With $\hat V$ any of the variances in 1.1–1.3,

$$\widehat{PSR}(SR^{\ast}) = \Phi\!\left(\frac{\widehat{SR} - SR^{\ast}}{\sqrt{\hat V / T}}\right),$$

where $\Phi$ is the standard normal CDF and $SR^{\ast}$ is per period, in the same units as $\widehat{SR}$. The paper uses $V_{\text{IID}}$ (1.2), which is the library's default here.

**Interpretation.** $\widehat{PSR}(SR^{\ast}) = 1 - p$, with $p$ the p-value of the one-sided test of 1.4 of $H_0: SR = SR^{\ast}$ against $SR > SR^{\ast}$. So $H_0$ is rejected at level $\alpha$ exactly when $\widehat{PSR}(SR^{\ast}) > 1 - \alpha$. The paper calls PSR the probability that the true Sharpe ratio exceeds $SR^{\ast}$. Strictly, $SR$ is a fixed number, and PSR is the confidence with which $SR \le SR^{\ast}$ can be rejected.

**Notes.**

- The paper divides by $T - 1$, the library by $T$, so that the identity with 1.4 is exact. The difference is $O(1/T)$.
- The paper assumes IID returns. Passing the HAC variance (1.3) extends PSR to serially dependent returns; this is the library's extension, not part of the paper.
- PSR assumes the strategy is the only one tried. If it is the best of many trials, $SR^{\ast} = 0$ is too lenient a threshold (see the Deflated Sharpe Ratio).

### 1.7 Minimum Track Record Length

**Idea.** How many observations would be needed for $\widehat{PSR}(SR^{\ast})$ to reach $1 - \alpha$, if $\widehat{SR}$ and $\hat V$ stayed at their current values?

**Result.** Setting $\widehat{PSR}(SR^{\ast}) = 1 - \alpha$ and solving for $T$,

$$\textnormal{MinTRL} = \hat V \left(\frac{z_{1-\alpha}}{\widehat{SR} - SR^{\ast}}\right)^2, \qquad \widehat{SR} > SR^{\ast},$$

with $z_{1-\alpha} = \Phi^{-1}(1 - \alpha)$. It is $+\infty$ when $\widehat{SR} \le SR^{\ast}$, since no track record length makes the evidence point above $SR^{\ast}$. The paper's version has an extra "$1 +$" because it uses $T - 1$.

**Interpretation.** MinTRL is in observations at the sampling frequency; divide by $q$ for years. If $T \ge \textnormal{MinTRL}$ the one-sided test of 1.4 already rejects at level $\alpha$. It is itself an estimate (it treats $\widehat{SR}$ and $\hat V$ as fixed), so read it as an order of magnitude.

### 1.8 Comparing the Sharpe ratio with a benchmark's

**Idea.** Test whether the strategy's Sharpe ratio differs from a benchmark's, $\Delta = SR_1 - SR_2$, where 1 is the strategy and 2 the benchmark (Ledoit and Wolf, 2008). Both Sharpe ratios are estimated on the **same dates**, so the two estimates are correlated, and the test must account for it.

**Assumptions.** The pair $(R_{1t}, R_{2t})$ is jointly stationary, with the same dependence conditions as 1.3. The two series are observed on the same $T$ dates, at the same frequency, with the same $R_f$; aligning the dates is the user's job.

**Result.** Let $\theta = (\mu_1, \sigma_1^2, \mu_2, \sigma_2^2)'$, $g(\theta) = \frac{\mu_1 - R_f}{\sigma_1} - \frac{\mu_2 - R_f}{\sigma_2}$, and $\varphi_t = (\varphi_{1t}', \varphi_{2t}')'$ the two moment vectors of 1.3 stacked. By the delta method,

$$\sqrt{T} \big(\hat\Delta - \Delta\big) \xrightarrow{d} N(0, V_\Delta), \qquad V_\Delta = \nabla g' \Sigma \nabla g, \qquad \nabla g = \big(\nabla g_1',\ -\nabla g_2'\big)' ,$$

with $\nabla g_i$ the gradient of 1.3 for series $i$ and $\Sigma$ the long-run covariance of $\varphi_t$, estimated as in 1.3 (`"hac"`) or with $m = 0$ (`"iid"`). Under IID bivariate normal returns, with $\rho = \textnormal{Corr}(R_{1t}, R_{2t})$ (Jobson and Korkie, 1981; Memmel, 2003),

$$V_\Delta^{\text{IID-N}} = 2 - 2\rho + \tfrac{1}{2}\big(SR_1^2 + SR_2^2 - 2\, SR_1 SR_2\, \rho^2\big) .$$

The test of $H_0: \Delta = \Delta_0$ then works exactly as in 1.4, with $z = (\hat\Delta - \Delta_0)/\sqrt{\hat V_\Delta / T}$. The default alternative is $\Delta > \Delta_0$ ("does the strategy beat the benchmark?"); the paper tests two-sided.

**Interpretation.** The term $2 - 2\rho$ is why the comparison must be done jointly: a strategy highly correlated with its benchmark can be distinguished from it with far less data than two separate confidence intervals would suggest.

**Notes.**

- **Small samples.** The paper's simulations show that HAC tests are liberal with fat tails or GARCH-like returns and a moderate $T$ (the caveat of 1.3). Its remedy is a **studentized circular block bootstrap**. It is **not implemented yet** and is planned for a later version.

### Usage

```python
from stratval.utils import ReturnSeries, ljung_box
from stratval.sharpe.sharpe import (
    sharpe_test, annualized_sharpe, annualized_sharpe_variance,
    probabilistic_sharpe_ratio, min_track_record_length,
    sharpe_difference_test,
)

rs = ReturnSeries(monthly_log_returns, periods_per_year=12, risk_free=0.0)

sharpe_test(rs)                          # H0: SR = 0 vs SR > 0, HAC standard error
annualized_sharpe(rs, method="lo")       # annual Sharpe ratio, autocorrelation-corrected
annualized_sharpe_variance(rs, "lo")     # its asymptotic variance V(q); SE = sqrt(V(q) / T)
ljung_box(rs.values, max_lag=11)         # diagnostic: are the first q - 1 autocorrelations zero?
probabilistic_sharpe_ratio(rs, sr_star=0.0)        # PSR(0), Mertens IID variance
mintrl = min_track_record_length(rs, alpha=0.05)   # observations needed for PSR(0) >= 95%
mintrl / rs.periods_per_year                        # ... in years

bench = ReturnSeries(benchmark_monthly_log_returns, periods_per_year=12, risk_free=0.0)
sharpe_difference_test(rs, bench)        # H0: SR - SR_bench = 0 vs > 0, HAC standard error
```

See `notebooks/01_sharpe_ratio_inference.ipynb` for worked examples on synthetic data.

### References

- Bailey, D. H., and López de Prado, M. (2012). The Sharpe ratio efficient frontier. *Journal of Risk*, 15(2), 3–44.
- Hansen, L. P. (1982). Large sample properties of generalized method of moments estimators. *Econometrica*, 50(4), 1029–1054.
- Jobson, J. D., and Korkie, B. M. (1981). Performance hypothesis testing with the Sharpe and Treynor measures. *Journal of Finance*, 36(4), 889–908.
- Ledoit, O., and Wolf, M. (2008). Robust performance hypothesis testing with the Sharpe ratio. *Journal of Empirical Finance*, 15(5), 850–859.
- Ljung, G. M., and Box, G. E. P. (1978). On a measure of lack of fit in time series models. *Biometrika*, 65(2), 297–303.
- Lo, A. W. (2002). The statistics of Sharpe ratios. *Financial Analysts Journal*, 58(4), 36–52.
- Memmel, C. (2003). Performance hypothesis testing with the Sharpe ratio. *Finance Letters*, 1, 21–23.
- Mertens, E. (2002). Comments on variance of the IID estimator in Lo (2002). Working paper, University of Basel.
- Newey, W. K., and West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. *Econometrica*, 55(3), 703–708.
- Newey, W. K., and West, K. D. (1994). Automatic lag selection in covariance matrix estimation. *Review of Economic Studies*, 61(4), 631–653.