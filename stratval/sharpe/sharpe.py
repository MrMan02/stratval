from __future__ import annotations
from typing import Literal
from dataclasses import asdict, dataclass

import numpy as np
from scipy import stats

from stratval.utils import ReturnSeries, long_run_covariance, newey_west_lags, autocorrelations

##############################################################################################################

VarianceMethod = Literal["iid_normal", "iid", "hac"]
Alternative = Literal["two-sided", "greater", "less"]
Annualization = Literal["sqrt", "lo"]

##############################################################################################################

def _moments(rs : ReturnSeries) -> tuple[float, float]:
    """
    Sample mean and variance of returns, divisor T (Lo, eq. 3).
    """
    
    return float(rs.values.mean()), float(rs.values.var(ddof=0))

def sharpe_ratio(rs : ReturnSeries) -> float:
    """
    Per-period Sharpe ratio (mu - R_f) / sigma (Lo, eq. 4).
    """
    if np.ptp(rs.values) == 0.0:
        raise ValueError("returns are constant: the Sharpe ratio is undefined")
    
    mu, sigma2 = _moments(rs)
    
    return (mu - rs.risk_free) / np.sqrt(sigma2)
     
def _moment_vector(rs : ReturnSeries) -> np.ndarray:
    """
    T x 2 matrix with rows phi_t = (R_t - mu, (R_t - mu)^2 - sigma2) (Lo, A8).
    """
    mu, sigma2 = _moments(rs)
    e = rs.values - mu
    
    return np.column_stack((e, e**2 - sigma2))

def _sharpe_gradient(mu : float, sigma2 : float, risk_free : float) -> np.ndarray:
    """
    Gradient of g(mu, sigma2) = (mu - R_f) / sqrt(sigma2) (Lo, A3).
    """
    sigma = np.sqrt(sigma2)
    
    return np.array([1.0 / sigma, -(mu - risk_free) / (2.0 * sigma**3)])

def sharpe_variance(rs : ReturnSeries, method : VarianceMethod = "hac", lags : int | None = None) -> float:
    """
    Asymptotic variance V of sqrt(T) (SR_hat - SR), so that Var(SR_hat) ~ V / T.

    - "iid_normal": 1 + SR^2 / 2 (Lo, A4)
    - "iid":        grad' Gamma_0 grad = 1 - g3 SR + (g4 - 1)/4 SR^2 (Mertens, 2002)
    - "hac":        grad' Sigma grad, Sigma by Newey-West with `lags` lags (Lo, A11)
    """
    sr = sharpe_ratio(rs)
    if method == "iid_normal":
        return 1.0 + 0.5 * sr**2
    if method == "iid":
        lags = 0
    elif method != "hac":
        raise ValueError("method must be 'iid_normal', 'iid' or 'hac'")
    
    mu, sigma2 = _moments(rs)
    grad = _sharpe_gradient(mu, sigma2, rs.risk_free)
    sigma_hat = long_run_covariance(_moment_vector(rs), lags = lags)
    
    return float(grad @ sigma_hat @ grad)

@dataclass(frozen=True)
class SharpeTestResult:
    """
    Result of a test of H0: SR = sr0 on the per-period Sharpe ratio (Lo, eq. 9-10).
    """
    
    sr: float
    sr0: float
    se: float
    stat: float
    p_value: float
    ci: tuple[float, float]
    alpha: float
    alternative: str
    method: str
    lags: int | None
    n_obs: int
    
    def to_dict(self) -> dict:
        return asdict(self)
    
def sharpe_test(
    rs: ReturnSeries,
    sr0: float = 0.0,
    method: VarianceMethod = "hac",
    alternative: Alternative = "greater",
    alpha: float = 0.05,
    lags: int | None = None,
) -> SharpeTestResult:
    """
    Asymptotic test of H0: SR vs sr0 and the matching (1 - alpha) confidence interval.

    The interval is two-sided for "two-sided" and one-sided otherwise.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    if method == "hac" and lags is None:
        lags = newey_west_lags(rs.n_obs)
    elif method == "iid":
        lags = 0
    elif method == "iid_normal":
        lags = None
        
    sr = float(sharpe_ratio(rs))
    se = float(np.sqrt(sharpe_variance(rs, method = method, lags = lags) / rs.n_obs))
    z = (sr - sr0) / se
    
    if alternative == "two-sided":
        p_value = 2.0 * stats.norm.sf(np.abs(z))
        z_crit = stats.norm.ppf(1.0 - alpha / 2.0)
        ci = (sr - z_crit * se, sr + z_crit * se)
    elif alternative == "greater":
        p_value = stats.norm.sf(z)
        z_crit = stats.norm.ppf(1.0 - alpha)
        ci = (sr - z_crit * se, float("inf"))
    elif alternative == "less":
        p_value = stats.norm.cdf(z)
        z_crit = stats.norm.ppf(alpha)
        ci = (-float("inf"), sr - z_crit * se)
    else:
        raise ValueError("alternative must be 'two-sided', 'greater' or 'less'")
    
    return SharpeTestResult(
        sr = sr,
        sr0 = sr0,
        se = se,
        stat = z,
        p_value = float(p_value),
        ci = (float(ci[0]), float(ci[1])),
        alpha = alpha,
        alternative = alternative,
        method = method,
        lags = lags,
        n_obs = rs.n_obs,
    )
    
def eta(rho : np.ndarray, q : int) -> float:
    """
    Lo's time-aggregation factor, SR(q) = eta(q) SR (Lo, eq. 20).

    rho = (rho_1, ..., rho_K) with K <= q - 1; autocorrelations beyond lag K
    are treated as zero. With rho = 0 it reduces to sqrt(q).
    """
    rho = np.asarray(rho, dtype = float)
    if rho.size > q - 1:
        raise ValueError("at most q - 1 autocorrelations are used")
    k = np.arange(1, rho.size + 1)
    denominator = q + 2.0 * np.sum((q - k) * rho)
    if denominator <= 0.0:
        raise ValueError("autocorrelations imply a non-positive q-period variance")
    
    return float(q / np.sqrt(denominator))

def annualized_sharpe(rs : ReturnSeries, method : Annualization = "lo", max_lag: int | None = None) -> float:
    """
    Annual Sharpe ratio from per-period returns, q = rs.periods_per_year.

    - "sqrt": sqrt(q) SR_hat, valid for IID returns (Lo, eq. 17)
    - "lo":   eta(q) SR_hat with sample autocorrelations up to max_lag (Lo, eq. 20).
              Default max_lag: the Newey-West lag, capped at q - 1.
    Exact for log returns, approximate for simple returns.
    """
    q = rs.periods_per_year
    sr = sharpe_ratio(rs)
    if method == "sqrt":
        return float(np.sqrt(q) * sr)
    if method != "lo":
        raise ValueError("method must be 'sqrt' or 'lo'")
    if max_lag is None:
        max_lag = min(q - 1, newey_west_lags(rs.n_obs))
    rho = autocorrelations(rs.values, max_lag)
    
    return eta(rho, q) * float(sr)

def _aggregation_moment_vector(rs : ReturnSeries, max_lag : int) -> np.ndarray:
    """
    (T - K) x (K + 2) matrix of moment vectors for (mu, sigma2, gamma_1..gamma_K) (Lo, A16).

    Rows start at t = K + 1, where all lags exist. Columns are not demeaned: their
    sample means are O(K/T), which is asymptotically negligible for Newey-West.
    """
    mu, sigma2 = _moments(rs)
    e = rs.values - mu
    n_obs = rs.n_obs
    k_max = max_lag
    columns = [e[k_max:], e[k_max:] ** 2 - sigma2]
    for k in range(1, k_max + 1):
        gamma_k = e[k:] @ e[:-k] / n_obs
        columns.append(e[k_max:] * e[k_max - k:-k] - gamma_k)
    phi = np.column_stack(columns)
    
    return phi

def _annualized_gradient(mu : float, sigma2 : float, gammas : np.ndarray, q : int, risk_free : float) -> np.ndarray:
    """
    Gradient of g(mu, sigma2, gamma_1..gamma_K) = q (mu - R_f) / sqrt(D),
    D = q sigma2 + 2 sum_k (q - k) gamma_k (Lo, A23-A25).

    This is eta(q) SR written in autocovariances gamma_k = sigma2 rho_k, the
    parameters estimated by the moment conditions (Lo, A16).
    """
    k = np.arange(1, gammas.size + 1)
    d = q * sigma2 + 2.0 * np.sum((q - k) * gammas)
    excess = mu - risk_free
    
    return np.concatenate(
        [
            [q / np.sqrt(d), -(q**2) * excess / (2.0 * d**1.5)],
            -q * (q - k) * excess / d**1.5,
        ]
    )
    
def annualized_sharpe_variance(
    rs : ReturnSeries, 
    method : Annualization = "lo",
    max_lag : int | None = None, 
    variance_method : VarianceMethod = "hac",
    lags : int | None = None
) -> float:
    """
    Asymptotic variance V(q) of sqrt(T) (SR_hat(q) - SR(q)), so Var(SR_hat(q)) ~ V(q) / T.

    - "sqrt": q * V, with V from sharpe_variance(rs, variance_method, lags) (Lo, eq. 18)
    - "lo":   grad' Sigma grad over theta = (mu, sigma2, gamma_1..gamma_K), Sigma by
              Newey-West with `lags` lags (Lo, A22). max_lag is K, default the
              Newey-West lag capped at q - 1.
    """
    q = rs.periods_per_year
    if method == "sqrt":
        return q * sharpe_variance(rs, method = variance_method, lags = lags)
    if method != "lo":
        raise ValueError("method must be 'sqrt' or 'lo'")
    if max_lag is None:
        max_lag = min(q - 1, newey_west_lags(rs.n_obs))
    if not 0 <= max_lag < q:
        raise ValueError("max_lag must satisfy 0 <= max_lag <= q - 1!")
    
    mu, sigma2 = _moments(rs)
    gammas = sigma2 * autocorrelations(rs.values, max_lag)
    phi = _aggregation_moment_vector(rs, max_lag)
    sigma_hat = long_run_covariance(phi, lags=lags)
    grad = _annualized_gradient(mu, sigma2, gammas, q, rs.risk_free)
    
    return float(grad @ sigma_hat @ grad)

##############################################################################################################

def probabilistic_sharpe_ratio(
    rs : ReturnSeries,
    sr_star : float = 0.0,
    method: VarianceMethod = "iid",
    lags: int | None = None
) -> float:
    """
    Probabilistic Sharpe Ratio PSR(SR*) = Phi((SR_hat - SR*) / SE) (Bailey and Lopez de Prado, 2012).

    sr_star is per period, in the same units as sharpe_ratio(rs). SE uses T, not
    the paper's T - 1, so PSR = 1 - p_value of sharpe_test with alternative "greater".
    Default method "iid" is the paper's non-normal IID variance (Mertens, 2002).
    """
    result = sharpe_test(rs, sr0 = sr_star, method = method, alternative = "greater", lags = lags)
    
    return float(1.0 - result.p_value)

def min_track_record_length(
    rs : ReturnSeries,
    sr_star : float = 0.0,
    alpha : float = 0.05,
    method: VarianceMethod = "iid",
    lags: int | None = None
) -> float:
    """
    Minimum Track Record Length (Bailey and Lopez de Prado, 2012).

    Number of observations T* such that PSR(SR*) = 1 - alpha, keeping SR_hat and
    the variance V fixed: T* = V (z_{1-alpha} / (SR_hat - SR*))^2. Uses T, not
    T - 1, so the paper's "1 +" is dropped. Returns inf if SR_hat <= SR*.
    Divide by rs.periods_per_year to express it in years.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    
    sr = float(sharpe_ratio(rs))
    if sr <= sr_star:
        return float("inf")
    v = sharpe_variance(rs, method = method, lags = lags)
    z = stats.norm.ppf(1.0 - alpha)
    
    return float(v * (z / (sr - sr_star))**2)

##############################################################################################################

def _check_aligned(
    rs : ReturnSeries,
    benchmark : ReturnSeries
) -> None:
    """
    The two series must cover the same dates, at the same frequency, with the same risk-free rate.
    """
    if rs.n_obs != benchmark.n_obs:
        raise ValueError("rs and benchmark must have the same number of observations")
    if rs.periods_per_year != benchmark.periods_per_year:
        raise ValueError("rs and benchmark must have the same periods_per_year")
    if rs.risk_free != benchmark.risk_free:
        raise ValueError("rs and benchmark must have the same risk_free")

def sharpe_difference_variance(
    rs : ReturnSeries,
    benchmark : ReturnSeries,
    method : VarianceMethod = "hac",
    lags : int | None = None,
) -> float:
    """
    Asymptotic variance V of sqrt(T) (Delta_hat - Delta), Delta = SR_rs - SR_benchmark,
    so that Var(Delta_hat) ~ V / T (Ledoit and Wolf, 2008, sec. 3.1).

    - "iid_normal": 2 - 2 rho + (SR1^2 + SR2^2 - 2 SR1 SR2 rho^2) / 2 (Jobson-Korkie, Memmel)
    - "iid":        grad' Gamma_0 grad on the stacked 4-vector of moments
    - "hac":        grad' Sigma grad, Sigma by Newey-West with `lags` lags
    """
    _check_aligned(rs, benchmark)
    
    if method == "iid_normal":
        sr1, sr2 = sharpe_ratio(rs), sharpe_ratio(benchmark)
        rho = float(np.corrcoef(rs.values, benchmark.values)[0, 1])
        v = 2.0 - 2.0 * rho + 0.5 * (sr1**2 + sr2**2 - 2.0 * sr1 * sr2 * rho**2)
    else:
        if method == "iid":
            lags = 0
        elif method != "hac":
            raise ValueError("method must be 'iid_normal', 'iid' or 'hac'")
        mu1, sigma2_1 = _moments(rs)
        mu2, sigma2_2 = _moments(benchmark)
        grad = np.concatenate((
            _sharpe_gradient(mu1, sigma2_1, rs.risk_free),
            -_sharpe_gradient(mu2, sigma2_2, benchmark.risk_free),
        ))
        phi = np.column_stack((_moment_vector(rs), _moment_vector(benchmark)))
        v = float(grad @ long_run_covariance(phi, lags = lags) @ grad)
    
    if v <= 1e-12:
        raise ValueError("the variance of the difference is zero: are rs and benchmark the same series?")
    
    return v

@dataclass(frozen = True)
class SharpeDifferenceResult:
    """
    Result of a test of H0: SR_rs - SR_benchmark = delta0 (Ledoit and Wolf, 2008, sec. 3.1).
    """
    
    sr: float
    sr_benchmark: float
    delta: float
    delta0: float
    se: float
    stat: float
    p_value: float
    ci: tuple[float, float]
    alpha: float
    alternative: str
    method: str
    lags: int | None
    n_obs: int
    
    def to_dict(self) -> dict:
        return asdict(self)
    
def sharpe_difference_test(
    rs: ReturnSeries,
    benchmark: ReturnSeries,
    delta0: float = 0.0,
    method: VarianceMethod = "hac",
    alternative: Alternative = "greater",
    alpha: float = 0.05,
    lags: int | None = None
) -> SharpeDifferenceResult:
    """
    Asymptotic test of H0: SR_rs - SR_benchmark vs delta0 and the matching (1 - alpha)
    confidence interval for the difference (Ledoit and Wolf, 2008, sec. 3.1).

    The interval is two-sided for "two-sided" and one-sided otherwise.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    if method == "hac" and lags is None:
        lags = newey_west_lags(rs.n_obs)
    elif method == "iid":
        lags = 0
    elif method == "iid_normal":
        lags = None
    
    v = sharpe_difference_variance(rs, benchmark, method = method, lags = lags)
    sr = float(sharpe_ratio(rs))
    sr_benchmark = float(sharpe_ratio(benchmark))
    delta = sr - sr_benchmark
    se = float(np.sqrt(v/rs.n_obs))
    z = (delta -delta0)/se
    
    if alternative == "two-sided":
        p_value = 2.0*stats.norm.sf(np.abs(z))
        z_crit = stats.norm.ppf(1.0 - alpha / 2.0)
        ci = (delta - z_crit * se, delta + z_crit * se)
    elif alternative == "greater":
        p_value = stats.norm.sf(z)
        z_crit = stats.norm.ppf(1.0 - alpha)
        ci = (delta - z_crit * se, float("inf"))
    elif alternative == "less":
        p_value = stats.norm.cdf(z)
        z_crit = stats.norm.ppf(alpha)
        ci = (-float("inf"), delta - z_crit * se)
    else:
        raise ValueError("alternative must be 'two-sided', 'greater' or 'less'")
 
    return SharpeDifferenceResult(
        sr = sr,
        sr_benchmark = sr_benchmark,
        delta = delta,
        delta0 = delta0,
        se = se,
        stat = float(z),
        p_value = float(p_value),
        ci = (float(ci[0]), float(ci[1])),
        alpha = alpha,
        alternative = alternative,
        method = method,
        lags = lags,
        n_obs = rs.n_obs,
    )