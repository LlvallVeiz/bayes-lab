"""Conjugate Bayesian models and special functions, from scratch.

Only ``math`` and ``numpy`` are used.  The Beta CDF is the regularised
incomplete beta function I_x(a, b), evaluated with the classic continued
fraction expansion (Lentz's algorithm, as in Numerical Recipes, ``betacf``);
quantiles invert the CDF by bisection.  The Gamma CDF is the regularised
lower incomplete gamma P(a, x), evaluated by its series expansion for
x < a + 1 and by a continued fraction for the complement Q(a, x) otherwise
(Numerical Recipes, ``gser``/``gcf``); its quantile also uses bisection.

Conjugate updates implemented
-----------------------------
Beta-Binomial
    Prior      p ~ Beta(alpha, beta)
    Likelihood y successes in n trials, y | p ~ Binomial(n, p)
    Posterior  p | y ~ Beta(alpha + y, beta + n - y)

Normal-Normal (known observation variance sigma^2)
    Prior      mu ~ Normal(m0, v0)
    Likelihood x_i | mu ~ Normal(mu, sigma^2), i = 1..n
    Posterior  mu | x ~ Normal(m_n, v_n) with
        1/v_n = 1/v0 + n/sigma^2
        m_n   = v_n * (m0/v0 + n*xbar/sigma^2)
    i.e. precisions add and the posterior mean is the precision-weighted
    average of the prior mean and the sample mean.

Gamma-Poisson (rate parameterisation)
    Prior      lambda ~ Gamma(shape=a, rate=b)   [mean a/b, var a/b^2]
    Likelihood y_i | lambda ~ Poisson(lambda * exposure_i)
    Posterior  lambda | y ~ Gamma(a + sum(y), b + sum(exposure))
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# --------------------------------------------------------------------------
# Special functions
# --------------------------------------------------------------------------

_MAX_ITER = 200
_EPS = 3.0e-14
_FPMIN = 1.0e-300


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the incomplete beta function (Lentz)."""
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < _FPMIN:
        d = _FPMIN
    d = 1.0 / d
    h = d
    for m in range(1, _MAX_ITER + 1):
        m2 = 2 * m
        # Even step.
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < _FPMIN:
            d = _FPMIN
        c = 1.0 + aa / c
        if abs(c) < _FPMIN:
            c = _FPMIN
        d = 1.0 / d
        h *= d * c
        # Odd step.
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < _FPMIN:
            d = _FPMIN
        c = 1.0 + aa / c
        if abs(c) < _FPMIN:
            c = _FPMIN
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < _EPS:
            break
    return h


def beta_cdf(x: float, a: float, b: float) -> float:
    """CDF of Beta(a, b) at x: the regularised incomplete beta I_x(a, b)."""
    if a <= 0 or b <= 0:
        raise ValueError("beta shape parameters must be positive")
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    # Front factor x^a (1-x)^b / (a B(a,b)), in log space for stability.
    log_bt = (
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log1p(-x)
    )
    bt = math.exp(log_bt)
    # Use the continued fraction on whichever side converges faster, using
    # the symmetry I_x(a, b) = 1 - I_{1-x}(b, a).
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def beta_ppf(q: float, a: float, b: float, tol: float = 1e-12) -> float:
    """Quantile of Beta(a, b) by bisection on :func:`beta_cdf`."""
    if not 0.0 < q < 1.0:
        raise ValueError("q must lie strictly between 0 and 1")
    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if beta_cdf(mid, a, b) < q:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return 0.5 * (lo + hi)


def _gamma_p_series(a: float, x: float) -> float:
    """Regularised lower incomplete gamma P(a, x) via its series."""
    ap = a
    term = 1.0 / a
    total = term
    for _ in range(_MAX_ITER):
        ap += 1.0
        term *= x / ap
        total += term
        if abs(term) < abs(total) * _EPS:
            break
    return total * math.exp(-x + a * math.log(x) - math.lgamma(a))


def _gamma_q_cf(a: float, x: float) -> float:
    """Regularised upper incomplete gamma Q(a, x) via continued fraction."""
    b = x + 1.0 - a
    c = 1.0 / _FPMIN
    d = 1.0 / b if b != 0 else 1.0 / _FPMIN
    h = d
    for i in range(1, _MAX_ITER + 1):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < _FPMIN:
            d = _FPMIN
        c = b + an / c
        if abs(c) < _FPMIN:
            c = _FPMIN
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < _EPS:
            break
    return math.exp(-x + a * math.log(x) - math.lgamma(a)) * h


def gamma_cdf(x: float, shape: float, rate: float = 1.0) -> float:
    """CDF of Gamma(shape, rate) at x, i.e. P(shape, rate * x)."""
    if shape <= 0 or rate <= 0:
        raise ValueError("gamma shape and rate must be positive")
    if x <= 0.0:
        return 0.0
    z = rate * x
    if z < shape + 1.0:
        return _gamma_p_series(shape, z)
    return 1.0 - _gamma_q_cf(shape, z)


def gamma_ppf(q: float, shape: float, rate: float = 1.0,
              tol: float = 1e-10) -> float:
    """Quantile of Gamma(shape, rate) by bracket expansion + bisection."""
    if not 0.0 < q < 1.0:
        raise ValueError("q must lie strictly between 0 and 1")
    lo, hi = 0.0, max(shape / rate, 1.0 / rate)
    while gamma_cdf(hi, shape, rate) < q:
        hi *= 2.0
        if hi > 1e15:  # pragma: no cover - pathological parameters only
            raise ArithmeticError("gamma_ppf bracket expansion failed")
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if gamma_cdf(mid, shape, rate) < q:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return 0.5 * (lo + hi)


def normal_cdf(x: float, mean: float = 0.0, sd: float = 1.0) -> float:
    """Normal CDF via the error function: Phi(z) = 0.5*(1 + erf(z/sqrt(2)))."""
    if sd <= 0:
        raise ValueError("sd must be positive")
    return 0.5 * (1.0 + math.erf((x - mean) / (sd * math.sqrt(2.0))))


def normal_ppf(q: float, mean: float = 0.0, sd: float = 1.0) -> float:
    """Normal quantile by bisection on :func:`normal_cdf`."""
    if not 0.0 < q < 1.0:
        raise ValueError("q must lie strictly between 0 and 1")
    lo, hi = mean - 12.0 * sd, mean + 12.0 * sd
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if normal_cdf(mid, mean, sd) < q:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# --------------------------------------------------------------------------
# Posterior summaries
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class BetaPosterior:
    """Beta(alpha, beta) posterior for a binomial success probability."""

    alpha: float
    beta: float

    @property
    def mean(self) -> float:
        return self.alpha / (self.alpha + self.beta)

    @property
    def mode(self) -> float:
        """Interior mode (a-1)/(a+b-2); boundary/undefined cases documented.

        a <= 1 < b -> mode at 0;  b <= 1 < a -> mode at 1;
        a <= 1 and b <= 1 -> density is U-shaped or uniform, no unique
        mode, so NaN is returned rather than a fabricated value.
        """
        a, b = self.alpha, self.beta
        if a > 1.0 and b > 1.0:
            return (a - 1.0) / (a + b - 2.0)
        if a <= 1.0 < b:
            return 0.0
        if b <= 1.0 < a:
            return 1.0
        return float("nan")

    @property
    def variance(self) -> float:
        a, b = self.alpha, self.beta
        return a * b / ((a + b) ** 2 * (a + b + 1.0))

    @property
    def sd(self) -> float:
        return math.sqrt(self.variance)

    def cdf(self, x: float) -> float:
        return beta_cdf(x, self.alpha, self.beta)

    def ppf(self, q: float) -> float:
        return beta_ppf(q, self.alpha, self.beta)

    def credible_interval(self, mass: float = 0.95) -> tuple[float, float]:
        """Equal-tailed credible interval containing ``mass`` probability."""
        if not 0.0 < mass < 1.0:
            raise ValueError("mass must lie strictly between 0 and 1")
        tail = (1.0 - mass) / 2.0
        return self.ppf(tail), self.ppf(1.0 - tail)

    def sample(self, size: int, seed: int = 42) -> np.ndarray:
        rng = np.random.default_rng(seed)
        return rng.beta(self.alpha, self.beta, size=size)


def beta_binomial_posterior(alpha: float, beta: float,
                            successes: int, trials: int) -> BetaPosterior:
    """Beta(alpha, beta) prior + Binomial data -> Beta posterior."""
    if alpha <= 0 or beta <= 0:
        raise ValueError("prior alpha and beta must be positive")
    if trials < 0 or not 0 <= successes <= trials:
        raise ValueError("need 0 <= successes <= trials")
    return BetaPosterior(alpha + successes, beta + trials - successes)


@dataclass(frozen=True)
class NormalPosterior:
    """Normal(mean, variance) posterior for a mean with known sigma^2."""

    mean: float
    variance: float

    @property
    def sd(self) -> float:
        return math.sqrt(self.variance)

    def cdf(self, x: float) -> float:
        return normal_cdf(x, self.mean, self.sd)

    def ppf(self, q: float) -> float:
        return normal_ppf(q, self.mean, self.sd)

    def credible_interval(self, mass: float = 0.95) -> tuple[float, float]:
        if not 0.0 < mass < 1.0:
            raise ValueError("mass must lie strictly between 0 and 1")
        tail = (1.0 - mass) / 2.0
        return self.ppf(tail), self.ppf(1.0 - tail)


def normal_normal_posterior(prior_mean: float, prior_var: float,
                            data=None, *, sample_mean: float | None = None,
                            n: int | None = None,
                            sigma: float = 1.0) -> NormalPosterior:
    """Normal prior + Normal likelihood with known ``sigma``.

    Pass either raw ``data`` or the sufficient statistics
    ``sample_mean`` and ``n``.
    """
    if prior_var <= 0:
        raise ValueError("prior_var must be positive")
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    if data is not None:
        arr = np.asarray(data, dtype=float)
        if arr.size == 0:
            raise ValueError("data must be non-empty")
        sample_mean, n = float(arr.mean()), int(arr.size)
    if sample_mean is None or n is None or n <= 0:
        raise ValueError("provide data, or sample_mean and positive n")
    post_var = 1.0 / (1.0 / prior_var + n / sigma ** 2)
    post_mean = post_var * (prior_mean / prior_var
                            + n * sample_mean / sigma ** 2)
    return NormalPosterior(post_mean, post_var)


@dataclass(frozen=True)
class GammaPosterior:
    """Gamma(shape, rate) posterior for a Poisson rate."""

    shape: float
    rate: float

    @property
    def mean(self) -> float:
        return self.shape / self.rate

    @property
    def mode(self) -> float:
        return (self.shape - 1.0) / self.rate if self.shape >= 1.0 else 0.0

    @property
    def variance(self) -> float:
        return self.shape / self.rate ** 2

    @property
    def sd(self) -> float:
        return math.sqrt(self.variance)

    def cdf(self, x: float) -> float:
        return gamma_cdf(x, self.shape, self.rate)

    def ppf(self, q: float) -> float:
        return gamma_ppf(q, self.shape, self.rate)

    def credible_interval(self, mass: float = 0.95) -> tuple[float, float]:
        if not 0.0 < mass < 1.0:
            raise ValueError("mass must lie strictly between 0 and 1")
        tail = (1.0 - mass) / 2.0
        return self.ppf(tail), self.ppf(1.0 - tail)


def gamma_poisson_posterior(shape: float, rate: float, counts,
                            exposures=None) -> GammaPosterior:
    """Gamma(shape, rate) prior + Poisson counts -> Gamma posterior.

    ``counts`` may be a scalar total or an array; ``exposures`` defaults to
    one unit of exposure per count (scalar total = one observation period
    unless exposures says otherwise).
    """
    if shape <= 0 or rate <= 0:
        raise ValueError("prior shape and rate must be positive")
    counts_arr = np.atleast_1d(np.asarray(counts, dtype=float))
    if np.any(counts_arr < 0):
        raise ValueError("counts must be non-negative")
    if exposures is None:
        total_exposure = float(counts_arr.size)
    else:
        exp_arr = np.atleast_1d(np.asarray(exposures, dtype=float))
        if np.any(exp_arr <= 0):
            raise ValueError("exposures must be positive")
        total_exposure = float(exp_arr.sum())
    return GammaPosterior(shape + float(counts_arr.sum()),
                          rate + total_exposure)


# --------------------------------------------------------------------------
# Highest density interval from samples
# --------------------------------------------------------------------------

def hdi(samples, mass: float = 0.95) -> tuple[float, float]:
    """Highest-density interval: shortest interval containing ``mass``.

    Sorts the samples and finds the narrowest window holding
    ceil(mass * n) of them.  This is the standard sample HDI; for a
    unimodal posterior it approximates the true HDI, and unlike an
    equal-tailed interval it is not invariant under transformation.
    """
    if not 0.0 < mass < 1.0:
        raise ValueError("mass must lie strictly between 0 and 1")
    arr = np.sort(np.asarray(samples, dtype=float).ravel())
    if arr.size == 0:
        raise ValueError("samples must be non-empty")
    k = int(math.ceil(mass * arr.size))
    if k >= arr.size:
        return float(arr[0]), float(arr[-1])
    widths = arr[k - 1:] - arr[: arr.size - k + 1]
    i = int(np.argmin(widths))
    return float(arr[i]), float(arr[i + k - 1])
