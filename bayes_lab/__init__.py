"""bayes_lab: Bayesian inference from scratch (numpy + matplotlib only).

Conjugate models, random-walk Metropolis-Hastings MCMC, split-R-hat /
ESS / MCSE diagnostics, posterior predictive checks and WAIC.
"""
from .conjugate import (BetaPosterior, GammaPosterior, NormalPosterior,
                        beta_binomial_posterior, beta_cdf, beta_ppf,
                        gamma_cdf, gamma_poisson_posterior, gamma_ppf, hdi,
                        normal_cdf, normal_normal_posterior, normal_ppf)
from .diagnostics import (effective_sample_size, gelman_rubin, mcse,
                          split_rhat, summarise)
from .mcmc import MCMCResult, metropolis, run_chains
from .models import (logistic_log_posterior, logistic_pointwise_loglik,
                     normal_log_posterior, normal_pointwise_loglik,
                     synthetic_logistic_data, synthetic_normal_data)
from .predictive import beta_binomial_ppc, normal_ppc
from .waic import WaicComparison, WaicResult, compare_waic, waic

__version__ = "1.0.0"

__all__ = [
    "BetaPosterior", "GammaPosterior", "NormalPosterior",
    "beta_binomial_posterior", "beta_cdf", "beta_ppf",
    "gamma_cdf", "gamma_poisson_posterior", "gamma_ppf", "hdi",
    "normal_cdf", "normal_normal_posterior", "normal_ppf",
    "effective_sample_size", "gelman_rubin", "mcse", "split_rhat",
    "summarise", "MCMCResult", "metropolis", "run_chains",
    "logistic_log_posterior", "logistic_pointwise_loglik",
    "normal_log_posterior", "normal_pointwise_loglik",
    "synthetic_logistic_data", "synthetic_normal_data",
    "beta_binomial_ppc", "normal_ppc",
    "WaicComparison", "WaicResult", "compare_waic", "waic",
    "__version__",
]
