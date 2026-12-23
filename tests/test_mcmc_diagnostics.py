"""Tests for Metropolis-Hastings, diagnostics, models and PPC."""
import unittest

import numpy as np

from bayes_lab.conjugate import beta_binomial_posterior
from bayes_lab.diagnostics import (effective_sample_size, gelman_rubin,
                                   mcse, split_rhat, summarise)
from bayes_lab.mcmc import metropolis, run_chains
from bayes_lab.models import (logistic_log_posterior, normal_log_posterior,
                              synthetic_logistic_data, synthetic_normal_data)
from bayes_lab.predictive import beta_binomial_ppc, normal_ppc


def _std_normal_log_post(theta):
    return -0.5 * float(np.sum(np.asarray(theta) ** 2))


class TestMetropolis(unittest.TestCase):
    def test_recovers_standard_normal(self):
        result = metropolis(_std_normal_log_post, [0.0], proposal_sd=1.0,
                            n_samples=8000, burn_in=1000, seed=42)
        draws = result.samples[:, 0]
        self.assertAlmostEqual(draws.mean(), 0.0, delta=0.08)
        self.assertAlmostEqual(draws.std(ddof=1), 1.0, delta=0.08)

    def test_acceptance_rate_in_unit_interval(self):
        result = metropolis(_std_normal_log_post, [0.0], proposal_sd=1.0,
                            n_samples=2000, burn_in=500, seed=1)
        self.assertGreater(result.acceptance_rate, 0.0)
        self.assertLess(result.acceptance_rate, 1.0)
        self.assertEqual(result.n_proposed, 2500)

    def test_deterministic_given_seed(self):
        a = metropolis(_std_normal_log_post, [1.0], n_samples=500,
                       burn_in=100, seed=7)
        b = metropolis(_std_normal_log_post, [1.0], n_samples=500,
                       burn_in=100, seed=7)
        c = metropolis(_std_normal_log_post, [1.0], n_samples=500,
                       burn_in=100, seed=8)
        np.testing.assert_array_equal(a.samples, b.samples)
        self.assertFalse(np.array_equal(a.samples, c.samples))

    def test_burn_in_and_thinning_shapes(self):
        result = metropolis(_std_normal_log_post, [0.0, 0.0],
                            proposal_sd=[0.5, 1.5], n_samples=300,
                            burn_in=200, thin=3, seed=3)
        self.assertEqual(result.samples.shape, (300, 2))
        self.assertEqual(result.log_post.shape, (300,))
        self.assertEqual(result.n_proposed, 200 + 300 * 3)

    def test_invalid_start_rejected(self):
        with self.assertRaises(ValueError):
            metropolis(lambda t: -np.inf, [0.0], n_samples=10, burn_in=0)

    def test_recovers_normal_mean_and_sigma(self):
        data = synthetic_normal_data(n=200, mu=5.0, sigma=2.0, seed=0)
        results = run_chains(normal_log_posterior(data),
                             [[2.0, 0.0], [8.0, 0.5]],
                             proposal_sd=[0.25, 0.08], n_samples=4000,
                             burn_in=1000, seed=42)
        pooled = np.vstack([r.samples for r in results])
        self.assertAlmostEqual(pooled[:, 0].mean(), 5.0, delta=0.35)
        self.assertAlmostEqual(np.exp(pooled[:, 1]).mean(), 2.0, delta=0.35)
        for r in results:
            self.assertTrue(0.05 < r.acceptance_rate < 0.95)

    def test_logistic_recovers_coefficient_signs(self):
        X, y, true_beta = synthetic_logistic_data(n=300, seed=42)
        results = run_chains(logistic_log_posterior(X, y),
                             [np.zeros(3), np.array([0.5, -0.5, 0.5])],
                             proposal_sd=0.20, n_samples=3000,
                             burn_in=1000, seed=42)
        pooled = np.vstack([r.samples for r in results])
        means = pooled.mean(axis=0)
        for est, truth in zip(means, true_beta):
            self.assertEqual(np.sign(est), np.sign(truth))
            self.assertAlmostEqual(est, truth, delta=0.45)


class TestDiagnostics(unittest.TestCase):
    def test_rhat_near_one_for_same_distribution(self):
        rng = np.random.default_rng(0)
        chains = [rng.normal(0, 1, size=2000) for _ in range(4)]
        self.assertLess(split_rhat(chains), 1.02)
        self.assertLess(gelman_rubin(chains), 1.02)

    def test_rhat_large_for_shifted_chains(self):
        rng = np.random.default_rng(0)
        chains = [rng.normal(0, 1, size=1000),
                  rng.normal(2, 1, size=1000)]
        self.assertGreater(split_rhat(chains), 1.1)

    def test_rhat_detects_within_chain_drift_via_split(self):
        rng = np.random.default_rng(0)
        drifting = np.concatenate([rng.normal(0, 1, 1000),
                                   rng.normal(2, 1, 1000)])
        self.assertGreater(split_rhat([drifting]), 1.1)

    def test_ess_iid_close_to_n_and_bounded(self):
        rng = np.random.default_rng(0)
        chains = [rng.normal(size=2000) for _ in range(2)]
        ess = effective_sample_size(chains)
        self.assertGreater(ess, 0)
        self.assertLessEqual(ess, 4000)
        self.assertGreater(ess, 0.5 * 4000)

    def test_ess_small_for_autocorrelated_chain(self):
        rng = np.random.default_rng(0)
        n, rho = 4000, 0.95
        chain = np.empty(n)
        chain[0] = rng.normal()
        for t in range(1, n):
            chain[t] = rho * chain[t - 1] + np.sqrt(1 - rho ** 2) * rng.normal()
        ess = effective_sample_size([chain])
        self.assertGreater(ess, 0)
        self.assertLess(ess, n / 5)

    def test_mcse_consistent_with_sd_and_ess(self):
        rng = np.random.default_rng(1)
        chains = [rng.normal(3, 2, size=2000) for _ in range(2)]
        pooled = np.concatenate(chains)
        expected = pooled.std(ddof=1) / np.sqrt(
            effective_sample_size(chains))
        self.assertAlmostEqual(mcse(chains), expected, places=10)
        self.assertLess(mcse(chains), pooled.std(ddof=1) / 10)

    def test_summarise_fields(self):
        rng = np.random.default_rng(2)
        chains = [rng.normal(1, 1, size=1000) for _ in range(2)]
        s = summarise(chains)
        self.assertAlmostEqual(s["mean"], 1.0, delta=0.15)
        self.assertLess(s["ci_low"], s["mean"])
        self.assertGreater(s["ci_high"], s["mean"])
        self.assertEqual(s["n_draws"], 2000)


class TestPredictiveChecks(unittest.TestCase):
    def test_beta_binomial_ppc(self):
        post = beta_binomial_posterior(1, 1, successes=7, trials=10)
        ppc = beta_binomial_ppc(post, 7, 10, reps=4000, seed=42)
        self.assertEqual(ppc["observed"], 7)
        self.assertAlmostEqual(ppc["rep_mean"], 10 * post.mean, delta=0.3)
        self.assertTrue(0.05 < ppc["bayes_p_value"] < 0.95)

    def test_normal_ppc_sd(self):
        data = synthetic_normal_data(n=100, mu=5.0, sigma=2.0, seed=0)
        results = run_chains(normal_log_posterior(data), [[5.0, 0.7]],
                             proposal_sd=[0.25, 0.08], n_samples=2000,
                             burn_in=500, seed=42)
        ppc = normal_ppc(results[0].samples, data, statistic="sd", seed=42)
        self.assertAlmostEqual(ppc["observed"], data.std(ddof=1))
        self.assertTrue(0.01 < ppc["bayes_p_value"] < 0.99)

    def test_normal_ppc_invalid_statistic(self):
        with self.assertRaises(ValueError):
            normal_ppc(np.zeros((10, 2)), [1.0, 2.0], statistic="median")


if __name__ == "__main__":
    unittest.main()
