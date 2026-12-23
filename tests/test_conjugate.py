"""Tests for conjugate models, special functions and HDI."""
import math
import unittest

import numpy as np

from bayes_lab.conjugate import (beta_binomial_posterior, beta_cdf, beta_ppf,
                                 gamma_cdf, gamma_poisson_posterior,
                                 gamma_ppf, hdi, normal_cdf,
                                 normal_normal_posterior, normal_ppf)


class TestBetaBinomial(unittest.TestCase):
    def test_posterior_params(self):
        post = beta_binomial_posterior(1, 1, successes=7, trials=10)
        self.assertEqual((post.alpha, post.beta), (8, 4))

    def test_posterior_params_informative_prior(self):
        post = beta_binomial_posterior(2, 5, successes=3, trials=4)
        self.assertEqual((post.alpha, post.beta), (5, 6))

    def test_mean_mode_variance(self):
        post = beta_binomial_posterior(1, 1, successes=7, trials=10)
        self.assertAlmostEqual(post.mean, 8 / 12)
        self.assertAlmostEqual(post.mode, 7 / 10)
        self.assertAlmostEqual(post.variance, 8 * 4 / (12 ** 2 * 13))

    def test_mode_boundary_and_undefined(self):
        self.assertEqual(beta_binomial_posterior(0.5, 2, 0, 0).mode, 0.0)
        self.assertEqual(beta_binomial_posterior(2, 0.5, 0, 0).mode, 1.0)
        self.assertTrue(math.isnan(
            beta_binomial_posterior(1, 1, 0, 0).mode))

    def test_invalid_data_rejected(self):
        with self.assertRaises(ValueError):
            beta_binomial_posterior(1, 1, successes=11, trials=10)
        with self.assertRaises(ValueError):
            beta_binomial_posterior(0, 1, successes=1, trials=10)


class TestBetaCdfPpf(unittest.TestCase):
    def test_uniform_cdf_is_identity(self):
        for x in (0.1, 0.25, 0.5, 0.9):
            self.assertAlmostEqual(beta_cdf(x, 1, 1), x, places=10)

    def test_beta_2_2_known_values(self):
        # Beta(2,2) CDF = 3x^2 - 2x^3.
        self.assertAlmostEqual(beta_cdf(0.5, 2, 2), 0.5, places=10)
        self.assertAlmostEqual(beta_cdf(0.25, 2, 2), 0.15625, places=10)

    def test_beta_1_3_and_3_1_known_values(self):
        # Beta(1,3): 1-(1-x)^3 ; Beta(3,1): x^3.
        self.assertAlmostEqual(beta_cdf(0.5, 1, 3), 0.875, places=10)
        self.assertAlmostEqual(beta_cdf(0.5, 3, 1), 0.125, places=10)

    def test_cdf_endpoints_and_monotonicity(self):
        self.assertEqual(beta_cdf(0.0, 2, 5), 0.0)
        self.assertEqual(beta_cdf(1.0, 2, 5), 1.0)
        xs = np.linspace(0.05, 0.95, 19)
        cdfs = [beta_cdf(float(x), 2, 5) for x in xs]
        self.assertTrue(all(b > a for a, b in zip(cdfs, cdfs[1:])))

    def test_ppf_cdf_round_trip(self):
        for q in (0.025, 0.25, 0.5, 0.975):
            x = beta_ppf(q, 8, 4)
            self.assertAlmostEqual(beta_cdf(x, 8, 4), q, places=8)

    def test_ppf_uniform_is_identity(self):
        self.assertAlmostEqual(beta_ppf(0.3, 1, 1), 0.3, places=9)

    def test_credible_interval_contains_mean(self):
        post = beta_binomial_posterior(1, 1, successes=7, trials=10)
        lo, hi = post.credible_interval(0.95)
        self.assertLess(lo, post.mean)
        self.assertGreater(hi, post.mean)
        self.assertAlmostEqual(post.cdf(hi) - post.cdf(lo), 0.95, places=8)

    def test_interval_width_shrinks_with_more_data(self):
        small = beta_binomial_posterior(1, 1, successes=7, trials=10)
        large = beta_binomial_posterior(1, 1, successes=700, trials=1000)
        w_small = np.diff(small.credible_interval(0.95))[0]
        w_large = np.diff(large.credible_interval(0.95))[0]
        self.assertLess(w_large, w_small / 5)


class TestNormalNormal(unittest.TestCase):
    def test_posterior_formula(self):
        # 1/v = 1/10 + 20/4 = 5.1 ; m = v*(0 + 20*5.2/4) = 26/5.1
        post = normal_normal_posterior(0.0, 10.0, sample_mean=5.2, n=20,
                                       sigma=2.0)
        self.assertAlmostEqual(post.variance, 1 / 5.1)
        self.assertAlmostEqual(post.mean, 26 / 5.1)

    def test_flat_prior_limit_recovers_sample_mean(self):
        post = normal_normal_posterior(0.0, 1e12, sample_mean=3.0, n=10,
                                       sigma=1.0)
        self.assertAlmostEqual(post.mean, 3.0, places=6)
        self.assertAlmostEqual(post.variance, 0.1, places=6)

    def test_raw_data_matches_sufficient_statistics(self):
        data = [1.0, 2.0, 3.0, 4.0]
        a = normal_normal_posterior(0.0, 4.0, data, sigma=1.5)
        b = normal_normal_posterior(0.0, 4.0, sample_mean=2.5, n=4,
                                    sigma=1.5)
        self.assertAlmostEqual(a.mean, b.mean)
        self.assertAlmostEqual(a.variance, b.variance)

    def test_credible_interval(self):
        post = normal_normal_posterior(0.0, 10.0, sample_mean=5.2, n=20,
                                       sigma=2.0)
        lo, hi = post.credible_interval(0.95)
        self.assertAlmostEqual(hi - post.mean, post.mean - lo, places=9)
        self.assertAlmostEqual(post.cdf(hi) - post.cdf(lo), 0.95, places=8)


class TestGammaPoisson(unittest.TestCase):
    def test_posterior_params(self):
        post = gamma_poisson_posterior(2, 1, counts=17, exposures=5)
        self.assertEqual((post.shape, post.rate), (19, 6))

    def test_mean_mode_variance(self):
        post = gamma_poisson_posterior(2, 1, counts=[3, 4, 5])
        # shape 2 + (3+4+5) = 14, rate 1 + 3 unit exposures = 4
        self.assertEqual((post.shape, post.rate), (14, 4))
        self.assertAlmostEqual(post.mean, 14 / 4)
        self.assertAlmostEqual(post.mode, 13 / 4)
        self.assertAlmostEqual(post.variance, 14 / 16)

    def test_gamma_cdf_known_values(self):
        # Gamma(1,1) is Exp(1): CDF = 1 - e^-x.
        self.assertAlmostEqual(gamma_cdf(1.0, 1, 1), 1 - math.exp(-1),
                               places=10)
        # Gamma(2,1): CDF = 1 - e^-x (1 + x).
        self.assertAlmostEqual(gamma_cdf(2.0, 2, 1),
                               1 - math.exp(-2) * 3, places=10)

    def test_gamma_ppf_round_trip_and_interval(self):
        post = gamma_poisson_posterior(2, 1, counts=17, exposures=5)
        lo, hi = post.credible_interval(0.95)
        self.assertLess(lo, post.mean)
        self.assertGreater(hi, post.mean)
        self.assertAlmostEqual(gamma_cdf(gamma_ppf(0.9, 19, 6), 19, 6),
                               0.9, places=8)


class TestNormalSpecialFunctions(unittest.TestCase):
    def test_normal_cdf_known_values(self):
        self.assertAlmostEqual(normal_cdf(0.0), 0.5, places=12)
        self.assertAlmostEqual(normal_cdf(1.959963984540054), 0.975,
                               places=9)

    def test_normal_ppf_known_value(self):
        self.assertAlmostEqual(normal_ppf(0.975), 1.959963984540054,
                               places=8)
        self.assertAlmostEqual(normal_ppf(0.5, mean=3.0, sd=2.0), 3.0,
                               places=9)


class TestHdi(unittest.TestCase):
    def test_hdi_uniform_grid(self):
        # 0..99, 90% mass -> narrowest window of 90 points has width 89.
        lo, hi = hdi(np.arange(100, dtype=float), mass=0.90)
        self.assertAlmostEqual(hi - lo, 89.0)

    def test_hdi_finds_dense_cluster(self):
        samples = np.concatenate([np.linspace(0, 1, 950),
                                  np.linspace(10, 20, 50)])
        lo, hi = hdi(samples, mass=0.95)
        self.assertLessEqual(hi, 1.0 + 1e-9)
        self.assertGreaterEqual(lo, 0.0)

    def test_hdi_narrower_than_equal_tailed_for_skewed(self):
        rng = np.random.default_rng(0)
        samples = rng.beta(2, 8, size=20000)
        lo, hi = hdi(samples, 0.95)
        et_lo, et_hi = np.quantile(samples, [0.025, 0.975])
        self.assertLessEqual(hi - lo, (et_hi - et_lo) + 0.01)

    def test_hdi_invalid_mass(self):
        with self.assertRaises(ValueError):
            hdi([1.0, 2.0], mass=1.0)


if __name__ == "__main__":
    unittest.main()
