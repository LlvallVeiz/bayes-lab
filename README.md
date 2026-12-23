# bayes-lab

A Bayesian inference lab built **from scratch** with only NumPy and
Matplotlib — no SciPy, scikit-learn or PyMC. It implements the core
machinery of applied Bayesian statistics end to end: closed-form
conjugate posteriors, a Metropolis–Hastings MCMC sampler, convergence
diagnostics (split-R-hat, effective sample size, MCSE), posterior
predictive checks, and WAIC model comparison.

Every random draw is seeded, so all demos and tests are exactly
reproducible.

## What is implemented

| Piece | Where | Notes |
|---|---|---|
| Beta–Binomial conjugate model | `bayes_lab/conjugate.py` | Posterior params, mean, mode, variance, equal-tailed credible interval |
| Normal–Normal (known σ²) | `bayes_lab/conjugate.py` | Precision-weighted posterior |
| Gamma–Poisson (rate) | `bayes_lab/conjugate.py` | Posterior shape/rate, mean, mode, variance, credible interval |
| Beta / Gamma / Normal CDFs & quantiles | `bayes_lab/conjugate.py` | Regularised incomplete beta (continued fraction), incomplete gamma (series + continued fraction), erf-based Normal; quantiles by bisection |
| HDI from samples | `bayes_lab/conjugate.py` | Shortest interval containing a given posterior mass |
| Metropolis–Hastings MCMC | `bayes_lab/mcmc.py` | Generic sampler: any unnormalised log-posterior callable, Gaussian random-walk proposal (scalar or per-dimension sd), burn-in, thinning, acceptance rate, multi-chain runs |
| Demo models | `bayes_lab/models.py` | Normal(μ, log σ) unknown; logistic regression with weakly-informative Normal(0, 2.5) priors; seeded synthetic data |
| Diagnostics | `bayes_lab/diagnostics.py` | Split-R-hat (and classic Gelman–Rubin), ESS via Geyer initial positive sequence, MCSE, per-parameter summaries |
| Posterior predictive checks | `bayes_lab/predictive.py` | Replicated datasets vs observed statistic, Bayesian p-value |
| WAIC | `bayes_lab/waic.py` | lppd, p_waic (variance form), elpd_waic, WAIC, standard errors, pairwise comparison with SE of the difference |
| CLI | `bayes_lab/cli.py` | `conjugate`, `mcmc`, `compare`, `plot` subcommands |
| Tests | `tests/` | `unittest` suite covering formulas, known CDF values, sampler recovery, diagnostics behaviour, WAIC hand-check and CLI smoke tests |

## Formulas

### Conjugate models

**Beta–Binomial.** Prior p ~ Beta(α, β), data y successes in n trials:

```
p | y ~ Beta(α + y, β + n − y)
mean = a/(a+b),   mode = (a−1)/(a+b−2)  (a, b > 1),
var  = ab / ((a+b)² (a+b+1))
```

The Beta CDF is the regularised incomplete beta function Iₓ(a, b),
evaluated with the continued-fraction expansion of Numerical Recipes
(`betacf`, Lentz's algorithm) using the symmetry
Iₓ(a, b) = 1 − I₁₋ₓ(b, a) on whichever side converges faster.
Quantiles invert the CDF by bisection, which is how the equal-tailed
credible interval [q_{(1−m)/2}, q_{(1+m)/2}] is obtained.

**Normal–Normal, known σ².** Prior μ ~ N(m₀, v₀), xᵢ ~ N(μ, σ²):

```
1/vₙ = 1/v₀ + n/σ²
mₙ   = vₙ · (m₀/v₀ + n·x̄/σ²)
```

Precisions add; the posterior mean is the precision-weighted average of
prior mean and sample mean.

**Gamma–Poisson.** Prior λ ~ Gamma(shape = a, rate = b) (mean a/b,
variance a/b²), counts yᵢ ~ Poisson(λ·exposureᵢ):

```
λ | y ~ Gamma(a + Σyᵢ, b + Σexposureᵢ)
```

The Gamma CDF is the regularised lower incomplete gamma P(a, bx),
computed by series expansion for x < a + 1 and by a continued fraction
for the complement otherwise; quantiles by bracket expansion + bisection.

**HDI.** Sort the posterior draws and take the narrowest window
containing ⌈mass · n⌉ of them — the shortest interval with that
posterior mass.

### Metropolis–Hastings

Symmetric Gaussian random-walk proposal θ′ ~ N(θ, diag(sd²)), so the
Hastings ratio is 1 and proposals are accepted with probability

```
min(1, exp(log_post(θ′) − log_post(θ)))
```

where `log_post` is the unnormalised log posterior (log prior + log
likelihood); the normalising constant cancels. Acceptance is decided in
log space to avoid overflow. Burn-in iterations are discarded and every
`thin`-th remaining draw is retained.

Demo models:

- **Normal(μ, σ), both unknown**, sampled as θ = (μ, log σ) with priors
  μ ~ N(0, 10) and log σ ~ N(0, 1) placed directly on the sampled
  parameters (so no Jacobian term is needed).
- **Logistic regression** βⱼ ~ N(0, 2.5) (weakly informative, the scale
  proposed by Gelman et al. 2008 for logistic coefficients),
  loglikᵢ = yᵢηᵢ − log(1 + e^{ηᵢ}) with η = Xβ, computed stably via
  `logaddexp`.

### Diagnostics

**Split-R-hat.** Each of the m chains is split in half (2m chains of
length n/2). With W the mean within-chain variance and B the
between-chain variance of the means (× half-length):

```
var_plus = ((n/2 − 1)/(n/2))·W + B/(n/2),    R-hat = sqrt(var_plus / W)
```

R-hat ≈ 1 (rule of thumb < 1.01) suggests the chains have mixed.

**Effective sample size.** ESS = N / τ with integrated autocorrelation
time τ = 1 + 2·Σ_{t≥1} ρₜ. The sum is truncated by Geyer's initial
positive sequence: pair sums Pₖ = ρ₂ₖ + ρ₂ₖ₊₁ are accumulated while
positive and forced monotone non-increasing, giving
τ = −1 + 2·Σₖ Pₖ. Autocorrelations are averaged across chains and
computed by FFT. ESS is capped at N (a conservative reporting choice;
antithetic chains can in principle exceed N).

**MCSE** of the posterior mean = posterior sd / √ESS.

### Posterior predictive checks

For each posterior draw, simulate a replicated dataset of the observed
size, compute a statistic T(y_rep) (successes, mean, sd, max, min), and
report Pr(T(y_rep) ≥ T(y_obs)) — the Bayesian p-value. Values near 0 or
1 flag aspects of the data the model cannot reproduce; ≈ 0.5 is good
agreement. It is a diagnostic, not a frequentist test.

### WAIC

From the pointwise log-likelihood matrix (S draws × N observations),
Watanabe (2010); variance form of p_waic after Gelman, Hwang &
Vehtari (2014):

```
lppdᵢ    = log( (1/S) Σₛ exp(loglik[s, i]) )
p_waicᵢ  = Varₛ(loglik[s, i])            (sample variance, ddof = 1)
elpdᵢ    = lppdᵢ − p_waicᵢ
elpd_waic = Σᵢ elpdᵢ,    WAIC = −2 · elpd_waic    (lower is better)
se(elpd) = sqrt(N · Varᵢ(elpdᵢ)),    se(WAIC) = 2 · se(elpd)
```

Model differences use the pointwise differences
dᵢ = elpdᵢᴬ − elpdᵢᴮ with se = sqrt(N · Varᵢ(dᵢ)).

## How to run

Requires Python 3.10+, NumPy and Matplotlib:

```bash
pip install -r requirements.txt
```

```bash
# Conjugate posteriors
python -m bayes_lab conjugate beta   --successes 7 --trials 10
python -m bayes_lab conjugate normal --prior-mean 0 --prior-var 10 \
    --sample-mean 5.2 --n 20 --sigma 2
python -m bayes_lab conjugate gamma  --shape 2 --rate 1 \
    --count 17 --exposure 5

# MCMC demos (posterior mean/sd/CI, R-hat, ESS, MCSE, acceptance, PPC)
python -m bayes_lab mcmc normal
python -m bayes_lab mcmc logistic

# WAIC: logistic regression with vs without a pure-noise feature
python -m bayes_lab compare

# Posterior histogram + trace plot (PNG, headless Agg backend)
python -m bayes_lab plot --model normal --output posterior.png
python -m bayes_lab plot --model beta   --output beta_posterior.png
```

All commands accept `--seed` (default 42); `mcmc`/`compare`/`plot`
accept `--samples`, `--burn-in`, `--chains` and `--n`. Run
`python -m bayes_lab <command> --help` for the full option list.

Example output (seed 42 defaults):

```
$ python -m bayes_lab conjugate beta
Beta-Binomial: prior Beta(1, 1), data 7/10 successes
posterior Beta(8, 4)
mean 0.6667  mode 0.7000  sd 0.1307
95% equal-tailed credible interval [0.3903, 0.8907]
...

$ python -m bayes_lab compare
WAIC comparison on n=300 synthetic logistic data (true beta [-0.5  1.2 -0.8]; ...)
 base (2 features): WAIC 342.56 (se 16.13)  elpd_waic -171.28 (se 8.06)  lppd -168.35  p_waic 2.93
   + noise feature: WAIC 344.38 (se 16.13)  elpd_waic -172.19 (se 8.06)  lppd -168.28  p_waic 3.92
elpd difference (base - noise model) 0.91 (se 0.50); positive favours the base model
```

Note how `p_waic` recovers the effective parameter count (≈ 3 for the
base model, ≈ 4 with the noise feature) and WAIC penalises the useless
feature even though its lppd is marginally higher.

As a library:

```python
from bayes_lab import beta_binomial_posterior, metropolis, split_rhat

post = beta_binomial_posterior(1, 1, successes=7, trials=10)
print(post.mean, post.credible_interval(0.95))
```

## Tests

```bash
python -m unittest discover -s tests -v
```

The suite checks, among other things: conjugate posterior parameters
and moments against the closed forms; Beta/Gamma/Normal CDFs against
known values (e.g. Beta(1,1) CDF = x, Beta(2,2) CDF(0.5) = 0.5,
Gamma(1,1) CDF = 1 − e⁻ˣ); quantile round-trips; credible intervals
containing the mean and shrinking with more data; HDI on known samples;
MCMC recovery of a standard Normal, a Normal(μ, σ) and logistic
coefficient signs under fixed seeds; R-hat ≈ 1 for same-distribution
chains and > 1.1 for shifted/drifting chains; ESS bounds for iid vs
AR(1) chains; WAIC against a hand-computed two-draw example; and CLI
smoke tests including PNG output.

## Limitations

- Random-walk Metropolis only — no Hamiltonian Monte Carlo / NUTS, no
  gradient information, and no automatic proposal adaptation. Correlated
  or high-dimensional posteriors will mix slowly; proposal sds in the
  demos are hand-chosen for the demo scales.
- Split-R-hat is the classic (non-rank-normalised) version; Vehtari et
  al. (2021) recommend rank-normalised folded R-hat, which is not
  implemented.
- ESS uses the bulk (mean) autocorrelation only — no tail-ESS — and is
  capped at the total number of draws.
- WAIC only, no PSIS-LOO; WAIC can be unstable when a few observations
  dominate the pointwise variance.
- Demo data are synthetic and seeded; the Normal demo's seeded sample
  (n = 100, seed 42) happens to have sample sd ≈ 1.55 although σ = 2,
  so its σ interval misses the truth — the posterior correctly tracks
  the data it was given.
- No model-specification language: log posteriors are plain Python
  callables, and pointwise log-likelihoods must be supplied for WAIC.

## References

- Gelman, A. et al. (2013). *Bayesian Data Analysis*, 3rd ed. CRC Press.
- Gelman, A., Jakulin, A., Pittau, M. G., Su, Y.-S. (2008). A weakly
  informative default prior distribution for logistic and other
  regression models. *Annals of Applied Statistics* 2(4), 1360–1383.
- Gelman, A., Hwang, J., Vehtari, A. (2014). Understanding predictive
  information criteria for Bayesian models. *Statistics and Computing*
  24, 997–1016.
- Geyer, C. J. (1992). Practical Markov chain Monte Carlo. *Statistical
  Science* 7(4), 473–483.
- Vehtari, A. et al. (2021). Rank-normalization, folding, and
  localization: An improved R-hat for assessing convergence of MCMC.
  *Bayesian Analysis* 16(2), 667–718.
- Watanabe, S. (2010). Asymptotic equivalence of Bayes cross validation
  and widely applicable information criterion in singular learning
  theory. *JMLR* 11, 3571–3594.
- Press, W. H. et al. *Numerical Recipes* — continued-fraction and
  series expansions for the incomplete beta/gamma functions.

## License

MIT — see [LICENSE](LICENSE).
