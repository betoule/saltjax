---
orphan: true
---

# Robust light-curve fitting: implementation and validation plan

Branch `robust-loss`, worktree `/home/marc/Soft/saltjax-robust`.

Goal: make the SALT light-curve fit returned by `saltjax.fit_lc` robust to
outliers by plugging a robust loss into the JAX model, and validate it on
simulations.

## 1. Where the loss lives today

There is no likelihood object: the fit minimises a chi2 written by hand.

| piece | location |
|---|---|
| SALT objective `r @ C^-1 r` | `src/saltjax/fitter.py:154-156` |
| inverse covariance operator (Woodbury) | `src/saltjax/fitter.py:61-111` |
| Levenberg-Marquardt (fixed `niter`, JIT) | `src/saltjax/fitter.py:114-173` |
| parameter errors `2 x inv(H)` | `src/saltjax/fitter.py:172` |
| time-series objective | `src/saltjax/timeseries.py:777-779` |
| entry point / fitter dispatch | `src/saltjax/sources.py:76`, `:28` |
| SALT pipeline | `src/saltjax/fit.py:40` |

The only existing per-point down-weighting is `packed["mask"]`: masked points
contribute exactly zero. There is no soft-weighting hook, no outlier test, and
no simulation utility in `src/` (simulations live in `tests/`).

## 2. Robust loss module

`src/saltjax/robust.py` *(implemented)*:

* a registry of losses: `linear` (the current chi2, the default), `huber`,
  `soft_l1`, `cauchy`, `tukey`;
* for each, the IRLS weight `w(z) = rho(z) / z^2` of the standardised residual
  `residual / sigma`, normalised so that `rho(z) ~ z^2` near 0 (`w -> 1`);
  `sigma` is the flux error, or `sqrt(err^2 + flux^2 * rvar)` (the diagonal
  part of the covariance) in the model-covariance refits;
* `f_scale` expresses the transition point in units of `sigma`, so it transfers
  across bands and luminosities;
* the weights are computed under `jax.lax.stop_gradient`: this is a true IRLS,
  which keeps the Gauss-Newton structure of the LM step and its Jacobian.

`w == 1` for `linear`, so the default path is bit-for-bit the current one.

## 3. Integration in the SALT fitter

*(as implemented, stage 1)*

* the weights enter the Levenberg-Marquardt step directly: the residual and the
  Jacobian rows are scaled by `sqrt(w)`, and the objective minimised (and used
  for the LM accept/reject) is `rw @ C^-1 rw`. `get_cinv_operator` is **not**
  modified: the covariance keeps its `D + U U^T` form and the Woodbury operator
  is applied to the weighted residual, which is equivalent and keeps the
  change to a few lines of `levenberg_marquardt`;
* `"linear"` is the special case `w = 1`: one single step/objective code path,
  bit-for-bit the previous chi2 (test);
* weights are recomputed at every iteration of the existing `lax.scan`, under
  `stop_gradient`;
* in the model-covariance refits, `sigma` is the full diagonal error
  `sqrt(err^2 + flux^2 rvar)` at the current best fit;
* `loss` and `f_scale` are threaded through `fit_one` -> `fit_batch` ->
  `fit_batches` -> `fit_salt` -> `fit_lc` (both are `static_argnames` of the
  jitted steps); `fit_lc` passes `loss` only to SALT sources (TypeError
  otherwise), and `fit_salt` validates the name early (ValueError);
* the initial guesses (`initial_batch`) stay plain least squares: with a redescending
  loss such as `tukey` a robust initialisation can degenerate;
* parameter errors stay `2 x inv(H)`. For a non-quadratic loss this is only
  approximate: it is documented as such rather than replaced by a sandwich
  estimator, which the batched/JIT refit loop would make fragile.

The time-series path is deliberately left for a follow-up: it is diagonal, so it
is the same change without the Woodbury step.

## 4. Tests

*(implemented in `tests/test_robust.py`, 30 tests)*

* unit tests of the weights `w`: values, symmetry, scaling with `f_scale`,
  JIT-ability, `w == 1` for `linear`, `tukey` cutoff at `4.685 f_scale`;
* `loss="linear"` reproduces the current results bit-for-bit; the existing
  suite stays green;
* option plumbing: `ValueError` for a bad loss name, `TypeError` when `loss`
  is passed to a time-series source;
* `add_outliers(data, frac, amp, seed)` helper, and a recovery test on the
  simulated SNe of `tests/conftest.py`: with `frac ~ 0.1` and `amp ~ 10 sigma`,
  the robust losses recover `x1`, `c` and `x0` closer to truth than `linear`
  (4 losses x modelcov on/off), and equal it on clean data. Tolerances are
  kept loose so the test is not flaky.

## 5. Validation notebook

`docs/examples/robust_loss.ipynb`, built in two stages.

### Stage 1 - one test case (done, reviewed and approved)

One simulated SALT3 SN at `z = 0.35` on SNLS-like sampling (megacam6 g/r/i,
30 points), 3 injected outliers (`+8`, `-6` and `+10 sigma`). A 3x3 figure
(one column per band; flux, standardised residuals, tukey weights) and a table
of `(t0, x0, x1, c)` for the truth / clean chi2 / contaminated chi2 / huber /
tukey fits, with the deviation from the clean fit in units of its errors:
the contaminated chi2 is off by 1.7 sigma_ref while huber and tukey stay
within 0.8 sigma_ref and give the outliers zero weight.

No-cost check: `benchmarks/fit_linear.py` times `fit_batches` and is run
against both source trees (`PYTHONPATH`): `loss="linear"` fits at the same
speed as the pre-robust code (~1% machine noise, CPU, 100 SNe x 40 points).

### Stage 2 - recovery statistics under light contamination (done)

Simulation representative of SNLS: the z, `mwebv`, cadence, bands and `fluxerr`
of real SNLS candidates are reused from the parquet files of the calib6 study
(`snls_lc.parquet`, `snls_sne.parquet`, `sncosmo_data.py` loaders), the SALT3
fluxes are simulated from truth parameters drawn in plausible SNLS ranges
(`x1 ~ N(0, 1)`, `c ~ N(0, 0.1)`, z from the candidate distribution), for ~200
targets. Shared standard bandpasses are used so the batched `fit_lc` stays fast.

Contamination scenarios: 0, 1 or 2 outlier points per light curve (random
position, `+- k sigma` with `k ~ U(5, 10)`), several seeds.

Recovery metrics, `linear` against each robust loss:

* pulls `(theta_hat - theta_true) / sigma_theta_hat`, per parameter and per loss;
* median `|delta theta| / sigma_theta`, and the fraction of SNe for which the
  robust fit is closer to truth than the chi2 fit;
* detection power: the fraction of injected outliers receiving a small final IRLS
  weight.

One summary figure per contamination level, and a short conclusion.

Outcome (in `docs/examples/robust_loss.ipynb`, second part): 200 SNLS
candidates, cadence thinned to <= 30 points and mapped to the shared
megacam6 g/r/i bands (points whose band falls outside the SALT3 spectral
range at their redshift are dropped, as `fit_lc` does; g is thus unavailable
above z ~ 0.51), 4528 points, 3 contamination seeds (147 s of fits, CPU). The
median |pull| (pooled, well-behaved fits: 0.62-0.66 for all losses at 0
outliers) rises to 1.3-1.5 (1 outlier) and 1.7-2.1 (2 outliers) for the
chi2 fit, while tukey stays at 0.5-0.7 and huber/cauchy at 0.7-1.3; the
robust fits are closer to truth than the chi2 fit for 0.90-0.95 of the
supernovae; the final tukey weights flag 0.91-0.94 of the injected outliers
(huber: 0.56-0.66, its weight never reaching 0).

### Stage 2 follow-up - the `residual_weights` API (done)

The detection above recomputed the weights by hand with sncosmo; this is now
the public `saltjax.residual_weights(data, results, targets, ...)`: the
standardised residual and IRLS weight of every point at the fitted
parameters, with the same sigma as the fit (`modelcov` model variance
included), NaN for the points the fit did not use. The notebook detection
cell uses it (weights are then exactly those of the last fit iteration, hence
the slightly different huber/tukey numbers above); the README quick start
shows the two-line robust usage.

## 6. Verification

`nox -s tests` and `ruff` on the worktree *(stage 1: done — 134 tests pass,
ruff clean, docs build warning-free)*.
