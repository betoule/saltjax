# Pointwise engine benchmark

## Protocol

Measured on 2026-12-22 on Linux x86_64 with Python 3.13.15, JAX 0.12.1,
sncosmo 2.13.2, NumPy 2.5.5, and pandas 3.1.2. JAX x64 was enabled and each
pass ran under an 8 GiB `systemd-run` memory scope.

The baseline is the tables-based engine at commit `06908c9`. The pointwise
column is the current branch, including the uncertainty and documentation
cleanup. The pull request is stacked on `robust-loss`; that commit is used only
as the performance baseline. Each engine/mode ran in a fresh Python process.
Three passes were run; the tables below give medians and warm-time ranges over
those passes.

All cases use deterministic SALT2 simulations with 60 points per target,
`modelcov=True`, `loss="linear"`, `guess="truth"`, and
`phase_range=[-25, 55]`. The sncosmo reference fits each target separately with
the same source, dust, and wide bounds used by the existing profile benchmark.

| Case | Targets | Bands |
| --- | ---: | --- |
| `single` | 1 | 3 per-SN effective bandpasses |
| `shared20` | 20 | 3 shared registered bandpasses |
| `different20` | 20 | 60 per-SN effective bandpasses |
| `tmax` | 1 | 3 per-SN effective bandpasses; 50 fixed-t0 fits |

For the non-tmax cases, cold time is the first `fit_lc` call or sncosmo batch,
and warm time is the mean of two subsequent full calls/batches. For tmax, cold
and warm times are complete 50-node grids; the grid is centered at the sncosmo
free-fit `t0 = 59044.04814502575`, spans +/-3 days, and varies `x0`, `x1`, and
`c`. Compile time is wall time spent in `compile_all`; sncosmo has no JAX
compilation phase. Warm saltjax times include per-call preparation, while cold
times also include compilation and, for the baseline, table construction.

## Single and 20-target calls

Warm entries are `median [minimum, maximum]` in seconds.

| Case | Engine | Cold total (s) | Compile (s) | Warm call/batch (s) |
| --- | --- | ---: | ---: | ---: |
| single | baseline | 2.314 | 1.692 | 0.161 [0.157, 0.162] |
| single | pointwise, uncertainties=True | 1.927 | 1.613 | 0.017 [0.016, 0.018] |
| single | pointwise, uncertainties=False | 1.709 | 1.389 | 0.015 [0.014, 0.015] |
| single | sncosmo | 0.222 | 0.000 | 0.093 [0.092, 0.094] |
| shared20 | baseline | 2.587 | 1.691 | 0.244 [0.243, 0.245] |
| shared20 | pointwise, uncertainties=True | 2.219 | 1.736 | 0.119 [0.118, 0.120] |
| shared20 | pointwise, uncertainties=False | 1.935 | 1.467 | 0.119 [0.114, 0.121] |
| shared20 | sncosmo | 2.392 | 0.000 | 2.251 [2.243, 2.314] |
| different20 | baseline | 11.303 | 1.730 | 2.588 [2.567, 2.619] |
| different20 | pointwise, uncertainties=True | 2.221 | 1.722 | 0.123 [0.121, 0.124] |
| different20 | pointwise, uncertainties=False | 1.947 | 1.481 | 0.124 [0.122, 0.125] |
| different20 | sncosmo | 2.404 | 0.000 | 2.273 [2.270, 2.294] |

The largest cold-time effect is the 20-target case with 60 band labels: the
baseline spends substantial additional time constructing its tables, whereas
the pointwise engine prepares only the required per-group data. Sncosmo is
fastest for the single-target cold call because it avoids JAX compilation, but
its per-target loop is much slower for 20 targets.

## tmax grid

Warm grid entries are `median [minimum, maximum]` in seconds; the last column
is the median warm time per node in milliseconds.

| Engine | Cold 50-fit grid (s) | Compile (s) | Warm 50-fit grid (s) | Warm per node (ms) |
| --- | ---: | ---: | ---: | ---: |
| baseline | 10.114 | 1.688 | 8.000 [7.974, 8.043] | 160.0 |
| pointwise, uncertainties=True | 2.723 | 1.648 | 0.782 [0.774, 0.785] | 15.6 |
| pointwise, uncertainties=False | 2.486 | 1.431 | 0.747 [0.694, 0.760] | 14.9 |
| sncosmo | 4.712 | 0.000 | 4.582 [4.548, 4.600] | 91.6 |

## Speedups and numerical checks

Speedups below are ratios of the median warm times; they are approximate, not
confidence intervals.

| Case | Pointwise True / baseline | Pointwise False / baseline | Pointwise True / sncosmo |
| --- | ---: | ---: | ---: |
| single | 9.3x | 11.1x | 5.3x |
| shared20 | 2.1x | 2.1x | 18.9x |
| different20 | 21.0x | 20.9x | 18.4x |
| tmax grid | 10.2x | 10.7x | 5.9x |

The pointwise True and False runs produced identical parameters and chi2 in
these tests. False sets `valid=False` and returns NaN output parameter errors
and covariances. With `modelcov=True`, internal refit Hessians are still
computed for the convergence test, so False is not a completely Hessian-free
fit; this explains why its warm-time improvement is small or absent in the
20-target cases while its compile-time reduction is consistent.

Maximum absolute chi2 differences against the tables baseline were:

| Case | Pointwise True/False vs baseline | sncosmo vs baseline |
| --- | ---: | ---: |
| single | 1.25e-6 | 3.95e-4 |
| shared20 | 1.11e-5 | 2.22e-2 |
| different20 | 1.11e-5 | 1.97e-2 |
| tmax grid | 2.80e-5 | 4.88e-2 |

All engines selected tmax grid node 25. The sncosmo differences are independent
optimizer differences; the pointwise/baseline agreement is at the `1e-5` level
or better in these simulations.

## What changed and why

- The pointwise engine builds per-point model data once per `(target, band)`
  group instead of maintaining upstream tables per band and redshift.
- Targets are batched by lightcurve length, and shape-specific JAX kernels run
  the same Levenberg–Marquardt and model-covariance refit procedure.
- Per-group preparation avoids repeating band integrals for points sharing a
  target and band, which is especially beneficial when every SN has different
  effective bandpasses.
- `uncertainties=False` skips the output Hessian and its covariance/error
  assembly while preserving the default fit trajectory.
- The API reference and implementation guide were updated, and Ruff is now
  available through the `dev` extra and `nox -s lint`.

Compatibility note: this branch intentionally removes the tables/model modules
and replaces the retired tables-based `dz` option with `spacing`. It is not a
claim of drop-in compatibility with the baseline's complete Python API; a
strict compatibility shim would be a separate change.

## Reproduction

```bash
git worktree add /tmp/opencode/saltjax-base 06908c9
.venv/bin/python benchmarks/compare_engines.py prepare \
  --workdir /tmp/opencode/saltjax-engine-benchmark
.venv/bin/python benchmarks/compare_engines.py run \
  --workdir /tmp/opencode/saltjax-engine-benchmark \
  --baseline-src /tmp/opencode/saltjax-base/src \
  --cases single shared20 different20 tmax \
  --engines baseline pointwise sncosmo --warm-runs 2
```

Use a new workdir for each repeated pass. Each pass writes `results.json`,
per-engine JSON files, and logs. The sncosmo reference always computes its
usual covariance; there is no sncosmo equivalent of the saltjax
`uncertainties=False` output option.
