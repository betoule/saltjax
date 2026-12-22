# Pointwise engine benchmark

## Protocol

Measured on 2026-12-22 on Linux x86_64 with Python 3.13.15, JAX 0.12.1,
sncosmo 2.13.2, NumPy 2.5.5, and pandas 3.1.2. JAX x64 was enabled and each
pass ran under an 8 GiB `systemd-run` memory scope.

The baseline is the tables-based engine at commit `06908c9`. The pointwise
column is the current branch, including the documentation cleanup. The pull
request is stacked on `robust-loss`; that commit is used only as the performance
baseline. Each engine ran in a fresh Python process. Three passes were run on
the cleaned branch; the tables below give medians and warm-time ranges over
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
| single | baseline | 2.314 | 1.708 | 0.166 [0.163, 0.169] |
| single | pointwise | 2.004 | 1.680 | 0.015 [0.015, 0.017] |
| single | sncosmo | 0.233 | 0.000 | 0.097 [0.096, 0.136] |
| shared20 | baseline | 2.667 | 1.746 | 0.251 [0.249, 0.279] |
| shared20 | pointwise | 2.250 | 1.755 | 0.121 [0.121, 0.121] |
| shared20 | sncosmo | 2.533 | 0.000 | 2.379 [2.332, 2.487] |
| different20 | baseline | 11.456 | 1.711 | 2.642 [2.630, 2.794] |
| different20 | pointwise | 2.272 | 1.780 | 0.126 [0.125, 0.129] |
| different20 | sncosmo | 2.569 | 0.000 | 2.378 [2.277, 2.412] |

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
| baseline | 10.323 | 1.713 | 8.170 [8.079, 8.231] | 163.4 |
| pointwise | 2.812 | 1.727 | 0.769 [0.739, 0.803] | 15.4 |
| sncosmo | 5.073 | 0.000 | 4.895 [4.737, 5.379] | 97.9 |

## Speedups and numerical checks

Speedups below are ratios of the median warm times; they are approximate, not
confidence intervals.

| Case | Pointwise / baseline | Pointwise / sncosmo |
| --- | ---: | ---: |
| single | 10.7x | 6.3x |
| shared20 | 2.1x | 19.7x |
| different20 | 21.0x | 18.9x |
| tmax grid | 10.6x | 6.4x |

Maximum absolute chi2 differences against the tables baseline were:

| Case | Pointwise vs baseline | sncosmo vs baseline |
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
- The API reference and implementation guide were updated, and Ruff is now
  available through the `dev` extra and `nox -s lint`.

Compatibility note: the pointwise engine replaces the tables/model modules and
uses `spacing` instead of the retired tables-based `dz` option.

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
per-engine JSON files, and logs.
