"""Wall-time benchmark of the SALT fit (chi2), to check that options such as the
robust losses add no cost when they are not used (`loss="linear"`).

Simulates a batch of SALT3 supernovae, packs it and times `fit_batches`
(the first call compiles, the others run the cached compiled fits). Compare
two versions of the code by running the same script with `PYTHONPATH` pointing
to the other source tree (only needs the saltjax public API of both):

    python benchmarks/fit_linear.py                       # this checkout
    PYTHONPATH=/path/to/old/src python benchmarks/fit_linear.py   # the baseline

Measured on 2026-12-07 (CPU, 100 targets x 40 points, megacam g/r/i, 4 batches,
branch robust-loss versus its main@9c1ad6d base, 8 alternating rounds of 7
cached runs): compile 3030 vs 3007 ms, cached fits 1116 +/- 24 vs 1127 +/- 15
ms mean — no significant difference (~1% machine noise).
Re-measured on 2026-12-09 after the `vary` and effective-bandpass changes and
the audit cleanup, 2 alternating rounds each: compile 2215/2352 vs 2222/2173 ms,
cached fits 839/837 vs 827/843 ms mean — no significant difference.
"""
import argparse
import time

import numpy as np
import pandas as pd
import sncosmo

from saltjax.fit import (get_salt_source, get_tables, phase_grids, pack_lightcurves,
                         select_fittable, get_initial_theta, get_batches, fit_batches)
from saltjax.fitter import enable_x64


def simulate(n, npoints, bands, zp=25., seed=123):
    rng = np.random.default_rng(seed)
    rows, idx, truth_rows = [], [], []
    for i in range(n):
        z = rng.uniform(0.25, 0.45)
        t0 = 59_000. + rng.uniform(0, 50.)
        x0 = 10 ** rng.uniform(-4.2, -3.4)
        x1, c, mwebv = rng.normal(0., 1.), rng.normal(0., .1), rng.uniform(0., .1)
        model = sncosmo.Model(sncosmo.get_source("salt3"), effects=[sncosmo.CCM89Dust()],
                              effect_names=["mw"], effect_frames=["obs"])
        model.set(z=z, t0=t0, x0=x0, x1=x1, c=c, mwebv=mwebv)
        time_ = t0 + np.sort(rng.uniform(-10, 40, npoints)) * (1 + z)
        band = rng.choice(bands, npoints)
        flux = model.bandflux(band, time_, zp=zp, zpsys="ab")
        fluxerr = 0.02 * flux.max() + 0.02 * np.abs(flux)
        rows += list(zip(time_, band, flux + rng.normal(0, fluxerr), fluxerr))
        idx += [(i, j) for j in range(npoints)]
        truth_rows.append((z, t0, x0, x1, c))
    data = pd.DataFrame(rows, columns=["time", "band", "flux", "fluxerr"],
                        index=pd.MultiIndex.from_tuples(idx, names=["index", "index_obs"]))
    data["zp"], data["zpsys"] = zp, "ab"
    targets = pd.DataFrame(truth_rows, columns=["z", "t0", "x0", "x1", "c"],
                           index=pd.Index(range(n), name="index"))
    return data, targets


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--targets", type=int, default=100)
    ap.add_argument("--points", type=int, default=40)
    ap.add_argument("--runs", type=int, default=10)
    args = ap.parse_args()

    data, targets = simulate(args.targets, args.points, ["megacam6::g", "megacam6::r", "megacam6::i"])
    src = get_salt_source("salt3", None)
    tables = get_tables(sorted(data["band"].unique()), src,
                        targets["z"].min(), targets["z"].max())
    grid, nbands = phase_grids(tables), len(tables["bands"])

    with enable_x64(True):
        packed = pack_lightcurves(data, targets, tables)
        fittable = select_fittable(packed)
        theta_in, scan = get_initial_theta(packed, targets)
        batches = get_batches(packed, theta_in, fittable)

        ts = []
        for _ in range(args.runs):
            t0 = time.perf_counter()
            fit_batches(batches, grid, nbands, scan)
            ts.append((time.perf_counter() - t0) * 1e3)

    cached = sorted(ts[1:])
    print(f"{args.targets} targets x {args.points} points, {len(batches)} batches")
    print(f"compile + first fit: {ts[0]:.0f} ms")
    print(f"cached fits (n={len(cached)}): mean {np.mean(cached):.1f} ms, "
          f"median {cached[len(cached) // 2]:.1f} ms, "
          f"p10 {cached[len(cached) // 10]:.0f} ms, p90 {cached[9 * len(cached) // 10]:.0f} ms")
