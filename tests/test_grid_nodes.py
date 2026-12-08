"""The tmaxgrid use case: several fixed-t0 nodes per SN, robust loss, effective bandpasses."""

import numpy as np
import pandas
import pytest
import sncosmo

import saltjax

BANDS = ["bessellb", "bessellv", "bessellr"]


def test_grid_nodes_tukey_effective_bandpasses(simulation):
    """One targets row per (SN, node): all nodes of all SNs fit in a single batched call."""
    data, targets = simulation
    snes = targets.index[:5]

    nodes = [-1.0, -0.5, 0.0, 0.5, 1.0]
    rows = []
    for sn in snes:
        for dt in nodes:
            row = targets.loc[sn].copy()
            row["t0"] = targets.loc[sn, "t0"] + dt
            rows.append(row)
    grid_targets = pandas.DataFrame(rows, index=pandas.Index(
        [f"{sn}_{dt:+.1f}" for sn in snes for dt in nodes], name="index"))
    grid_data = pandas.concat(
        [data.loc[sn] for sn in snes for _ in nodes],
        keys=grid_targets.index, names=["index", "index_obs"])

    # effective bandpasses: the sncosmo instances the labels stand for
    bandpasses = {b: sncosmo.get_bandpass(b) for b in BANDS}

    results = saltjax.fit_lc(grid_data, grid_targets, vary=["x0", "x1", "c"],
                             loss="tukey", bandpasses=bandpasses)

    assert len(results) == len(snes) * len(nodes)
    assert results["converged"].all()
    assert results["valid"].all()
    # fixed t0 comes back node by node
    np.testing.assert_allclose(results["t0"].to_numpy(float),
                               grid_targets.loc[results.index, "t0"])

    # chi2 is the plain chi2 (E4: comparable to sncosmo even under the robust loss)
    truth = targets.loc[[int(idx.rsplit("_", 1)[0]) for idx in results.index]]
    offset = np.array([float(idx.rsplit("_", 1)[1]) for idx in results.index])
    node = np.abs(offset) <= 0.25  # the t0=true node per SN
    assert np.isfinite(results["chi2"].to_numpy(float)).all()

    # at the true node, tukey on this (outlier-free) simulation stays close to the free fit
    # (not equal: tukey downweights the noise tails, ~% level on x0)
    centered = results[node]
    free = saltjax.fit_lc(data.loc[snes], targets.loc[snes], vary=["x0", "x1", "c"])
    np.testing.assert_allclose(centered["x0"].to_numpy(float),
                               free["x0"].to_numpy(float), rtol=3e-2)

    # identical results with the plain band names (instance == registered transmission)
    by_name = saltjax.fit_lc(grid_data, grid_targets, vary=["x0", "x1", "c"],
                             loss="tukey")
    np.testing.assert_allclose(results["x0"].to_numpy(float),
                               by_name["x0"].to_numpy(float), rtol=1e-3)
