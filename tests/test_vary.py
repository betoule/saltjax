"""Fit a subset of the parameters (`vary`), as ``sncosmo.fit_lc(data, model, vary)``."""

import numpy as np
import pandas
import pytest

import saltjax
from saltjax.fit import fit_salt

PARAMS = ["t0", "x0", "x1", "c"]


def assert_pulls(results, truth, params, nsigma=4.):
    """The fitted parameters must be within nsigma of the truth."""
    for p in params:
        pull = (results[p].to_numpy(float) - truth[p].to_numpy(float)) / results[f"{p}_err"].to_numpy(float)
        assert (np.abs(pull) < nsigma).all(), f"{p}: max |pull| {np.abs(pull).max():.1f}"


def test_fixed_t0_is_not_fitted(simulation):
    """t0 comes back exactly as given, with zero error and covariance row/column."""
    data, targets = simulation
    results = saltjax.fit_lc(data, targets, vary=["x0", "x1", "c"])

    np.testing.assert_array_equal(results["t0"].to_numpy(float), targets.loc[results.index, "t0"])
    np.testing.assert_array_equal(results["t0_err"].to_numpy(float), 0.0)
    for q in PARAMS:
        np.testing.assert_array_equal(results[f"cov_t0{q}"].to_numpy(float), 0.0)
        np.testing.assert_array_equal(results[f"cov_{q}t0"].to_numpy(float), 0.0)
    assert results["converged"].all()
    assert results["valid"].all()
    assert_pulls(results, targets.loc[results.index], ["x0", "x1", "c"])


def test_fixed_t0_recovers_truth(simulation):
    """At the true t0, (x0, x1, c) are recovered; ndof is one less than the free fit."""
    data, targets = simulation

    fixed = saltjax.fit_lc(data, targets, vary=["x0", "x1", "c"])
    free = saltjax.fit_lc(data, targets)

    assert_pulls(fixed, targets.loc[fixed.index], ["x0", "x1", "c"])
    assert (fixed["ndof"].to_numpy(int) == free["ndof"].to_numpy(int) + 1).all()


def test_vary_subsets_consistent(simulation):
    """Every vary subset recovers x0, and returns the fixed parameters untouched."""
    data, targets = simulation

    for vary in (["x0", "x1", "c"], ["x0", "c"], ["x0"]):
        results = saltjax.fit_lc(data, targets, vary=vary)
        truth = targets.loc[results.index]
        assert_pulls(results, truth, ["x0"])
        for p in (p for p in PARAMS if p not in vary):
            np.testing.assert_array_equal(results[p].to_numpy(float), truth[p])
            np.testing.assert_array_equal(results[f"{p}_err"].to_numpy(float), 0.0)


def test_guess_scan_keeps_fixed_t0(simulation):
    """guess='data' scans t0/c for the start: the fixed t0 never moves."""
    data, targets = simulation

    results = saltjax.fit_lc(data, targets, vary=["x0", "x1", "c"], guess="data")

    np.testing.assert_array_equal(results["t0"].to_numpy(float), targets.loc[results.index, "t0"])
    assert results["converged"].all()


def test_robust_loss_at_fixed_t0(simulation):
    """tukey at fixed t0: robust_loss reported, chi2 standard."""
    data, targets = simulation

    results = saltjax.fit_lc(data, targets, vary=["x0", "x1", "c"], loss="tukey", f_scale=1.0)

    assert "robust_loss" in results.columns
    assert_pulls(results, targets.loc[results.index], ["x0"])
    # weights <= 1: the robust objective never exceeds the chi2 of the same parameters
    assert (results["robust_loss"].to_numpy(float) <= results["chi2"].to_numpy(float) + 1e-9).all()


def test_residual_weights_at_fixed_t0(simulation):
    """residual_weights works with the results of a fixed-t0 fit."""
    data, targets = simulation

    results = saltjax.fit_lc(data, targets, vary=["x0", "x1", "c"], loss="tukey")
    _, w = saltjax.residual_weights(data, results, targets, loss="tukey")

    used = w.notna()
    assert used.any()
    assert ((w[used] >= 0.) & (w[used] <= 1.)).all()


def test_vary_validation(simulation):
    """Unknown or empty vary raise ValueError."""
    data, targets = simulation
    with pytest.raises(ValueError, match="vary"):
        saltjax.fit_lc(data, targets, vary=["x0", "amplitude"])
    with pytest.raises(ValueError, match="vary"):
        saltjax.fit_lc(data, targets, vary=[])


def test_fixed_without_column_raises(simulation):
    """A fixed parameter must have a column in targets."""
    data, targets = simulation
    targets = targets.drop(columns=["t0"])
    with pytest.raises(ValueError, match="t0"):
        saltjax.fit_lc(data, targets, vary=["x0", "x1", "c"])


def test_fit_lc_passes_vary_to_fit_salt(simulation):
    """fit_lc(..., vary=...) is fit_salt(..., vary=...)."""
    data, targets = simulation

    direct = fit_salt(data, targets, vary=["x0", "x1", "c"])
    through = saltjax.fit_lc(data, targets, vary=["x0", "x1", "c"])

    pandas.testing.assert_frame_equal(direct, through)
