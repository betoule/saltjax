"""Robust losses (saltjax.robust) and the robust SALT fit (loss=...)."""
import jax
import numpy as np
import pytest

import saltjax

PARAMS = ["t0", "x0", "x1", "c"]


def add_outliers(data, frac=0.06, amp=(8., 15.), seed=0):
    """Copy of `data` with `frac` of the points shifted by +- amp x fluxerr.

    Returns
    -------
    (outliers_data, index) : the contaminated copy and the index of the
    modified rows.
    """
    rng = np.random.default_rng(seed)
    out = data.copy()
    k = max(1, int(round(frac * len(out))))
    rows = rng.choice(len(out), k, replace=False)
    idx = out.index[rows]
    shifts = rng.choice([-1., 1.], k) * rng.uniform(*amp, k) * out.loc[idx, "fluxerr"].to_numpy()
    out.loc[idx, "flux"] = out.loc[idx, "flux"].to_numpy() + shifts
    return out, idx


@pytest.fixture(scope="module")
def contaminated(simulation):
    """(data, targets): the simulation fixture with ~6% of the points shifted by 8-15 sigma."""
    data, targets = simulation
    return add_outliers(data, frac=0.06, amp=(8., 15.), seed=1234)[0], targets


# ============ #
#
#   losses
#
# ============ #
@pytest.mark.parametrize("loss", sorted(saltjax.robust.LOSSES))
def test_weight_at_zero_is_one(loss):
    weight = saltjax.robust.get_loss(loss)
    np.testing.assert_allclose(np.asarray(weight(jax.numpy.array([0., 1e-12, -1e-9]), 1.)), 1.,
                               rtol=1e-4)


def test_linear_weight_is_one():
    weight = saltjax.robust.get_loss("linear")
    z = np.array([-1e6, -3., 0., 2., 1e6])
    np.testing.assert_array_equal(np.asarray(weight(z, 1.)), 1.)


@pytest.mark.parametrize("loss", ["huber", "soft_l1", "cauchy", "tukey"])
def test_weight_decreases_and_symmetric(loss):
    weight = saltjax.robust.get_loss(loss)
    z = jax.numpy.linspace(0., 6., 61)
    w = np.asarray(weight(z, 1.))
    assert np.all(w <= 1. + 1e-12) and np.all(w >= 0.)
    assert np.all(np.diff(w) <= 1e-12)                          # non-increasing
    np.testing.assert_allclose(np.asarray(weight(-z, 1.)), w)   # even


@pytest.mark.parametrize("loss", sorted(saltjax.robust.LOSSES))
def test_weight_scaling(loss):
    """the losses only depend on z / f_scale."""
    weight = saltjax.robust.get_loss(loss)
    z, f_scale = jax.numpy.array([0., 0.7, 2., 5., 20.]), 2.5
    np.testing.assert_allclose(np.asarray(weight(z, f_scale)),
                               np.asarray(weight(z / f_scale, 1.)), rtol=1e-6)


def test_tukey_cutoff():
    weight = saltjax.robust.get_loss("tukey")
    z = jax.numpy.array([4.5, 4.68, 4.685, 5., 100.])
    w = np.asarray(weight(z, 1.))
    assert (w[:2] > 0).all() and (w[2:] == 0).all()


def test_weight_jit_and_large_residual():
    for weight in saltjax.robust.LOSSES.values():
        w = jax.jit(weight)(jax.numpy.array([0., 1., 1e6]), 1.)
        assert np.all(np.isfinite(w)) and np.all(w >= 0.)


def test_unknown_loss_raises():
    with pytest.raises(ValueError, match="loss must be"):
        saltjax.robust.get_loss("robust")


# ============ #
#
#   robust fit
#
# ============ #
def test_linear_loss_is_the_default(simulation):
    """loss='linear' must give bit-for-bit the same fit as no loss argument."""
    data, targets = simulation
    ref = saltjax.fit.fit_salt(data, targets, modelcov=False)
    lin = saltjax.fit.fit_salt(data, targets, modelcov=False, loss="linear")
    for col in PARAMS + [f"{p}_err" for p in PARAMS] + ["chi2"]:
        np.testing.assert_array_equal(lin[col].to_numpy(), ref[col].to_numpy())
    assert "robust_loss" not in lin.columns


def test_bad_loss_raises(simulation):
    data, targets = simulation
    with pytest.raises(ValueError, match="loss must be"):
        saltjax.fit.fit_salt(data, targets, modelcov=False, loss="student")


@pytest.mark.parametrize("loss", ["huber", "soft_l1", "cauchy", "tukey"])
@pytest.mark.parametrize("modelcov", [False, True])
def test_robust_recovers_better_with_outliers(simulation, contaminated, modelcov, loss):
    """With ~6% of the points at 8-15 sigma, the robust losses must recover
    x0, x1 and c closer to the truth (median normalised deviation) than the chi2."""
    data, targets = simulation
    cont, _ = contaminated
    clean = saltjax.fit.fit_salt(data, targets, modelcov=modelcov)
    sigma = clean[[f"{p}_err" for p in ["x0", "x1", "c"]]].to_numpy()

    def deviation(res):
        fit = res[["x0", "x1", "c"]].to_numpy()
        truth = targets.loc[res.index, ["x0", "x1", "c"]].to_numpy()
        return np.abs(fit - truth) / sigma

    lin = deviation(saltjax.fit.fit_salt(cont, targets, modelcov=modelcov))
    rob = deviation(saltjax.fit.fit_salt(cont, targets, modelcov=modelcov, loss=loss,
                                         f_scale=2.0))
    assert np.all(np.median(rob, axis=0) < np.median(lin, axis=0)), (loss, modelcov)
    assert np.all(np.median(rob, axis=0) < 1.5), (loss, modelcov)     # ~ within the clean-fit sigma


def test_robust_clean_data_close_to_linear(simulation):
    """On clean data a robust loss must stay close to the chi2 fit."""
    data, targets = simulation
    lin = saltjax.fit.fit_salt(data, targets, modelcov=False)
    rob = saltjax.fit.fit_salt(data, targets, modelcov=False, loss="huber", f_scale=2.0)
    pull = ((rob[PARAMS] - lin.loc[rob.index, PARAMS]) / lin[[f"{p}_err" for p in PARAMS]].to_numpy())
    assert pull.abs().to_numpy().max() < 0.1


def test_fit_lc_passes_loss_and_validates(simulation):
    data, targets = simulation
    res = saltjax.fit_lc(data, targets, source="salt2", modelcov=False, loss="huber")
    assert "robust_loss" in res.columns and res["valid"].all()
    with pytest.raises(ValueError, match="loss must be"):
        saltjax.fit_lc(data, targets, source="salt2", loss="nope")
    with pytest.raises(TypeError, match="loss"):       # loss is a SALT-only option
        saltjax.fit_lc(data, targets, source="hsiao", loss="huber")
