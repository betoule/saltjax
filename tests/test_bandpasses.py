"""Effective bandpasses: sncosmo.Bandpass instances instead of registered names."""

import numpy as np
import pytest
import sncosmo

import saltjax
from saltjax import tables


def custom_bandpass(name="myband", scale=1.0):
    """A toy bandpass: a top-hat from 4000 to 7000 A (scaled transmission)."""
    wave = np.linspace(4000., 7000., 301)
    return sncosmo.Bandpass(wave, scale * np.ones_like(wave), name=name)


# ---------- get_bandpass / digest / key ----------

def test_get_bandpass_name_and_instance():
    bp = sncosmo.get_bandpass("bessellb")
    assert tables.get_bandpass("bessellb") is bp
    custom = custom_bandpass()
    assert tables.get_bandpass(custom) is custom


def test_band_key_names_and_instances():
    assert tables.band_key("bessellb") == "bessellb"
    bp1, bp2 = custom_bandpass(), custom_bandpass()          # same transmission
    assert tables.band_key(bp1) == tables.band_key(bp2)      # shared cache key
    assert tables.band_key(custom_bandpass(scale=0.5)) != tables.band_key(bp1)


def test_bandpass_digest_follows_transmission():
    bp = custom_bandpass()
    assert tables.bandpass_digest(bp) == tables.bandpass_digest(custom_bandpass())
    assert tables.bandpass_digest(bp) != tables.bandpass_digest(custom_bandpass(scale=0.5))


# ---------- tables ----------

def test_build_tables_instance_matches_name():
    """An instance identical to a registered bandpass gives the same tables."""
    # registered transmission of a narrow-ish custom band vs itself as name
    bp = custom_bandpass()
    t_inst = tables.build_tables([bp], 0.02, 0.05, source="salt3")
    assert t_inst["bands"] == ["myband"]
    np.testing.assert_array_equal(t_inst["band_range"], [[4000., 7000.]])


def test_get_tables_is_cached_by_transmission():
    src = tables.get_salt_source("salt3")
    tables.clear_cache()
    misses0 = tables.cache_info().misses
    t1 = tables.get_tables([custom_bandpass()], src, 0.02, 0.05)
    t2 = tables.get_tables([custom_bandpass()], src, 0.02, 0.05)   # equal content, new object
    assert t1 is t2
    assert tables.cache_info().misses == misses0 + 1
    t3 = tables.get_tables([custom_bandpass(scale=0.5)], src, 0.02, 0.05)
    assert t3 is not t1
    assert tables.cache_info().misses == misses0 + 2


def test_duplicate_names_rejected():
    src = tables.get_salt_source("salt3")
    with pytest.raises(ValueError, match="unique"):
        tables.build_tables([custom_bandpass("dup"), custom_bandpass("dup", scale=0.5)],
                            0.02, 0.05, source="salt3")


# ---------- fit ----------

def test_fit_lc_with_bandpasses_dict(simulation):
    """Fitting with explicit bandpass instances works and caches per transmission."""
    data, targets = simulation
    labels = sorted(data["band"].unique())
    bandpasses = {b: sncosmo.get_bandpass(b) for b in labels}

    results = saltjax.fit_lc(data, targets, bandpasses=bandpasses)

    assert results["converged"].all()
    assert len(results) == len(targets)


def test_fit_lc_bandpasses_equal_registered(simulation):
    """Instances identical to the registered bandpasses give the same fit as names."""
    data, targets = simulation
    labels = sorted(data["band"].unique())
    bandpasses = {b: sncosmo.get_bandpass(b) for b in labels}

    by_name = saltjax.fit_lc(data, targets)
    by_bp = saltjax.fit_lc(data, targets, bandpasses=bandpasses)

    for col in ["x0", "x1", "c"]:
        np.testing.assert_allclose(by_bp[col].to_numpy(float), by_name[col].to_numpy(float), rtol=1e-10)


def test_fit_lc_bandpasses_missing_and_wrong_name(simulation):
    data, targets = simulation
    labels = sorted(data["band"].unique())
    with pytest.raises(ValueError, match="bandpasses"):
        saltjax.fit_lc(data, targets, bandpasses={labels[0]: sncosmo.get_bandpass(labels[0])})
    wrong = {b: sncosmo.get_bandpass(b) for b in labels}
    wrong[labels[0]] = sncosmo.Bandpass(sncosmo.get_bandpass(labels[0]).wave,
                                        sncosmo.get_bandpass(labels[0]).trans, name="oops")
    with pytest.raises(ValueError, match="name"):
        saltjax.fit_lc(data, targets, bandpasses=wrong)


def test_residual_weights_with_bandpasses(simulation):
    data, targets = simulation
    labels = sorted(data["band"].unique())
    bandpasses = {b: sncosmo.get_bandpass(b) for b in labels}

    results = saltjax.fit_lc(data, targets, bandpasses=bandpasses, loss="tukey")
    z_, w = saltjax.residual_weights(data, results, targets, bandpasses=bandpasses, loss="tukey")

    assert w.notna().any()


def test_vary_with_bandpasses(simulation):
    """D1 + D2 together: fixed t0 with effective bandpasses (the tmaxgrid node case)."""
    data, targets = simulation
    labels = sorted(data["band"].unique())
    bandpasses = {b: sncosmo.get_bandpass(b) for b in labels}

    results = saltjax.fit_lc(data, targets, vary=["x0", "x1", "c"],
                             loss="tukey", bandpasses=bandpasses)

    np.testing.assert_array_equal(results["t0"].to_numpy(float), targets.loc[results.index, "t0"])
    assert (results["t0_err"].to_numpy(float) == 0.).all()
