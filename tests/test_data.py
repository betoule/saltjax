import numpy as np
import pytest
import sncosmo

from saltjax.effects import get_effects
from saltjax import data as sjdata

BANDS = ["bessellb", "bessellv", "bessellr"]
# a near-infrared band out of the SALT2 wavelength range, defined locally (no download)
NIR_BAND = "saltjax_test_nir"
sncosmo.register(sncosmo.Bandpass([11_000., 11_500., 13_000., 13_500.], [0., 1., 1., 0.], name=NIR_BAND),
                 force=True)


@pytest.fixture(scope="module")
def band_info():
    """The band info of select_covered_points and get_lightcurve_arrays."""
    bands = BANDS + [NIR_BAND]
    _, _, _, band_range = sjdata.pad_band_grids(sjdata.get_band_grids(bands))
    src = sncosmo.get_source("salt2")
    return dict(bands=bands, band_range=band_range, wave_range=(src.minwave(), src.maxwave()))


# tests for the func check_magsys
def test_check_magsys(simulation):
    data, _ = simulation
    sjdata.check_magsys(data)                       # all 'ab': no error
    sjdata.check_magsys(data.drop(columns="zpsys"))  # no zpsys: assumed 'ab'
    with pytest.raises(NotImplementedError):
        sjdata.check_magsys(data.assign(zpsys="vega"))


# tests for the func get_time_key
def test_get_time_key(simulation):
    data, _ = simulation
    assert sjdata.get_time_key(data) == "time"
    assert sjdata.get_time_key(data.rename(columns={"time": "mjd"})) == "mjd"
    with pytest.raises(ValueError):
        sjdata.get_time_key(data.drop(columns="time"))


# tests for the func get_target_position
def test_get_target_position(simulation):
    data, targets = simulation
    indexes = list(targets.index[::-1])             # reversed order
    position = sjdata.get_target_position(data, indexes)
    assert position.shape == (len(data),)
    assert np.all(np.asarray(indexes)[position] == data.index.get_level_values(0))


# tests for the func get_lightcurve_slots
def test_get_lightcurve_slots():
    position = np.array([1, 0, 1, 1, 0])
    slot, npoints_max = sjdata.get_lightcurve_slots(position, pad_to=4)
    assert list(slot) == [0, 0, 1, 2, 1], "points must keep their order within each target"
    assert npoints_max == 4

    slot, npoints_max = sjdata.get_lightcurve_slots(np.array([], int), pad_to=4)
    assert len(slot) == 0 and npoints_max == 4


# tests for the func select_phase_range
def test_select_phase_range(simulation):
    data, targets = simulation
    position = sjdata.get_target_position(data, list(targets.index))
    t0, z = targets["t0"].to_numpy(), targets["z"].to_numpy()
    selected, position_sel = sjdata.select_phase_range(data, position, t0, z, (-10, 40))
    phase = (selected["time"].to_numpy() - t0[position_sel]) / (1 + z[position_sel])
    assert len(selected) == len(position_sel) < len(data)
    assert np.all((phase >= -10) & (phase <= 40))


# tests for the func select_covered_points
def test_select_covered_points_warns(simulation, band_info):
    data, targets = simulation
    data = data.copy()
    data.loc[data.index[:5], "band"] = NIR_BAND      # out of the SALT2 wavelength range
    position = sjdata.get_target_position(data, list(targets.index))
    effects = get_effects(targets)
    with pytest.warns(UserWarning, match="5 points dropped"):
        selected, position_sel = sjdata.select_covered_points(data, position, band_info,
                                                              targets["z"].to_numpy(), effects)
    assert len(selected) == len(position_sel) == len(data) - 5


# tests for the func get_lightcurve_arrays
def test_get_lightcurve_arrays(simulation, band_info):
    data, targets = simulation
    position = sjdata.get_target_position(data, list(targets.index))
    arrays = sjdata.get_lightcurve_arrays(data, position, len(targets), band_info["bands"], pad_to=16)
    assert set(arrays) == set(sjdata.LC_KEYS)
    assert arrays["flux"].shape[0] == len(targets) and arrays["flux"].shape[1] % 16 == 0
    assert arrays["mask"].sum() == len(data)
    assert np.all(arrays["err"] > 0), "padded points must have err > 0"


