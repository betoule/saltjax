"""SALT2 / SALT3 model tables: surfaces, band grids and model covariance.

The SALT band flux is linear in the (phase, wavelength) surfaces, so the
surfaces are band-integrated at their native phase nodes (per target, with its
effects, see :func:`saltjax.data.band_integrals`); the color law is written as
an exact band-mean factor times a power series of the deviation from that
mean. The model covariance does not depend on the effects and is tabulated on
a redshift grid.

sncosmo interpolates the surfaces with a bicubic convolution, which becomes
bilinear (in both dimensions) when the phase is in the first or last interval
of the grid. The tables are therefore built from the raw grid files with the
same kernel in wavelength: cubic at every phase node ("regular" tables), and
linear for the two nodes of each edge interval ("edge" tables).
"""

import hashlib
import math
import os
from functools import lru_cache

import numpy as np
from scipy import sparse
import sncosmo
from sncosmo.constants import HC_ERG_AA
from sncosmo.utils import integration_grid
from sncosmo.models import read_griddata_ascii

from .kernel import kernel_weights

from .data import (LN10_04, EDGE_NODES, get_bandpass, bandpass_digest,
                   get_band_grids, pad_band_grids)
from .fitter import (Surface, load_surfaces, check_surface_grids, _variance_keys,
                     get_salt_source, get_modeldir, get_ncolor_terms,
                     _SOURCE_KINDS, _SURFACE_FILES)

__all__ = ["get_salt_source", "build_tables", "get_tables",
           # building blocks
           "Surface", "load_surfaces", "check_surface_grids", "get_modeldir", "get_ncolor_terms",
           "get_band_grids", "get_bandpass", "bandpass_digest", "band_key",
           "get_max_colorlaw_deviation", "get_covariance_tables", "pad_band_grids",
           "clear_cache", "cache_info"]










def band_key(band):
    """Hashable identity of a band for the table cache of :func:`get_tables`.

    A name maps to itself; a bandpass instance maps to a ``(name, digest)``
    key, so that two identical effective bandpasses share their tables even
    when they are different objects (a survey builds them per observation),
    while same-named bandpasses with different transmissions do not.
    """
    if not isinstance(band, sncosmo.Bandpass):
        return band
    return (band.name or "", bandpass_digest(band))


# band_key -> bandpass instance, for the cached build of custom bandpasses
# (lru_cache keys must be hashable; the instances are resolved through here)
_CUSTOM_BANDPASSES = {}


def _register_bandpasses(bandpasses):
    """Set {band_key: instance} for _get_cached_tables_ to resolve.

    Replaces (not updates) the registry: the instances are only resolved by
    the :func:`get_tables` call that registers them — a cache hit resolves
    nothing, a miss resolves the keys of the same call — so this stays bounded
    when a survey builds thousands of distinct effective bandpasses.
    """
    _CUSTOM_BANDPASSES.clear()
    _CUSTOM_BANDPASSES.update(bandpasses)


def _resolve_band(key):
    """Band name or registered instance for a cache key (see :func:`band_key`)."""
    return _CUSTOM_BANDPASSES[key] if isinstance(key, tuple) else key


# ================== #
#                    #
#   Tables           #
#                    #
# ================== #
def build_tables(bands, zmin, zmax, source="salt2", version=None, modeldir=None,
                 c_max=1.5, dz=2.5e-4, spacing=5.):
    """Prepare the SALT2 / SALT3 model for the given bands and redshift range.

    The band fluxes are integrated per target (see
    :func:`saltjax.data.band_integrals`) from the band integration grids and
    the M0/M1 surfaces returned here. The model covariance, which does not
    depend on the effects (as in sncosmo), is tabulated on a redshift grid.

    This:

    1. loads the source surfaces (:func:`load_surfaces`) and checks their grids,
    2. builds the band integration grids (:func:`get_band_grids`),
    3. sets the number of color terms needed up to `c_max`
       (:func:`get_ncolor_terms`),
    4. tabulates the model covariance on the redshift grid
       (:func:`get_covariance_tables`),
    5. pads the band grids to a common length (:func:`pad_band_grids`).

    Parameters
    ----------
    bands : list of str or sncosmo.Bandpass
        Bandpasses: names of the sncosmo-registered bandpasses, or
        ``sncosmo.Bandpass`` instances (e.g. effective bandpasses built
        from a survey filterlib). The ``name`` of an instance labels the
        observations in the 'band' column of the data (like the str bands);
        it must be unique among the bands.

    zmin, zmax : float
        Redshift range to tabulate.

    source : str or sncosmo.SALT2Source or sncosmo.SALT3Source, optional
        SALT2 or SALT3 source (name or instance, see :func:`get_salt_source`).
        The default is 'salt2'.

    version : str or None, optional
        Version of the source, if given by name. The default is None (latest).

    modeldir : str or None, optional
        Directory of the source files (with sncosmo's default file names).
        If None, it is found from the sncosmo registry, so it is required
        for a source that is not registered in sncosmo. The default is None.

    c_max : float, optional
        Maximum absolute SALT color to support exactly (sets the number of
        color terms). The default is 1.5.

    dz : float, optional
        Redshift step of the model-covariance tables. The default is 2.5e-4.

    spacing : float, optional
        Wavelength step of the band integration, in Angstrom (sncosmo's
        ``MODEL_BANDFLUX_SPACING``). The default is 5.

    Returns
    -------
    dict
        The model-covariance tables (``F``, ``V``, ``CD``) and their grids;
        arrays ending with 'e' (``Fe``, ``Ve``) hold the edge-interval nodes
        (see :data:`EDGE_NODES`). The band integration grids (``band_wave``,
        ``band_base``, ``band_wgt``, zero-padded to the same length), the
        M0/M1 surfaces at their nodes (``M``, ``M_wave``) and the number of
        color terms ``nc``. ``relative_var`` is True for SALT2 (model
        variance relative to M0, with an error scaling) and False for SALT3
        (model variance in flux units: ``F`` then holds band averages and the
        error scaling is 1).

    Raises
    ------
    NotImplementedError
        If the source grids are not supported (non-uniform phase grids, M0
        and M1 not sharing their grid, or LCRV and errscale grids not sharing
        their phase nodes).
    """
    # Source
    src = get_salt_source(source, version)
    kind = _SOURCE_KINDS[type(src)]
    relative_var = kind == "salt2"     # SALT2: variance relative to M0; SALT3: in flux units
    modeldir = get_modeldir(src) if modeldir is None else modeldir
    surfaces = load_surfaces(modeldir, kind, src._SCALE_FACTOR)
    check_surface_grids(surfaces)

    # Bands and color terms
    zgrid = np.arange(max(zmin - 3 * dz, 0.), zmax + 4 * dz, dz)  # margin for the kernel
    band_grids = get_band_grids(bands, spacing=spacing)
    xmax = abs(LN10_04) * c_max * get_max_colorlaw_deviation(src, band_grids, zgrid)
    ncolor = get_ncolor_terms(xmax)

    # Model covariance on the redshift grid
    F, Fe, V, Ve, CD = get_covariance_tables(surfaces, band_grids, zgrid, src,
                                             relative_var=relative_var, spacing=spacing)

    band_wave, band_base, band_wgt, band_range = pad_band_grids(band_grids)
    labels = [band if isinstance(band, str) else band.name for band in bands]
    if len(set(labels)) != len(labels):
        raise ValueError(f"band names must be unique when bandpass instances are used: {labels}")
    return dict(F=F, Fe=Fe, V=V, Ve=Ve, CD=CD,
                M=np.stack([surfaces["M0"].values, surfaces["M1"].values]), M_wave=surfaces["M0"].wave,
                band_wave=band_wave, band_base=band_base, band_wgt=band_wgt,
                zgrid=zgrid, phM=surfaces["M0"].phase, phV=surfaces["LCRV00"].phase, bands=labels,
                band_range=band_range, wave_range=(src.minwave(), src.maxwave()),
                nc=ncolor, relative_var=relative_var, source=src)




def get_max_colorlaw_deviation(source, band_grids, zgrid):
    """Get the largest deviation of the color law from its band mean.

    Parameters
    ----------
    source : sncosmo.SALT2Source or sncosmo.SALT3Source
        SALT source.

    band_grids : list of dict
        Output of :func:`get_band_grids`.

    zgrid : numpy.ndarray
        Redshifts.

    Returns
    -------
    float
        Largest ``|CL - CLb|`` over the bands and redshifts.
    """
    a = 1. / (1. + zgrid)
    deviation = 0.
    for grid_ in band_grids:
        rest_wave = grid_["wave"][None, :] * a[:, None]                    # (nz, nlambda)
        colorlaw = source._colorlaw(rest_wave.ravel()).reshape(len(zgrid), -1)
        colorlaw_mean = (colorlaw * grid_["wgt"]).sum(1, keepdims=True) / grid_["wgt"].sum()
        deviation = max(deviation, np.abs(colorlaw - colorlaw_mean).max())
    return deviation


def get_covariance_tables(surfaces, band_grids, zgrid, source, relative_var=True, spacing=5.):
    """Tabulate the model covariance of each band on a redshift grid.

    Computed as sncosmo does, in the rest-frame (shifted) band: band integral
    (SALT2) or band average (SALT3) of M0 and M1, and the variance surfaces
    at the band effective wavelength.

    Parameters
    ----------
    surfaces : dict
        Output of :func:`load_surfaces`.

    band_grids : list of dict
        Output of :func:`get_band_grids`.

    zgrid : numpy.ndarray
        Redshifts.

    source : sncosmo.SALT2Source or sncosmo.SALT3Source
        SALT source (for its color dispersion).

    relative_var : bool, optional
        True for SALT2 (variance relative to M0: band integrals), False for
        SALT3 (band averages). The default is True.

    spacing : float, optional
        Wavelength step of the integration [A]. The default is 5.

    Returns
    -------
    F : numpy.ndarray
        M0 and M1 in each rest-frame band, shape (nz, nbands, 2, nphase).

    Fe : numpy.ndarray
        Same at the edge phase nodes (linear in wavelength), shape (nz, nbands, 2, 4).

    V : numpy.ndarray
        LCRV00, LCRV11, LCRV01 and errscale, shape (nz, nbands, 4, nphase_var).

    Ve : numpy.ndarray
        Same at the edge phase nodes, shape (nz, nbands, 4, 4).

    CD : numpy.ndarray
        Color dispersion, shape (nz, nbands).
    """
    edge = list(EDGE_NODES)
    variance_keys = _variance_keys(surfaces)
    a = 1. / (1. + zgrid)
    nz, nbands = len(zgrid), len(band_grids)
    nphase, nphase_var = len(surfaces["M0"].phase), len(surfaces["LCRV00"].phase)

    F = np.zeros((nz, nbands, 2, nphase))
    Fe = np.zeros((nz, nbands, 2, 4))
    V = np.zeros((nz, nbands, 4, nphase_var))
    Ve = np.zeros((nz, nbands, 4, 4))
    CD = np.zeros((nz, nbands))
    for iband, grid_ in enumerate(band_grids):
        # rest-frame band at each redshift, and its integration grid
        rest_bands = [grid_["bp"].shifted(a_) for a_ in a]
        rest_grids = [integration_grid(band_.minwave(), band_.maxwave(), spacing) for band_ in rest_bands]
        rest_wave = np.concatenate([wave_ for wave_, _ in rest_grids])
        rest_wgts = [band_(wave_) * wave_ for band_, (wave_, _) in zip(rest_bands, rest_grids)]
        # SALT2: band integral; SALT3: band average
        weight = np.concatenate([wgt_ * dwave_ / HC_ERG_AA if relative_var else wgt_ / wgt_.sum()
                                 for wgt_, (_, dwave_) in zip(rest_wgts, rest_grids)])
        starts = np.cumsum([0] + [len(wave_) for wave_, _ in rest_grids[:-1]])  # first point per redshift

        for k, key in enumerate(("M0", "M1")):
            F[:, iband, k] = np.add.reduceat(surfaces[key].get_values(rest_wave) * weight, starts, axis=1).T
            Fe[:, iband, k] = np.add.reduceat(surfaces[key].get_values(rest_wave, edge, linear=True) * weight,
                                              starts, axis=1).T

        # variance surfaces at the band effective wavelength
        wave_eff = np.array([band_.wave_eff for band_ in rest_bands])
        for j, key in enumerate(variance_keys):
            V[:, iband, j] = surfaces[key].get_values(wave_eff).T
            Ve[:, iband, j] = surfaces[key].get_values(wave_eff, edge, linear=True).T
        if "errscale" not in surfaces:       # SALT3: no error scaling
            V[:, iband, 3] = Ve[:, iband, 3] = 1.

        CD[:, iband] = source._colordisp(wave_eff)

    return F, Fe, V, Ve, CD




# ================== #
#                    #
#   Cache            #
#                    #
# ================== #
def get_tables(bands, source, zmin, zmax, c_max=1.5, dz=2.5e-4, modeldir=None):
    """Get tables covering the given ranges (cached).

    The redshift range is snapped to a 0.01 grid, so that similar calls
    share the same (cached) tables.

    Parameters
    ----------
    bands : list of str or sncosmo.Bandpass
        Bandpasses: names of the sncosmo-registered bandpasses, or
        ``sncosmo.Bandpass`` instances (e.g. effective bandpasses built from
        a survey filterlib). Instances are cached by a digest of their
        transmission (see :func:`band_key`).

    source : sncosmo.SALT2Source or sncosmo.SALT3Source
        SALT source (see :func:`get_salt_source`).

    zmin, zmax : float
        Redshift range to cover.

    c_max : float, optional
        Maximum absolute SALT color to support exactly. The default is 1.5.

    dz : float, optional
        Redshift step of the model-covariance tables. The default is 2.5e-4.

    modeldir : str or None, optional
        Directory of the source files (see :func:`build_tables`); required
        for a source that is not registered in sncosmo. The default is None.

    Returns
    -------
    dict
        Output of :func:`build_tables`.

    See Also
    --------
    build_tables : Build the tables (no cache).
    clear_cache : Empty the cache.
    """
    zmin, zmax = np.floor(zmin * 100) / 100, np.ceil(zmax * 100) / 100 + 0.01
    # registered sources are cached by (name, version), others by instance
    key = (source.name, source.version) if source.name is not None else (source, None)
    modeldir = None if modeldir is None else os.path.abspath(modeldir)
    band_keys = tuple(band_key(band) for band in bands)
    _register_bandpasses({band_key(band): band for band in bands
                          if isinstance(band, sncosmo.Bandpass)})
    return _get_cached_tables_(band_keys, *key, modeldir, float(zmin), float(zmax),
                               float(c_max), float(dz))


@lru_cache(maxsize=16)
def _get_cached_tables_(bands, source, version, modeldir, zmin, zmax, c_max, dz):
    """Cached :func:`build_tables` (arguments must be hashable, see :func:`get_tables`)."""
    return build_tables([_resolve_band(key) for key in bands], zmin, zmax, source=source,
                        version=version, modeldir=modeldir, c_max=c_max, dz=dz)


def clear_cache():
    """Empty the cache of :func:`get_tables` (tables are rebuilt at the next call)."""
    _get_cached_tables_.cache_clear()


def cache_info():
    """Get the statistics of the cache of :func:`get_tables`.

    Returns
    -------
    functools._CacheInfo
        hits, misses (number of tables built), maxsize and currsize.
    """
    return _get_cached_tables_.cache_info()
