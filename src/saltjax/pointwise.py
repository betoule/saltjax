"""Pointwise SALT2 / SALT3 model: no upstream tables, tiny compiled kernel.

Exploratory alternative to :mod:`saltjax.fit` for surveys where every SN has
its own effective bandpasses (SNLS-like). There, the upstream tables of the
standard pipeline explode: the model covariance is tabulated on
(redshifts x all bands), the band integrals are built for all bands of all
targets (O(ntargets x nbands), with nbands growing with the survey), and the
compiled fit is keyed on those shapes. Here:

- the only static objects are the raw SALT surfaces (fixed shapes, so one
  compilation serves the whole survey, whatever the bandpasses),
- everything else is computed per call, per point, in numpy (no cache, no
  table indexed by band or redshift, linear in the number of points): the
  band integration grids of each point (its bandpass, its redshift, its
  effects), the color-law terms, and the fold of the integrands onto the
  surface wavelength nodes (:func:`build_point_data`),
- the compiled kernel (:func:`make_pointwise_model`) only interpolates the
  surfaces at the phase and wavelength nodes of each point, and contracts
  with the folded weights.

The model covariance keeps the sncosmo structure (diagonal variance + one
block per band). When the blocks are disjoint -- the case of per-SN effective
bandpasses, where each block belongs to a single target -- the Woodbury
inverse uses scatter-adds over dynamic block ids (no static number of bands);
with shared bands (few blocks spanning the targets) it falls back to the
dense Woodbury of :mod:`saltjax.fitter`.

The entry point is :func:`fit_lc_pointwise`, which mirrors
:func:`saltjax.fit_salt`: same selection, initial guess, Levenberg-Marquardt
and refit procedure, robust losses and `vary`.
"""

import math
import os
import warnings
from functools import partial

import numpy as np
import pandas
import sncosmo
from scipy import sparse
from sncosmo.constants import HC_ERG_AA, SPECTRUM_BANDFLUX_SPACING
from sncosmo.utils import integration_grid

import jax
import jax.numpy as jnp

from .kernel import kernel_weights
from .tables import (get_salt_source, load_surfaces, check_surface_grids, get_modeldir,
                     get_ncolor_terms, bandpass_digest, _SOURCE_KINDS, LN10_04)
from .effects import get_effects, parameter_table, transmission, wave_limits
from .data import (get_time_key, check_magsys, get_target_position, select_phase_range,
                   get_lightcurve_slots, get_lightcurve_arrays)
from .fit import get_initial_theta, get_bucket_length, select_fittable, check_results, PARAMS
from .robust import get_loss
from .fitter import enable_x64, get_compiled, compile_all

__all__ = ["fit_lc_pointwise", "get_static_model", "build_point_data", "make_pointwise_model"]

# snap the compiled shapes, to limit the number of compilations
NNODES_SNAP = 64
NC_SNAP = 4

# static models, by key (the compiled functions look them up from their static
# 'smodel' argument, so that the compilation cache key stays hashable)
_STATICS = {}


# ================== #
#                    #
#   Static model     #
#                    #
# ================== #
def get_static_model(source="salt2", version=None, modeldir=None, c_max=1.5, spacing=5.):
    """Get the static objects of the pointwise model: the raw SALT surfaces.

    These have fixed shapes for a given source, so the compiled kernel does
    not depend on the survey (unlike the tables of :func:`saltjax.tables`).

    Parameters
    ----------
    source : str or sncosmo.SALT2Source or sncosmo.SALT3Source, optional
        SALT2 or SALT3 source (name or instance). The default is 'salt2'.

    version : str or None, optional
        Version of the source, if given by name. The default is None (latest).

    modeldir : str or None, optional
        Directory of the source files; required for a source instance that is
        not registered in sncosmo. The default is None.

    c_max : float, optional
        Maximum absolute SALT color to support exactly (it bounds the number
        of color terms of each batch). The default is 1.5.

    spacing : float, optional
        Wavelength step of the band integrations [A]. The default is 5.

    Returns
    -------
    dict
        The surfaces and grids: 'M' (M0 and M1 at their phase nodes, shape
        (2, nphase, nwave)), 'M_wave', 'phM', 'V' (LCRV00, LCRV11, LCRV01 and
        errscale -- 1 for SALT3 -- at their phase nodes, shape
        (4, nphase_var, nwave_var)), 'V_wave', 'phV', 'edge_m' / 'edge_v'
        (the edge phase nodes, as ``sncosmo``), 'source', 'wave_range',
        'relative_var', 'c_max', 'spacing' and 'key' (compilation identity).
    """
    src = get_salt_source(source, version)
    kind = _SOURCE_KINDS[type(src)]
    relative_var = kind == "salt2"
    modeldir = get_modeldir(src) if modeldir is None else os.path.abspath(modeldir)
    surfaces = load_surfaces(modeldir, kind, src._SCALE_FACTOR)
    check_surface_grids(surfaces)

    variance_keys = [key_ for key_ in ("LCRV00", "LCRV11", "LCRV01", "errscale") if key_ in surfaces]
    V = [surfaces[key_].values for key_ in variance_keys]        # each on its own wave grid
    V_wave = [surfaces[key_].wave for key_ in variance_keys]
    nphase, nwave = surfaces["M0"].values.shape
    nphase_var = surfaces["LCRV00"].values.shape[0]
    if "errscale" not in surfaces:       # SALT3: no error scaling
        V.append(np.ones((nphase_var, len(V_wave[0]))))
        V_wave.append(V_wave[0])
    static = dict(M=np.stack([surfaces["M0"].values, surfaces["M1"].values]),
                  M_wave=surfaces["M0"].wave, phM=surfaces["M0"].phase,
                  V=V, V_wave=V_wave, phV=surfaces["LCRV00"].phase,
                  edge_m=[0, 1, nphase - 2, nphase - 1], edge_v=[0, 1, nphase_var - 2, nphase_var - 1],
                  source=src, wave_range=(float(src.minwave()), float(src.maxwave())),
                  relative_var=relative_var, c_max=float(c_max), spacing=float(spacing),
                  key=f"{src.name}|{src.version}|{modeldir}|{c_max}|{spacing}")
    _STATICS[static["key"]] = static
    return static


# ================== #
#                    #
#   Per-point data   #
# ================== #
def build_point_data(points, position, z, labels, bandpasses, static, effects,
                     time_key=None, pad_to=16):
    """Build the per-point arrays of the pointwise model for a batch of targets.

    Everything is computed here, in numpy, for these points only (no cache,
    no table): the band integration grids (the flux grid of each bandpass,
    scaled by the redshift of the target; the shifted grid of the model
    variance, as ``sncosmo``), the transmission of the effects, the color-law
    terms, and their fold onto the surface wavelength nodes. The results
    depend only on the points, the surfaces and the effects -- never on the
    number of bands or on the size of the survey.

    Parameters
    ----------
    points : pandas.DataFrame
        Rows of the selected lightcurves of the batch (columns: `time_key`,
        'band', 'flux', 'fluxerr' and 'zp').
    position : numpy.ndarray
        (npoints,) row of each point in the targets of the batch.
    z : numpy.ndarray
        (ntargets,) redshifts of the targets of the batch.
    labels : list of str
        Band labels (values of the 'band' column of `points`).
    bandpasses : dict or None
        ``{label: sncosmo.Bandpass}``; None: the registered bandpasses.
    static : dict
        Output of :func:`get_static_model`.
    effects : list of dict
        Effects with their parameters for the targets of the batch
        (see :func:`saltjax.effects.get_effects`).
    time_key : str or None, optional
        Time column of `points`. The default is None.
    pad_to : int, optional
        Number of points per target of the padded arrays. The default is 16.

    Returns
    -------
    dict
        Packed arrays (one row per target; padded points are zero): the
        lightcurves ('t', 'flux', 'err', 'zpn', 'mask'), the per-point model
        data ('z', 'CLb', 'lo', 'G', 'Ge', 'lo0', 'G0', 'Ge0', 'Vcol',
        'Vecol', 'CD', 'blockid', 'bandid'), plus the meta entries 'nnodes'
        and 'nnodes0' (node spans of the flux / variance integrals), 'nc'
        (number of color terms), 'disjoint' (True when each covariance block
        belongs to a single target) and 'nbands' (number of labels).
    """
    ntargets = len(z)
    z = np.asarray(z, float)
    a = 1. / (1. + z)
    npts = len(position)

    # lightcurves (padded), and the label of each point
    slot, npoints = get_lightcurve_slots(position, pad_to=pad_to)
    lightcurves = get_lightcurve_arrays(points, position, ntargets, labels,
                                        time_key=time_key, pad_to=pad_to)
    band_ids = {label_: i for i, label_ in enumerate(labels)}
    label_of_point = points["band"].map(band_ids).to_numpy(int)

    # bandpass of each label, and its integration grid (observer frame)
    grids = []
    for label_ in labels:
        bp = sncosmo.get_bandpass(label_) if bandpasses is None else bandpasses[label_]
        wave, dwave = integration_grid(bp.minwave(), bp.maxwave(), static["spacing"])
        wgt = wave * bp(wave)
        grids.append(dict(bp=bp, wave=wave, wgt=wgt,
                          base=wgt * dwave / HC_ERG_AA / sncosmo.get_magsystem("ab").zpbandflux(bp)))
    ngrid_max = max(len(grid_["wave"]) for grid_ in grids)

    def pad_(array_, mode="edge"):
        return np.array([np.pad(line_, (0, ngrid_max - len(line_)), mode=mode) for line_ in array_])

    wave_pad = pad_([grid_["wave"] for grid_ in grids])       # (nlabels, ngrid_max)
    wgt_pad = pad_([grid_["wgt"] for grid_ in grids], mode="constant")
    base_pad = pad_([grid_["base"] for grid_ in grids], mode="constant")

    # rest wavelengths of the flux integrals, and the effects transmission
    a_point = a[position]                                     # (npts,)
    rest_wave = a_point[:, None] * wave_pad[label_of_point]   # (npts, ngrid_max)
    trans = np.zeros(rest_wave.shape)
    for ilabel, grid_ in enumerate(grids):
        pts = np.flatnonzero(label_of_point == ilabel)
        if len(pts) == 0:
            continue
        rows = np.unique(position[pts])
        eff_ = [effect_ | dict(params={name_: values_[rows] for name_, values_ in effect_["params"].items()})
                for effect_ in effects]
        trans_l = np.zeros((len(pts), ngrid_max))
        trans_l[:, :len(grid_["wave"])] = transmission(eff_, grid_["wave"], a[rows])[
            np.searchsorted(rows, position[pts])]
        trans[pts] = trans_l

    # color law: band mean and deviation from it (as saltjax.data)
    colorlaw = static["source"]._colorlaw(rest_wave.ravel()).reshape(rest_wave.shape)
    wgt_point = wgt_pad[label_of_point]
    CLb = (colorlaw * wgt_point).sum(-1) / wgt_point.sum(-1)
    colorlaw_dev = LN10_04 * (colorlaw - CLb[:, None])

    # number of color terms: exact up to c_max for these points
    nc = NC_SNAP * math.ceil(get_ncolor_terms(static["c_max"] * np.abs(colorlaw_dev).max()) / NC_SNAP)

    # flux integrand and its color powers
    P = np.zeros(rest_wave.shape + (nc,))
    P[..., 0] = a_point[:, None] * base_pad[label_of_point] * trans
    for n in range(1, nc):
        P[..., n] = P[..., n - 1] * colorlaw_dev / n

    # fold onto the surface wavelength nodes (flux grid)
    idx, weights, weights_linear = _kernels_(rest_wave, static["M_wave"])
    lo = idx.min((-2, -1))
    nnodes = _snap_(int((idx.max((-2, -1)) + 1 - lo).max()))
    G = _fold_(idx, weights, P, lo, nnodes)
    Ge = _fold_(idx, weights_linear, P, lo, nnodes)

    # model variance: M0 / M1 integrals on the shifted grids (as sncosmo)
    bp_min = np.array([grid_["bp"].minwave() for grid_ in grids])[label_of_point]
    bp_max = np.array([grid_["bp"].maxwave() for grid_ in grids])[label_of_point]
    grid_v, dwave_v, valid_v = _shifted_grids_(a_point * bp_min, a_point * bp_max, static["spacing"])
    P0 = np.zeros(grid_v.shape)
    for ilabel, grid_ in enumerate(grids):
        pts = np.flatnonzero(label_of_point == ilabel)
        if len(pts) == 0:
            continue
        obs_wave = grid_v[pts] / a_point[pts][:, None]        # observer-frame wavelengths
        trans_v = np.interp(obs_wave.ravel(), grid_["bp"].wave, grid_["bp"].trans).reshape(obs_wave.shape)
        P0[pts] = np.where(valid_v[pts], trans_v * grid_v[pts] * dwave_v[pts][:, None] / HC_ERG_AA, 0.)
    idx0, weights0, weights0_linear = _kernels_(grid_v, static["M_wave"])
    lo0 = idx0.min((-2, -1))
    nnodes0 = _snap_(int((idx0.max((-2, -1)) + 1 - lo0).max()))
    G0 = _fold_(idx0, weights0, P0[..., None], lo0, nnodes0)[:, :, 0]
    Ge0 = _fold_(idx0, weights0_linear, P0[..., None], lo0, nnodes0)[:, :, 0]

    # LCRV / errscale at the effective (rest-frame) wavelength of each shifted
    # bandpass (as sncosmo), and color dispersion
    wave_eff = np.zeros(npts)
    for ilabel, grid_ in enumerate(grids):
        pts = np.flatnonzero(label_of_point == ilabel)
        if len(pts) == 0:
            continue
        rows = np.unique(position[pts])
        wave_eff[pts] = _shifted_wave_eff_(a[rows], grid_["bp"])[np.searchsorted(rows, position[pts])]
    Vcol, Vecol = _variance_columns_(wave_eff, static)
    CD = static["source"]._colordisp(wave_eff)

    # covariance blocks: one per distinct transmission (bandpass digest)
    digests = [bandpass_digest(grid_["bp"]) for grid_ in grids]
    _, block_of_label = np.unique(digests, return_inverse=True)
    blockid = block_of_label[label_of_point]
    # disjoint: each block holds the points of at most one target
    pairs = np.unique(blockid * ntargets + position)
    disjoint = bool(np.all(np.bincount(pairs // ntargets, minlength=len(digests)) <= 1))

    # scatter to the padded (ntargets, npoints, ...) arrays
    out = {key_: lightcurves[key_] for key_ in ("t", "flux", "err", "zpn", "mask")}
    for key_, value_ in dict(z=z[position], CLb=CLb, lo=lo, lo0=lo0,
                             CD=CD, blockid=blockid, bandid=label_of_point).items():
        out[key_] = _pad1d_(value_, position, slot, ntargets, npoints)
    for key_, value_ in dict(G=G, Ge=Ge, G0=G0, Ge0=Ge0, Vcol=Vcol, Vecol=Vecol).items():
        out[key_] = _padnd_(value_, position, slot, ntargets, npoints)
    out.update(nnodes=nnodes, nnodes0=nnodes0, nc=nc, disjoint=disjoint, nbands=len(labels))
    return out


def _snap_(nnodes):
    """Snap a node span up to a multiple of NNODES_SNAP (compiled shape)."""
    return NNODES_SNAP * math.ceil(max(nnodes, 1) / NNODES_SNAP)


def _pad1d_(values, position, slot, ntargets, npoints):
    """Scatter per-point values (npts,) to a padded (ntargets, npoints) array."""
    out = np.zeros(ntargets * npoints, dtype=np.asarray(values).dtype)
    out[position * npoints + slot] = values
    return out.reshape(ntargets, npoints)


def _padnd_(values, position, slot, ntargets, npoints):
    """Scatter per-point arrays (npts, ...) to padded (ntargets, npoints, ...)."""
    out = np.zeros((ntargets * npoints,) + values.shape[1:], dtype=values.dtype)
    out[position * npoints + slot] = values
    return out.reshape((ntargets, npoints) + values.shape[1:])


def _kernels_(rest_wave, surface_wave):
    """Interpolation kernels of the surfaces at the rest wavelengths.

    As ``sncosmo`` (cubic convolution in node-index space, linear in the first
    and last interval), as :func:`saltjax.data.get_wavelength_kernels`.

    Parameters
    ----------
    rest_wave : numpy.ndarray
        Rest-frame wavelengths [A], shape (n, nlambda).
    surface_wave : numpy.ndarray
        Wavelength nodes of the surfaces [A].

    Returns
    -------
    idx, weights, weights_linear : numpy.ndarray
        Node indices and cubic / linear kernel weights, shape (n, nlambda, 4).
    """
    nwave = len(surface_wave)
    u = np.interp(rest_wave, surface_wave, np.arange(nwave), left=-1., right=nwave)
    idx, weights = kernel_weights(u, nwave)
    frac = u - idx[..., 1]
    inside = weights.sum(-1, keepdims=True) > 0
    weights_linear = np.stack([np.zeros_like(frac), 1 - frac, frac, np.zeros_like(frac)], -1) * inside
    return idx, weights, weights_linear


def _shifted_grids_(low, high, spacing):
    """Integration grids of the redshifted bands (as ``sncosmo``), vectorised.

    ``sncosmo.utils.integration_grid`` divides [low, high] into a number of
    uniform bins with spacing <= `spacing` and returns the bin centers; here
    `low` and `high` are per point (one grid each), padded to the common
    maximum length with zero weight (`valid`).

    Parameters
    ----------
    low, high : numpy.ndarray
        Wavelength range of each (shifted) band [A], shape (npts,).
    spacing : float
        Target wavelength step [A].

    Returns
    -------
    grid : numpy.ndarray
        Wavelengths (bin centers), shape (npts, ngrid).
    dwave : numpy.ndarray
        Spacing of each grid, shape (npts,).
    valid : numpy.ndarray
        True within each grid, shape (npts, ngrid).
    """
    span = np.asarray(high, float) - np.asarray(low, float)
    nbin = np.maximum(np.ceil(span / spacing).astype(int), 1)
    dwave = span / nbin
    ngrid = int(nbin.max())
    k = np.arange(ngrid)[None, :]
    grid = np.asarray(low, float)[:, None] + dwave[:, None] * (k + 0.5)
    valid = k < nbin[:, None]
    return grid, dwave, valid


def _shifted_wave_eff_(a_rows, bandpass):
    """Effective wavelength of each redshifted bandpass (as ``sncosmo``).

    ``Bandpass.shifted(a).wave_eff`` resamples the bandpass on a grid of
    ``SPECTRUM_BANDFLUX_SPACING`` over the shifted range, which is not exactly
    ``a * bandpass.wave_eff``; this computes the same values without building
    the shifted ``Bandpass`` objects.

    Parameters
    ----------
    a_rows : numpy.ndarray
        Scale factors 1/(1+z) of the targets, shape (nrows,).
    bandpass : sncosmo.Bandpass
        Observer-frame bandpass.

    Returns
    ----------
    numpy.ndarray
        Effective (rest-frame) wavelengths, shape (nrows,).
    """
    low = a_rows * bandpass.minwave()
    high = a_rows * bandpass.maxwave()
    span = high - low
    nbin = np.maximum(np.ceil(span / SPECTRUM_BANDFLUX_SPACING).astype(int), 1)
    dwave = span / nbin
    k = np.arange(int(nbin.max()))[None, :]
    grid = low[:, None] + dwave[:, None] * (k + 0.5)
    valid = k < nbin[:, None]
    weights = np.where(valid, np.interp(grid / a_rows[:, None], bandpass.wave, bandpass.trans), 0.)
    return np.sum(grid * weights, axis=1) / np.sum(weights, axis=1)


def _fold_(idx, weights, P, lo, nnodes):
    """Fold the integrands onto the surface wavelength nodes, per point.

    ``out[i, node - lo[i]] = sum_lambda weights[i, lambda, node] P[i, lambda]``,
    as one sparse matrix product for the whole batch (each wavelength only
    uses 4 nodes, as in :func:`saltjax.data._get_node_weights_`).

    Parameters
    ----------
    idx, weights : numpy.ndarray
        Wavelength interpolation kernel, shape (npts, nlambda, 4).
    P : numpy.ndarray
        Integrands, shape (npts, nlambda, ncolor).
    lo : numpy.ndarray
        First surface node of each point, shape (npts,).
    nnodes : int
        Node span (zero-padded).

    Returns
    -------
    numpy.ndarray
        Folded weights, shape (npts, nnodes, ncolor).
    """
    npts, nlambda, ncolor = P.shape
    point_ = np.arange(npts)[:, None, None]
    rows = point_ * nnodes + (idx - lo[:, None, None])
    cols = np.broadcast_to(point_ * nlambda + np.arange(nlambda)[None, :, None], idx.shape)
    W = sparse.csr_matrix((weights.ravel(), (rows.ravel(), cols.ravel())),
                          shape=(npts * nnodes, npts * nlambda))
    return (W @ P.reshape(-1, ncolor)).reshape(npts, nnodes, ncolor)


def _variance_columns_(wave_eff, static):
    """LCRV / errscale values at the effective wavelength of each point.

    The surfaces are interpolated in wavelength (cubic kernel, and linear for
    the edge phase nodes) at ``wave_eff``, at all their phase nodes: the fit
    then interpolates them in phase (see :func:`make_pointwise_model`).

    Parameters
    ----------
    wave_eff : numpy.ndarray
        Effective (rest-frame) wavelength of each point [A], shape (npts,).
    static : dict
        Output of :func:`get_static_model`.

    Returns
    -------
    Vcol : numpy.ndarray
        Values at all phase nodes, shape (npts, 4, nphase_var).
    Vecol : numpy.ndarray
        Values at the 4 edge phase nodes (linear kernel), shape (npts, 4, 4).
    """
    cols, edges = [], []
    for values_, wave_ in zip(static["V"], static["V_wave"]):
        nwave = len(wave_)
        u = np.interp(wave_eff, wave_, np.arange(nwave), left=-1., right=nwave)
        idx, weights = kernel_weights(u, nwave)
        frac = u - idx[:, 1]
        inside = weights.sum(-1, keepdims=True) > 0
        weights_linear = np.stack([np.zeros_like(frac), 1 - frac, frac, np.zeros_like(frac)], -1) * inside

        cols.append(np.einsum("pnw,nw->pn", values_[:, idx], weights))           # (nphase_var, npts)
        edges.append(np.einsum("enw,nw->ne", values_[static["edge_v"]][:, idx], weights_linear))

    Vcol = np.stack(cols, axis=0).transpose(2, 0, 1)     # (npts, 4, nphase_var)
    Vecol = np.stack(edges, axis=0).transpose(1, 0, 2)   # (npts, 4, 4)
    return Vcol, Vecol


# ================== #
#                    #
#   Compiled kernel  #
#                    #
# ================== #
def make_pointwise_model(static, nnodes, nnodes0, nc):
    """Get the compiled kernel of the pointwise model.

    The closure holds the surfaces as constants: the compiled function only
    depends on the source (fixed shapes) and on the batch shapes `nnodes`,
    `nnodes0` and `nc` -- never on the bandpasses or on the survey.

    A fresh closure is built at each call and must not be reused across
    compilations: tracing a closure created while lowering another computation
    into this one makes jax turn its constants (and some intermediates) into
    inputs of the new computation, which then fails at call time.

    Parameters
    ----------
    static : dict
        Output of :func:`get_static_model`.
    nnodes, nnodes0 : int
        Node spans of the flux / variance integrals (see :func:`build_point_data`).
    nc : int
        Number of color terms.

    Returns
    -------
    callable
        ``model(theta, pt)``: ``(flux, rvar, cdisp)`` per point, for
        ``theta = (t0, x0, x1, c)`` and the per-target arrays `pt` (one target
        of :func:`build_point_data`).
    """
    with enable_x64(True):        # the surfaces are kept in float64
        M = jnp.asarray(static["M"])                          # (2, nphase, nwave)
        M_edge = M[:, np.asarray(static["edge_m"])]           # (2, 4, nwave)
    phM = static["phM"]
    phase0, dphase, nphase = float(phM[0]), float(phM[1] - phM[0]), len(phM)
    phV = static["phV"]
    phase0v, dphasev, nphasev = float(phV[0]), float(phV[1] - phV[0]), len(phV)
    nwave = M.shape[2]
    relative_var = static["relative_var"]
    nodes, nodes0 = jnp.arange(nnodes), jnp.arange(nnodes0)
    powers = jnp.arange(nc)

    def model(theta, pt):
        t0, x0, x1, c = theta
        a = 1. / (1. + pt["z"])
        phase = (pt["t"] - t0) * a

        # phase interpolation (sncosmo kernel, bilinear in the edge intervals)
        idxph, wph = kernel_weights((phase - phase0) / dphase, nphase, xp=jnp)
        first, last = idxph[:, 1] == 0, idxph[:, 1] == nphase - 2
        idxv, wv = kernel_weights((phase - phase0v) / dphasev, nphasev, xp=jnp)
        first_v, last_v = idxv[:, 1] == 0, idxv[:, 1] == nphasev - 2

        # surfaces at the (phase, wavelength) nodes of each point
        node = jnp.clip(pt["lo"][:, None] + nodes, 0, nwave - 1)
        M4 = M[:, idxph[:, :, None], node[:, None, :]]       # (2, n, 4, nnodes)
        Me = M_edge[:, :, node.ravel()].reshape(2, 4, len(phase), nnodes).transpose(0, 2, 1, 3)

        # the edge intervals take the edge-node values (linear fold) in slots 1, 2
        Me_used = Me.at[:, :, 1].set(jnp.where(first[:, None], Me[:, :, 0],
                                               jnp.where(last[:, None], Me[:, :, 2], Me[:, :, 1])))
        Me_used = Me_used.at[:, :, 2].set(jnp.where(first[:, None], Me[:, :, 1],
                                                    jnp.where(last[:, None], Me[:, :, 3], Me[:, :, 2])))
        w_edge = jnp.zeros_like(wph)
        w_edge = w_edge.at[:, 1].set(wph[:, 1] * (first | last))
        w_edge = w_edge.at[:, 2].set(wph[:, 2] * (first | last))
        w_cubic = wph - w_edge

        # band integrals at the phase of each point: cubic fold + edge correction
        def band_integrals(G_, Ge_):
            cubic = jnp.einsum("kijm,imn,ij->kin", M4, G_, w_cubic)
            edge = jnp.einsum("kijm,imn,ij->kin", Me_used, Ge_, w_edge)
            return cubic + edge

        F = band_integrals(pt["G"], pt["Ge"])                 # (2, n, nc)

        # color factor and flux
        color = jnp.sum(F * (c ** powers)[None], axis=-1) * 10. ** (-0.4 * c * pt["CLb"])
        flux = x0 * (color[0] + x1 * color[1]) * pt["zpn"]

        # model variance: M0 / M1 integrals, LCRV / errscale at wave_eff
        F0 = band_integrals(pt["G0"][:, :, None], pt["Ge0"][:, :, None])[:, :, 0]   # (2, n)
        flux0, ftot = F0[0], F0[0] + x1 * F0[1]
        Vnodes = jnp.take_along_axis(pt["Vcol"], idxv[:, None, :], axis=2)          # (n, 4, 4)
        Vnodes = Vnodes.at[:, :, 1].set(jnp.where(first_v[:, None], pt["Vecol"][:, :, 0],
                                                  jnp.where(last_v[:, None], pt["Vecol"][:, :, 2],
                                                            Vnodes[:, :, 1])))
        Vnodes = Vnodes.at[:, :, 2].set(jnp.where(first_v[:, None], pt["Vecol"][:, :, 1],
                                                  jnp.where(last_v[:, None], pt["Vecol"][:, :, 3],
                                                            Vnodes[:, :, 2])))
        Vt = jnp.sum(Vnodes * wv[:, None, :], axis=-1)                              # (n, 4)
        variance = Vt[:, 0] + 2. * x1 * Vt[:, 2] + x1 * x1 * Vt[:, 1]
        variance = jnp.where(variance < 0., 1e-4, variance)          # as sncosmo
        numerator = flux0 if relative_var else jnp.ones_like(ftot)
        rvar = jnp.where(ftot <= 0., 1e4,
                         variance * (numerator / jnp.where(ftot == 0., 1., ftot)) ** 2 * Vt[:, 3] ** 2)
        return flux, rvar, pt["CD"]

    return model


# ================== #
#                    #
#   Fit              #
#                    #
# ================== #
def get_cinv_pointwise(pt, model, theta=None, disjoint=True, nblocks=None):
    """Get the operator v -> C^-1 v of the data covariance (+ model covariance).

    Without `theta`: C = diag(fluxerr^2). With `theta`: C = diag(fluxerr^2) +
    f f^T rcov(theta), block-diagonal with one block per band. Disjoint blocks
    (per-SN bandpasses: each block belongs to a single target) are inverted
    with scatter-adds over the dynamic block ids; shared blocks use the dense
    Woodbury of :func:`saltjax.fitter.get_cinv_operator`.

    Parameters
    ----------
    pt : dict
        Per-target arrays of one target (see :func:`build_point_data`).
    model : callable
        The pointwise model (see :func:`make_pointwise_model`).
    theta : jax.Array or None, optional
        (t0, x0, x1, c) at which the model covariance is computed. If None,
        no model covariance. The default is None.
    disjoint : bool, optional
        Each covariance block belongs to a single target. The default is True.
    nblocks : int or None, optional
        Number of band labels; required when not `disjoint`. The default is None.

    Returns
    -------
    callable
        ``apply(v)``: C^-1 v, for v of shape (npoints,) or (npoints, k).
        Masked (padded) points have C^-1 = 0.
    """
    mask = pt["mask"]
    if theta is None:
        dinv = mask / pt["err"] ** 2

        def apply_diagonal(v):
            return dinv.reshape(dinv.shape + (1,) * (v.ndim - 1)) * v
        return apply_diagonal

    flux, rvar, cdisp = model(theta, pt)
    dinv = mask / (pt["err"] ** 2 + flux ** 2 * rvar)
    u = cdisp * flux * mask

    if not disjoint:
        # dense Woodbury: one column per band label (as saltjax.fitter)
        U = (cdisp * flux * mask)[:, None] * (pt["bandid"][:, None] == jnp.arange(nblocks)[None, :])
        DU = dinv[:, None] * U
        S = jnp.linalg.inv(jnp.eye(nblocks) + U.T @ DU)

        def apply_dense(v):
            dv = dinv.reshape(dinv.shape + (1,) * (v.ndim - 1)) * v
            return dv - DU @ (S @ (DU.T @ v))
        return apply_dense

    # disjoint blocks: S_b = 1 / (1 + sum_{i in b} dinv_i u_i^2), by scatter-adds
    blockid = pt["blockid"]
    nbuf = max(mask.shape[0], int(nblocks) + 1 if nblocks is not None else 0)
    du = dinv * u

    def apply(v):
        # Woodbury: (D + U U^T)^-1 = D^-1 - D^-1 U (1 + U^T D^-1 U)^-1 U^T D^-1
        extra = (1,) * (v.ndim - 1)
        dv = dinv.reshape(dinv.shape + extra) * v
        s = jnp.zeros(nbuf).at[blockid].add(du * u)
        tv = jnp.zeros((nbuf,) + v.shape[1:]).at[blockid].add(du.reshape(du.shape + extra) * v)
        denom = (1. + s)[blockid].reshape((-1,) + extra)
        return dv - du.reshape(du.shape + extra) * tv[blockid] / denom
    return apply


def levenberg_marquardt_pointwise(q0, scale, pt, model, cinv, niter, loss="linear", f_scale=1.0,
                                  sigma=None, base=None, free=None):
    """Minimise r^T C^-1 r (or its robust counterpart) by Levenberg-Marquardt.

    As :func:`saltjax.fitter.levenberg_marquardt`, with the pointwise model.

    Parameters
    ----------
    q0, scale : jax.Array
        Initial rescaled free parameters and their scale, shape (nfree,).
    pt : dict
        Per-target arrays of one target.
    model : callable
        The pointwise model (see :func:`make_pointwise_model`).
    cinv : callable
        Inverse covariance operator (see :func:`get_cinv_pointwise`).
    niter : int
        Number of iterations (fixed, for the JIT).
    loss : str, optional
        Robust loss (see :data:`saltjax.robust.LOSSES`). The default is 'linear'.
    f_scale : float, optional
        Tuning scale of `loss`. The default is 1.0.
    sigma : jax.Array or None, optional
        Standard deviation of each point (robust losses only). The default is None.
    base : jax.Array or None, optional
        Full (4,) model theta holding the fixed parameters. The default is None.
    free : numpy.ndarray or None, optional
        Indices of the fitted parameters. The default is None (all four).

    Returns
    -------
    q : jax.Array
        Best-fit rescaled free parameters, shape (nfree,).
    obj : jax.Array
        Objective (chi2 for `loss='linear'`) at `q`.
    cov_q : jax.Array
        Covariance of `q` (2 x the inverse Hessian of the objective).
    """
    if loss != "linear" and sigma is None:
        raise ValueError("sigma is required when loss is not 'linear'")

    free = np.arange(4) if free is None else np.asarray(free)
    base = jnp.zeros(4) if base is None else base

    def theta_of(q):
        return base.at[free].set(q * scale)

    def model_of(q):
        return model(theta_of(q), pt)[0] * pt["mask"]

    def residual_of(q):
        return pt["flux"] * pt["mask"] - model_of(q)

    weight = get_loss(loss)

    def sw_of(q):
        if loss == "linear":
            return jnp.ones_like(pt["flux"])
        return jnp.sqrt(jax.lax.stop_gradient(weight(residual_of(q) / sigma, f_scale)))

    def obj(q):
        rw = sw_of(q) * residual_of(q)
        return rw @ cinv(rw)

    def step(carry, _):
        q, damping, obj_ = carry
        sw = sw_of(q)
        residual_w = sw * residual_of(q)
        J = sw[:, None] * jax.jacfwd(model_of)(q)            # (npoints, 4)
        CJ = cinv(J)
        A = J.T @ CJ
        q_new = q + jnp.linalg.solve(A + damping * jnp.diag(jnp.diag(A) + 1e-12), CJ.T @ residual_w)
        obj_new = obj(q_new)
        better = obj_new < obj_
        return (jnp.where(better, q_new, q), jnp.where(better, damping * 0.3, damping * 10.),
                jnp.where(better, obj_new, obj_)), None

    (q, _, obj_), _ = jax.lax.scan(step, (q0, 1e-3, obj(q0)), None, length=niter)
    cov_q = 2. * jnp.linalg.inv(jax.hessian(obj)(q))         # as Minuit HESSE
    return q, obj_, cov_q


def fit_one_pointwise(theta0, pt, model, disjoint, nblocks, modelcov=True, niter=20, niter_refit=10,
                      nrefit=10, tol=0.1, loss="linear", f_scale=1.0, free=None):
    """Fit one target, following ``sncosmo.fit_lc`` for the model covariance.

    As :func:`saltjax.fitter.fit_one`, with the pointwise model.

    Parameters
    ----------
    theta0 : jax.Array
        Initial (t0, x0, x1, c); the fixed parameters keep this value.
    pt : dict
        Per-target arrays of one target.
    model : callable
        The pointwise model (see :func:`make_pointwise_model`).
    disjoint, nblocks : bool, int
        Covariance block structure (see :func:`get_cinv_pointwise`).
    modelcov, niter, niter_refit, nrefit, tol : optional
        See :func:`saltjax.fitter.fit_one`.
    loss, f_scale : optional
        Robust loss and its tuning scale. The default is 'linear', 1.0.
    free : numpy.ndarray or None, optional
        Indices of the fitted parameters in (t0, x0, x1, c). The default is None.

    Returns
    -------
    dict
        theta, cov, chi2, ndof, converged, nrefit (and robust_loss with a
        robust loss), as :func:`saltjax.fitter.fit_one`.
    """
    free = np.arange(4) if free is None else np.asarray(free)
    full_scale = jnp.array([1., theta0[1], 1., 1.])
    scale = full_scale[free]
    q = theta0[free] / scale
    q, obj, cov_q = levenberg_marquardt_pointwise(q, scale, pt, model,
                                                  get_cinv_pointwise(pt, model), niter, loss, f_scale,
                                                  pt["err"], base=theta0, free=free)
    nrefit_done, converged = jnp.array(0), jnp.array(True)

    def theta_of(q_):
        return theta0.at[free].set(q_ * scale)

    if modelcov:
        def refit(carry, _):
            q, obj, cov_q, converged, nrefit_done = carry
            theta = jax.lax.stop_gradient(theta_of(q))
            cinv = get_cinv_pointwise(pt, model, theta, disjoint, nblocks)
            sigma = None
            if loss != "linear":
                flux_, rvar_, _ = model(theta, pt)
                sigma = jnp.sqrt(pt["err"] ** 2 + flux_ ** 2 * rvar_)
            q_new, obj_new, cov_new = levenberg_marquardt_pointwise(q, scale, pt, model, cinv,
                                                                    niter_refit, loss, f_scale, sigma,
                                                                    base=theta0, free=free)
            moved_little = jnp.all(jnp.abs(q_new - q) / jnp.sqrt(jnp.diag(cov_new)) < tol)
            return (jnp.where(converged, q, q_new), jnp.where(converged, obj, obj_new),
                    jnp.where(converged, cov_q, cov_new), converged | moved_little,
                    nrefit_done + (~converged)), None

        (q, obj, cov_q, converged, nrefit_done), _ = jax.lax.scan(
            refit, (q, obj, cov_q, jnp.array(False), nrefit_done), None, length=nrefit)

    out = dict(theta=theta_of(q),
               cov=jnp.zeros((4, 4)).at[np.ix_(np.asarray(free), np.asarray(free))]
                   .set(cov_q * jnp.outer(scale, scale)),
               ndof=jnp.sum(pt["mask"]) - len(free),
               converged=converged, nrefit=nrefit_done)
    if loss == "linear":
        out["chi2"] = obj
    else:
        theta = jax.lax.stop_gradient(theta_of(q))
        cinv = (get_cinv_pointwise(pt, model, theta, disjoint, nblocks) if modelcov
                else get_cinv_pointwise(pt, model))
        residual = pt["flux"] * pt["mask"] - model(theta, pt)[0] * pt["mask"]
        out["chi2"] = residual @ cinv(residual)
        out["robust_loss"] = obj
    return out


@partial(jax.jit, static_argnames=("smodel", "nnodes", "nnodes0", "nc", "t0_offsets", "c_values", "free"))
def initial_pointwise(theta_in, packed, smodel, nnodes, nnodes0, nc,
                      t0_offsets=(0.,), c_values=None, free=None):
    """Initial guess of a batch of targets (as :func:`saltjax.fitter.initial_batch`).

    Parameters
    ----------
    theta_in : jax.Array
        Starting (t0, x0, x1, c), shape (ntargets, 4); x0 is ignored.
    packed : dict
        Packed arrays of the batch (one row per target).
    smodel : str
        Key of the static model (see :func:`get_static_model`).
    nnodes, nnodes0, nc : int
        Compiled shapes of the batch (see :func:`build_point_data`).
    t0_offsets : tuple, optional
        Offsets added to the starting t0. The default is (0.,).
    c_values : tuple or None, optional
        Colors to try. The default is None (the starting c).
    free : tuple of int or None, optional
        Indices of the fitted parameters. The default is None (all four).

    Returns
    -------
    jax.Array
        Initial (t0, x0, x1, c), shape (ntargets, 4).
    """
    model = make_pointwise_model(_STATICS[smodel], nnodes, nnodes0, nc)
    free_ = np.arange(4) if free is None else np.asarray([int(i) for i in free])

    dt0, color = jnp.meshgrid(jnp.asarray(t0_offsets),
                              jnp.asarray(c_values if c_values is not None else (jnp.nan,)))
    dt0, color = dt0.ravel(), color.ravel()

    def initial_one(packed_, theta_):
        weight = packed_["mask"] / packed_["err"] ** 2

        # scan over the trials (not a vmap): the model gather would otherwise be
        # materialized over (ntrials, ntargets, ...), tens of GB for the default
        # 204-trial grid. The strict < keeps the first minimum, as argmin does.
        def body(carry, inp):
            best_theta, best_chi2 = carry
            dt0_, color_ = inp
            theta_trial = theta_.at[0].add(dt0_).at[1].set(1.).at[3].set(
                jnp.where(jnp.isnan(color_), theta_[3], color_))
            model_flux = model(theta_trial, packed_)[0]      # for x0 = 1
            norm = jnp.sum(weight * model_flux * model_flux)
            x0 = jnp.clip(jnp.sum(weight * model_flux * packed_["flux"]) / jnp.where(norm > 0, norm, 1.),
                          1e-15, None)
            theta_solved = theta_trial.at[1].set(x0)
            chi2 = jnp.sum(weight * (packed_["flux"] - x0 * model_flux) ** 2)
            better = chi2 < best_chi2
            return (jnp.where(better, theta_solved, best_theta), jnp.where(better, chi2, best_chi2)), None

        carry0 = (theta_.at[1].set(1.), jnp.inf)
        (best_theta, _), _ = jax.lax.scan(body, carry0, (dt0, color))
        fixed = np.setdiff1d(np.arange(4), free_)
        return best_theta.at[fixed].set(theta_[fixed])

    return jax.vmap(initial_one)(packed, theta_in)


@partial(jax.jit, static_argnames=("smodel", "nnodes", "nnodes0", "nc", "disjoint", "nblocks",
                                   "modelcov", "nrefit", "loss", "f_scale", "free"))
def fit_pointwise_batch(theta0, packed, smodel, nnodes, nnodes0, nc, disjoint, nblocks,
                        modelcov=True, nrefit=10, loss="linear", f_scale=1.0, free=None):
    """Fit a batch of targets (vectorised :func:`fit_one_pointwise`).

    Parameters
    ----------
    theta0 : jax.Array
        Initial (t0, x0, x1, c), shape (ntargets, 4).
    packed : dict
        Packed arrays of the batch (one row per target).
    smodel : str
        Key of the static model (see :func:`get_static_model`).
    nnodes, nnodes0, nc : int
        Compiled shapes of the batch (see :func:`build_point_data`).
    disjoint, nblocks : bool, int
        Covariance block structure (see :func:`get_cinv_pointwise`).
    modelcov, nrefit : optional
        See :func:`saltjax.fitter.fit_batch`.
    loss, f_scale : optional
        Robust loss and its tuning scale. The default is 'linear', 1.0.
    free : tuple of int or None, optional
        Indices of the fitted parameters. The default is None (all four).

    Returns
    -------
    dict
        theta, cov, chi2, ndof, converged and nrefit, one entry per target.
    """
    model = make_pointwise_model(_STATICS[smodel], nnodes, nnodes0, nc)
    free = (0, 1, 2, 3) if free is None else tuple(int(i) for i in free)
    return jax.vmap(lambda theta_, pt_: fit_one_pointwise(theta_, pt_, model, disjoint, nblocks,
                                                          modelcov, 20, 10, nrefit, 0.1, loss, f_scale,
                                                          free))(theta0, packed)


# ================== #
#                    #
#   Entry point      #
#                    #
# ================== #
def fit_lc_pointwise(data, targets, indexes=None, modelcov=True, phase_range=[-10, 40],
                     guess="data", source="salt2", version=None, modeldir=None,
                     effects=None, effect_names=None, effect_frames=None, mwebv_key="mwebv", mw_r_v=3.1,
                     c_max=1.5, spacing=5., batch_points=2048, minsnr=5., nrefit=10,
                     loss="linear", f_scale=1.0, vary=None, bandpasses=None,
                     time_key=None, progress_bar=False, verbose=False):
    """Fit a SALT model on many lightcurves at once, without any upstream table.

    The pointwise counterpart of :func:`saltjax.fit_salt` (same selection,
    initial guess, Levenberg-Marquardt and model-covariance refits, robust
    losses and `vary`), designed for surveys where each SN has its own
    effective bandpasses: nothing is tabulated per band or per redshift, and
    the compiled kernel only depends on the source and on the batch shapes
    (see this module's docstring).

    Parameters
    ----------
    data : pandas.DataFrame
        Lightcurves, as in :func:`saltjax.fit_salt`.
    targets : pandas.DataFrame
        Targets, as in :func:`saltjax.fit_salt`.
    indexes : list or None, optional
        Targets to fit. If None, all those with data. The default is None.
    modelcov : bool, optional
        Include the model covariance. The default is True.
    phase_range : list or None, optional
        Rest-frame phase range of the data used. The default is [-10, 40].
    guess : {'data', 'truth'}, optional
        Initial guess. The default is 'data'.
    source, version, modeldir : optional
        The SALT source, as in :func:`saltjax.fit_salt`. The default is 'salt2'.
    effects, effect_names, effect_frames : list or None, optional
        Propagation effects, as in :func:`saltjax.fit_salt`. The default is None.
    mwebv_key, mw_r_v : optional
        Milky Way dust defaults, as in :func:`saltjax.fit_salt`. The default
        is 'mwebv', 3.1.
    c_max : float, optional
        Largest absolute SALT color for which the model is exact. The default is 1.5.
    spacing : float, optional
        Wavelength step of the band integrations [A]. The default is 5.
    batch_points : int, optional
        Number of lightcurve points fitted together. The default is 2048.
    minsnr : float, optional
        Minimum S/N of the best point. The default is 5.
    nrefit : int, optional
        Maximum number of refits with model covariance. The default is 10.
    loss : str, optional
        Robust loss. The default is 'linear'.
    f_scale : float, optional
        Tuning scale of `loss`. The default is 1.0.
    vary : list of str or None, optional
        Parameters to fit, as in ``sncosmo.fit_lc``. The default is None (all).
    bandpasses : dict or None, optional
        ``{label: sncosmo.Bandpass}`` effective bandpasses (e.g. per-SN), as
        in :func:`saltjax.fit_salt`. The default is None (registered bands).
    time_key : str or None, optional
        Time column of the lightcurves. The default is None.
    progress_bar : bool, optional
        Display a progress bar (requires tqdm). The default is False.
    verbose : bool, optional
        Print progress information. The default is False.

    Returns
    -------
    pandas.DataFrame
        One row per fitted target, as :func:`saltjax.fit_salt`.

    Raises
    ------
    ValueError
        If `guess` is not 'data' or 'truth', or the options are inconsistent.
    """
    if guess not in ("data", "truth"):
        raise ValueError(f"guess must be 'data' or 'truth', not {guess!r}")
    get_loss(loss)

    if vary is None:
        free = tuple(range(len(PARAMS)))
    else:
        unknown = [p for p in vary if p not in PARAMS]
        if unknown:
            raise ValueError(f"vary: {unknown} not in {PARAMS}")
        free = tuple(i for i, p in enumerate(PARAMS) if p in vary)
        if not free:
            raise ValueError("vary must contain at least one parameter")
        missing = [PARAMS[i] for i in range(len(PARAMS)) if i not in free and PARAMS[i] not in targets.columns]
        if missing:
            raise ValueError(f"targets must provide a column for each fixed parameter: {missing}")

    if indexes is None:
        indexes = data.index.get_level_values(0).unique()
    indexes = list(indexes)

    static = get_static_model(source, version, modeldir, c_max, spacing)
    truth = targets.loc[indexes]
    z = truth["z"].to_numpy(float)
    labels = sorted(data.loc[indexes]["band"].unique())
    if bandpasses is not None:
        missing = [b for b in labels if b not in bandpasses]
        if missing:
            raise ValueError(f"bandpasses must provide an instance for every band in the data: {missing}")
        wrong = [b for b in labels if bandpasses[b].name != b]
        if wrong:
            raise ValueError(f"bandpasses: the name of each instance must match its label: {wrong}")

    with enable_x64(True):
        # Data: selected points
        data = data.loc[indexes]
        time_key = get_time_key(data, time_key)
        check_magsys(data)
        position = get_target_position(data, indexes)
        effects = get_effects(truth, effects, effect_names, effect_frames,
                              mwebv_key=mwebv_key, mw_r_v=mw_r_v)

        band_range = np.array([[bp_.minwave(), bp_.maxwave()]
                               for bp_ in (sncosmo.get_bandpass(b) if bandpasses is None else bandpasses[b]
                                           for b in data["band"])])
        wmin, wmax = static["wave_range"]
        eff_min, eff_max = wave_limits(effects, z)
        zpoint = z[position]
        covered = ((band_range[:, 0] >= np.maximum(wmin * (1 + zpoint), eff_min[position])) &
                   (band_range[:, 1] <= np.minimum(wmax * (1 + zpoint), eff_max[position])))
        if not np.all(covered):
            dropped = ", ".join(sorted(data["band"][~covered].unique()))
            warnings.warn(f"{np.sum(~covered)} points dropped: band out of the model wavelength range "
                          f"({dropped})")
            data, position = data[covered], position[covered]
        if phase_range is not None:
            data, position = select_phase_range(data, position, truth["t0"].to_numpy(float),
                                                z, phase_range, time_key)

        # lightcurves of all targets: fittability and initial guess
        packed_lc = get_lightcurve_arrays(data, position, len(indexes), labels, time_key=time_key)
        fittable = select_fittable(packed_lc, minsnr=minsnr)
        theta_in, scan = get_initial_theta(packed_lc, truth, guess=guess, free=free)

        # batches: targets bucketed by number of points. No row padding: the
        # compiled kernel of a batch size is reused across calls, and padding
        # single-target calls (profile scans) up to a full batch would multiply
        # the work per iteration by the batch size.
        npoints_t = packed_lc["mask"].sum(1).astype(int)
        length = np.array([get_bucket_length(n_) for n_ in npoints_t])
        batches = []
        for length_ in np.unique(length[fittable]):
            members = np.flatnonzero(fittable & (length == length_))
            nbatch = max(1, int(batch_points) // int(length_))
            for start in range(0, len(members), nbatch):
                batches.append((int(length_), members[start:start + nbatch]))

        # per batch: the pointwise data (numpy, no cache), then compile and fit
        prepared = []
        for length_, sel in batches:
            row_of = np.full(len(indexes), -1)
            row_of[sel] = np.arange(len(sel))
            pts = np.flatnonzero(row_of[position] >= 0)
            eff_batch = [effect_ | dict(params={name_: values_[sel] for name_, values_ in effect_["params"].items()})
                         for effect_ in effects]
            pd = build_point_data(data.iloc[pts], row_of[position[pts]], z[sel], labels, bandpasses,
                                  static, eff_batch, time_key=time_key, pad_to=length_)
            theta_batch = jnp.asarray(theta_in[sel])
            packed = {key_: jnp.asarray(value_) for key_, value_ in pd.items()
                      if key_ not in ("nnodes", "nnodes0", "nc", "disjoint", "nbands")}
            prepared.append((length_, sel, theta_batch, packed, pd))

        pbar = None
        if progress_bar:
            from tqdm.auto import tqdm
            pbar = tqdm(total=len(batches), unit="batch")
            pbar.set_description("compiling")

        tasks = []
        for length_, sel, theta_batch, packed, pd in prepared:
            init_static = dict(smodel=static["key"], nnodes=pd["nnodes"], nnodes0=pd["nnodes0"], nc=pd["nc"],
                               t0_offsets=tuple(scan["t0_offsets"]),
                               c_values=tuple(scan["c_values"]) if "c_values" in scan else None,
                               free=free)
            fit_static = dict(smodel=static["key"], nnodes=pd["nnodes"], nnodes0=pd["nnodes0"], nc=pd["nc"],
                              disjoint=pd["disjoint"], nblocks=pd["nbands"], modelcov=modelcov, nrefit=nrefit,
                              loss=loss, f_scale=f_scale, free=free)
            tasks.append((initial_pointwise, (theta_batch, packed), init_static))
            tasks.append((fit_pointwise_batch, (theta_batch, packed), fit_static))
            if verbose:
                print(f"batch: {len(sel)} targets with <= {length_} points, "
                      f"nc={pd['nc']}, nnodes={pd['nnodes']}/{pd['nnodes0']}, disjoint={pd['disjoint']}")
        compile_all(tasks)
        if pbar is not None:
            pbar.set_description("fitting")

        out = {}
        for (length_, sel, theta_batch, packed, pd), init_task, fit_task in zip(prepared, tasks[::2], tasks[1::2]):
            theta0 = get_compiled(initial_pointwise, init_task[1], init_task[2])(theta_batch, packed)
            result = get_compiled(fit_pointwise_batch, fit_task[1], fit_task[2])(theta0, packed)
            result = {key_: np.asarray(value_)[:len(sel)] for key_, value_ in jax.block_until_ready(result).items()}
            for key_, value_ in result.items():
                out.setdefault(key_, []).append(value_)
            out.setdefault("pos", []).append(sel)
            if pbar is not None:
                pbar.update(1)

        if pbar is not None:
            pbar.close()

    if not out:
        return pandas.DataFrame(columns=PARAMS)

    results = _get_results_(out, z, parameter_table(effects, index=truth.index), indexes, free=free)
    check_results(results, c_max=c_max, modelcov=modelcov, nrefit=nrefit)
    return results


def _get_results_(out, z, effects_table, indexes, free=None):
    """Gather the fit outputs in a table, one row per fitted target.

    Parameters
    ----------
    out : dict
        Concatenated outputs of :func:`fit_pointwise_batch` (theta, cov, chi2,
        ndof, converged, nrefit, and robust_loss with a robust loss) and
        'pos', the rows of the fitted targets.
    z : numpy.ndarray
        (ntargets,) redshifts of all the targets.
    effects_table : pandas.DataFrame
        Parameters of the effects, one row per target (see
        :func:`saltjax.effects.parameter_table`).
    indexes : list
        The fitted targets.
    free : tuple of int or None, optional
        Indices of the fitted parameters. The default is None (all four).

    Returns
    -------
    pandas.DataFrame
        As :func:`saltjax.fit_salt`.
    """
    out = dict(out)
    pos = out.pop("pos")
    free = (0, 1, 2, 3) if free is None else tuple(int(i) for i in free)
    results = pandas.DataFrame(np.concatenate(out["theta"]), columns=PARAMS,
                               index=np.asarray(indexes)[np.concatenate(pos)])

    cov = np.concatenate(out["cov"])
    variances = np.diagonal(cov, axis1=1, axis2=2)
    valid = np.all(np.isfinite(cov), axis=(1, 2)) & np.all(variances[:, list(free)] > 0, axis=1)
    for i, param_i in enumerate(PARAMS):
        results[f"{param_i}_err"] = (np.sqrt(np.where(variances[:, i] > 0, variances[:, i], np.nan))
                                     if i in free else 0.0)
        for j, param_j in enumerate(PARAMS):
            results[f"cov_{param_i}{param_j}"] = cov[:, i, j]

    results["z"] = np.asarray(z)[np.concatenate(pos)]
    for col_ in effects_table.columns:
        results[col_] = effects_table[col_].to_numpy()[np.concatenate(pos)]
    for key_ in ("chi2", "ndof", "converged", "nrefit"):
        results[key_] = np.concatenate(out[key_])
    if "robust_loss" in out:
        results["robust_loss"] = np.concatenate(out["robust_loss"])
    results["valid"] = valid

    order = np.argsort(np.concatenate(pos))
    return results.iloc[order]