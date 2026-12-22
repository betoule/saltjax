"""Per-point data of the SALT fit: bandpass grids, effects, color law and band integrals.

:func:`build_point_data` integrates the SALT surfaces and the effects transmission
over each lightcurve point (its bandpass at its redshift), and contracts the surfaces
with the integrands at the surface phase nodes -- without any upstream table: the
results depend only on the points, the surfaces and the effects. The compiled model
then only interpolates these band integrals in phase, at every model evaluation.

The band and lightcurve helpers are also available on their own, to check or plot
intermediate products: :func:`get_band_grids`, :func:`pad_band_grids`,
:func:`get_bandpass`, :func:`bandpass_digest`, :func:`check_magsys`,
:func:`get_target_position`, :func:`select_covered_points`,
:func:`select_phase_range`, :func:`get_lightcurve_slots`,
:func:`get_lightcurve_arrays`.
"""

import hashlib
import math
import warnings

import numpy as np
from scipy import sparse
import sncosmo
from sncosmo.constants import HC_ERG_AA, SPECTRUM_BANDFLUX_SPACING
from sncosmo.utils import integration_grid

from .kernel import kernel_weights
from .effects import transmission, wave_limits

__all__ = ["build_point_data",
           # bands, step by step
           "get_band_grids", "pad_band_grids", "get_bandpass", "bandpass_digest",
           # lightcurves, step by step
           "get_time_key", "check_magsys", "get_target_position",
           "select_covered_points", "select_phase_range",
           "get_lightcurve_slots", "get_lightcurve_arrays"]

# keys of the packed lightcurve arrays
LC_KEYS = ("t", "flux", "err", "zpn", "band", "mask")     # (ntargets, npoints) arrays


LN10_04 = -0.4 * np.log(10)

# ================== #
#                    #
#   Bands            #
#                    #
# ================== #
def get_bandpass(band):
    """The ``sncosmo.Bandpass`` of a band: a registered name or an instance (as-is).

    Parameters
    ----------
    band : str or sncosmo.Bandpass
        Name of a sncosmo-registered bandpass, or a ``sncosmo.Bandpass``
        instance (e.g. an effective bandpass built from a survey filterlib).

    Returns
    -------
    sncosmo.Bandpass
        The bandpass.
    """
    return band if isinstance(band, sncosmo.Bandpass) else sncosmo.get_bandpass(band)


def bandpass_digest(bandpass):
    """Short digest of the transmission of a bandpass (its cache identity)."""
    return hashlib.sha1(np.asarray(bandpass.wave, dtype=np.float64).tobytes()
                        + np.asarray(bandpass.trans, dtype=np.float64).tobytes()).hexdigest()[:16]

def get_band_grids(bands, spacing=5.):
    """Get the band integration grids (as ``sncosmo.Model.bandflux``).

    Parameters
    ----------
    bands : list of str or sncosmo.Bandpass
        Bandpasses: names of the sncosmo-registered bandpasses, or
        ``sncosmo.Bandpass`` instances (e.g. effective bandpasses built
        from a survey filterlib).

    spacing : float, optional
        Wavelength step of the integration [A]. The default is 5.

    Returns
    -------
    list of dict
        One dict per band: 'bp' (the ``sncosmo.Bandpass``), 'wave' (observer
        frame [A]), 'wgt' (wave x transmission) and 'base' (the integration
        weight, wgt dwave / (hc zp_ab)).
    """
    ab = sncosmo.get_magsystem("ab")
    band_grids = []
    for band_ in bands:
        bandpass = get_bandpass(band_)
        wave, dwave = integration_grid(bandpass.minwave(), bandpass.maxwave(), spacing)
        wgt = wave * bandpass(wave)
        band_grids.append(dict(bp=bandpass, wave=wave, wgt=wgt,
                               base=wgt * dwave / HC_ERG_AA / ab.zpbandflux(bandpass)))
    return band_grids

def pad_band_grids(band_grids):
    """Pad the band integration grids to the same length (zero weight).

    Parameters
    ----------
    band_grids : list of dict
        Output of :func:`get_band_grids`.

    Returns
    -------
    band_wave : numpy.ndarray
        Wavelengths [A] (edge-padded), shape (nbands, nlambda).

    band_base : numpy.ndarray
        Integration weights (zero-padded), shape (nbands, nlambda).

    band_wgt : numpy.ndarray
        wave x transmission (zero-padded), shape (nbands, nlambda).

    band_range : numpy.ndarray
        Wavelength range of each band [A], shape (nbands, 2).
    """
    nlambda = max(len(grid_["wave"]) for grid_ in band_grids)
    band_wave = np.array([np.pad(grid_["wave"], (0, nlambda - len(grid_["wave"])), mode="edge")
                          for grid_ in band_grids])
    band_base, band_wgt = (np.array([np.pad(grid_[key], (0, nlambda - len(grid_[key]))) for grid_ in band_grids])
                           for key in ("base", "wgt"))
    band_range = np.array([[grid_["bp"].minwave(), grid_["bp"].maxwave()] for grid_ in band_grids])
    return band_wave, band_base, band_wgt, band_range


# ================== #
#                    #
#   Per-point data   #
#                    #
# ================== #

# snap the compiled shapes, to limit the number of compilations
NNODES_SNAP = 64

NC_SNAP = 4


def get_ncolor_terms(xmax, tol=1e-13):
    """Get the number of terms of the exponential series so that the remainder < tol.

    The color factor ``exp(x)`` with ``x = -0.4 ln10 c dCL`` is written as its
    series; ``xmax`` is the largest ``|x|``.

    Parameters
    ----------
    xmax : float
        Largest absolute value of the exponent.

    tol : float, optional
        Tolerance on the first neglected term. The default is 1e-13.

    Returns
    -------
    int
        Number of terms.
    """
    return next(n for n in range(1, 200) if xmax ** n / math.factorial(n) < tol)


def build_point_data(points, position, z, labels, bandpasses, static, effects,
                     time_key=None, pad_to=16):
    """Build the per-point arrays of the pointwise model for a batch of targets.

    Everything is computed here, in numpy, for these points only (no cache,
    no table): the band integration grids (the flux grid of each bandpass,
    scaled by the redshift of the target; the shifted grid of the model
    variance, as ``sncosmo``), the transmission of the effects, the color-law
    terms, and the band integrals of the surfaces at their phase nodes. Every
    model quantity is constant within a (target, band) group -- points of a
    group share their redshift, bandpass and effects -- so it is computed once
    per group (the integrands are folded onto the surface wavelength nodes,
    then contracted with the surfaces) and scattered to the points. The
    results depend only on the points, the surfaces and the effects -- never
    on the number of bands or on the size of the survey.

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
        Output of :func:`saltjax.fitter.get_static_model`.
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
        data ('z', 'CLb', 'Vnrm', 'Vcol', 'Vecol', 'CD', 'blockid', 'bandid'),
        and the band integrals at the surface phase nodes: 'B' (flux integrals,
        shape (npoints, 2, nphase, nc)), 'Be' (edge phase nodes, linear
        wavelength fold, shape (npoints, 2, 4, nc)), 'B0' and 'B0e' (model
        variance integrals, shapes (npoints, 2, nphase) and (npoints, 2, 4)),
        plus the meta entries 'nc' (number of color terms), 'disjoint' (True
        when each covariance block belongs to a single target) and 'nbands'
        (number of labels).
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

    # (target, band) groups: every model quantity is constant within a group
    # (same redshift, bandpass and effects), so it is computed once per group
    # and scattered to the points of the group afterwards
    key = position * len(labels) + label_of_point
    _, rep, group_of_point = np.unique(key, return_index=True, return_inverse=True)
    ngroups = len(rep)
    group_position = position[rep]                            # (ngroups,)
    group_label = label_of_point[rep]                         # (ngroups,)

    # rest wavelengths of the flux integrals, and the effects transmission
    a_group = a[group_position]                               # (ngroups,)
    rest_wave = a_group[:, None] * wave_pad[group_label]      # (ngroups, ngrid_max)
    trans = np.zeros(rest_wave.shape)
    for ilabel, grid_ in enumerate(grids):
        gs = np.flatnonzero(group_label == ilabel)
        if len(gs) == 0:
            continue
        rows = np.unique(group_position[gs])
        eff_ = [effect_ | dict(params={name_: values_[rows] for name_, values_ in effect_["params"].items()})
                for effect_ in effects]
        trans_l = np.zeros((len(gs), ngrid_max))
        trans_l[:, :len(grid_["wave"])] = transmission(eff_, grid_["wave"], a[rows])[
            np.searchsorted(rows, group_position[gs])]
        trans[gs] = trans_l

    # color law: band mean and deviation from it
    colorlaw = static["source"]._colorlaw(rest_wave.ravel()).reshape(rest_wave.shape)
    wgt_group = wgt_pad[group_label]
    CLb = (colorlaw * wgt_group).sum(-1) / wgt_group.sum(-1)
    colorlaw_dev = LN10_04 * (colorlaw - CLb[:, None])

    # number of color terms: exact up to c_max for these points
    nc = NC_SNAP * math.ceil(get_ncolor_terms(static["c_max"] * np.abs(colorlaw_dev).max()) / NC_SNAP)

    # flux integrand and its color powers
    P = np.zeros(rest_wave.shape + (nc,))
    P[..., 0] = a_group[:, None] * base_pad[group_label] * trans
    for n in range(1, nc):
        P[..., n] = P[..., n - 1] * colorlaw_dev / n

    # fold onto the surface wavelength nodes (flux grid)
    idx, weights, weights_linear = _kernels_(rest_wave, static["M_wave"])
    lo = idx.min((-2, -1))
    nnodes = _snap_(int((idx.max((-2, -1)) + 1 - lo).max()))
    G = _fold_(idx, weights, P, lo, nnodes)
    Ge = _fold_(idx, weights_linear, P, lo, nnodes)

    # model variance: M0 / M1 integrals on the shifted grids (as sncosmo)
    bp_min = np.array([grid_["bp"].minwave() for grid_ in grids])[group_label]
    bp_max = np.array([grid_["bp"].maxwave() for grid_ in grids])[group_label]
    grid_v, dwave_v, valid_v = _shifted_grids_(a_group * bp_min, a_group * bp_max, static["spacing"])
    P0 = np.zeros(grid_v.shape)
    S0 = np.zeros(ngroups)                                    # sum of the transmission weights
    for ilabel, grid_ in enumerate(grids):
        gs = np.flatnonzero(group_label == ilabel)
        if len(gs) == 0:
            continue
        obs_wave = grid_v[gs] / a_group[gs][:, None]          # observer-frame wavelengths
        trans_v = np.interp(obs_wave.ravel(), grid_["bp"].wave, grid_["bp"].trans).reshape(obs_wave.shape)
        P0[gs] = np.where(valid_v[gs], trans_v * grid_v[gs] * dwave_v[gs][:, None] / HC_ERG_AA, 0.)
        S0[gs] = np.where(valid_v[gs], trans_v * grid_v[gs], 0.).sum(-1)
    idx0, weights0, weights0_linear = _kernels_(grid_v, static["M_wave"])
    lo0 = idx0.min((-2, -1))
    nnodes0 = _snap_(int((idx0.max((-2, -1)) + 1 - lo0).max()))
    G0 = _fold_(idx0, weights0, P0[..., None], lo0, nnodes0)[:, :, 0]
    Ge0 = _fold_(idx0, weights0_linear, P0[..., None], lo0, nnodes0)[:, :, 0]

    # SALT3: sncosmo divides the model variance by the band average (not the
    # band integral) of M0 + x1 M1; the average is the integral rescaled by
    # this per-point factor (the spacing is constant within each grid)
    Vnrm = np.where(static["relative_var"], 1., dwave_v * S0 / HC_ERG_AA)

    # LCRV / errscale at the effective (rest-frame) wavelength of each shifted
    # bandpass (as sncosmo), and color dispersion
    wave_eff = np.zeros(ngroups)
    for ilabel, grid_ in enumerate(grids):
        gs = np.flatnonzero(group_label == ilabel)
        if len(gs) == 0:
            continue
        rows = np.unique(group_position[gs])
        wave_eff[gs] = _shifted_wave_eff_(a[rows], grid_["bp"])[np.searchsorted(rows, group_position[gs])]
    Vcol, Vecol = _variance_columns_(wave_eff, static)
    CD = static["source"]._colordisp(wave_eff)

    # covariance blocks: one per distinct transmission (bandpass digest)
    digests = [bandpass_digest(grid_["bp"]) for grid_ in grids]
    _, block_of_label = np.unique(digests, return_inverse=True)
    blockid = block_of_label[label_of_point]
    # disjoint: each block holds the points of at most one target
    pairs = np.unique(blockid * ntargets + position)
    disjoint = bool(np.all(np.bincount(pairs // ntargets, minlength=len(digests)) <= 1))

    # band integrals at the surface phase nodes: contract the surfaces with the
    # group folds (chunked to bound the memory of the gathered surfaces), so the
    # compiled model only interpolates in phase and never reads the
    # wavelength-node folds at evaluation time
    M = static["M"]                                   # (2, nphase, nwave)
    nphase, nwave = M.shape[1], M.shape[2]
    M_edge = M[:, np.asarray(static["edge_m"])]       # (2, 4, nwave)
    B = np.zeros((ngroups, 2, nphase, nc))
    Be = np.zeros((ngroups, 2, 4, nc))
    B0 = np.zeros((ngroups, 2, nphase))
    B0e = np.zeros((ngroups, 2, 4))
    if ngroups:
        node = np.clip(lo[:, None] + np.arange(nnodes), 0, nwave - 1)     # (ngroups, nnodes)
        node0 = np.clip(lo0[:, None] + np.arange(nnodes0), 0, nwave - 1)
        chunk = max(1, int(2e8 / (2 * nphase * max(nnodes, nnodes0) * 8)))
        for start in range(0, ngroups, chunk):
            sl = slice(start, start + chunk)
            Mg = M[:, :, node[sl]]                    # (2, nphase, ng, nnodes)
            B[sl] = np.matmul(Mg.transpose(2, 0, 1, 3), G[sl][:, None])
            Mge = M_edge[:, :, node[sl]]              # (2, 4, ng, nnodes)
            Be[sl] = np.matmul(Mge.transpose(2, 0, 1, 3), Ge[sl][:, None])
            Mg0 = M[:, :, node0[sl]]                  # (2, nphase, ng, nnodes0)
            B0[sl] = np.matmul(Mg0.transpose(2, 0, 1, 3), G0[sl][:, None, :, None])[..., 0]
            Mge0 = M_edge[:, :, node0[sl]]            # (2, 4, ng, nnodes0)
            B0e[sl] = np.matmul(Mge0.transpose(2, 0, 1, 3), Ge0[sl][:, None, :, None])[..., 0]

    # scatter the group values to the points, then to the padded arrays
    B, Be, B0, B0e = (value[group_of_point] for value in (B, Be, B0, B0e))
    CLb, Vnrm, Vcol, Vecol, CD = (value[group_of_point] for value in (CLb, Vnrm, Vcol, Vecol, CD))

    out = {key_: lightcurves[key_] for key_ in ("t", "flux", "err", "zpn", "mask")}
    for key_, value_ in dict(z=z[position], CLb=CLb, CD=CD, blockid=blockid,
                             bandid=label_of_point).items():
        out[key_] = _pad1d_(value_, position, slot, ntargets, npoints)
    for key_, value_ in dict(B=B, Be=Be, B0=B0, B0e=B0e, Vcol=Vcol, Vecol=Vecol).items():
        out[key_] = _padnd_(value_, position, slot, ntargets, npoints)
    out["Vnrm"] = _padnd_(Vnrm, position, slot, ntargets, npoints, fill=1.)   # padded points: unused
    out.update(nc=nc, disjoint=disjoint, nbands=len(labels))
    return out


def _snap_(nnodes):
    """Snap a node span up to a multiple of NNODES_SNAP (compiled shape)."""
    return NNODES_SNAP * math.ceil(max(nnodes, 1) / NNODES_SNAP)


def _pad1d_(values, position, slot, ntargets, npoints):
    """Scatter per-point values (npts,) to a padded (ntargets, npoints) array."""
    out = np.zeros(ntargets * npoints, dtype=np.asarray(values).dtype)
    out[position * npoints + slot] = values
    return out.reshape(ntargets, npoints)


def _padnd_(values, position, slot, ntargets, npoints, fill=0.):
    """Scatter per-point arrays (npts, ...) to padded (ntargets, npoints, ...)."""
    out = np.full((ntargets * npoints,) + values.shape[1:], fill, dtype=np.asarray(values).dtype)
    out[position * npoints + slot] = values
    return out.reshape((ntargets, npoints) + values.shape[1:])


def _kernels_(rest_wave, surface_wave):
    """Interpolation kernels of the surfaces at the rest wavelengths.

    As ``sncosmo`` (cubic convolution in node-index space, linear in the first
    and last interval).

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
    uses 4 nodes).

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
    then interpolates them in phase (see :func:`saltjax.fitter.make_pointwise_model`).

    Parameters
    ----------
    wave_eff : numpy.ndarray
        Effective (rest-frame) wavelength of each point [A], shape (npts,).
    static : dict
        Output of :func:`saltjax.fitter.get_static_model`.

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
#   Lightcurves      #
#                    #
# ================== #
def get_time_key(data, time_key=None):
    """Get the time column of the lightcurves.

    Parameters
    ----------
    data : pandas.DataFrame
        Lightcurve data.

    time_key : str or None, optional
        Time column. If None, the first of 'time', 'mjd' or 'jd' found.
        The default is None.

    Returns
    -------
    str
        Name of the time column.

    Raises
    ------
    ValueError
        If `time_key` is None and no time column is found.
    """
    if time_key is not None:
        return time_key

    time_key = next((k for k in ("time", "mjd", "jd") if k in data.columns), None)
    if time_key is None:
        raise ValueError(f"cannot parse the time column, provide time_key. {list(data.columns)=}")

    return time_key


def check_magsys(data):
    """Check that all points are in the 'ab' magnitude system.

    Parameters
    ----------
    data : pandas.DataFrame
        Lightcurves. Points are assumed 'ab' if there is no 'zpsys' column.

    Raises
    ------
    NotImplementedError
        If a magnitude system other than 'ab' is used.
    """
    if "zpsys" in data.columns and not data["zpsys"].str.lower().eq("ab").all():
        magsys = sorted(data["zpsys"].str.lower().unique())
        raise NotImplementedError(f"only the 'ab' magnitude system is supported, {magsys=}")


def get_target_position(data, indexes):
    """Get the row (position in `indexes`) of the target of each point.

    Parameters
    ----------
    data : pandas.DataFrame
        Lightcurves, the target is the first level of the index.

    indexes : list
        Packed targets.

    Returns
    -------
    numpy.ndarray
        (npoints,) row of each point.
    """
    target_to_row = {index_: row_ for row_, index_ in enumerate(indexes)}
    return np.fromiter((target_to_row[index_] for index_ in data.index.get_level_values(0)),
                       int, len(data))


def select_covered_points(data, position, tables, z, effects):
    """Drop the points whose band is out of the model wavelength range.

    As ``sncosmo.fit_lc``: the band must be within the (redshifted) model
    wavelength range, and within the range allowed by the effects.

    Parameters
    ----------
    data : pandas.DataFrame
        Lightcurves.

    position : numpy.ndarray
        (npoints,) row of the target of each point.

    tables : dict
        Band info: 'bands', 'band_range' and 'wave_range' (as in
        :func:`saltjax.timeseries.get_timeseries_tables`).

    z : numpy.ndarray
        (ntargets,) redshifts.

    effects : list of dict
        Effects of the targets (see :func:`saltjax.effects.get_effects`).

    Returns
    -------
    data : pandas.DataFrame
        Lightcurves, covered points only.

    position : numpy.ndarray
        Row of the target of each kept point.

    Warns
    -----
    UserWarning
        If points are dropped.
    """
    band_ids = data["band"].map({band_: i for i, band_ in enumerate(tables["bands"])}).to_numpy()
    band_range = tables["band_range"][band_ids]            # (npoints, 2) observer frame [A]
    wmin, wmax = tables["wave_range"]                      # rest frame [A]
    effect_min, effect_max = wave_limits(effects, z)       # (ntargets,) observer frame [A]

    zpoint = z[position]
    covered = ((band_range[:, 0] >= np.maximum(wmin * (1 + zpoint), effect_min[position])) &
               (band_range[:, 1] <= np.minimum(wmax * (1 + zpoint), effect_max[position])))
    if np.all(covered):
        return data, position

    dropped_bands = ", ".join(sorted(data["band"][~covered].unique()))
    warnings.warn(f"{np.sum(~covered)} points dropped: band out of the model wavelength range "
                  f"({dropped_bands})")
    return data[covered], position[covered]


def select_phase_range(data, position, t0, z, phase_range, time_key=None):
    """Keep the points within the rest-frame phase range.

    Parameters
    ----------
    data : pandas.DataFrame
        Lightcurves.

    position : numpy.ndarray
        (npoints,) row of the target of each point.

    t0 : numpy.ndarray
        (ntargets,) times of maximum.

    z : numpy.ndarray
        (ntargets,) redshifts.

    phase_range : list
        [min, max] rest-frame phase [day].

    time_key : str or None, optional
        Time column of `data`. If None, the first of 'time', 'mjd' or 'jd'
        found (see :func:`get_time_key`). The default is None.

    Returns
    -------
    data : pandas.DataFrame
        Lightcurves, points within `phase_range` only.

    position : numpy.ndarray
        Row of the target of each kept point.
    """
    time_key = get_time_key(data, time_key)
    phase = (data[time_key].to_numpy() - t0[position]) / (1 + z[position])  # rest frame [day]
    keep = (phase >= phase_range[0]) & (phase <= phase_range[1])
    return data[keep], position[keep]


def get_lightcurve_slots(position, pad_to=16):
    """Get the column of each point in the padded arrays.

    Points keep their order within each target.

    Parameters
    ----------
    position : numpy.ndarray
        (npoints,) row of the target of each point.

    pad_to : int, optional
        The number of columns is padded to a multiple of `pad_to`.
        The default is 16.

    Returns
    -------
    slot : numpy.ndarray
        (npoints,) column of each point.

    npoints_max : int
        Number of columns of the padded arrays.
    """
    order = np.argsort(position, kind="stable")             # points grouped by target
    sorted_position = position[order]
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_position)) + 1]  # first point of each target
    counts = np.diff(np.r_[starts, len(sorted_position)])    # points per target

    slot = np.empty(len(sorted_position), int)
    slot[order] = np.arange(len(sorted_position)) - np.repeat(starts, counts)

    if len(slot) == 0:
        return slot, pad_to

    npoints_max = int(np.ceil((slot.max() + 1) / pad_to) * pad_to)
    return slot, npoints_max


def get_lightcurve_arrays(data, position, ntargets, bands, time_key=None, pad_to=16):
    """Place the lightcurve points in padded (ntargets, npoints) arrays.

    Parameters
    ----------
    data : pandas.DataFrame
        Lightcurves (selected points).

    position : numpy.ndarray
        (npoints,) row of the target of each point.

    ntargets : int
        Number of rows.

    bands : list of str
        Bands of the tables; 'band' is stored as the index in this list.

    time_key : str or None, optional
        Time column of `data`. If None, the first of 'time', 'mjd' or 'jd'
        found (see :func:`get_time_key`). The default is None.

    pad_to : int, optional
        The number of columns is padded to a multiple of `pad_to`.
        The default is 16.

    Returns
    -------
    dict
        One array per key of `LC_KEYS`. Padded points have ``mask=0`` and
        ``err=1`` (to avoid divisions by 0).
    """
    time_key = get_time_key(data, time_key)
    slot, npoints_max = get_lightcurve_slots(position, pad_to=pad_to)
    band_ids = {band_: i for i, band_ in enumerate(bands)}

    out = {k: np.zeros((ntargets, npoints_max)) for k in LC_KEYS}
    out["t"][position, slot] = data[time_key]
    out["flux"][position, slot] = data["flux"]
    out["err"][position, slot] = data["fluxerr"]
    out["zpn"][position, slot] = 10 ** (0.4 * data["zp"].to_numpy(float))  # zero point in flux
    out["band"][position, slot] = data["band"].map(band_ids)
    out["mask"][position, slot] = 1.

    out["err"][out["mask"] == 0] = 1.          # padded points: avoid divisions by 0
    out["band"] = out["band"].astype(int)
    return out


