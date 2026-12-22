"""Batched Levenberg-Marquardt SALT fit (compiled with JAX).

- The pointwise engine: :func:`get_static_model` (SALT surfaces),
  :func:`make_pointwise_model` (the compiled model), :func:`get_cinv_pointwise`
  (inverse data + model covariance), :func:`levenberg_marquardt_pointwise`,
  :func:`fit_one_pointwise`, :func:`initial_pointwise` and
  :func:`fit_pointwise_batch`, compiled by :func:`get_compiled` /
  :func:`compile_all` and cached (see :func:`clear_cache`).
- The SALT surfaces and sources: :func:`get_salt_source`, :func:`load_surfaces`
  (see :class:`Surface`).
"""

import os
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache, partial

import numpy as np
from scipy import sparse
import sncosmo
from sncosmo.models import read_griddata_ascii

import jax
import jax.numpy as jnp

from .kernel import kernel_weights
from .robust import get_loss

__all__ = ["get_static_model", "make_pointwise_model", "get_cinv_pointwise",
           # one batch
           "levenberg_marquardt_pointwise", "fit_one_pointwise",
           "initial_pointwise", "fit_pointwise_batch",
           # compilation cache
           "compile_all", "get_compiled", "enable_x64", "clear_cache", "get_ncompiled",
           # SALT surfaces and sources
           "Surface", "load_surfaces", "check_surface_grids",
           "get_salt_source", "get_modeldir"]


# file names of the surfaces (sncosmo defaults), per source type. SALT2 gives
# the model variance relative to M0 (with an error scaling); SALT3 gives it in
# flux units (scaled as M0**2), without error scaling.
_SURFACE_FILES = {
    "salt2": {"M0": "salt2_template_0.dat",
              "M1": "salt2_template_1.dat",
              "LCRV00": "salt2_lc_relative_variance_0.dat",
              "LCRV11": "salt2_lc_relative_variance_1.dat",
              "LCRV01": "salt2_lc_relative_covariance_01.dat",
              "errscale": "salt2_lc_dispersion_scaling.dat"},
    "salt3": {"M0": "salt3_template_0.dat",
              "M1": "salt3_template_1.dat",
              "LCRV00": "salt3_lc_variance_0.dat",
              "LCRV11": "salt3_lc_variance_1.dat",
              "LCRV01": "salt3_lc_covariance_01.dat"},
}
_SOURCE_KINDS = {sncosmo.SALT2Source: "salt2", sncosmo.SALT3Source: "salt3"}

# ================== #
#                    #
#   SALT surfaces    #
#                    #
# ================== #
class Surface:
    """A SALT surface on its (phase, wavelength) grid.

    It is interpolated in wavelength with sncosmo's kernel at its phase nodes
    (see :meth:`get_values`). As in sncosmo, the kernel is applied in
    node-index space, so non-uniform wavelength grids are supported; the
    phase grid must be uniform.

    Instances are usually loaded with :meth:`Surface.from_file` (or all at once
    with :func:`load_surfaces`).

    Parameters
    ----------
    phase : numpy.ndarray
        Phase nodes [day], uniformly spaced.

    wave : numpy.ndarray
        Wavelength nodes [A].

    values : numpy.ndarray
        Values at the nodes, shape (nphase, nwave).

    Raises
    ------
    NotImplementedError
        If the phase grid is not uniform.
    """

    def __init__(self, phase, wave, values):
        """Initialize the Surface (see the class docstring for parameters)."""
        if not np.allclose(np.diff(phase), phase[1] - phase[0]):
            raise NotImplementedError("non-uniform SALT phase grids are not supported")

        self._phase = phase
        self._wave = wave
        self._values = values

    @classmethod
    def from_file(cls, filename, scale=1.):
        """Load a surface from a SALT grid file (sncosmo's ascii format).

        Parameters
        ----------
        filename : str
            Path of the file.

        scale : float, optional
            Multiplicative factor of the values. The default is 1.

        Returns
        -------
        Surface
            The loaded surface.
        """
        phase, wave, values = read_griddata_ascii(filename)
        return cls(phase, wave, values * scale)

    # --------- #
    #  GETTER   #
    # --------- #
    def get_values(self, wave, rows=slice(None), linear=False):
        """Get the values at the phase nodes `rows` and wavelengths `wave`.

        Parameters
        ----------
        wave : numpy.ndarray
            Wavelengths [A].

        rows : slice or list, optional
            Phase nodes. The default is all.

        linear : bool, optional
            Linear (instead of cubic convolution) interpolation in wavelength.
            The default is False.

        Returns
        -------
        numpy.ndarray
            Values, shape (nrows, len(wave)).
        """
        nwave = len(self.wave)
        # fractional node index (-1 or n outside the grid, where the kernel is 0)
        u = np.interp(np.asarray(wave, float), self.wave, np.arange(nwave), left=-1., right=nwave)
        idx, weights = kernel_weights(u, nwave)
        if linear:
            frac = u - idx[:, 1]
            inside = weights.sum(-1, keepdims=True) > 0
            weights = np.stack([np.zeros_like(frac), 1 - frac, frac, np.zeros_like(frac)], -1) * inside

        # sparse (len(wave), nwave) interpolation matrix: one product for all phase nodes
        W = sparse.csr_matrix((weights.ravel(), (np.repeat(np.arange(len(u)), 4), idx.ravel())),
                              shape=(len(u), nwave))
        return (W @ self.values[rows].T).T

    # --------- #
    #  Plotting #
    # --------- #
    def show(self, ax=None, phases=None, **kwargs):  # pragma: no cover
        """Show the surface at a few phase nodes, as a function of wavelength.

        Parameters
        ----------
        ax : matplotlib.axes.Axes or None, optional
            Axes to plot on. If None, a new figure is created. The default is None.

        phases : list of float or None, optional
            Phases [day] to show (the closest nodes are used). If None, -10,
            0, +10, +20 and +40 days. The default is None.

        **kwargs
            Passed to `matplotlib.axes.Axes.plot`.

        Returns
        -------
        matplotlib.figure.Figure
            The figure containing the plot.
        """
        if ax is None:
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=[7, 3.5])
        else:
            fig = ax.figure

        if phases is None:
            phases = [-10, 0, 10, 20, 40]

        for phase_ in phases:
            row = np.argmin(np.abs(self.phase - phase_))      # closest phase node
            ax.plot(self.wave, self.values[row], label=f"{self.phase[row]:+.0f} d", **kwargs)

        ax.set_xlabel("Rest-frame wavelength [Å]", fontsize="large")
        ax.legend(fontsize="small", frameon=False)
        return fig

    # ============= #
    #   Properties  #
    # ============= #
    @property
    def phase(self):
        """Phase nodes [day]."""
        return self._phase

    @property
    def wave(self):
        """Wavelength nodes [A]."""
        return self._wave

    @property
    def values(self):
        """Values at the nodes, shape (nphase, nwave)."""
        return self._values


@lru_cache(maxsize=8)
def load_surfaces(modeldir, kind, scale_factor):
    """Load (once per session, cached) the SALT surfaces of a model directory.

    Parameters
    ----------
    modeldir : str
        Directory of the source files (see :func:`get_modeldir`).

    kind : {'salt2', 'salt3'}
        Kind of source: sets the file names.

    scale_factor : float
        Flux scale of the source (``source._SCALE_FACTOR``): M0 and M1 are
        scaled by it, and the SALT3 variances (in flux units) by its square.

    Returns
    -------
    dict
        `Surface` per key: 'M0', 'M1', 'LCRV00', 'LCRV11', 'LCRV01', and
        'errscale' (SALT2 only).
    """
    def get_scale(key):
        if key in ("M0", "M1"):
            return scale_factor
        return scale_factor ** 2 if kind == "salt3" and key.startswith("LCRV") else 1.

    return {key: Surface.from_file(os.path.join(modeldir, filename), scale=get_scale(key))
            for key, filename in _SURFACE_FILES[kind].items()}


def check_surface_grids(surfaces):
    """Check that the surface grids are supported.

    Parameters
    ----------
    surfaces : dict
        Output of :func:`load_surfaces`.

    Raises
    ------
    NotImplementedError
        If M0 and M1 do not share their grid, or the LCRV and errscale grids
        do not share their phase nodes.
    """
    phase_var = surfaces["LCRV00"].phase
    if not all(np.allclose(surfaces[key].phase, phase_var) for key in _variance_keys(surfaces)):
        raise NotImplementedError("LCRV and errscale grids must share their phase nodes")
    if not (np.array_equal(surfaces["M0"].phase, surfaces["M1"].phase) and
            np.array_equal(surfaces["M0"].wave, surfaces["M1"].wave)):
        raise NotImplementedError("M0 and M1 must share their grid")


def _variance_keys(surfaces):
    """Keys of the model-variance surfaces present (errscale is SALT2 only)."""
    return [key for key in ("LCRV00", "LCRV11", "LCRV01", "errscale") if key in surfaces]

# ================== #
#                    #
#   Sources          #
#                    #
# ================== #
def get_salt_source(source, version=None):
    """Get a SALT2 or SALT3 source and check it is supported.

    Parameters
    ----------
    source : str or sncosmo.SALT2Source or sncosmo.SALT3Source
        Source name (any SALT2 or SALT3 source registered in sncosmo, e.g.
        'salt2', 'salt2-extended', 'salt3', 'salt3-nir') or instance.

    version : str or None, optional
        Version of the source, if given by name. The default is None (latest).

    Returns
    -------
    sncosmo.SALT2Source or sncosmo.SALT3Source
        The source.

    Raises
    ------
    NotImplementedError
        If the source is neither an ``sncosmo.SALT2Source`` nor an
        ``sncosmo.SALT3Source`` (their subclasses are not supported).
    """
    src = sncosmo.get_source(source, version=version) if isinstance(source, str) else source
    if type(src) not in _SOURCE_KINDS:
        raise NotImplementedError("only sncosmo.SALT2Source and sncosmo.SALT3Source are "
                                  f"supported, got {type(src).__name__}")
    return src


def get_modeldir(source):
    """Get the directory of the files of a registered SALT source.

    Parameters
    ----------
    source : sncosmo.SALT2Source or sncosmo.SALT3Source
        A source registered in sncosmo (see :func:`get_salt_source`).

    Returns
    -------
    str
        Directory of the source files (downloaded by sncosmo if needed).

    Raises
    ------
    ValueError
        If the source is not registered in sncosmo.
    """
    from sncosmo.builtins import DATADIR
    loader = sncosmo.models._SOURCES._loaders.get((source.name, source.version))
    if loader is None:
        raise ValueError(f"cannot locate the files of source {source.name!r} ({source.version}); "
                         "provide modeldir.")
    return DATADIR.abspath(loader[1][0], isdir=True)


def enable_x64(enabled=True):
    """Context manager to enable (or disable) 64-bit precision in JAX.

    Works with any jax version: recent jax provides ``jax.enable_x64``,
    older jax (e.g. the last versions supporting python 3.10) only
    ``jax.experimental.enable_x64``.

    Parameters
    ----------
    enabled : bool, optional
        Enable (True) or disable (False) 64-bit precision. The default is True.

    Returns
    -------
    contextmanager
        To be used as ``with enable_x64(): ...``. The flag is thread-local.

    Examples
    --------
    >>> with enable_x64():
    ...     x = jax.numpy.ones(3)  # float64
    """
    if hasattr(jax, "enable_x64"):          # recent jax
        return jax.enable_x64(enabled)

    from jax.experimental import enable_x64 as experimental_enable_x64  # older jax
    return experimental_enable_x64(enabled)


# ================== #
#                    #
#   Compilation      #
#                    #
# ================== #
_COMPILED = {}   # compiled functions, per (function, argument shapes, static arguments)


def _get_compile_key_(fn, args, static):
    """Key of `_COMPILED`: function name, argument structure/shapes/dtypes and static arguments."""
    leaves, tree = jax.tree_util.tree_flatten(args)
    return (fn.__name__, tree, tuple((leaf_.shape, str(leaf_.dtype)) for leaf_ in leaves),
            tuple(sorted(static.items())))


def get_compiled(fn, args, static):
    """Get `fn` compiled for these argument shapes (cached).

    Parameters
    ----------
    fn : callable
        A jitted function (e.g. :func:`fit_pointwise_batch`).

    args : tuple
        Positional (array) arguments.

    static : dict
        Static keyword arguments.

    Returns
    -------
    callable
        The compiled function, called with `args` only.
    """
    key = _get_compile_key_(fn, args, static)
    if key not in _COMPILED:
        with enable_x64(True):   # the x64 flag is thread-local
            _COMPILED[key] = fn.lower(*args, **static).compile()
    return _COMPILED[key]


def compile_all(tasks, max_workers=None):
    """Compile (fn, args, static) tasks in parallel threads (XLA releases the GIL).

    Parameters
    ----------
    tasks : list of tuple
        (fn, args, static) to compile (see :func:`get_compiled`).

    max_workers : int or None, optional
        Number of threads. If None, one per task, up to the number of CPUs.
        The default is None.
    """
    todo = {_get_compile_key_(*task_): task_ for task_ in tasks if _get_compile_key_(*task_) not in _COMPILED}
    if len(todo) > 1:
        with ThreadPoolExecutor(max_workers=max_workers or min(len(todo), os.cpu_count() or 1)) as executor:
            list(executor.map(lambda task_: get_compiled(*task_), todo.values()))
    else:
        for task_ in todo.values():
            get_compiled(*task_)


def clear_cache():
    """Empty the cache of compiled functions (they are recompiled when needed)."""
    _COMPILED.clear()


def get_ncompiled():
    """Get the number of compiled functions in the cache.

    Returns
    -------
    int
        Number of compiled (function, shapes, static arguments).
    """
    return len(_COMPILED)


# ================== #
#                    #
#   Pointwise engine #
#                    #
# ================== #

# static models, by key (the compiled functions look them up from their static
# 'smodel' argument, so that the compilation cache key stays hashable)
_STATICS = {}


def get_static_model(source="salt2", version=None, modeldir=None, c_max=1.5, spacing=5.):
    """Get the static objects of the pointwise model: the raw SALT surfaces.

    These have fixed shapes for a given source, so the compiled kernel does
    not depend on the survey.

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


def make_pointwise_model(static, nc):
    """Get the compiled kernel of the pointwise model.

    The closure holds the surfaces as constants: the compiled function only
    depends on the source (fixed shapes) and on the number of color terms `nc`
    -- never on the bandpasses or on the survey. The band integrals of the
    surfaces at their phase nodes are precomputed per call
    (:func:`saltjax.data.build_point_data`): each evaluation only interpolates
    them in phase, with no wavelength dimension.

    A fresh closure is built at each call and must not be reused across
    compilations: tracing a closure created while lowering another computation
    into this one makes jax turn its constants (and some intermediates) into
    inputs of the new computation, which then fails at call time.

    Parameters
    ----------
    static : dict
        Output of :func:`get_static_model`.
    nc : int
        Number of color terms.

    Returns
    -------
    callable
        ``model(theta, pt)``: ``(flux, rvar, cdisp)`` per point, for
        ``theta = (t0, x0, x1, c)`` and the per-target arrays `pt` (one target
        of :func:`saltjax.data.build_point_data`).
    """
    phM = static["phM"]
    phase0, dphase, nphase = float(phM[0]), float(phM[1] - phM[0]), len(phM)
    phV = static["phV"]
    phase0v, dphasev, nphasev = float(phV[0]), float(phV[1] - phV[0]), len(phV)
    relative_var = static["relative_var"]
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

        w_edge = jnp.zeros_like(wph)
        w_edge = w_edge.at[:, 1].set(wph[:, 1] * (first | last))
        w_edge = w_edge.at[:, 2].set(wph[:, 2] * (first | last))
        w_cubic = wph - w_edge

        # band integrals at the phase of each point: gather the phase-node
        # integrals (cubic fold) and add the edge correction (linear fold at
        # the edge phase nodes, slots 1 and 2 of the edge intervals)
        B_sel = jnp.take_along_axis(pt["B"], idxph[:, None, :, None], axis=2)   # (n, 2, 4, nc)
        cubic = jnp.einsum("ij,ikjn->kin", w_cubic, B_sel)
        Be1 = jnp.where(first[:, None, None], pt["Be"][:, :, 0, :], pt["Be"][:, :, 2, :])
        Be2 = jnp.where(first[:, None, None], pt["Be"][:, :, 1, :], pt["Be"][:, :, 3, :])
        edge = jnp.einsum("ij,ikjn->kin", w_edge[:, 1:3], jnp.stack([Be1, Be2], axis=2))
        F = cubic + edge                                                      # (2, n, nc)

        # color factor and flux
        color = jnp.sum(F * (c ** powers)[None], axis=-1) * 10. ** (-0.4 * c * pt["CLb"])
        flux = x0 * (color[0] + x1 * color[1]) * pt["zpn"]

        # model variance: M0 / M1 integrals (band averages for SALT3, as
        # sncosmo: rescaled by "Vnrm"), LCRV / errscale at wave_eff
        B0_sel = jnp.take_along_axis(pt["B0"], idxph[:, None, :], axis=2)       # (n, 2, 4)
        cubic0 = jnp.einsum("ij,ikj->ki", w_cubic, B0_sel)
        B0e1 = jnp.where(first[:, None], pt["B0e"][:, :, 0], pt["B0e"][:, :, 2])
        B0e2 = jnp.where(first[:, None], pt["B0e"][:, :, 1], pt["B0e"][:, :, 3])
        edge0 = w_edge[:, 1][None] * B0e1.T + w_edge[:, 2][None] * B0e2.T       # (2, n)
        F0 = cubic0 + edge0                                                   # (2, n)
        flux0 = F0[0]
        ftot = (F0[0] + x1 * F0[1]) / pt["Vnrm"]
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


def get_cinv_pointwise(pt, model, theta=None, disjoint=True, nblocks=None):
    """Get the operator v -> C^-1 v of the data covariance (+ model covariance).

    Without `theta`: C = diag(fluxerr^2). With `theta`: C = diag(fluxerr^2) +
    f f^T rcov(theta), block-diagonal with one block per band. Disjoint blocks
    (per-SN bandpasses: each block belongs to a single target) are inverted
    with scatter-adds over the dynamic block ids; shared blocks use a dense
    Woodbury.

    Parameters
    ----------
    pt : dict
        Per-target arrays of one target (see :func:`saltjax.data.build_point_data`).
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
        # dense Woodbury: one column per band label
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
                                  sigma=None, base=None, free=None, uncertainties=True):
    """Minimise r^T C^-1 r (or its robust counterpart) by Levenberg-Marquardt.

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
    uncertainties : bool, optional
        Compute the covariance as 2 x the inverse Hessian of the objective (as
        Minuit HESSE). If False, skip the Hessian and return a NaN covariance.
        The default is True.

    Returns
    -------
    q : jax.Array
        Best-fit rescaled free parameters, shape (nfree,).
    obj : jax.Array
        Objective (chi2 for `loss='linear'`) at `q`.
    cov_q : jax.Array
        Covariance of `q` (2 x the inverse Hessian of the objective, or NaN if
        `uncertainties` is False).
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

    def sw_residual_of(q):
        residual = residual_of(q)
        if loss == "linear":
            return jnp.ones_like(residual), residual
        sw = jnp.sqrt(jax.lax.stop_gradient(weight(residual / sigma, f_scale)))
        return sw, sw * residual

    def obj(q):
        _, rw = sw_residual_of(q)
        return rw @ cinv(rw)

    def step(carry, _):
        q, damping, obj_ = carry
        sw, residual_w = sw_residual_of(q)
        J = sw[:, None] * jax.jacfwd(model_of)(q)            # (npoints, 4)
        CJ = cinv(J)
        A = J.T @ CJ
        q_new = q + jnp.linalg.solve(A + damping * jnp.diag(jnp.diag(A) + 1e-12), CJ.T @ residual_w)
        obj_new = obj(q_new)
        better = obj_new < obj_
        return (jnp.where(better, q_new, q), jnp.where(better, damping * 0.3, damping * 10.),
                jnp.where(better, obj_new, obj_)), None

    (q, _, obj_), _ = jax.lax.scan(step, (q0, 1e-3, obj(q0)), None, length=niter)
    if uncertainties:
        cov_q = 2. * jnp.linalg.inv(jax.hessian(obj)(q))     # as Minuit HESSE
    else:
        cov_q = jnp.full((len(free), len(free)), jnp.nan, dtype=q.dtype)
    return q, obj_, cov_q


def fit_one_pointwise(theta0, pt, model, disjoint, nblocks, modelcov=True, niter=20, niter_refit=10,
                      nrefit=10, tol=0.1, loss="linear", f_scale=1.0, free=None, uncertainties=True):
    """Fit one target, following ``sncosmo.fit_lc`` for the model covariance.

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
        See :func:`saltjax.fit.fit_salt`.
    loss, f_scale : optional
        Robust loss and its tuning scale. The default is 'linear', 1.0.
    free : numpy.ndarray or None, optional
        Indices of the fitted parameters in (t0, x0, x1, c). The default is None.
    uncertainties : bool, optional
        Compute the covariance (see :func:`levenberg_marquardt_pointwise`). If
        False, the covariance of the output is NaN. With model covariance, the
        internal refit Hessian is still used for the convergence test. The
        default is True.

    Returns
    -------
    dict
        theta, cov, chi2, ndof, converged, nrefit (and robust_loss with a
        robust loss).
    """
    free = np.arange(4) if free is None else np.asarray(free)
    full_scale = jnp.array([1., theta0[1], 1., 1.])
    scale = full_scale[free]
    q = theta0[free] / scale
    q, obj, cov_q = levenberg_marquardt_pointwise(q, scale, pt, model,
                                                  get_cinv_pointwise(pt, model), niter, loss, f_scale,
                                                  pt["err"], base=theta0, free=free,
                                                  uncertainties=uncertainties)
    nrefit_done, converged = jnp.array(0), jnp.array(True)

    def theta_of(q_):
        return theta0.at[free].set(q_ * scale)

    if modelcov:
        def refit(carry):
            q, obj, cov_q, converged, nrefit_done = carry
            theta = jax.lax.stop_gradient(theta_of(q))
            cinv = get_cinv_pointwise(pt, model, theta, disjoint, nblocks)
            sigma = None
            if loss != "linear":
                flux_, rvar_, _ = model(theta, pt)
                sigma = jnp.sqrt(pt["err"] ** 2 + flux_ ** 2 * rvar_)
            q_new, obj_new, cov_new = levenberg_marquardt_pointwise(q, scale, pt, model, cinv,
                                                                    niter_refit, loss, f_scale, sigma,
                                                                    base=theta0, free=free,
                                                                    uncertainties=True)
            moved_little = jnp.all(jnp.abs(q_new - q) / jnp.sqrt(jnp.diag(cov_new)) < tol)
            # `converged` is False on entry (the loop exits otherwise): the
            # wheres of the scan version collapse to the new values
            return q_new, obj_new, cov_new, moved_little, nrefit_done + 1

        # while_loop, not scan: once every target of the batch has converged,
        # the remaining refits are skipped at runtime (under vmap a cond would
        # run both branches). The carried values match the scan + where version.
        q, obj, cov_q, converged, nrefit_done = jax.lax.while_loop(
            lambda carry: ~carry[3] & (carry[4] < nrefit),
            refit, (q, obj, cov_q, jnp.array(False), nrefit_done))

    cov_free = cov_q * jnp.outer(scale, scale) if uncertainties else jnp.full_like(cov_q, jnp.nan)
    out = dict(theta=theta_of(q),
               cov=jnp.zeros((4, 4)).at[np.ix_(np.asarray(free), np.asarray(free))].set(cov_free),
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


@partial(jax.jit, static_argnames=("smodel", "nc", "t0_offsets", "c_values", "free"))
def initial_pointwise(theta_in, packed, smodel, nc,
                      t0_offsets=(0.,), c_values=None, free=None):
    """Initial guess of a batch of targets.

    Parameters
    ----------
    theta_in : jax.Array
        Starting (t0, x0, x1, c), shape (ntargets, 4); x0 is ignored.
    packed : dict
        Packed arrays of the batch (one row per target).
    smodel : str
        Key of the static model (see :func:`get_static_model`).
    nc : int
        Number of color terms (see :func:`saltjax.data.build_point_data`).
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
    model = make_pointwise_model(_STATICS[smodel], nc)
    free_ = np.arange(4) if free is None else np.asarray([int(i) for i in free])

    dt0, color = jnp.meshgrid(jnp.asarray(t0_offsets),
                              jnp.asarray(c_values if c_values is not None else (jnp.nan,)))
    dt0, color = dt0.ravel(), color.ravel()

    # the per-trial model evaluation is latency-bound, not flop-bound: trials
    # are evaluated in chunks of CHUNK vmapped together, then folded in order
    # with the same strict < (which keeps the first minimum, as argmin does).
    # Padding repeats the first trial so it never wins; the batched reductions
    # can differ from the sequential scan in the last bits only.
    CHUNK = 8
    npad = (-dt0.shape[0]) % CHUNK
    if npad:
        dt0 = jnp.concatenate([dt0, jnp.repeat(dt0[:1], npad)])
        color = jnp.concatenate([color, jnp.repeat(color[:1], npad)])
    trials = jnp.stack([dt0, color], -1).reshape(-1, CHUNK, 2)

    def initial_one(packed_, theta_):
        weight = packed_["mask"] / packed_["err"] ** 2

        def one(inp):
            dt0_, color_ = inp[0], inp[1]
            theta_trial = theta_.at[0].add(dt0_).at[1].set(1.).at[3].set(
                jnp.where(jnp.isnan(color_), theta_[3], color_))
            model_flux = model(theta_trial, packed_)[0]      # for x0 = 1
            norm = jnp.sum(weight * model_flux * model_flux)
            x0 = jnp.clip(jnp.sum(weight * model_flux * packed_["flux"]) / jnp.where(norm > 0, norm, 1.),
                          1e-15, None)
            theta_solved = theta_trial.at[1].set(x0)
            chi2 = jnp.sum(weight * (packed_["flux"] - x0 * model_flux) ** 2)
            return theta_solved, chi2

        def body(carry, chunk):
            best_theta, best_chi2 = carry
            thetas, chi2s = jax.vmap(one)(chunk)
            for k in range(CHUNK):
                better = chi2s[k] < best_chi2
                best_theta = jnp.where(better, thetas[k], best_theta)
                best_chi2 = jnp.where(better, chi2s[k], best_chi2)
            return (best_theta, best_chi2), None

        carry0 = (theta_.at[1].set(1.), jnp.inf)
        (best_theta, _), _ = jax.lax.scan(body, carry0, trials)
        fixed = np.setdiff1d(np.arange(4), free_)
        return best_theta.at[fixed].set(theta_[fixed])

    return jax.vmap(initial_one)(packed, theta_in)


@partial(jax.jit, static_argnames=("smodel", "nc", "disjoint", "nblocks",
                                   "modelcov", "nrefit", "loss", "f_scale", "free", "uncertainties"))
def fit_pointwise_batch(theta0, packed, smodel, nc, disjoint, nblocks,
                        modelcov=True, nrefit=10, loss="linear", f_scale=1.0, free=None,
                        uncertainties=True):
    """Fit a batch of targets (vectorised :func:`fit_one_pointwise`).

    Parameters
    ----------
    theta0 : jax.Array
        Initial (t0, x0, x1, c), shape (ntargets, 4).
    packed : dict
        Packed arrays of the batch (one row per target).
    smodel : str
        Key of the static model (see :func:`get_static_model`).
    nc : int
        Number of color terms (see :func:`saltjax.data.build_point_data`).
    disjoint, nblocks : bool, int
        Covariance block structure (see :func:`get_cinv_pointwise`).
    modelcov, nrefit : optional
        See :func:`fit_one_pointwise`.
    loss, f_scale : optional
        Robust loss and its tuning scale. The default is 'linear', 1.0.
    free : tuple of int or None, optional
        Indices of the fitted parameters. The default is None (all four).
    uncertainties : bool, optional
        Compute the covariance (the Hessian of the objective). If False, the
        output covariance is NaN; with model covariance, internal refit
        Hessians are still used for convergence. The default is True.

    Returns
    -------
    dict
        theta, cov, chi2, ndof, converged and nrefit, one entry per target.
    """
    model = make_pointwise_model(_STATICS[smodel], nc)
    free = (0, 1, 2, 3) if free is None else tuple(int(i) for i in free)
    return jax.vmap(lambda theta_, pt_: fit_one_pointwise(theta_, pt_, model, disjoint, nblocks,
                                                          modelcov, 20, 10, nrefit, 0.1, loss, f_scale,
                                                          free, uncertainties=uncertainties))(theta0, packed)

