"""Batched Levenberg-Marquardt SALT fit (compiled with JAX).

- One target: :func:`get_cinv_operator` (inverse data + model covariance),
  :func:`levenberg_marquardt` (minimisation) and :func:`fit_one` (first fit,
  then refits with the model covariance, as ``sncosmo.fit_lc``).
- Batches: :func:`initial_batch` (initial guess) and :func:`fit_batch`
  (vectorised :func:`fit_one`), compiled by :func:`get_compiled` /
  :func:`compile_all` and cached (see :func:`clear_cache`).
"""

import math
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
from .model import bandflux, rvar_and_cdisp
from .robust import get_loss

__all__ = ["fit_batch", "initial_batch", "compile_all", "get_compiled", "enable_x64",
           # one target
           "get_cinv_operator", "levenberg_marquardt", "fit_one",
           # cache
           "clear_cache", "get_ncompiled"]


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


def get_ncolor_terms(xmax, tol=1e-13):
    """Get the number of terms of the exponential series so that the remainder < tol.

    The color factor ``exp(x)`` with ``x = -0.4 ln10 c dCL`` is written as its
    series; ``xmax`` is the largest ``|x|`` (see :func:`build_tables`).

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
#   One target       #
#                    #
# ================== #
def get_cinv_operator(packed, theta=None, grid=None, nbands=None):
    """Get the operator v -> C^-1 v of the data covariance (+ model covariance).

    Without `theta`: C = diag(fluxerr^2). With `theta`: C = diag(fluxerr^2) +
    f f^T rcov(theta) = D + U U^T, with D diagonal and U (npoints, nbands)
    holding cdisp_b * f on the points of band b, inverted exactly with the
    Woodbury identity (the dense covariance is never built).

    Parameters
    ----------
    packed : dict
        Packed arrays of the target (see :func:`saltjax.data.pack_lightcurves`).

    theta : jax.Array or None, optional
        (t0, x0, x1, c) at which the model covariance is computed. If None,
        no model covariance. The default is None.

    grid : tuple or None, optional
        Output of :func:`saltjax.model.phase_grids`. Required with `theta`.
        The default is None.

    nbands : int or None, optional
        Number of bands of the tables. Required with `theta`. The default is None.

    Returns
    -------
    callable
        ``apply(v)``: C^-1 v, for v of shape (npoints,) or (npoints, k).
        Masked (padded) points have C^-1 = 0.
    """
    mask = packed["mask"]
    if theta is None:
        dinv = mask / packed["err"] ** 2

        def apply_diagonal(v):
            return dinv.reshape(dinv.shape + (1,) * (v.ndim - 1)) * v
        return apply_diagonal

    # D: data variance + diagonal model variance; U: color dispersion (one column per band)
    flux = bandflux(theta, packed, grid)
    rvar, cdisp = rvar_and_cdisp(theta, packed, grid)
    dinv = mask / (packed["err"] ** 2 + flux ** 2 * rvar)                                 # (npoints,)
    U = (cdisp * flux * mask)[:, None] * (packed["band"][:, None] == jnp.arange(nbands)[None, :])  # (npoints, nbands)
    DU = dinv[:, None] * U
    S = jnp.linalg.inv(jnp.eye(nbands) + U.T @ DU)                                       # (nbands, nbands)

    def apply(v):
        # Woodbury: (D + U U^T)^-1 = D^-1 - D^-1 U (1 + U^T D^-1 U)^-1 U^T D^-1
        dv = dinv.reshape(dinv.shape + (1,) * (v.ndim - 1)) * v
        return dv - DU @ (S @ (DU.T @ v))
    return apply


def levenberg_marquardt(q0, scale, packed, grid, cinv, niter, loss="linear", f_scale=1.0,
                        sigma=None, base=None, free=None):
    """Minimise r^T C^-1 r (or its robust counterpart), with r = flux - model, by Levenberg-Marquardt.

    The parameters are rescaled (``theta = q * scale``) so that they are all
    of order 1 (x0 is ~1e-5). Only the parameters of `free` are fitted: the
    model theta is ``base`` with its entries `free` set to ``q * scale``, so
    fixed parameters keep their `base` value.

    Parameters
    ----------
    q0 : jax.Array
        Initial rescaled free parameters, shape (nfree,).

    scale : jax.Array
        Scale of each free parameter, shape (nfree,).

    packed : dict
        Packed arrays of the target.

    grid : tuple
        Output of :func:`saltjax.model.phase_grids`.

    cinv : callable
        Inverse covariance operator (see :func:`get_cinv_operator`).

    niter : int
        Number of iterations (fixed, for the JIT).

    loss : str, optional
        Robust loss (see :data:`saltjax.robust.LOSSES`). 'linear' (the default)
        minimises the chi2 r^T C^-1 r; the other losses minimise the
        IRLS-weighted objective rw^T C^-1 rw, with rw = sqrt(w) r and w the
        weight of the standardised residual (see :mod:`saltjax.robust`). The
        weights are recomputed at each iteration, under ``stop_gradient``.

    f_scale : float, optional
        Tuning scale of `loss`, in units of `sigma`. The default is 1.0.

    sigma : jax.Array or None, optional
        Standard deviation of each point used to standardise the residual,
        shape (npoints,). Required if `loss` is not 'linear'. The default is None.

    base : jax.Array or None, optional
        Full (4,) model theta holding the values of the fixed parameters (the
        entries `free` are ignored, taken from q). If None, zeros: all four
        parameters free. The default is None.

    free : numpy.ndarray or None, optional
        Indices of the fitted parameters in (t0, x0, x1, c). If None, all four.
        The default is None. Must be static (it sets the shapes of q and J).

    Returns
    -------
    q : jax.Array
        Best-fit rescaled free parameters, shape (nfree,).

    obj : jax.Array
        Objective (chi2 for `loss='linear'`) at `q`.

    cov_q : jax.Array
        Covariance of `q` (the free parameters): 2 x the inverse Hessian of the
        objective (as Minuit HESSE). For a robust loss this is only approximate
        (it ignores the residual dependence of the weights).
    """
    if loss != "linear" and sigma is None:
        raise ValueError("sigma is required when loss is not 'linear'")

    free = np.arange(4) if free is None else np.asarray(free)
    base = jnp.zeros(4) if base is None else base

    def theta_of(q):
        """Full (t0, x0, x1, c): base with the free entries set to q * scale."""
        return base.at[free].set(q * scale)

    def model(q):
        return bandflux(theta_of(q), packed, grid) * packed["mask"]

    def residual_of(q):
        return packed["flux"] * packed["mask"] - model(q)

    weight = get_loss(loss)

    def sw_of(q):
        """Sqrt of the IRLS weights (1 for 'linear', so chi2 unchanged)."""
        if loss == "linear":
            return jnp.ones_like(packed["flux"])
        return jnp.sqrt(jax.lax.stop_gradient(weight(residual_of(q) / sigma, f_scale)))

    def obj(q):
        rw = sw_of(q) * residual_of(q)
        return rw @ cinv(rw)

    def step(carry, _):
        q, damping, obj_ = carry
        sw = sw_of(q)
        residual_w = sw * residual_of(q)
        J = sw[:, None] * jax.jacfwd(model)(q)            # (npoints, 4), weights stopped
        CJ = cinv(J)
        A = J.T @ CJ                                      # (4, 4) normal matrix
        q_new = q + jnp.linalg.solve(A + damping * jnp.diag(jnp.diag(A) + 1e-12), CJ.T @ residual_w)
        obj_new = obj(q_new)
        # accept the step if the objective decreases (and trust the quadratic model more)
        better = obj_new < obj_
        return (jnp.where(better, q_new, q), jnp.where(better, damping * 0.3, damping * 10.),
                jnp.where(better, obj_new, obj_)), None

    (q, _, obj_), _ = jax.lax.scan(step, (q0, 1e-3, obj(q0)), None, length=niter)
    cov_q = 2. * jnp.linalg.inv(jax.hessian(obj)(q))       # as Minuit HESSE
    return q, obj_, cov_q


def fit_one(theta0, packed, grid, nbands, modelcov=True, niter=20, niter_refit=10, nrefit=10, tol=0.1,
            loss="linear", f_scale=1.0, free=None):
    """Fit one target, following ``sncosmo.fit_lc`` for the model covariance.

    A first fit without model covariance, then (if `modelcov`) refits with
    the model covariance computed at the current best fit, until all
    parameters move by less than `tol` sigma (or `nrefit` refits).

    It is traced and compiled by :func:`fit_batch` (one call per target);
    calling it directly (not compiled) is useful to check a single fit.

    Parameters
    ----------
    theta0 : jax.Array
        Initial (t0, x0, x1, c); the fixed parameters keep this value.

    packed : dict
        Packed arrays of the target.

    grid : tuple
        Output of :func:`saltjax.model.phase_grids`.

    nbands : int
        Number of bands of the tables.

    modelcov, niter, niter_refit, nrefit, tol : optional
        See :func:`fit_batch`.

    loss, f_scale : optional
        Robust loss and its tuning scale (see :func:`levenberg_marquardt`).
        The refits standardise the residual with the full diagonal variance
        ``err^2 + flux^2 * rvar`` at the current best fit.

    free : numpy.ndarray or None, optional
        Indices of the fitted parameters in (t0, x0, x1, c); the others stay
        at their `theta0` value (e.g. ``[1, 2, 3]`` to fit x0, x1, c at fixed
        t0 — a grid node). If None, all four. The default is None.

    Returns
    -------
    dict
        theta, cov (free parameters), chi2 (the plain chi2 at the best fit),
        robust_loss (the objective minimised, only if `loss` is not 'linear'),
        ndof (npoints - nfree), converged and nrefit.
    """
    free = np.arange(4) if free is None else np.asarray(free)
    full_scale = jnp.array([1., theta0[1], 1., 1.])        # x0 rescaled to ~1
    scale = full_scale[free]
    q = theta0[free] / scale
    q, obj, cov_q = levenberg_marquardt(q, scale, packed, grid,
                                        get_cinv_operator(packed), niter, loss, f_scale,
                                        packed["err"], base=theta0, free=free)
    nrefit_done, converged = jnp.array(0), jnp.array(True)

    def theta_of(q_):
        return theta0.at[free].set(q_ * scale)

    if modelcov:
        def refit(carry, _):
            q, obj, cov_q, converged, nrefit_done = carry
            # model covariance at the current best fit (not differentiated)
            theta = jax.lax.stop_gradient(theta_of(q))
            cinv = get_cinv_operator(packed, theta, grid, nbands)
            sigma = None
            if loss != "linear":
                rvar, _ = rvar_and_cdisp(theta, packed, grid)
                sigma = jnp.sqrt(packed["err"] ** 2 + bandflux(theta, packed, grid) ** 2 * rvar)
            q_new, obj_new, cov_new = levenberg_marquardt(q, scale, packed, grid, cinv, niter_refit,
                                                          loss, f_scale, sigma, base=theta0, free=free)
            moved_little = jnp.all(jnp.abs(q_new - q) / jnp.sqrt(jnp.diag(cov_new)) < tol)
            # once converged, keep the values (scan has a fixed length)
            return (jnp.where(converged, q, q_new), jnp.where(converged, obj, obj_new),
                    jnp.where(converged, cov_q, cov_new), converged | moved_little,
                    nrefit_done + (~converged)), None

        (q, obj, cov_q, converged, nrefit_done), _ = jax.lax.scan(
            refit, (q, obj, cov_q, jnp.array(False), nrefit_done), None, length=nrefit)

    out = dict(theta=theta_of(q),
               cov=jnp.zeros((4, 4)).at[np.ix_(np.asarray(free), np.asarray(free))]
                   .set(cov_q * jnp.outer(scale, scale)),      # fixed parameters: zero covariance
               ndof=jnp.sum(packed["mask"]) - len(free),
               converged=converged, nrefit=nrefit_done)
    if loss == "linear":
        out["chi2"] = obj
    else:
        # report the plain chi2 (comparable to sncosmo) and the objective minimised
        theta = jax.lax.stop_gradient(theta_of(q))
        cinv = get_cinv_operator(packed, theta, grid, nbands) if modelcov else get_cinv_operator(packed)
        residual = (packed["flux"] * packed["mask"] - bandflux(theta, packed, grid) * packed["mask"])
        out["chi2"] = residual @ cinv(residual)
        out["robust_loss"] = obj
    return out


# ================== #
#                    #
#   Batches          #
#                    #
# ================== #
@partial(jax.jit, static_argnames=("grid", "nbands", "modelcov", "niter", "niter_refit",
                                   "nrefit", "tol", "loss", "f_scale", "free"))
def fit_batch(theta0, packed, grid, nbands, modelcov=True, niter=20, niter_refit=10,
              nrefit=10, tol=0.1, loss="linear", f_scale=1.0, free=None):
    """Fit a batch of targets (vectorised :func:`fit_one`).

    Parameters
    ----------
    theta0 : jax.Array
        Initial (t0, x0, x1, c), shape (ntargets, 4).

    packed : dict
        Packed arrays of the targets (one row per target).

    grid : tuple
        Output of :func:`saltjax.model.phase_grids`.

    nbands : int
        Number of bands of the tables.

    modelcov : bool, optional
        Include the model covariance (as ``sncosmo.fit_lc``). The default is True.

    niter : int, optional
        Number of Levenberg-Marquardt iterations of the first fit.
        The default is 20.

    niter_refit : int, optional
        Number of iterations of each refit with model covariance.
        The default is 10.

    nrefit : int, optional
        Maximum number of refits with model covariance. The default is 10.

    tol : float, optional
        Refits stop when all parameters move by less than `tol` sigma.
        The default is 0.1 (as sncosmo).

    loss, f_scale : optional
        Robust loss and its tuning scale (see :func:`levenberg_marquardt`).

    free : tuple of int or None, optional
        Indices of the fitted parameters in (t0, x0, x1, c) (see
        :func:`fit_one`); a static argument (it sets the shape of the fit).
        If None, all four. The default is None.

    Returns
    -------
    dict
        theta, cov, chi2, ndof, converged and nrefit, one entry per target.
    """
    free = (0, 1, 2, 3) if free is None else tuple(int(i) for i in free)
    return jax.vmap(lambda theta_, packed_: fit_one(theta_, packed_, grid, nbands, modelcov, niter,
                                                    niter_refit, nrefit, tol, loss, f_scale, free))(theta0, packed)


@partial(jax.jit, static_argnames=("grid", "t0_offsets", "c_values", "free"))
def initial_batch(packed, theta_in, grid, t0_offsets=(0.,), c_values=None, free=None):
    """Get the initial guess of a batch of targets.

    t0 is scanned over `t0_offsets` (and c over `c_values`, if given), x0 is
    solved linearly, and the lowest chi2 is kept.

    Parameters
    ----------
    packed : dict
        Packed arrays of the targets (one row per target).

    theta_in : jax.Array
        Starting (t0, x0, x1, c), shape (ntargets, 4); x0 is ignored.

    grid : tuple
        Output of :func:`saltjax.model.phase_grids`.

    t0_offsets : tuple, optional
        Offsets added to the starting t0. The default is (0.,).

    c_values : tuple or None, optional
        Colors to try. If None, the starting c. The default is None.

    free : tuple of int or None, optional
        Indices of the fitted parameters in (t0, x0, x1, c); the scan may
        change them only, the others keep their `theta_in` value. If None,
        all four. The default is None.

    Returns
    -------
    jax.Array
        Initial (t0, x0, x1, c), shape (ntargets, 4).
    """
    free_ = np.asarray(range(4)) if free is None else np.asarray([int(i) for i in free])

    # grid of (t0 offset, c) trials; c = nan means "keep the starting c"
    dt0, color = jnp.meshgrid(jnp.asarray(t0_offsets),
                              jnp.asarray(c_values if c_values is not None else (jnp.nan,)))
    dt0, color = dt0.ravel(), color.ravel()

    def initial_one(packed_, theta_):
        weight = packed_["mask"] / packed_["err"] ** 2

        def trial(dt0_, color_):
            theta_trial = theta_.at[0].add(dt0_).at[1].set(1.).at[3].set(
                jnp.where(jnp.isnan(color_), theta_[3], color_))
            model_flux = bandflux(theta_trial, packed_, grid)          # for x0 = 1
            # x0: weighted linear least squares
            norm = jnp.sum(weight * model_flux * model_flux)
            x0 = jnp.clip(jnp.sum(weight * model_flux * packed_["flux"]) / jnp.where(norm > 0, norm, 1.),
                          1e-15, None)
            return theta_trial.at[1].set(x0), jnp.sum(weight * (packed_["flux"] - x0 * model_flux) ** 2)

        thetas, chi2 = jax.vmap(trial)(dt0, color)
        best = thetas[jnp.argmin(chi2)]
        # the fixed parameters never move: restore them from theta_in
        fixed = np.setdiff1d(np.arange(4), free_)
        return best.at[fixed].set(theta_[fixed])

    return jax.vmap(initial_one)(packed, theta_in)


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
        A jitted function (e.g. :func:`fit_batch`).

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
