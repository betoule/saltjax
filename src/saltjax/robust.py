"""Robust losses (IRLS weights) for the fit.

A robust fit replaces the chi2 `sum r^2 / sigma^2` by `sum rho(z)`, with
`z = residual / sigma` the standardised residual. Each loss is implemented
through its IRLS weight `w(z) = rho(z) / z^2`, normalised so that
`rho(z) ~ z^2` near 0 (`w -> 1`): the fit minimises `sum_i w(z_i) z_i^2`
(diagonal covariance), or `rw @ C^-1 rw` with `rw = sqrt(w) * residual` when
using the model covariance. This equals the original chi2 for
`loss="linear"` (`w = 1`), and down-weights the points whose residual exceeds
the tuning scale for the other losses. The weights are recomputed at every
Levenberg-Marquardt iteration, under `jax.lax.stop_gradient`
(majorise-minimise / IRLS, which preserves the Gauss-Newton structure of the
step).

`f_scale` expresses the tuning scale in units of `sigma`; the tuning
constants are the standard ones (asymptotic efficiency ~95% at the Gaussian):
Huber `delta = 1.345 f_scale`, Cauchy `c = 2.385 f_scale`, Tukey
`c = 4.685 f_scale`.
"""

import jax.numpy as jnp

__all__ = ["LOSSES", "get_loss"]


def _linear(z, f_scale):
    """No robustness: the chi2 (w = 1)."""
    return jnp.ones_like(z)


def _huber(z, f_scale):
    """Huber: quadratic near 0, linear beyond delta = 1.345 f_scale."""
    delta = 1.345 * f_scale
    a = jnp.abs(z)
    return jnp.where(a <= delta, 1., delta * (2. * a - delta) / jnp.where(a > 0., a * a, 1.))


def _soft_l1(z, f_scale):
    """Pseudo-Huber: smooth, quadratic near 0, linear beyond f_scale."""
    t = (z / f_scale) ** 2
    return 2. / (1. + jnp.sqrt(1. + t))


def _cauchy(z, f_scale):
    """Lorentzian: logarithmic growth, c = 2.385 f_scale."""
    t = (z / (2.385 * f_scale)) ** 2
    return jnp.where(t > 0., jnp.log1p(t) / jnp.where(t > 0., t, 1.), 1.)


def _tukey(z, f_scale):
    """Tukey biweight: redescending, zero weight beyond c = 4.685 f_scale."""
    t = jnp.abs(z) / (4.685 * f_scale)
    return jnp.where(t < 1., (1. - t * t) ** 3, 0.)


LOSSES = {"linear": _linear, "huber": _huber, "soft_l1": _soft_l1, "cauchy": _cauchy,
          "tukey": _tukey}
"""dict: the IRLS weight function `w(z, f_scale)` of each loss, by name."""


def get_loss(loss):
    """Get the weight function `w(z, f_scale)` of a named loss.

    Parameters
    ----------
    loss : str
        One of the keys of :data:`LOSSES`: 'linear' (the chi2, the default),
        'huber', 'soft_l1', 'cauchy', 'tukey'.

    Returns
    -------
    callable
        ``weight(z, f_scale)``: the IRLS weight ``rho(z) / z^2`` of the
        standardised residual `z` (1 for 'linear'; 0 beyond the cutoff for
        'tukey').

    Raises
    ------
    ValueError
        If `loss` is not a known loss.
    """
    try:
        return LOSSES[loss]
    except KeyError:
        raise ValueError(f"loss must be one of {sorted(LOSSES)}, not {loss!r}") from None
