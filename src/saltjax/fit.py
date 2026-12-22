"""Batched SALT2 / SALT3 fit of many lightcurves.

:func:`fit_salt` is the SALT2 / SALT3 fitter called by :func:`saltjax.fit_lc`
for a SALT source, without any upstream table (the band integrals at the
surface phase nodes are built per call). Its steps are also available on their
own, to check or reproduce a fit: :func:`select_fittable`,
:func:`get_initial_theta`, :func:`get_bucket_length` and :func:`check_results`.
"""

import warnings

import numpy as np
import pandas
import sncosmo
import jax
import jax.numpy as jnp

from .data import (build_point_data, get_time_key, check_magsys, get_target_position,
                   select_phase_range, get_lightcurve_arrays)
from .effects import get_effects, parameter_table, wave_limits
from .fitter import (enable_x64, get_compiled, compile_all, get_static_model,
                     make_pointwise_model, initial_pointwise, fit_pointwise_batch)
from .robust import get_loss

__all__ = ["fit_salt", "residual_weights",
           # steps of fit_salt
           "select_fittable", "get_initial_theta", "get_bucket_length", "check_results"]

PARAMS = ["t0", "x0", "x1", "c"]
LENGTH_BASE = 2      # growth factor of the lightcurve-length buckets
LENGTH_MIN = 16      # smallest bucket (number of points)
# initial guess scan (guess='data'): t0 offsets [day] around the highest S/N point, and colors
T0_OFFSETS = tuple(np.arange(-25., 25.5, 1.))
C_VALUES = (-0.2, 0., 0.2, 0.4)


# ================== #
#                    #
#   Fit              #
#                    #
# ================== #
def fit_salt(data, targets, indexes=None, modelcov=True, phase_range=[-10, 40],
                     guess="data", source="salt2", version=None, modeldir=None,
                     effects=None, effect_names=None, effect_frames=None, mwebv_key="mwebv", mw_r_v=3.1,
                     c_max=1.5, spacing=5., batch_points=2048, minsnr=5., nrefit=10,
                     loss="linear", f_scale=1.0, vary=None, bandpasses=None,
                     time_key=None, progress_bar=False, verbose=False, uncertainties=True):
    """Fit a SALT model on many lightcurves at once, without any upstream table.

    Reproduces ``sncosmo.fit_lc``, designed for surveys where each SN has its
    own effective bandpasses: nothing is tabulated per band or per redshift --
    the band integrals at the surface phase nodes are built per call
    (:func:`saltjax.data.build_point_data`) -- and the compiled kernel only
    depends on the source and on the batch shapes.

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
        Wavelength step of the band integrations [A]. The default is 5. This
        replaces the retired tables-based `dz` redshift-step option.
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
        Time column of `data`. The default is None.
    progress_bar : bool, optional
        Display a progress bar (requires tqdm). The default is False.
    verbose : bool, optional
        Print progress information. The default is False.
    uncertainties : bool, optional
        Compute the parameter covariance and errors (2 x the inverse Hessian
        of the objective at the best fit, as Minuit HESSE). If False, skip the
        output Hessian: the fitted-parameter `*_err` and `cov_*` columns are
        NaN and `valid` is False. With `modelcov=True`, internal refit
        Hessians are still computed to preserve the refit convergence test.
        The default is True.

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
                      if key_ not in ("nc", "disjoint", "nbands")}
            prepared.append((length_, sel, theta_batch, packed, pd))

        pbar = None
        if progress_bar:
            from tqdm.auto import tqdm
            pbar = tqdm(total=len(batches), unit="batch")
            pbar.set_description("compiling")

        tasks = []
        for length_, sel, theta_batch, packed, pd in prepared:
            init_static = dict(smodel=static["key"], nc=pd["nc"],
                               t0_offsets=tuple(scan["t0_offsets"]),
                               c_values=tuple(scan["c_values"]) if "c_values" in scan else None,
                               free=free)
            fit_static = dict(smodel=static["key"], nc=pd["nc"],
                              disjoint=pd["disjoint"], nblocks=pd["nbands"], modelcov=modelcov, nrefit=nrefit,
                              loss=loss, f_scale=f_scale, free=free, uncertainties=uncertainties)
            tasks.append((initial_pointwise, (theta_batch, packed), init_static))
            tasks.append((fit_pointwise_batch, (theta_batch, packed), fit_static))
            if verbose:
                print(f"batch: {len(sel)} targets with <= {length_} points, "
                      f"nc={pd['nc']}, disjoint={pd['disjoint']}")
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
    results.index.name = targets.index.name
    check_results(results, c_max=c_max, modelcov=modelcov, nrefit=nrefit, uncertainties=uncertainties)
    return results


def residual_weights(data, results, targets, source="salt2", version=None, modeldir=None,
                     modelcov=True, phase_range=[-10, 40],
                     effects=None, effect_names=None, effect_frames=None, mwebv_key="mwebv",
                     mw_r_v=3.1, c_max=1.5, spacing=5., loss="tukey", f_scale=1.0,
                     bandpasses=None, time_key=None):
    """Standardised residuals and IRLS weights of each point at the fitted parameters.

    Companion of :func:`fit_salt` / :func:`saltjax.fit_lc` with a robust `loss`:
    it re-evaluates the SALT model at the fitted (t0, x0, x1, c) and returns,
    for every point of the fitted targets, the standardised residual

    .. math::  z = (flux - model) / \\\\sqrt{fluxerr^2 + model^2 \\\\cdot rvar}
    (`rvar`: the model relative variance when `modelcov`, as in the fit) and
    the weight ``w = rho(z) / z^2`` of `loss` (see :mod:`saltjax.robust`) — the
    weights the last iteration of the fit used, which flag the outlier / bad
    photometry points. Points the fit did not use (band out of the model range,
    outside `phase_range`) get NaN.

    Give the same source and data options (`modelcov`, `phase_range`, effects,
    `c_max`, `spacing`, `time_key`) as the fit.

    Parameters
    ----------
    data : pandas.DataFrame
        Lightcurves, as in :func:`fit_salt`.

    results : pandas.DataFrame
        Output of :func:`fit_salt` / :func:`saltjax.fit_lc` (the fitted targets).

    targets : pandas.DataFrame
        Targets, as in :func:`fit_salt` (redshift, `t0` if `phase_range`, and
        the parameters of the effects).

    source : str or sncosmo.Source, optional
        The source of the fit (SALT2 / SALT3 only). The default is 'salt2'.

    version : str or None, optional
        Version of the source, if given by name. The default is None.

    modeldir : str or None, optional
        Directory of the source files, as in :func:`fit_salt`. The default is None.

    modelcov : bool, optional
        Include the model variance in the standardisation, as in the fit.
        The default is True.

    phase_range : list or None, optional
        Rest-frame phase range of the fit. The default is [-10, 40].

    effects, effect_names, effect_frames, mwebv_key, mw_r_v : optional
        The effects of the fit (see :func:`fit_salt`).

    c_max : float, optional
        Largest absolute colour for which the model is exact, as in the fit.
        The default is 1.5.

    spacing : float, optional
        Wavelength step of the band integrations [A]. The default is 5. This
        replaces the retired tables-based `dz` redshift-step option.

    loss : str, optional
        Robust loss whose weight to return. The default is 'tukey'.

    f_scale : float, optional
        Tuning scale of `loss`, in units of sigma. The default is 1.0.

    bandpasses : dict or None, optional
        ``{label: sncosmo.Bandpass}`` effective bandpasses, as in :func:`fit_salt`.
        The default is None (registered bands).

    time_key : str or None, optional
        Time column of the lightcurves. The default is None.

    Returns
    -------
    z, weight : pandas.Series
        The standardised residual and the loss weight of every point of the
        fitted targets (index as `data`; NaN for the points the fit did not
        use). A small weight flags an outlier: at `f_scale` = 1, `tukey` sets
        w = 0 beyond 4.685 sigma and gives w < 0.5 beyond ~2.1 sigma, while
        `huber` and `cauchy` only decrease w (no hard cut).

    Raises
    ------
    NotImplementedError
        If the source is not a SALT2 or SALT3 source.

    ValueError
        If `loss` is not a known loss.

    See Also
    --------
    fit_salt, saltjax.robust.get_loss : the fit, and the weight profiles.

    Examples
    --------
    >>> results = saltjax.fit_lc(data, targets, source="salt3", loss="tukey")  # doctest: +SKIP
    >>> z, w = saltjax.residual_weights(data, results, targets, source="salt3")  # doctest: +SKIP
    >>> outliers = w < 0.5   # doctest: +SKIP
    """
    weight = get_loss(loss)
    indexes = list(results.index)
    static = get_static_model(source, version, modeldir, c_max, spacing)

    truth = targets.loc[indexes]
    z = truth["z"].to_numpy(float)
    labels = sorted(data.loc[indexes]["band"].unique())

    with enable_x64(True):
        # the points used by the fit: the same selection as fit_salt, tracking the rows
        points = data.loc[indexes]
        time_key_ = get_time_key(points, time_key)
        check_magsys(points)
        index = points.index
        position = get_target_position(points, indexes)
        eff = get_effects(truth, effects, effect_names, effect_frames,
                          mwebv_key=mwebv_key, mw_r_v=mw_r_v)
        band_range = np.array([[bp_.minwave(), bp_.maxwave()]
                               for bp_ in (sncosmo.get_bandpass(b) if bandpasses is None
                                           else bandpasses[b] for b in points["band"])])
        wmin, wmax = static["wave_range"]
        eff_min, eff_max = wave_limits(eff, z)
        zpoint = z[position]
        covered = ((band_range[:, 0] >= np.maximum(wmin * (1 + zpoint), eff_min[position])) &
                   (band_range[:, 1] <= np.minimum(wmax * (1 + zpoint), eff_max[position])))
        points, position = points[covered], position[covered]
        if phase_range is not None:
            points, position = select_phase_range(points, position, truth["t0"].to_numpy(float),
                                                  z, phase_range, time_key)

        pd = build_point_data(points, position, z, labels, bandpasses, static, eff,
                              time_key=time_key_, pad_to=16)
        model = make_pointwise_model(static, pd["nc"])
        theta = jnp.asarray(results.loc[indexes, PARAMS].to_numpy(float))
        packed = {key_: pd[key_] for key_ in pd
                  if key_ not in ("nc", "disjoint", "nbands")}

        def one(theta_, pt_):
            flux, rvar, _ = model(theta_, pt_)
            flux = flux * pt_["mask"]
            sigma = jnp.sqrt(pt_["err"] ** 2 + flux ** 2 * rvar) if modelcov else pt_["err"]
            z_of_point = (pt_["flux"] * pt_["mask"] - flux) / sigma
            return z_of_point, weight(z_of_point, f_scale)

        z_grid, w_grid = jnp.asarray(jax.vmap(one)(theta, packed))

        # (target, slot) values back to the row order of the points (position is sorted by target)
        starts = np.r_[0, np.cumsum(np.bincount(position, minlength=len(indexes)))][:-1]
        slot = np.arange(len(position)) - starts[position]
        out_z, out_w = np.full(len(index), np.nan), np.full(len(index), np.nan)
        keep = index.isin(points.index)
        out_z[keep] = np.asarray(z_grid)[position, slot]
        out_w[keep] = np.asarray(w_grid)[position, slot]

    return (pandas.Series(out_z, index=index, name="residual_z"),
            pandas.Series(out_w, index=index, name="weight"))


# ================== #
#                    #
#   Steps            #
#                    #
# ================== #
def select_fittable(packed, minsnr=5.):
    """Select the targets that can be fitted.

    A target is fitted if it has at least one point with S/N >= `minsnr`, and
    more points than parameters (4).

    Parameters
    ----------
    packed : dict
        Output of :func:`saltjax.data.get_lightcurve_arrays`.

    minsnr : float, optional
        Minimum S/N of the best point. The default is 5.

    Returns
    -------
    numpy.ndarray
        (ntargets,) True for the targets to fit.

    Warns
    -----
    UserWarning
        If targets are not fitted (and why).
    """
    npoints = packed["mask"].sum(1).astype(int)
    detected = np.any((packed["flux"] / packed["err"] >= minsnr) & (packed["mask"] > 0), axis=1)
    constrained = npoints > len(PARAMS)
    if not np.all(detected):
        warnings.warn(f"{np.sum(~detected)} targets without data or detection are not fitted")
    if np.any(detected & ~constrained):
        warnings.warn(f"{np.sum(detected & ~constrained)} targets with <= {len(PARAMS)} points "
                      "(no degree of freedom) are not fitted")

    return detected & constrained


def get_initial_theta(packed, truth, guess="data", free=None):
    """Get the starting (t0, x0, x1, c) of each target, and the scan of the initial guess.

    The returned values are refined by :func:`saltjax.fitter.initial_pointwise`,
    which scans t0 (and c) and solves x0 linearly.

    Parameters
    ----------
    packed : dict
        Output of :func:`saltjax.data.get_lightcurve_arrays`.

    truth : pandas.DataFrame
        Targets (same order as `packed`), with 't0', 'x1' and 'c' columns if
        ``guess='truth'``.

    guess : {'data', 'truth'}, optional
        'data': t0 of the highest S/N point, x1 = c = 0, and a scan of t0
        (within +-25 days, 1-day steps) and c (`C_VALUES`). 'truth': the
        targets' t0, x1 and c (no scan). The default is 'data'.

    free : tuple of int or None, optional
        Indices of the fitted parameters in (t0, x0, x1, c) (see
        :func:`saltjax.fitter.fit_one_pointwise`). The fixed parameters take their
        value from the corresponding `truth` column (required), and the
        guess scan does not scan them. If None, all four. The default is
        None.

    Returns
    -------
    theta_in : numpy.ndarray
        (ntargets, 4) starting (t0, x0=1, x1, c).

    scan : dict
        Scan of the initial guess: ``t0_offsets`` and ``c_values`` (keyword
        arguments of :func:`saltjax.fitter.initial_pointwise`).

    Raises
    ------
    ValueError
        If `guess` is not 'data' or 'truth', or if a fixed parameter has no
        `truth` column.
    """
    free = (0, 1, 2, 3) if free is None else tuple(int(i) for i in free)

    if guess == "truth":
        t0_x1_c = truth[["t0", "x1", "c"]].to_numpy(float)
        scan = dict(t0_offsets=(0.,))
    elif guess == "data":
        # t0: time of the highest S/N point
        snr = np.where(packed["mask"] > 0, packed["flux"] / packed["err"], -np.inf)
        t0_best = packed["t"][np.arange(len(snr)), np.argmax(snr, axis=1)]
        t0_x1_c = np.column_stack([t0_best, np.zeros(len(snr)), np.zeros(len(snr))])
        scan = dict(t0_offsets=T0_OFFSETS, c_values=C_VALUES)
    else:
        raise ValueError(f"guess must be 'data' or 'truth', not {guess!r}")

    theta_in = np.column_stack([t0_x1_c[:, 0], np.ones(len(t0_x1_c)), t0_x1_c[:, 1], t0_x1_c[:, 2]])

    # fixed parameters: value from the targets, and no scan of them
    missing = [PARAMS[i] for i in range(4) if i not in free and PARAMS[i] not in truth.columns]
    if missing:
        raise ValueError(f"targets must provide a column for each fixed parameter: {missing}")
    for i in range(4):
        if i not in free:
            theta_in[:, i] = truth[PARAMS[i]].to_numpy(float)
    if 0 not in free:
        scan["t0_offsets"] = (0.,)
    if 3 not in free:
        scan["c_values"] = (float("nan"),)    # nan: keep the starting (fixed) c

    return theta_in, scan


def get_bucket_length(npoints, base=LENGTH_BASE, minimum=LENGTH_MIN):
    """Get the padded lightcurve length of a target: smallest ``minimum * base**k >= npoints``.

    Parameters
    ----------
    npoints : int
        Number of points of the lightcurve.

    base : int, optional
        Growth factor of the buckets. The default is `LENGTH_BASE` (2).

    minimum : int, optional
        Smallest bucket. The default is `LENGTH_MIN` (16).

    Returns
    -------
    int
        Padded length.
    """
    length = minimum
    while length < npoints:
        length *= base
    return length


def check_results(results, c_max=1.5, modelcov=True, nrefit=10, uncertainties=True):
    """Warn about invalid, out-of-range or non-converged fits.

    Parameters
    ----------
    results : pandas.DataFrame
        Output of :func:`fit_salt`.

    c_max : float, optional
        Largest absolute color for which the model is exact. The default is 1.5.

    modelcov : bool, optional
        Whether the model covariance was included (convergence is only
        checked then). The default is True.

    nrefit : int, optional
        Maximum number of refits (for the message). The default is 10.

    uncertainties : bool, optional
        Whether the covariance and errors were computed (if False, `valid`
        is False by design and no covariance warning is issued). The default
        is True.

    Warns
    -----
    UserWarning
        For each kind of problem found.
    """
    if uncertainties and not results["valid"].all():
        warnings.warn(f"{(~results['valid']).sum()} fits have an invalid covariance "
                      "(errors set to NaN, see the 'valid' column)")
    if (results["c"].abs() > c_max).any():
        warnings.warn(f"{(results['c'].abs() > c_max).sum()} fits have |c| > c_max={c_max}: "
                      "the model is not exact there, increase c_max.")
    if modelcov and not results["converged"].all():
        warnings.warn(f"{(~results['converged']).sum()} targets did not converge in {nrefit} refits")


def _get_results_(out, z, effects_table, indexes, free=None):
    """Gather the fit outputs in a table, one row per fitted target.

    Parameters
    ----------
    out : dict
        Concatenated outputs of :func:`saltjax.fitter.fit_pointwise_batch` (theta, cov, chi2,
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
