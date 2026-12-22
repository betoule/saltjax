.. _api:

API reference
=============

.. currentmodule:: saltjax

Top-level API
-------------

The entry point, directly accessible as ``saltjax.fit_lc``: any supported sncosmo source
(SALT2 / SALT3 or time series), with any effects.

.. autosummary::
   :toctree: generated/
   :nosignatures:

   fit_lc

Source families (``saltjax.sources``): which fitter :func:`fit_lc` uses for a source.

.. autosummary::
   :toctree: generated/
   :nosignatures:

   sources.get_source_kind

SALT2 / SALT3 fit (``saltjax.fit``): what :func:`fit_lc` calls for a SALT source, and its
steps, to check or reproduce a fit.

.. autosummary::
   :toctree: generated/
   :nosignatures:

   fit.fit_salt
   fit.residual_weights
   fit.select_fittable
   fit.get_initial_theta
   fit.get_bucket_length
   fit.check_results

Robust losses (``saltjax.robust``): the ``loss=`` option of the SALT fit, the
IRLS weight ``w(z) = rho(z) / z^2`` of each standardized residual (see
:doc:`/examples/robust_loss`).

.. autosummary::
   :toctree: generated/
   :nosignatures:

   robust.get_loss
   robust.LOSSES

The building blocks below live in their submodules. You do not need them to fit
lightcurves, but they let you check or reproduce each step of the fit (see
:doc:`/how_it_works`).

SALT surfaces and pointwise model (``saltjax.fitter`` and ``saltjax.data``)
--------------------------------------------------------------------------------

SALT2 / SALT3 surfaces, per-target band integrals, and the compiled pointwise
model. No upstream model or covariance tables are required.

.. autosummary::
   :toctree: generated/
   :nosignatures:

   fitter.Surface
   fitter.load_surfaces
   fitter.check_surface_grids
   fitter.get_salt_source
   fitter.get_modeldir
   fitter.get_static_model
   fitter.make_pointwise_model
   fitter.get_cinv_pointwise
   data.build_point_data
   data.get_bandpass
   data.bandpass_digest
   data.get_band_grids
   data.pad_band_grids
   data.get_ncolor_terms

Effects (``saltjax.effects``)
-----------------------------

Propagation effects (dust), as in ``sncosmo.Model`` (see :doc:`/examples/dust`).

.. autosummary::
   :toctree: generated/
   :nosignatures:

   effects.get_effects
   effects.parameter_table
   effects.get_extinction
   effects.transmission
   effects.wave_limits

Data (``saltjax.data``)
-----------------------

Pack lightcurves into arrays and build the per-target pointwise data.

.. autosummary::
   :toctree: generated/
   :nosignatures:

   data.get_time_key
   data.check_magsys
   data.get_target_position
   data.select_covered_points
   data.select_phase_range
   data.get_lightcurve_slots
   data.get_lightcurve_arrays

Interpolation kernel (``saltjax.kernel``)
-----------------------------------------

The Keys interpolation kernel used for the SALT surfaces.

.. autosummary::
   :toctree: generated/
   :nosignatures:

   kernel.keys_kernel
   kernel.kernel_weights

Low-level fitter (``saltjax.fitter``)
-------------------------------------

The compiled, batched functions used by :func:`~fit.fit_salt`.

.. autosummary::
   :toctree: generated/
   :nosignatures:

   fitter.fit_pointwise_batch
   fitter.initial_pointwise
   fitter.compile_all
   fitter.get_compiled
   fitter.enable_x64
   fitter.clear_cache
   fitter.get_ncompiled

Fit of a single target (traced and compiled by :func:`~fitter.fit_pointwise_batch`).

.. autosummary::
   :toctree: generated/
   :nosignatures:

   fitter.fit_one_pointwise
   fitter.levenberg_marquardt_pointwise

Time-series templates (``saltjax.timeseries``)
-----------------------------------------------

Fit of any ``sncosmo.TimeSeriesSource``: what :func:`fit_lc` calls for a time-series source.

.. autosummary::
   :toctree: generated/
   :nosignatures:

   timeseries.fit_timeseries
   timeseries.TimeSeriesTemplate

The steps of :func:`~timeseries.fit_timeseries`, to check or reproduce a fit.

.. autosummary::
   :toctree: generated/
   :nosignatures:

   timeseries.get_bspline_weights
   timeseries.get_timeseries_tables
   timeseries.get_band_integrals
   timeseries.pack_timeseries
   timeseries.timeseries_bandflux
   timeseries.select_fittable
   timeseries.get_initial_t0
   timeseries.get_t0_offsets
   timeseries.get_timeseries_batches
   timeseries.fit_timeseries_batches
   timeseries.get_results_table
   timeseries.fit_timeseries_one
   timeseries.fit_timeseries_batch
   timeseries.initial_timeseries_batch
