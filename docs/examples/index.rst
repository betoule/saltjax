Examples
========

Complete, executed notebooks. Download one (button at the top of each page) and adapt it.

.. grid:: 1 2 2 2
   :gutter: 3

   .. grid-item-card:: :octicon:`check-circle;1.5em;sd-mr-1` Validation against sncosmo
      :link: validation
      :link-type: doc

      Interpolation, model fluxes, model covariance, fitted parameters, errors
      and :math:`\chi^2`, compared with sncosmo.

   .. grid-item-card:: :octicon:`globe;1.5em;sd-mr-1` Dust and other effects
      :link: dust
      :link-type: doc

      Milky Way and host dust with any sncosmo dust law, per-target :math:`E(B-V)`
      and :math:`R_V`, user-defined effects, compared with sncosmo.

   .. grid-item-card:: :octicon:`graph;1.5em;sd-mr-1` Time-series templates
      :link: timeseries
      :link-type: doc

      Any ``sncosmo.TimeSeriesSource`` (Hsiao, Nugent, SNANA templates) with
      Milky Way and host dust: fits, comparison with sncosmo, speed.

   .. grid-item-card:: :octicon:`stopwatch;1.5em;sd-mr-1` Speed: saltjax vs sncosmo
      :link: speed
      :link-type: doc

      Timing breakdown and scaling with the number of SNe on a realistic ZTF
      simulation.

   .. grid-item-card:: :octicon:`shield-check;1.5em;sd-mr-1` Robust fit against outliers
      :link: robust_loss
      :link-type: doc

      The ``loss=`` option (huber, cauchy, tukey...): outlier photometry points
      down-weighted by IRLS instead of dragging the :math:`\chi^2` fit.

   .. grid-item-card:: :octicon:`graph;1.5em;sd-mr-1` Fitting :math:`t_0` grid nodes, choosing the robust loss
      :link: tmax_profile
      :link-type: doc

      The ``vary=`` option: one :math:`t_0` fixed per grid node, all nodes of a
      supernova in a single batched call; why a redescending loss must not drive
      the grid, and how the robust objective reads in :math:`\chi^2` units.

.. toctree::
   :hidden:
   :maxdepth: 1

   validation
   dust
   timeseries
   speed
   robust_loss
   tmax_profile
