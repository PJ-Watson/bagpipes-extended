User Guide
==========

This guide provides detailed explanations of the methodology, configuration
options, and caveats behind ``bagpipes-extended``. For a short example of an
end-to-end workflow, I would recommended starting with the
:doc:`../quickstart`. For a complete description of all class and function
signatures, consult the :doc:`../reference`.

The guide is organised into three sections:

- **Atlas Fitting** --- sampling strategies, analytical ``massformed``
  factoring, bounded Laplace marginalisation, marginal log-evidence and Kish
  effective sample size (``n_eff``), photometric unit and filter handling,
  optional emission-line flux fitting, ``extra_derived`` SFH quantities, memory
  management, analysis hooks, and current atlas-mode caveats.
- **Spectrum Synthesis** --- accelerated repeated model evaluation with
  ``BagpipesSpecGenerator``, ``ExtendedModelGalaxy``, and ``ExtendedSFH``,
  ``sample_spec`` options (including ``cont_only``, ``rm_line``, and
  ``exact_line_phot``), standalone emission-line synthesis via
  ``gen_emline_spectra``, and flux-conserving spectral resampling backends.
- **Extensions & Utilities** --- explicit, idempotent hook registration, the
  redshift-varying continuity star formation history (``contvz``),
  ``ExtendedFitCatalogue``, preset builders, catalogue loaders, and plotting
  helpers.

.. toctree::
   :maxdepth: 2

   atlas_fitting
   specgen
   extensions
