Reference/API
=============

``bagpipes-extended`` exposes its primary public classes and functions at the
top level (``bagpipes_extended``) via PEP 562 lazy imports (``__getattr__`` and
``__dir__``). Lower-level utilities, including the Cython kernels in
``bagpipes_extended.c_utils``, individual hook implementations, and auxiliary
plotting helpers, remain in their respective submodules.

Top-Level Exports
-----------------

As defined in ``src/bagpipes_extended/__init__.py``, importing
``bagpipes_extended`` does **not** eagerly import ``bagpipes``, load
stellar/Cloudy model grids, or monkey-patch upstream ``bagpipes`` automatically
(see :doc:`user_guide/extensions` for explicit hook registration).

Only the two version attributes (``__version__`` and ``__version_tuple__``) are
loaded eagerly on import. All remaining public classes and functions listed in
``bagpipes_extended.__all__`` are resolved on first attribute access via
``__getattr__``, and cached in the package namespace, with ``__dir__`` exposing
all entries in ``__all__`` for reference.

.. code-block:: python

   from bagpipes_extended import (
       AtlasFitter,
       AtlasGenerator,
       BagpipesSpecGenerator,
   )

The complete list of symbols in ``bagpipes_extended.__all__`` is summarised
below:

.. list-table::
   :header-rows: 1
   :widths: 24 28 48

   * - Symbol
     - Origin
     - Description
   * - ``__version__``
     - ``bagpipes_extended._version`` (eager)
     - Installed package version string (managed by ``setuptools_scm``).
   * - ``__version_tuple__``
     - ``bagpipes_extended._version`` (eager)
     - Installed package version tuple (managed by ``setuptools_scm``).
   * - ``AtlasFitter``
     - ``bagpipes_extended.atlas.fitter``
     - Fit photometric (and optional emission-line) catalogues against a
       pre-computed HDF5 model atlas.
   * - ``AtlasGenerator``
     - ``bagpipes_extended.atlas.generator``
     - Generate and write pre-filtered, redshift-sorted HDF5 model atlases.
   * - ``inspect_atlas``
     - ``bagpipes_extended.atlas.fitter``
     - Read metadata, schema summary, and memory footprint from an HDF5 model
       atlas without loading ``model_atlas`` into RAM.
   * - ``BagpipesSpecGenerator``
     - ``bagpipes_extended.specgen``
     - Synthesise galaxy model spectra (``sample_spec``) and standalone
       emission-line spectra (``gen_emline_spectra``).
   * - ``ExtendedModelGalaxy``
     - ``bagpipes_extended.specgen``
     - Extension of ``bagpipes.models.model_galaxy`` with continuum-only mode,
       selective line removal, and spectral resampling options.
   * - ``ExtendedSFH``
     - ``bagpipes_extended.specgen``
     - Extension of ``bagpipes.models.star_formation_history`` supporting
       ``contvz`` and extended SFH derived quantities.
   * - ``air_to_vac``
     - ``bagpipes_extended.specgen``
     - Convert air wavelengths to vacuum wavelengths.
   * - ``ExtendedFitCatalogue``
     - ``bagpipes_extended.catalogue``
     - Extended ``bagpipes.catalogue.fit_catalogue`` with automatic hook
       registration, blended emission-line fluxes, ``pocomc`` argument
       forwarding, and microjansky summary plots.
   * - ``compute_contvz_bin_edges``
     - ``bagpipes_extended.sfh``
     - Compute ascending integer lookback-age bin edges (in Myr) for the
       ``contvz`` SFH.
   * - ``contvz``
     - ``bagpipes_extended.sfh``
     - Evaluate a redshift-varying continuity star formation history.
   * - ``register_contvz``
     - ``bagpipes_extended.sfh``
     - Idempotently register ``contvz`` on
       ``bagpipes.models.star_formation_history``.
   * - ``register_derived_quantities``
     - ``bagpipes_extended.sfh``
     - Idempotently register extended SFH derived quantities (``sfr10``,
       ``sfr100``, ``tform10``, ``tform50``, ``tform90``) on ``bagpipes``.
   * - ``register_extensions``
     - ``bagpipes_extended.extensions``
     - Idempotently register ``bagpipes_extended`` patches on upstream
       ``bagpipes`` (``contvz``, derived quantities, posterior helpers, and
       blended line-flux likelihoods).
   * - ``mujy_summary_plot``
     - ``bagpipes_extended.plotting``
     - Create a microjansky-scale SED and posterior summary plot for a
       ``bagpipes`` fit.
   * - ``setup_aanda_style``
     - ``bagpipes_extended.plotting``
     - Create a Matplotlib style context manager formatted for *Astronomy &
       Astrophysics* (A&A) figures.
   * - ``load_photom_bagpipes``
     - ``bagpipes_extended.io``
     - Load photometry from a catalogue into ``bagpipes``-formatted
       ``[flux, flux_err]`` arrays.
   * - ``load_lines_bagpipes``
     - ``bagpipes_extended.io``
     - Load integrated emission-line fluxes from a catalogue into ``bagpipes``
       format.
   * - ``generate_fit_params``
     - ``bagpipes_extended.presets``
     - Generate preset ``fit_instructions`` dictionaries for common
       ``bagpipes`` SFH and dust configurations.

.. note::

   ``AtlasGenerator``, ``AtlasFitter``, and ``inspect_atlas`` are also
   re-exported by ``bagpipes_extended.atlas``. The following lower-level public
   submodule symbols are intentionally omitted from the top-level ``__all__``
   and should be imported directly from their submodules when needed:

   - ``bagpipes_extended.c_utils``: ``calc_linear_stats``,
     ``calc_scaling_and_chisq``
   - ``bagpipes_extended.sfh``: ``mod_calculate_derived_quantities``
   - ``bagpipes_extended.extensions``: ``mod_get_basic_quantities``,
     ``mod_get_advanced_quantities``, ``mod_lnlike_line_fluxes``
   - ``bagpipes_extended.plotting``: ``modLogFormatter``, ``mscatter``

Model Atlas
-----------

.. automodapi:: bagpipes_extended.atlas
   :headings: ^~

Spectrum Synthesis
------------------

.. automodapi:: bagpipes_extended.specgen
   :headings: ^~

SFH, Extensions & Catalogue Fitting
-----------------------------------

.. automodapi:: bagpipes_extended.sfh
   :headings: ^~

.. automodapi:: bagpipes_extended.extensions
   :headings: ^~

.. automodapi:: bagpipes_extended.catalogue
   :headings: ^~

I/O, Presets & Plotting
-----------------------

.. automodapi:: bagpipes_extended.io
   :headings: ^~

.. automodapi:: bagpipes_extended.presets
   :headings: ^~

.. automodapi:: bagpipes_extended.plotting
   :headings: ^~

Cython Kernels
--------------

.. automodapi:: bagpipes_extended.c_utils
   :headings: ^~
