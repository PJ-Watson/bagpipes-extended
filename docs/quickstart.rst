Quickstart
==========

This guide shows a complete end-to-end workflow with ``bagpipes-extended``:
generating a model atlas, inspecting its metadata and memory footprint, fitting
a photometric catalogue, and synthesising model and emission-line spectra. If
you have not yet installed the package and the required ``bagpipes`` model
grids, see :doc:`installation` first.

1. Generate a Model Atlas
-------------------------

In the same way as when using the standard version of ``bagpipes``, we begin by
defining a filter list and a ``fit_instructions`` dictionary. We can then
generate and save a pre-filtered, redshift-sorted HDF5 model atlas with
``AtlasGenerator``:

.. code-block:: python

   import numpy as np
   from bagpipes_extended import AtlasGenerator

   filt_list = [
       "filters/F115W.txt",
       "filters/F150W.txt",
       "filters/F200W.txt",
       "filters/F444W.txt",
   ]

   fit_instructions = {
       "redshift": (0.5, 2.5),
       "delayed": {
           "massformed": (6.0, 12.0),
           "age": (0.05, 10.0),
           "tau": (0.1, 10.0),
           "metallicity": (0.02, 2.5),
       },
       "dust": {
           "type": "Calzetti",
           "Av": (0.0, 4.0),
       },
       "nebular": {
           "logU": (-4.0, -1.0),
       },
   }

   with AtlasGenerator(
       fit_instructions,
       filt_list=filt_list,
       phot_units="ergscma",
   ) as gen:
       gen.gen_samples(
           n_samples=200_000,
           seed=2744,
           parallel=-1,
           sampling="sobol",
           store_derived=True,
       )
       gen.write_samples("model_atlas.h5", atlas_dtype=np.float32)

Pass ``line_list=[...]`` (using Cloudy line names from
``bagpipes.config.line_names``, such as ``"H  1  6562.80A"`` or
``"O  3  5006.84A"``) to store integrated emission-line fluxes alongside the
photometry, and ``extra_derived=True`` to pre-compute ``sfr10``, ``sfr100``,
``tform10``, ``tform50``, and ``tform90`` in the atlas.

.. tip:: Always use a context manager (``with ...:``) or call ``.close()``
    explicitly so worker pools and shared-memory blocks are released cleanly.

1. Inspect an Existing Atlas
----------------------------

Use ``inspect_atlas`` to check an atlas's metadata, redshift coverage, schema,
and memory footprint without loading ``model_atlas`` into RAM:

.. code-block:: python

   from bagpipes_extended import inspect_atlas

   meta = inspect_atlas("model_atlas.h5")
   print(
       meta["n_samples"],
       meta["n_bands"],
       meta["z_range"],
       meta["massformed_factored"],
       meta["has_lines"],
       meta["has_extra_derived"],
       meta["atlas_dtype"],
       f"{meta['atlas_nbytes'] / 1024**2:.1f} MiB",
   )

3. Fit a Catalogue
------------------

As in upstream ``bagpipes``, we need to provide a ``load_data(obj_id)``
function, returning a 2D array of shape ``(n_bands, 2)`` containing
``[flux, flux_err]`` in ``phot_units`` (microjanskys by default):

.. code-block:: python

   import numpy as np
   from bagpipes_extended import AtlasFitter

   ids = ["1001", "1002", "1003"]
   redshifts = np.array([1.15, 1.62, 2.04])


   def load_data(obj_id):
       # Return ndarray of shape (n_bands, 2): [flux, flux_err] in microjanskys
       ...


   with AtlasFitter(
       fit_instructions,
       atlas_path="model_atlas.h5",
       out_path="./atlas_out",
       atlas_dtype=None,
   ) as fitter:
       fitter.fit_catalogue(
           IDs=ids,
           load_data=load_data,
           cat_filt_list=filt_list,
           redshifts=redshifts,
           redshift_range=0.01,
           run="example",
           n_posterior=500,
           parallel=-1,
           phot_units="mujy",
       )

Passing ``atlas_dtype=None`` preserves the on-disk ``float32`` precision in
RAM, while retaining ``float64`` precision for all subsequent calculations. For
most use cases, this should provide a reasonable reduction in memory usage with
no perceptible impact on the scientific output.

Following upstream ``bagpipes`` conventions, outputs are written to:

- ``{out_path}/pipes/posterior/{run}/{ID}.h5`` --- per-object posterior files,
  directly readable by ``bagpipes.fitting.posterior``.
- ``{out_path}/pipes/cats/{run}.fits`` --- the summary FITS catalogue
  (including marginal log-evidence ``lnz`` and the effective sample size
  ``n_eff``).
- ``{out_path}/pipes/plots/{run}`` --- standard ``bagpipes`` diagnostic plots
  when ``make_plots=True`` is passed.

Additional keyword arguments on ``fit_catalogue`` include
``load_line_fluxes`` for joint photometry and emission-line fitting,
``vary_filt_list=True`` for per-object filter subsets or reordered bands, and
``analysis_function`` for custom per-object post-processing. These have the
same arguments as their standard ``bagpipes`` equivalents.

1. Synthesise Spectra and Emission Lines
----------------------------------------

Use ``BagpipesSpecGenerator`` for fast repeated spectrum evaluation from a
parameter vector, ordered according to ``spec_gen.params``:

.. code-block:: python

   import numpy as np
   from bagpipes_extended import BagpipesSpecGenerator

   spec_wavs = np.linspace(1000.0, 25000.0, 2000)
   spec_gen = BagpipesSpecGenerator(
       fit_instructions,
       spec_wavs=spec_wavs,
       filt_list=filt_list,
   )

   # Inspect the expected parameter ordering
   print(spec_gen.params)

   # Evaluate a full model spectrum (returns wavelengths and fluxes)
   wavs, fluxes = spec_gen.sample_spec(param_vector, cont_only=False)

   # Omit all nebular emission, or remove specific Cloudy lines
   wavs_cont, fluxes_cont = spec_gen.sample_spec(param_vector, cont_only=True)
   wavs_no_ha, fluxes_no_ha = spec_gen.sample_spec(
       param_vector,
       rm_line=["H  1  6562.80A"],
   )

To synthesise emission-line-only spectra directly from integrated line fluxes
(in :math:`\mathrm{erg\,s^{-1}\,cm^{-2}}`) without instantiating stellar or
Cloudy nebular grids, call ``gen_emline_spectra``:

.. code-block:: python

   line_fluxes = {
       "H  1  4861.32A": 4.0e-17,
       "O  3  5006.84A": 2.5e-16,
       "H  1  6562.80A": 1.2e-16,
   }

   em_flux = spec_gen.gen_emline_spectra(
       line_fluxes=line_fluxes,
       redshifts=1.5,
       lines=["H  1  4861.32A", "O  3  5006.84A", "H  1  6562.80A"],
       veldisp=100.0,
   )

Next Steps
----------

For detailed methodology, caveats, and advanced configuration options, continue
to the :doc:`User Guide <user_guide/index>`:

- :doc:`Atlas Fitting <user_guide/atlas_fitting>` --- sampling strategies,
  analytical ``massformed`` factoring, marginal evidence and ``n_eff``,
  emission-line fitting, filter subsets, ``extra_derived`` quantities, and
  memory management.
- :doc:`Spectrum Synthesis <user_guide/specgen>` --- ``BagpipesSpecGenerator``,
  ``ExtendedModelGalaxy``, ``ExtendedSFH``, ``gen_emline_spectra``, and
  spectral resampling backends.
- :doc:`Extensions & Utilities <user_guide/extensions>` --- explicit hook
  registration, the ``contvz`` star formation history,
  ``ExtendedFitCatalogue``, preset builders, I/O loaders, and plotting helpers.

For complete class and function signatures, see the
:doc:`Reference/API <reference>`.
