Atlas Fitting
=============

``AtlasGenerator``, ``inspect_atlas``, and ``AtlasFitter`` replace per-object
nested sampling with a Bayesian grid search over a pre-computed, shared model
atlas. Rather than regenerating stellar population spectra on the fly for every
source, the model observables are generated once across the prior volume and
reused across an entire catalogue. For an end-to-end runnable example, see the
:doc:`../quickstart` guide.

Sampling Strategies, Grid Density, and Dimensionality
-----------------------------------------------------

``AtlasGenerator.gen_samples`` draws points in the unit hypercube
:math:`[0, 1)^{d}` before transforming them into physical parameter space via
``bagpipes.fitting.prior.transform``. Three strategies are controlled by the
``sampling`` argument:

- ``"sobol"`` --- scrambled Sobol' quasi-Monte Carlo sequence via
  ``scipy.stats.qmc.Sobol``. This gives the lowest-discrepancy coverage of the
  prior volume in moderate dimensions and is generally the best default. Any
  ``n_samples`` value is accepted, though power-of-two sample counts preserve
  the exact balance properties of the Sobol' sequence.
- ``"lhs"`` --- Latin Hypercube sampling via
  ``scipy.stats.qmc.LatinHypercube``. Ensures stratified marginal coverage
  along every axis for arbitrary ``n_samples``.
- ``"random"`` --- standard pseudorandom sampling via
  ``np.random.default_rng(seed)`` (default ``seed=2744``). Useful for quick
  checks, though ``"sobol"`` and ``"lhs"`` typically converge faster.

When ``AtlasGenerator.write_samples`` writes the HDF5 file, unphysical models
(and any rows with non-finite photometry or emission-line fluxes) are dropped,
the trailing unphysical flag column is stripped, and surviving rows are sorted
by ascending ``"redshift"`` whenever redshift is a free parameter. At fit time,
``AtlasFitter`` slices each object's redshift window
:math:`[z - z_{\mathrm{range}}/2,\, z + z_{\mathrm{range}}/2]` (default
``redshift_range=0.01``) in :math:`O(\log N)` time using ``np.searchsorted``.

Because posteriors and marginal evidences are evaluated over a discrete set of
prior draws, accurate inference requires dense coverage of the parameter space
--- typically :math:`\gtrsim 10^5`--:math:`10^6` models, depending on the
number of free parameters and the ratio of the atlas redshift span to each
object's ``redshift_range``. As dimensionality grows, the number of models
needed to maintain a given effective sample size increases rapidly. Providing
narrow priors and factoring out ``massformed`` (see below) helps keep
atlas sizes tractable, and computation times feasible.

Analytical Mass Factoring and Unscaled Fallback
-----------------------------------------------

For models whose overall flux scales linearly with a single stellar-mass
normalisation, sampling ``massformed`` explicitly wastes an entire dimension
of the grid. ``AtlasGenerator`` and ``AtlasFitter`` automatically detect and
factor out ``massformed`` when **all** of the following hold:

1. There is **exactly one** free parameter in ``fit_instructions`` whose name
   contains ``"massformed"``.
2. There is **no** ``"agn"`` component in ``fit_instructions``.
3. That ``massformed`` parameter is **not** referenced as the target of a
   mirrored parameter (i.e. it does not appear in ``mirror_pars.values()``).

When eligible, the atlas is generated at the midpoint reference mass

.. math::

   m_{\mathrm{ref}} = \frac{1}{2}(m_{\mathrm{lo}} + m_{\mathrm{hi}}),

reducing the sampled dimensionality by one. ``write_samples`` records
``massformed_factored = True``, ``massformed_ref``, and ``massformed_param`` in
the HDF5 file attributes.

At fit time, shifting the mass by :math:`\Delta m` multiplies all photometric
(and emission-line) model fluxes by :math:`a = 10^{\Delta m}`, constrained to

.. math::

  [a_{\mathrm{lo}}, a_{\mathrm{hi}}] = [10^{m_{\mathrm{lo}} -
  m_{\mathrm{ref}}},\, 10^{m_{\mathrm{hi}} - m_{\mathrm{ref}}}].

The Cython kernels ``calc_scaling_and_chisq`` and ``calc_linear_stats`` in
``bagpipes_extended.c_utils`` compute, for every template :math:`i` in the
active redshift slice:

- the unconstrained optimal linear scale factor :math:`a_i^{*}`,
- the inverse-variance-weighted model norm
  :math:`D_i = \sum_j m_{ij}^2 / \sigma_j^2`, and
- the effective :math:`\chi^2_{\mathrm{eff}, i}` evaluated at the clamped scale
  :math:`a_{c,i} = \mathrm{clip}(a_i^{*}, a_{\mathrm{lo}}, a_{\mathrm{hi}})`.

Bounded Laplace Marginalisation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

To weight each template :math:`i` after integrating out the factored mass,
``AtlasFitter`` applies bounded Laplace marginalisation over
:math:`[a_{\mathrm{lo}}, a_{\mathrm{hi}}]` using a truncated-Gaussian integral
(implemented with ``erf`` in the interior and scaled complementary error
function ``erfcx`` in the tails), combined with the change-of-variables
Jacobian :math:`(a_{c,i} \ln 10)^{-1}` and the normalised prior density
:math:`\pi(m_{\mathrm{ref}} + \log_{10} a_{c,i})`:

.. math::

   \ln w_i = -\frac{1}{2}\left(\chi^2_{\mathrm{eff}, i} - \chi^2_{\min}\right)
   + \ln \pi(m_{\mathrm{ref}} + \log_{10} a_{c,i})
   + \ln J_{\mathrm{rel}, i}
   - \ln(a_{c,i} \ln 10).

Supported ``massformed`` prior PDFs match ``bagpipes.fitting.prior``:
``"uniform"``, ``"gaussian"``, ``"log_10"``, ``"log_e"``, ``"pow_10"``,
``"recip"``, ``"recipsq"``, ``"exponential"``, and ``"student_t"``. For
numerical stability, only templates within
:math:`\chi^2_{\mathrm{eff}, i} - \chi^2_{\min} < 700` are retained when
accumulating weights.

Conditional Mass Resampling
^^^^^^^^^^^^^^^^^^^^^^^^^^^

Once ``n_posterior`` template indices are drawn with replacement according to
the normalised weights, a conditional mass shift :math:`\Delta m` is drawn for
each posterior sample from the exact 1D conditional density

.. math::

   \ln p(\Delta m \mid \theta_{\setminus m}, \mathrm{data})
   = \ln \pi(m_{\mathrm{ref}} + \Delta m)
   - \frac{1}{2} D_i \left(10^{\Delta m} - a_i^{*}\right)^2

via inverse-CDF interpolation on a local 65-point grid spanning
:math:`\pm 6\sigma_m` around :math:`\log_{10} a_i^{*}`, clipped to
:math:`[\Delta m_{\mathrm{lo}}, \Delta m_{\mathrm{hi}}]`. Pre-computed
extensive SFH derived quantities are updated in place without re-evaluating the
SFH: ``stellar_mass`` and ``formed_mass`` are shifted by :math:`+\Delta m`,
while ``sfr``, ``sfr10``, and ``sfr100`` are multiplied by
:math:`10^{\Delta m}`. Intensive quantities (``ssfr``, ``nsfr``, ages,
formation/quenching times, and ``mass_weighted_zmet``) are scale-invariant, and
are left unchanged.

Unscaled Fallback
^^^^^^^^^^^^^^^^^

Models with an ``"agn"`` component, a fixed ``massformed``, a mirrored
``massformed``, or multiple free ``massformed`` parameters cannot be scaled
linearly as a single factor. In these cases ``AtlasGenerator`` sets
``massformed_factored = False`` and samples all free parameters directly, and
``AtlasFitter`` evaluates unscaled :math:`\chi^2` values without Laplace
marginalisation. ``AtlasFitter`` checks that the atlas's
``massformed_factored`` flag agrees with the supplied ``fit_instructions`` and
raises a ``ValueError`` if they disagree. Because mass is no longer integrated
out analytically, unscaled atlases generally require significantly higher
sample counts to reach comparable posterior quality.

Marginal Evidence and Effective Sample Size
-------------------------------------------

For a redshift slice containing :math:`N_{\mathrm{slice}}` physical templates
with unnormalised weights :math:`w_i = \exp(\ln w_i - \max_k \ln w_k)`,
``AtlasFitter`` computes the Kish effective sample size

.. math::

   n_{\mathrm{eff}} = \frac{\left(\sum_i w_i\right)^2}{\sum_i w_i^2}

and the marginal log-evidence

.. math::

   \ln Z = K_{\mathrm{tot}}
   - \frac{1}{2}\chi^2_{\min}
   + \max_k \ln w_k
   + \ln\!\left(\sum_i w_i\right)
   - \ln N_{\mathrm{slice}}
   + \ln f_{\mathrm{phys}},

with approximate Monte Carlo standard error

.. math::

   \sigma_{\ln Z} = \sqrt{\max\!\left(0,\, \frac{1}{n_{\mathrm{eff}}} - \frac{1}{N_{\mathrm{slice}}}\right)}

(set to ``NaN`` when :math:`n_{\mathrm{eff}} \le 1`). Here
:math:`K_{\mathrm{tot}} = -\frac{1}{2}\sum_j \ln(2\pi \sigma_j^2)` is the
Gaussian likelihood normalisation constant (summing over both active photometric
bands and any fitted emission lines), and
:math:`f_{\mathrm{phys}} = N_{\mathrm{physical}} / N_{\mathrm{generated}}` is
the ``physical_fraction`` recorded by ``AtlasGenerator.write_samples``. The
:math:`\ln f_{\mathrm{phys}}` term corrects for unphysical SFHs dropped before
saving, placing ``lnz`` on the same full-prior-cube normalisation as upstream
``bagpipes``.

These diagnostics are saved to both outputs:

- Per-object posterior ``.h5`` files: ``lnz``, ``lnz_err``, and ``n_eff``.
- Summary FITS catalogue (``{out_path}/pipes/cats/{run}.fits``):
  ``log_evidence``, ``log_evidence_err``, and ``n_eff``.

By default, ``AtlasFitter.fit_catalogue`` sets ``min_n_eff=10.0`` and emits a
single ``UserWarning`` summary after fitting if any object has a finite
``n_eff < min_n_eff``. Pass ``min_n_eff=None`` (or ``<= 0``) to silence the
warning. A low ``n_eff`` indicates that posterior weight is concentrated on
very few atlas templates --- typically caused by sparse sampling, high
dimensionality, or a mismatch between the data and the prior volume. If
accurate posteriors are required (this may not be the case if performing an
initial coarse fit), either increase ``n_samples``, widen overly tight priors,
or check photometric calibration and redshift uncertainties before interpreting
the output.

Photometric Units and Filter-List Handling
------------------------------------------

Two photometric flux-density units are supported: ``"ergscma"``
(:math:`\mathrm{erg\,s^{-1}\,cm^{-2}}\,\mathring{\mathrm{A}}^{-1}`) and
``"mujy"`` (:math:`\mu\mathrm{Jy}`). To match upstream ``bagpipes``
conventions, the defaults intentionally differ:

- ``AtlasGenerator`` defaults to ``phot_units="ergscma"`` (matching
  ``bagpipes.model_galaxy``).
- ``AtlasFitter.fit_catalogue`` defaults to ``phot_units="mujy"`` (matching
  ``bagpipes.galaxy``).

``AtlasFitter`` reads ``atlas_phot_units`` directly from the atlas metadata and
converts observed photometry from the caller's ``phot_units`` into the atlas
units automatically using :math:`F_\lambda = F_\nu \cdot (10^{-29} \times
2.9979 \times 10^{18}) / \lambda_{\mathrm{eff}}^2`
(with :math:`\lambda_{\mathrm{eff}}` in :math:`\mathring{\mathrm{A}}`).

Filter lists passed via ``cat_filt_list`` are normalised (resolved to absolute
paths when the files exist on disk) and strictly validated against the atlas's
stored ``filt_list``:

- Empty filter lists, duplicate filter entries, and any filter absent from the
  atlas raise a ``ValueError``.
- When ``cat_filt_list=None`` and ``vary_filt_list=False``, ``fit_catalogue``
  defaults to the atlas's stored ``filt_list``.
- Subsets and reordered filter lists are mapped automatically to the matching
  atlas columns by setting unobserved bands' inverse variances to zero inside
  the likelihood evaluation.

For catalogues where each source has different filter coverage (for example,
mosaics with partial overlap), pass ``vary_filt_list=True`` together with a
sequence of per-object filter lists satisfying
``len(cat_filt_list) == len(IDs)``. This requires the atlas to have recorded
``filt_list`` in its ``model_kwargs`` attribute:

.. code-block:: python

   cat_filt_list = [
       ["filters/F115W.txt", "filters/F200W.txt", "filters/F444W.txt"],
       ["filters/F444W.txt", "filters/F150W.txt"],
   ]

   fitter.fit_catalogue(
       IDs=["1001", "1002"],
       load_data=load_data,
       cat_filt_list=cat_filt_list,
       vary_filt_list=True,
       redshifts=[1.2, 1.8],
       run="variable_filters",
   )

Emission-Line Flux Fitting
--------------------------

Atlases can optionally store integrated Cloudy emission-line fluxes (in
:math:`\mathrm{erg\,s^{-1}\,cm^{-2}}`) for joint photometry and emission-line
fitting. Pass a sequence of unique Cloudy line names from
``bagpipes.config.line_names`` to ``AtlasGenerator`` (this requires a
``"nebular"`` component in ``fit_instructions``):

.. code-block:: python

   line_list = [
       "H  1  4861.32A",
       "O  3  5006.84A",
       "H  1  6562.80A",
       "N  2  6548.05A",
       "N  2  6583.45A",
   ]

   with AtlasGenerator(
       fit_instructions,
       filt_list=filt_list,
       line_list=line_list,
   ) as gen:
       gen.gen_samples(n_samples=200_000, parallel=-1, sampling="sobol")
       gen.write_samples("model_atlas_lines.h5", atlas_dtype=np.float32)

At fit time, supply ``load_line_fluxes(obj_id)`` to
``AtlasFitter.fit_catalogue``. The callable must return
``(line_labels, line_fluxes)``, where ``line_fluxes`` has shape
``(len(line_labels), 2)`` containing ``[flux, flux_err]`` in
:math:`\mathrm{erg\,s^{-1}\,cm^{-2}}`.

.. note:: Unlike the standard implementation in ``bagpipes``, each entry in
  ``line_labels`` may be either a single Cloudy line name or a sequence of line
  names to sum into a blended feature (for example,
  :math:`\mathrm{H}\alpha + [\mathrm{N\,II}]`).

Returning empty sequences fits the object on photometry alone:

.. code-block:: python

   def load_line_fluxes(obj_id):
       line_labels = [
           "O  3  5006.84A",
           ("H  1  6562.80A", "N  2  6548.05A", "N  2  6583.45A"),
       ]
       # Array of shape (2, 2): [flux, flux_err] in erg/s/cm^2
       line_fluxes = get_measured_lines(obj_id)
       return line_labels, line_fluxes


   with AtlasFitter(
       fit_instructions,
       atlas_path="model_atlas_lines.h5",
       out_path="./atlas_out",
       atlas_dtype=None,
   ) as fitter:
       fitter.fit_catalogue(
           IDs=ids,
           load_data=load_data,
           redshifts=redshifts,
           load_line_fluxes=load_line_fluxes,
           full_catalogue=True,
           run="phot_and_lines",
       )

When ``massformed`` is factored, ``AtlasFitter`` solves for the optimal linear
scaling factor and joint :math:`\chi^2` across both photometry and emission
lines simultaneously. For unscaled atlases, the photometry and line-flux
:math:`\chi^2` arrays are summed directly. Per-object posterior ``.h5`` files
add ``chisq_lines`` and ``chisq_tot`` datasets, and ``full_catalogue=True``
adds ``chisq_tot``, ``chisq_lines``, and ``n_lines`` columns alongside
``chisq_phot`` and ``n_bands`` in the summary FITS catalogue.

.. note::

   If you re-run a catalogue with ``load_line_fluxes`` and
   ``full_catalogue=True`` pointing at existing photometry-only ``.h5``
   posterior files (which lack ``chisq_lines``), ``AtlasFitter`` raises a
   ``ValueError``. Pass ``overwrite=True`` to regenerate those posteriors.

For loading line fluxes from FITS tables with automatic zero-flux masking, see
``load_lines_bagpipes`` in :doc:`extensions`.

Extended SFH Derived Quantities
-------------------------------

By default, ``AtlasGenerator.gen_samples(..., store_derived=True)`` stores the
9 standard ``bagpipes`` SFH derived quantities in the atlas's ``derived/`` HDF5
group:

- ``stellar_mass``, ``formed_mass``, ``sfr``, ``ssfr``, ``nsfr``,
  ``mass_weighted_age``, ``tform``, ``tquench``, and ``mass_weighted_zmet``.

Five additional derived quantities are also available:

- ``sfr10`` and ``sfr100`` (the mean SFR over the past 10 and 100 Myr), and
- ``tform10``, ``tform50``, and ``tform90`` (cosmic times at which 10%, 50%,
  and 90% of the stellar mass had formed).

Pass ``extra_derived=True`` to ``AtlasGenerator`` (with ``store_derived=True``)
to register the hooks automatically and pre-compute all 14 quantities in the
atlas. On ``AtlasFitter``, ``extra_derived`` supports three modes:

- ``extra_derived=None`` (default) --- auto-detect from the atlas. If all 14
  quantities are present in ``derived/``, all 14 are written to the summary
  catalogue, otherwise only the 9 standard quantities are included.
- ``extra_derived=True`` --- always include all 14 quantities in the summary
  catalogue. On 14-variable atlases they are read directly from the array (with
  analytical mass scaling when applicable); on 9-variable atlases (or atlases
  generated without ``store_derived=True``), ``AtlasFitter`` falls back to
  evaluating the missing quantities with a lightweight ``ExtendedSFH`` instance
  on deduplicated posterior samples.
- ``extra_derived=False`` --- output only the 9 standard quantities even if the
  atlas stores the extra 5.

Separately, passing ``full_catalogue=True`` to ``fit_catalogue`` triggers full
``ExtendedModelGalaxy`` evaluation on deduplicated posterior samples to compute
rest-frame ``UV_colour`` and ``VJ_colour`` (while reusing pre-computed
``chisq_phot`` when already stored in the posterior file).

Memory Footprint, Shared Memory, and Cleanup
--------------------------------------------

``model_atlas`` is loaded into RAM for the duration of fitting. For :math:`N`
physical models and :math:`B` photometric bands, its size scales as:

- :math:`8 \times N \times B` bytes in ``float64``, or
- :math:`4 \times N \times B` bytes in ``float32``.

Additional memory is required for the sampled parameter arrays (always
``float64``), optional ``derived`` arrays (9 or 14 ``float64`` columns), and
any optional ``line_atlas`` (stored in the same ``atlas_dtype`` as
``model_atlas``). Before allocating arrays, ``AtlasGenerator`` checks
``psutil.virtual_memory().available`` and raises a ``MemoryError`` if the
request exceeds available RAM. Use ``inspect_atlas`` to check ``atlas_dtype``
and ``atlas_nbytes`` before loading an unfamiliar atlas.

For large atlases, writing with ``atlas_dtype=np.float32`` and loading with
``AtlasFitter(..., atlas_dtype=None)`` halves both disk and RAM usage (note
that ``AtlasFitter`` defaults to ``atlas_dtype=np.float64``; passing ``None``
preserves on-disk ``float32`` or ``float64`` unchanged). The Cython kernels
accept both ``float32`` and ``float64`` model arrays natively while performing
all internal accumulation in ``float64``.

When ``parallel=0`` (the default), both ``AtlasGenerator`` and ``AtlasFitter``
run in-process with no worker pool or shared-memory allocation. When
``parallel != 0`` (with negative values using ``multiprocessing.cpu_count()``),
arrays are placed in POSIX shared memory via ``SharedMemoryManager`` (using a
``forkserver`` or ``spawn`` context to avoid fork-after-thread warnings) so
workers attach to a single shared copy rather than duplicating the atlas per
process. On Linux systems, ensure ``/dev/shm`` is large enough to hold the
shared arrays, especially when running multiple jobs concurrently. Workers also
pin BLAS/OpenMP thread pools to 1 thread via ``threadpoolctl`` to prevent
oversubscription.

.. tip::

   Always wrap ``AtlasGenerator`` and ``AtlasFitter`` in a ``with ...:``
   context manager (or call ``.close()`` explicitly when finished) so worker
   pools are joined and POSIX shared-memory blocks are released cleanly.

Post-Fit Hooks: Plotting and Custom Analysis
--------------------------------------------

``AtlasFitter.fit_catalogue`` mirrors upstream ``bagpipes`` by accepting both
``analysis_function`` and ``make_plots``:

- ``analysis_function(obj_fit)`` is invoked **first** on a ``bagpipes.fit``
  object backed by the saved ``{out_path}/pipes/posterior/{run}/{ID}.h5``
  file.
- ``make_plots=True`` writes the standard ``bagpipes`` diagnostic PDFs
  (spectrum posterior, corner plot, 1D posteriors, SFH posterior, and
  calibration plot if present) to ``{out_path}/pipes/plots/{run}``.

When an atlas uses ``phot_units="mujy"``, ``AtlasFitter`` transparently builds
an ``"ergscma"`` ``bagpipes.galaxy`` object for the hook so upstream
``bagpipes`` plotting and model evaluation work as expected. With
``overwrite=False`` (default), existing ``.h5`` posterior files are reused
rather than refitted, allowing you to run new ``analysis_function`` callbacks
or generate plots without repeating the grid search; pass ``overwrite=True`` to
delete and regenerate existing posteriors for that ``run``.

.. warning:: Because reconstructing ``bagpipes.fit`` and generating PDF plots
  evaluates the full model spectra per object, enabling ``make_plots=True`` on
  large catalogues can dominate the total wall-clock time.

Limitations and Unsupported Observables
---------------------------------------

.. warning::

   Full 1D spectra (``spec_wavs``) and spectral indices (``index_list``) are
   **not supported** in atlas mode. Passing either to
   ``AtlasGenerator.gen_samples`` raises ``NotImplementedError``, and
   ``AtlasFitter`` requires ``photometry_exists=True``.

For full spectroscopic fitting, calibration models, or spectral-index fitting,
use upstream ``bagpipes`` directly or :doc:`extensions`
(``ExtendedFitCatalogue``).
