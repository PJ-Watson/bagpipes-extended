Extensions & Utilities
======================

Beyond atlas fitting and fast spectrum synthesis, ``bagpipes-extended`` also
provides explicit, idempotent hooks for upstream ``bagpipes`` --- a
redshift-varying continuity star formation history (``contvz``), an extended
catalogue fitter (``ExtendedFitCatalogue``), preset ``fit_instructions``
builders, catalogue loaders, and plotting helpers.

Explicit Hook Registration
--------------------------

Importing ``bagpipes_extended`` **does not** modify upstream ``bagpipes``
automatically (top-level exports are resolved lazily via PEP 562). In my
opinion, this should lead to less unexpected behaviour, as any package
modifications should be clearly and explicitly stated. If you use
extended SFHs, extra derived quantities, posterior helpers, or blended
emission-line likelihoods directly through upstream ``bagpipes`` classes (or
instantiate ``BagpipesSpecGenerator`` / ``ExtendedModelGalaxy`` with a
``"contvz"`` model) call the registration functions explicitly first:

- ``register_contvz()`` --- attaches ``contvz`` to
  ``bagpipes.models.star_formation_history``.
- ``register_derived_quantities()`` --- installs
  ``mod_calculate_derived_quantities`` and appends ``sfr10``, ``sfr100``,
  ``tform10``, ``tform50``, and ``tform90`` to
  ``bagpipes.models.star_formation_history.derived_quantities``.
- ``register_extensions(*, contvz=True, derived_quantities=True,
  posterior=True, line_fluxes=True)``
  --- master keyword-only helper combining the above with patches to
  ``bagpipes.fitting.posterior.get_basic_quantities``,
  ``bagpipes.fitting.posterior.get_advanced_quantities`` (storing
  ``chisq_lines`` when emission lines are present and avoiding redundant model
  updates), and ``bagpipes.fitting.fitted_model._lnlike_line_fluxes`` (summing
  blended line groups). Setting ``posterior=True`` enables
  ``derived_quantities`` automatically.

All three functions are idempotent and safe to call multiple times:

.. code-block:: python

   from bagpipes_extended import (
       register_contvz,
       register_derived_quantities,
       register_extensions,
   )

   # Register everything (contvz, derived quantities, posterior, line fluxes)
   register_extensions()

   # Or opt into individual hooks only
   register_contvz()
   register_derived_quantities()

The high-level ``bagpipes-extended`` entry points register the hooks they need
automatically: ``ExtendedFitCatalogue`` calls ``register_extensions()``,
``AtlasGenerator`` and ``AtlasFitter`` register ``contvz`` and/or derived
quantities as required by ``fit_instructions`` and ``extra_derived``, and
``generate_fit_params(..., sfh_type="contvz")`` calls ``register_contvz()``.

Redshift-Varying Continuity SFH (``contvz``)
--------------------------------------------

Upstream ``bagpipes`` implements the non-parametric continuity prior
(`Leja et al. 2019 <https://scixplorer.org/abs/2019ApJ...876....3L/abstract>`_)
using fixed lookback-age ``bin_edges``. When fitting a catalogue across a wide
redshift range with a single model atlas, or using a broad redshift prior,
fixed bin edges either become unphysical at high redshift or lose resolution at
low redshift.

``contvz`` keeps the youngest lookback-age bins fixed in Myr while scaling the
older bins dynamically with the age of the Universe at each model's redshift.
Bin edges are computed by ``compute_contvz_bin_edges(age_of_universe, param)``,
which takes ``age_of_universe`` in years and returns ascending ``int64``
lookback-age edges in Myr with shape ``(n_bins + 1,)``:

- ``"n_bins"`` (default ``7``) --- total number of SFH bins, paired with free
  log-SFR-ratio parameters ``dsfr1`` through ``dsfr{n_bins - 1}``.
- ``"bin_edges_low"`` (default ``[0, 30]`` Myr) --- fixed young lookback-age
  edges.
- ``"bin_edges_high"`` (default ``[0]`` Myr) --- offsets added to
  ``floor(age_of_universe) * 1e-6`` at the oldest end.
- ``"bin_frac_high"`` (optional) --- fraction of ``age_of_universe``; when set
  (not ``None``), overrides ``"bin_edges_high"`` with
  ``[bin_frac_high, 1.0] * age_univ_myr``.

Any remaining intermediate bin edges between ``bin_edges_low[-1]`` and
``bin_edges_high[0]`` are spaced logarithmically using ``np.geomspace``.
Invalid configurations (empty edge arrays, ``n_bins`` too small,
``bin_edges_low[-1] >= bin_edges_high[0]``, or logarithmic spacing starting at
:math:`\le 0`) raise a ``ValueError``.

.. code-block:: python

   from bagpipes_extended import compute_contvz_bin_edges

   edges_myr = compute_contvz_bin_edges(
       age_of_universe=4.2e9,
       param={"bin_edges_low": [0, 30, 100], "n_bins": 6},
   )
   print(edges_myr)

Extended Catalogue Fitting (``ExtendedFitCatalogue``)
-----------------------------------------------------

When full 1D spectra, spectral indices, calibration models, or direct nested /
SMC sampling are required --- i.e. cases unsupported by atlas mode (see
:doc:`atlas_fitting`) --- use ``ExtendedFitCatalogue``, a subclass of
``bagpipes.catalogue.fit_catalogue``.

``ExtendedFitCatalogue`` preserves parity with upstream ``fit_catalogue``
(same core constructor arguments, standard ``.fit()`` loop, and MPI support),
calls ``register_extensions()`` automatically in ``__init__``, and fixes
upstream ``bagpipes`` 1.5.0 omitting assignment of ``self.track_backlog``. It
adds four main extensions:

- **Blended emission-line flux fitting** --- pass ``load_line_fluxes``
  returning ``(line_labels, line_fluxes)`` in Cloudy format and
  :math:`\mathrm{erg\,s^{-1}\,cm^{-2}}` (each entry in ``line_labels`` may be a
  single line name or a sequence of blended lines). With
  ``full_catalogue=True`` and ``photometry_exists=True``, the output catalogue
  adds ``chisq_tot``, ``chisq_lines``, and ``n_lines`` evaluated at the
  minimum-``chisq_tot`` posterior sample.
- **Extended catalogue columns** --- when ``full_catalogue=True``, appends
  ``tform10``, ``tform50``, ``tform90``, ``sfr10``, and ``sfr100`` alongside
  ``UV_colour`` and ``VJ_colour``, plus ``bin_edge_0``, ``bin_edge_1``, ... for
  both ``"continuity"`` and ``"contvz"`` (computed at each source's median
  redshift via ``compute_contvz_bin_edges``). If ``make_plots=True`` has
  already populated ``spectrum_full``, redundant ``get_advanced_quantities()``
  calls are skipped.
- **Sampler argument forwarding** --- ``_run_fit`` forwards ``sampler``,
  ``pool``, ``n_particles``, ``device``, and ``dtype`` alongside ``verbose``,
  ``n_live``, and ``use_MPI``, supporting ``"multinest"``, ``"nautilus"``, and
  ``"pocomc"``.
- **Microjansky summary plots** --- pass ``mujy_plot=True`` (together with
  ``make_plots=True``) to generate an additional A&A-styled summary PDF in
  :math:`\mu\mathrm{Jy}` via ``mujy_summary_plot``.

.. code-block:: python

   from bagpipes_extended import ExtendedFitCatalogue

   fit_cat = ExtendedFitCatalogue(
       IDs=ids,
       fit_instructions=fit_instructions,
       load_data=load_data,
       cat_filt_list=filt_list,
       redshifts=redshifts,
       load_line_fluxes=load_line_fluxes,
       full_catalogue=True,
       make_plots=True,
       mujy_plot=True,
       run="pocomc_run",
   )
   fit_cat.fit(sampler="pocomc", n_particles=1000, use_MPI=False)

Preset ``fit_instructions`` Builders (``generate_fit_params``)
--------------------------------------------------------------

``generate_fit_params(obj_z, z_range=0.01, num_age_bins=5, min_age_bin=30,
sfh_type="continuity")`` builds ready-to-use ``fit_instructions`` dictionaries
paired with Calzetti dust (``Av: (0.0, 2.0)``, ``eta: 2.0``), nebular emission
(``logU: (-3.5, -1.0)``), ``t_bc: 0.02``, and a Gaussian metallicity prior
(``mu=1.0``, ``sigma=0.5``, bounds ``(0.0, 3.0)``). Age-of-Universe upper
bounds are computed using
``astropy.cosmology.FlatLambdaCDM(H0=70.0, Om0=0.3)``.

Three redshift specifications are recognised:

- A 2-element (or longer) sequence ``obj_z`` sets ``redshift`` explicitly to
  ``tuple(obj_z[:2])`` (ignoring ``z_range``).
- A scalar ``obj_z`` with ``z_range == 0.0`` fixes ``redshift`` to ``obj_z``.
- A scalar ``obj_z`` with ``z_range > 0`` creates a uniform window
  ``(round(obj_z - z_range / 2, 5), round(obj_z + z_range / 2, 5))``.

Four ``sfh_type`` presets are supported:

- ``"continuity"`` --- fixed-edge Leja et al. (2019) continuity SFH with
  ``num_age_bins`` bins starting at ``(0, min_age_bin)`` Myr and Student's
  :math:`t` priors (``df=2``, ``scale=0.5``) on each ``dsfr{i}``.
- ``"contvz"`` --- redshift-varying continuity SFH using
  ``bin_edges_low=[0, min_age_bin]`` and ``n_bins=num_age_bins``; calls
  ``register_contvz()`` automatically.
- ``"dblplaw"`` --- double power-law SFH with ``log_10`` priors on ``alpha``
  and ``beta`` and a uniform prior on ``tau``.
- ``"delayed"`` --- delayed exponential SFH with uniform priors on ``age`` and
  ``tau``.

Catalogue Loaders
-----------------

``bagpipes_extended.io`` provides two helpers that adapt Astropy tables or FITS
files into the callback signatures expected by ``AtlasFitter``,
``ExtendedFitCatalogue``, and upstream ``bagpipes``:

- ``load_photom_bagpipes(str_id, phot_cat, ...)`` --- reads an Astropy
  ``Table`` or file path (with ``cat_hdu_index=0``), matches ``str_id`` in
  ``id_colname="bin_id"`` (integer-aware with string fallback; raises
  ``IndexError`` if absent), discovers flux columns by case-insensitive
  ``sci_suffix="_sci"`` paired with ``var_suffix="_var"`` (taking
  :math:`\sqrt{\mathrm{var}}`) in preference to ``err_suffix="_err"``, scales
  from AB ``zeropoint=28.9`` to microjanskys, and adds ``extra_frac_err=0.1``
  (10%) in quadrature.
- ``load_lines_bagpipes(str_id, line_mapping, line_cat, ...)`` --- maps
  catalogue column base names in ``line_mapping`` to single or blended Cloudy
  line names using ``flux_prefix="flux_"``, ``err_prefix="err_"``,
  ``flux_suffix=""``, and ``err_suffix=""``. Returns
  ``(cloudy_names, emline_data)`` in :math:`\mathrm{erg\,s^{-1}\,cm^{-2}}`.
  If ``str_id`` is absent from ``line_cat``, all requested lines are masked to
  ``(0.0, 1e30)`` rather than raising an error.

Both loaders apply ``min_flux=0.0`` masking by default: non-finite fluxes or
uncertainties, entries with ``err <= 0``, and values with ``flux <= min_flux``
are replaced with ``(0.0, 1e30)`` so ``bagpipes`` ignores them in the
likelihood. Pass ``min_flux=None`` to disable the flux floor and retain finite
negative fluxes.

.. code-block:: python

   from functools import partial
   from astropy.table import Table
   from bagpipes_extended import load_lines_bagpipes, load_photom_bagpipes

   phot_table = Table.read("photometry.fits")
   line_table = Table.read("lines.fits")

   line_mapping = {
       "o3_5007": "O  3  5006.84A",
       "ha_n2": ["H  1  6562.80A", "N  2  6548.05A", "N  2  6583.45A"],
   }

   load_data = partial(
       load_photom_bagpipes,
       phot_cat=phot_table,
       id_colname="ID",
       min_flux=None,  # retain finite negative fluxes
   )
   load_line_fluxes = partial(
       load_lines_bagpipes,
       line_mapping=line_mapping,
       line_cat=line_table,
       id_colname="ID",
   )

Plotting Helpers
----------------

``bagpipes_extended.plotting`` provides four public helpers tailored to
publication-ready figures:

- ``mujy_summary_plot(fit, ...)`` --- generates a 4-panel A&A-styled summary
  figure from a completed ``bagpipes.fitting.fit.fit`` object: observed and
  posterior photometry/spectrum in :math:`\mu\mathrm{Jy}` (with a rest-frame
  top axis and markers distinguishing ``NIRISS``, ``JWST/HST``, and other
  filters), SFH posterior against age and redshift, smoothed
  :math:`\log_{10} M_*` and :math:`\log_{10}\mathrm{SFR}_{100}` 1D posteriors,
  and a reduced :math:`\chi^2_{\mathrm{phot}}` suptitle. Options include
  ``skip_no_obs``, ``log_lam``, ``background_spectrum``, ``save`` (default
  ``True``, saving to ``pipes/plots/{run}/{ID}_mujy_summary.pdf``), ``show``,
  and ``usetex``.
- ``setup_aanda_style(dark=False, usetex=None)`` --- returns a
  ``matplotlib.rc_context`` manager configuring A&A serif typography, inward
  minor ticks, and figure dimensions (``aanda_columnwidth``), with optional
  dark-theme colours and a LaTeX preamble (``amsmath``, ``txfonts``,
  ``siunitx``, and ``\ion``). Global ``matplotlib.rcParams`` are restored on
  exit.
- ``mscatter(ax, x, y, m=None, **kw)`` --- wrapper around ``ax.scatter``
  accepting a heterogeneous sequence of marker styles ``m``, one per point.
- ``modLogFormatter`` --- subclass of ``matplotlib.ticker.LogFormatter`` that
  formats intermediate tick values (:math:`0.001 \le x \le 10000`) cleanly
  without scientific notation and switches to compact exponents outside that
  range.

For complete class and function signatures, see the
:doc:`../reference`.
