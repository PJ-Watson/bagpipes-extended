Spectrum Synthesis
==================

``bagpipes_extended.specgen`` provides accelerated repeated synthesis of
model galaxy spectra, photometry, and standalone emission-line spectra while
remaining consistent with upstream ``bagpipes>=1.5.0``. Instead of
constructing a fresh ``bagpipes.model_galaxy`` (and reloading stellar and
Cloudy grids) for every parameter vector, a single model instance is reused in
place across draws. For a quick runnable example, see the :doc:`../quickstart`;
for grid-based photometric and line-flux fitting, see :doc:`atlas_fitting`.

Architecture Overview
---------------------

Three classes cooperate to provide fast model evaluation:

- ``ExtendedSFH`` (subclass of ``bagpipes.models.star_formation_history``) ---
  reuses pre-allocated ``sfh`` and per-component ``component_sfrs`` arrays in
  place, uses ``np.searchsorted`` for the Big Bang unphysical-SFH check, and
  clears cached ``derived_quantities`` on each ``.update()`` call so derived
  properties are only recomputed lazily when accessed.
- ``ExtendedModelGalaxy`` (subclass of ``bagpipes.models.model_galaxy``) ---
  pairs ``ExtendedSFH`` with pre-computed trapezoid integration weights for
  dust energy balance, lazily loaded rest-frame ``uvj_filter_set`` curves, a
  cached Gaussian ``veldisp`` convolution kernel, and air-to-vacuum wavelength
  conversion (``air_to_vac``) before final spectral resampling. Its
  ``.update()`` method adds ``cont_only``, ``rm_line``, ``fast_spec_only``
  (default ``True``), and ``compute_lines`` (default ``False``).
- ``BagpipesSpecGenerator`` --- high-level wrapper accepting
  ``fit_instructions``, optional scalar ``veldisp``, optional ``spec_wavs``
  (observed-frame vacuum wavelengths in :math:`\mathring{\mathrm{A}}`), and
  additional ``**model_kwargs`` forwarded to ``ExtendedModelGalaxy`` (such as
  ``filt_list``, ``spec_units``, ``phot_units``, ``index_list``, and
  ``exact_line_phot``). It parses free parameters into ``spec_gen.params``
  (sorted alphabetically, handling mirrored and Dirichlet parameters), lazily
  instantiates and reuses a single ``ExtendedModelGalaxy`` on the first
  ``sample_spec`` or ``sample_phot`` call, and provides grid-free
  emission-line synthesis via ``gen_emline_spectra``.

.. note::

   If ``fit_instructions`` uses the redshift-varying continuity SFH
   (``"contvz"``), call ``register_contvz()`` (or ``register_extensions()``)
   before instantiating ``BagpipesSpecGenerator`` or ``ExtendedModelGalaxy``
   directly. See :doc:`extensions` for details on explicit hook registration.

Model Spectrum Synthesis with ``sample_spec``
---------------------------------------------

``BagpipesSpecGenerator.sample_spec`` evaluates a full model spectrum for a
parameter vector ordered according to ``spec_gen.params``:

- When ``return_line_fluxes=False`` (default), it returns a 2D array of shape
  ``(2, n_wavs)`` containing ``[wavelengths, fluxes]`` (which can be unpacked
  cleanly as ``wavs, fluxes = spec_gen.sample_spec(param_vector)``).
- When ``return_line_fluxes=True``, it returns ``(fluxes, line_fluxes)``, where
  ``line_fluxes`` is a dictionary mapping ``bagpipes.config.line_names`` to
  attenuated observed-frame integrated fluxes in
  :math:`\mathrm{erg\,s^{-1}\,cm^{-2}}`.
- Output flux-density units are controlled by ``spec_units`` in
  ``**model_kwargs``: ``"ergscma"`` (default,
  :math:`\mathrm{erg\,s^{-1}\,cm^{-2}}\,\mathring{\mathrm{A}}^{-1}`) or
  ``"mujy"`` (:math:`\mu\mathrm{Jy}`).

Controlling Nebular Emission and Photometry
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

- ``cont_only=True`` --- omits both nebular continuum and nebular emission
  lines, returning the pure stellar (plus optional AGN/dust) continuum.
- ``rm_line`` --- accepts a single Cloudy line name or a list of names from
  ``bagpipes.config.line_names``. Each specified line is subtracted from its
  velocity-shifted rest-frame pixel (using ``nebular["velshift"]``) prior to
  dust attenuation, IGM/DLA transmission, and dispersion, and zeroed in both
  ``line_fluxes`` and exact line-photometry corrections. Unknown line names
  raise a ``ValueError``.
- ``exact_line_phot`` (default ``True``, passed via ``**model_kwargs`` to
  ``ExtendedModelGalaxy``) --- enables the exact emission-line placement
  corrections introduced in ``bagpipes>=1.5.0`` when computing photometry
  (either via ``sample_phot`` or ``sample_spec(..., fast_spec_only=False)``).
  Exact line-placement corrections are bypassed automatically when no
  ``"nebular"`` component is present or when ``cont_only=True``.

Velocity Dispersion and Variable Spectral Resolution
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

- ``veldisp`` --- Gaussian velocity dispersion in :math:`\mathrm{km\,s^{-1}}`
  (must be non-negative; ``0`` disables broadening). It can be fixed as a
  scalar in ``fit_instructions["veldisp"]``, fitted as a prior tuple in
  ``fit_instructions["veldisp"]``, or overridden as a scalar via
  ``BagpipesSpecGenerator(..., veldisp=...)``. Internally, the rest-frame
  spectrum is convolved with a trapezoid-normalised Gaussian kernel of width
  :math:`\sigma_{\mathrm{pix}} = \sigma_v / v_{\mathrm{res}}` with
  :math:`v_{\mathrm{res}} = 3 \times 10^5 / (2 R_{\mathrm{spec}})`. This kernel
  is cached on ``ExtendedModelGalaxy`` and reused whenever ``veldisp`` is
  unchanged.
- ``R_curve`` --- wavelength-dependent spectral resolution curve provided in
  ``fit_instructions["R_curve"]`` as a 2D array of ``[wavelength_A, R]``
  (cannot be fitted as a tuple). Optional scalar Chebyshev perturbation terms
  (``"resolution_p0"``, ``"resolution_p1"``, ...) multiply the curve just as in
  upstream ``bagpipes``. When ``R_curve`` is set, the spectrum is resampled
  onto an oversampled grid spanning
  :math:`[0.95\,\lambda_{\min},\, 1.05\,\lambda_{\max}]` at 4 pixels per FWHM,
  convolved with a Gaussian LSF kernel of width
  :math:`\sigma_{\mathrm{pix}} = 4 / 2.35`, converted to vacuum wavelengths,
  and finally resampled onto ``spec_wavs``.

Example
^^^^^^^

.. code-block:: python

   import numpy as np
   from bagpipes_extended import BagpipesSpecGenerator

   # Example observed-frame vacuum grid and variable resolution curve
   spec_wavs = np.linspace(10000.0, 22000.0, 1200)
   r_curve = np.column_stack([spec_wavs, np.linspace(100.0, 180.0, 1200)])

   fit_instructions = {
       "redshift": (0.5, 2.5),
       "delayed": {
           "massformed": (6.0, 12.0),
           "age": (0.05, 10.0),
           "tau": (0.1, 10.0),
           "metallicity": (0.02, 2.5),
       },
       "dust": {"type": "Calzetti", "Av": (0.0, 4.0)},
       "nebular": {"logU": (-4.0, -1.0)},
       "R_curve": r_curve,
   }

   spec_gen = BagpipesSpecGenerator(
       fit_instructions,
       veldisp=120.0,
       spec_wavs=spec_wavs,
       filt_list=["filters/F115W.txt", "filters/F200W.txt"],
       exact_line_phot=True,
   )

   # Ordered parameter vector matching spec_gen.params
   print(spec_gen.params)
   params = [0.5, 9.5, 0.2, 1.0, 1.5, -2.5, 1.5]

   # Full spectrum, continuum-only, and spectrum without H-alpha
   wavs, fluxes = spec_gen.sample_spec(params)
   _, cont_fluxes = spec_gen.sample_spec(params, cont_only=True)
   _, no_ha_fluxes = spec_gen.sample_spec(params, rm_line=["H  1  6562.80A"])

   # Also return attenuated integrated line fluxes (erg/s/cm^2)
   fluxes_only, line_fluxes = spec_gen.sample_spec(
       params, return_line_fluxes=True
   )

Standalone Emission-Line Synthesis and Air-to-Vacuum Conversion
---------------------------------------------------------------

When you already have integrated emission-line fluxes (in
:math:`\mathrm{erg\,s^{-1}\,cm^{-2}}`) and only need dispersed line-only
spectra on ``spec_wavs``, call
``BagpipesSpecGenerator.gen_emline_spectra``. It requires ``spec_wavs`` to be
set on the generator and runs **without** instantiating ``ExtendedModelGalaxy``
or loading stellar population and Cloudy nebular grids.

``gen_emline_spectra`` reuses the exact same rest-frame wavelength grid,
nearest-pixel line placement, ``veldisp`` and ``R_curve`` broadening,
``air_to_vac`` conversion, flux-conserving resampling, and ``spec_units``
conversion as ``sample_spec``. Each line's integrated observed flux
:math:`F_{\mathrm{line}}` is placed at its velocity-shifted rest-frame pixel
:math:`k` with flux density

.. math::

   f_{\lambda, k} = \frac{F_{\mathrm{line}}}{(1 + z)\,\Delta\lambda_k},

where :math:`\Delta\lambda_k = \frac{1}{2}(\lambda_{k+1} - \lambda_{k-1})`,
so integrating over observed wavelength preserves :math:`F_{\mathrm{line}}`
across redshifting and resampling.

Accepted Inputs and Options
^^^^^^^^^^^^^^^^^^^^^^^^^^^

- ``line_fluxes`` --- accepts four formats (all in
  :math:`\mathrm{erg\,s^{-1}\,cm^{-2}}`):

  1. A single ``Mapping[str, float]`` keyed by ``bagpipes.config.line_names``
     (returns shape ``(n_wavs,)``).
  2. A sequence of mappings, one per model (returns shape
     ``(n_models, n_wavs)``).
  3. A 1D array of length ``len(bagpipes.config.line_names)`` (returns shape
     ``(n_wavs,)``).
  4. A 2D array of shape ``(n_models, len(bagpipes.config.line_names))``
     (returns shape ``(n_models, n_wavs)``).

- ``redshifts`` --- scalar redshift (broadcast across all models) or 1D array
  of length ``n_models``.
- ``lines`` --- optional subset of Cloudy line names from
  ``bagpipes.config.line_names`` to include. ``None`` (default) includes all
  lines; an empty list returns zero-filled spectra.
- ``veldisp`` and ``velshift`` --- optional overrides in
  :math:`\mathrm{km\,s^{-1}}`. When ``None``, scalar values configured in
  ``fit_instructions["veldisp"]`` and ``fit_instructions["nebular"]["velshift"]``
  are reused (fitted prior tuples are ignored, with ``velshift`` defaulting to
  ``0.0``).
- ``apply_igm`` --- if ``True``, multiplies each line by the IGM transmission
  at its rest-frame grid pixel (matching ``sample_spec``). Default is
  ``False``.
- ``dtype`` --- NumPy floating dtype for the returned array (default
  ``np.float64``).

.. code-block:: python

   # Single model from a dictionary of integrated fluxes (erg/s/cm^2)
   single_flux = spec_gen.gen_emline_spectra(
       line_fluxes={
           "H  1  4861.32A": 4.0e-17,
           "O  3  5006.84A": 2.5e-16,
           "H  1  6562.80A": 1.2e-16,
       },
       redshifts=1.5,
       lines=["H  1  4861.32A", "O  3  5006.84A", "H  1  6562.80A"],
       veldisp=100.0,
   )

   # Batch of models at different redshifts
   batch_flux = spec_gen.gen_emline_spectra(
       line_fluxes=[
           {"H  1  6562.80A": 1.2e-16},
           {"H  1  6562.80A": 8.5e-17},
       ],
       redshifts=np.array([1.2, 1.8]),
       lines=["H  1  6562.80A"],
       apply_igm=True,
       dtype=np.float32,
   )

Air-to-Vacuum Wavelength Conversion (``air_to_vac``)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Both ``ExtendedModelGalaxy._calculate_spectrum`` and ``gen_emline_spectra``
convert redshifted model wavelengths from air to vacuum using ``air_to_vac``
before final resampling onto ``spec_wavs``, ensuring consistent alignment with
space-based vacuum wavelength grids (such as JWST and HST grism spectra).

``air_to_vac(wavelength)`` implements equation 65 of Greisen et al. (2006)
strictly above :math:`2000\,\mathring{\mathrm{A}}` (leaving wavelengths
:math:`\le 2000\,\mathring{\mathrm{A}}` unchanged):

.. math::

   \lambda_{\mathrm{vac}} = \lambda_{\mathrm{air}}
   \left[1 + 10^{-6}\left(287.6155 + 1.62887\,\sigma^2 + 0.01360\,\sigma^4
   \right)\right],
   \qquad \sigma = \frac{10^4\,\mathring{\mathrm{A}}}{\lambda_{\mathrm{air}}}.

It returns a new array copy in :math:`\mathring{\mathrm{A}}` without modifying
the input array:

.. code-block:: python

   import numpy as np
   from bagpipes_extended import air_to_vac

   wav_vac = air_to_vac(np.array([1500.0, 5006.84, 6562.80]))

Flux-Conserving Spectral Resampling
-----------------------------------

Spectral dispersion uses flux-conserving resampling rather than point
interpolation so that narrow emission lines and broadband flux densities are
preserved when mapping from the high-resolution internal model grid onto
coarser or non-uniform observed wavelength grids.

At import time, ``bagpipes_extended.specgen`` automatically selects the fastest
available resampling backend:

- **``grizli`` (optional accelerated backend)** --- when ``grizli`` is
  installed, ``grizli.utils_numba.interp.interp_conserve_c`` is used
  automatically. This provides substantially faster resampling, but introduces
  non-trivial package dependencies. Install the optional extra with
  ``pip install "bagpipes-extended[grizli]"`` (or ``pip install ".[grizli]"``
  from a local source; see :doc:`../installation`).
- **``spectres`` (default fallback)** --- when ``grizli`` is not installed,
  resampling falls back transparently to ``spectres.spectres(..., fill=0.0)``,
  which is a core runtime dependency.

For complete class and function signatures, see the
:doc:`../reference`.
