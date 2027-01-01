bagpipes-extended
=================

``bagpipes-extended`` extends `bagpipes <https://github.com/ACCarnall/\
bagpipes>`_ (``bagpipes>=1.5.0``; `Carnall et al. 2018 <https://scixplorer.org\
/abs/2018MNRAS.480.4379C/abstract>`_)
for fast, spatially resolved SED fitting using pre-computed shared model
atlases. It also provides accelerated spectrum and emission-line synthesis,
together with extended catalogue-fitting utilities. All outputs remain
backwards-compatible with the standard ``bagpipes`` ``.h5`` posterior files and
summary catalogues.

Key Features
------------

- **Pre-computed model atlas generation and fitting**: ``AtlasGenerator``,
  ``AtlasFitter``, and ``inspect_atlas`` generate, inspect, and fit large
  Bayesian-sampled photometric grids, with key scaling and :math:`\chi^2`
  calculations implemented in Cython (``bagpipes_extended.c_utils``).
- **Analytical mass factoring and marginal evidence**: single unmirrored linear
  ``massformed`` parameters (without an ``agn`` component) are factored out
  analytically using bounded Laplace marginalisation and conditional mass
  resampling. Marginal log-evidence (``lnz``, ``lnz_err``) and Kish effective
  sample size (``n_eff``) are computed with prior-volume correction for
  unphysical models.
- **Optional emission-line and filter-subset fitting**: atlases can optionally
  store Cloudy emission-line fluxes (``line_list``) for joint photometry and
  line-flux fitting (``load_line_fluxes``), including blended lines such as
  :math:`\mathrm{H}\alpha + [\mathrm{N\,II}]`. ``AtlasFitter`` validates
  catalogue filter lists against the atlas and supports subset and reordered
  bands (``vary_filt_list=True``).
- **Fast spectrum and emission-line synthesis**: ``BagpipesSpecGenerator``,
  ``ExtendedModelGalaxy``, and ``ExtendedSFH`` provide accelerated model
  spectrum generation (``sample_spec``, including ``cont_only`` and
  ``rm_line``) and standalone emission-line spectrum synthesis
  (``gen_emline_spectra``).
- **Extended bagpipes utilities**: includes the redshift-varying continuity star
  formation history (``contvz``, ``compute_contvz_bin_edges``), additional SFH
  derived quantities (``sfr10``, ``sfr100``, ``tform10``, ``tform50``,
  ``tform90``), explicit hook registration (``register_extensions``,
  ``register_contvz``, ``register_derived_quantities``),
  ``ExtendedFitCatalogue``, preset ``fit_instructions`` builders
  (``generate_fit_params``), catalogue loading helpers
  (``load_photom_bagpipes``, ``load_lines_bagpipes``), and plotting helpers
  (``mujy_summary_plot``, ``setup_aanda_style``).

Citation
--------

``bagpipes-extended`` builds directly on `bagpipes`_ and adapts parts of its
documentation and interfaces. Any publication using ``bagpipes-extended`` must
cite `Carnall et al. (2018) <https://scixplorer.org/abs/2018MNRAS.480.4379C/\
abstract>`_.

When applicable, please also cite
`Leja et al. (2019) <https://scixplorer.org/abs/2019ApJ...876....3L/abstract>`_
when using the ``continuity`` or ``contvz`` star formation history priors, as
well as the underlying stellar population and Cloudy photoionisation models
detailed in the
`bagpipes documentation <https://bagpipes.readthedocs.io/en/latest>`_.

As ``bagpipes-extended`` was primarily developed alongside ``wfss-tools``,
there are two main references for acknowledging the package itself:
`Watson et al. (2026) <https://scixplorer.org/abs/2026A%26A...714A.479W/\
abstract>`_, which covers the background, concept, and implementation, and
`Benotto et al. (2026) <https://scixplorer.org/abs/2026A%26A...706A.300B/\
abstract>`_, which demonstrates its application to 2D SED fitting.

Licence
-------

``bagpipes-extended`` is distributed under the GNU General Public License v3.0
or later (``GPL-3.0-or-later``). See the
`LICENCE <https://github.com/PJ-Watson/bagpipes-extended/blob/master/LICENCE>`_
file for the full terms.

.. toctree::
   :maxdepth: 2
   :hidden:

   installation
   quickstart
   user_guide/index
   reference
