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

All public classes and functions documented in the module sections below are
re-exported directly from ``bagpipes_extended`` (alongside ``__version__`` and
``__version_tuple__``), **except** for the following lower-level helpers, which
should be imported directly from their submodules when needed:

- ``bagpipes_extended.c_utils``: ``calc_linear_stats``,
  ``calc_scaling_and_chisq``
- ``bagpipes_extended.sfh``: ``mod_calculate_derived_quantities``
- ``bagpipes_extended.extensions``: ``mod_get_basic_quantities``,
  ``mod_get_advanced_quantities``, ``mod_lnlike_line_fluxes``
- ``bagpipes_extended.plotting``: ``modLogFormatter``, ``mscatter``

.. note::

   ``AtlasGenerator``, ``AtlasFitter``, and ``inspect_atlas`` are also
   re-exported by ``bagpipes_extended.atlas``.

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
