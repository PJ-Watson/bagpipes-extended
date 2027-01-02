Installation
============

In all cases, it is strongly recommended to install ``bagpipes-extended`` into
a new virtual environment to minimise dependency conflicts.

Installing from PyPI
--------------------

Install the latest release from PyPI with ``pip``:

.. code-block:: bash

   pip install bagpipes-extended

Pre-built wheels are provided for supported Python versions (3.11--3.14 on
Linux, macOS, and Windows). If no matching wheel is available for your
platform, ``pip`` will attempt to build the Cython extension from the source
distribution, which requires a C compiler.

.. warning:: Python 3.15 support is currently blocked by ``h5py``, which does
   not yet distribute ``cp315`` wheels (see `issue #2993 <https://github.com/\
   h5py/h5py/issues/2993>`__ on their GitHub tracker). Building ``h5py`` from
   source should resolve this, if running on Python 3.15 is required sooner.


Building from Source
--------------------

A C compiler (for example, ``gcc``, ``clang``, or MSVC on Windows) is required
to compile the Cython extension (``bagpipes_extended.c_utils.array_ops``). To
clone the repository from GitHub and install it locally:

.. code-block:: bash

   git clone https://github.com/PJ-Watson/bagpipes-extended.git
   cd bagpipes-extended
   pip install .

For local development, install in editable mode:

.. code-block:: bash

   pip install -e .

If you modify any ``.pyx`` source files, rebuild the Cython extension in place:

.. code-block:: bash

   python setup.py build_ext --inplace

Requirements
------------

Core Runtime Requirements
^^^^^^^^^^^^^^^^^^^^^^^^^

``bagpipes-extended`` requires the following packages:

- **Python** 3.11 or later
- **bagpipes** 1.5.0 or later, together with its required stellar population
  and Cloudy nebular model grids (see the
  `bagpipes documentation <https://bagpipes.readthedocs.io/en/latest>`_ for
  installation and grid setup instructions)
- **NumPy** 2.0 or later
- **SciPy** 1.14 or later
- **Astropy** 6.1 or later
- **Matplotlib** 3.9 or later
- **h5py**, **pandas**, **psutil**, **spectres** 3.0.0 or later,
  **threadpoolctl**, and **tqdm** 4.66 or later

.. note::

   ``bagpipes-extended`` relies on the same stellar population and Cloudy
   photoionisation grids configured for upstream ``bagpipes``. Ensure that your
   ``bagpipes`` environment has the required model grids installed before
   generating an atlas or synthesising spectra.

Build Requirements
^^^^^^^^^^^^^^^^^^

Building from source or recompiling the Cython extension additionally requires:

- **Cython** 3.0 or later
- **setuptools** 77.0.3 or later and **setuptools_scm** 8.0 or later
- **NumPy** 2.0 or later
- A C compiler (such as ``gcc``, ``clang``, or MSVC)

Optional Dependencies
---------------------

- **grizli**: used automatically when installed for faster flux-conserving
  spectral resampling in ``bagpipes_extended.specgen``. Otherwise, resampling
  falls back to ``spectres``.

To include the optional ``grizli`` extra when installing from a local source:

.. code-block:: bash

   pip install ".[grizli]"

Or when installing from PyPI:

.. code-block:: bash

   pip install "bagpipes-extended[grizli]"
