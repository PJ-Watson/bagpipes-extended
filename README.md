# bagpipes-extended
[![Documentation Status](https://readthedocs.org/projects/bagpipes-extended/badge/?version=latest)](https://bagpipes-extended.readthedocs.io/en/latest/?badge=latest)
[![DOI](https://img.shields.io/static/v1?label=DOI&message=10.1051/0004-6361/202661386&color=blue)](https://doi.org/10.1051/0004-6361/202661386)

This package extends [bagpipes](https://github.com/ACCarnall/bagpipes) (`bagpipes>=1.5.0`; [Carnall et al. 2018](https://scixplorer.org/abs/2018MNRAS.480.4379C/abstract)) for fast, spatially resolved and 2D SED fitting using pre-computed shared model atlases. It also contains accelerated spectrum and emission-line synthesis, and extended catalogue-fitting utilities. All outputs are backwards-compatible with upstream `bagpipes` `.h5` posterior files and summary catalogues.

## Key Features

- **Pre-computed model atlas generation and fitting**: `AtlasGenerator`, `AtlasFitter`, and `inspect_atlas` generate, inspect, and fit large bayesian-sampled photometric grids, with key scaling and $\chi^2$ functions implemented in Cython for faster computation (`bagpipes_extended.c_utils`).
- **Analytical `massformed` factoring and marginal evidence**: single unmirrored linear `massformed` parameters (without an `agn` component) are factored out analytically with bounded Laplace marginalisation and conditional mass resampling. Marginal log-evidence (`lnz`, `lnz_err`) and Kish effective sample size (`n_eff`) are computed with prior-volume correction for unphysical models.
- **Optional emission-line and filter-subset fitting**: atlases can optionally store Cloudy emission-line fluxes (`line_list`) for joint photometry and line-flux fitting (`load_line_fluxes`), including the possibility of blending lines such as $\mathrm{H}\alpha + [\mathrm{N\,II}]$. `AtlasFitter` validates catalogue filter lists against the atlas and supports subset and reordered bands (`vary_filt_list=True`).
- **Fast spectrum and emission-line synthesis**: `BagpipesSpecGenerator`, `ExtendedModelGalaxy`, and `ExtendedSFH` provide accelerated model spectrum generation (`sample_spec`, including `cont_only` and `rm_line`) and standalone emission-line spectrum synthesis (`gen_emline_spectra`).
- **Extended `bagpipes` utilities**: includes the redshift-varying continuity star formation history (`contvz`, `compute_contvz_bin_edges`), additional SFH derived quantities (`sfr10`, `sfr100`, `tform10`, `tform50`, `tform90`), explicit hook registration (`register_extensions`, `register_contvz`, `register_derived_quantities`), `ExtendedFitCatalogue`, preset `fit_instructions` builders (`generate_fit_params`), catalogue loading helpers (`load_photom_bagpipes`, `load_lines_bagpipes`), and plotting helpers (`mujy_summary_plot`, `setup_aanda_style`).

## Installation

In all cases, it is strongly recommended to install `bagpipes-extended` into a new virtual environment to minimise dependency conflicts.

### Building from Source

A C compiler (for example, `gcc` or `clang`) is required to compile the Cython extension (`bagpipes_extended.c_utils.array_ops`). To clone the latest repository from GitHub and install it locally:

```bash
git clone https://github.com/PJ-Watson/bagpipes-extended.git
cd bagpipes-extended
pip install .
```

For local development, install in editable mode:

```bash
pip install -e .
```

If you modify any `.pyx` source files, rebuild the Cython extension in place:

```bash
python setup.py build_ext --inplace
```


## Requirements

`bagpipes-extended` currently has the following requirements:

- **Python** 3.11 or later
- **bagpipes** 1.5.0 or later (along with its required stellar and nebular model grids; see the [bagpipes documentation](https://bagpipes.readthedocs.io/en/latest) for installation)
- **NumPy** 2.0 or later
- **SciPy**
- **Astropy** 6.1 or later
- **Matplotlib** 3.9 or later
- **h5py**, **pandas**, **psutil**, **spectres**, and **tqdm** 4.66 or later
- **Cython** 3.0 or later and a C compiler *(build-time)*

### Optional Packages

- **grizli**: used automatically when installed for faster flux-conserving spectral resampling in `bagpipes_extended.specgen`, otherwise this falls back to `spectres`.
- **threadpoolctl**: caps BLAS/OpenMP thread counts inside multiprocessing worker pools when installed.


## Quickstart

### 1. Generate a Model Atlas

Define a `fit_instructions` dictionary and filter list following standard `bagpipes` conventions, then generate and write a pre-filtered, redshift-sorted HDF5 model atlas:

```python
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
```

Pass `line_list=[...]` (using Cloudy line names from `bagpipes.config.line_names`) to store integrated emission-line fluxes alongside photometry, and `extra_derived=True` to pre-compute `sfr10`, `sfr100`, `tform10`, `tform50`, and `tform90` in the atlas.

### 2. Inspect an Existing Atlas

Use `inspect_atlas` to check an atlas's metadata, redshift bounds, schema, and memory footprint without loading `model_atlas` into memory:

```python
from bagpipes_extended import inspect_atlas

meta = inspect_atlas("model_atlas.h5")
print(
    meta["n_samples"],
    meta["n_bands"],
    meta["z_range"],
    meta["massformed_factored"],
    meta["has_lines"],
    meta["has_extra_derived"],
    meta["atlas_nbytes"],
)
```

### 3. Fit a Catalogue

As in `bagpipes`, provide a `load_data(obj_id)` function returning an array of shape `(n_bands, 2)` containing `[flux, flux_err]` in `phot_units` (microjanskys by default, matching `bagpipes`):

```python
from bagpipes_extended import AtlasFitter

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
```

Following the `bagpipes` convention, posterior files are saved to `{out_path}/pipes/posterior/{run}/{ID}.h5` (directly readable by `bagpipes.fitting.posterior`) and the summary catalogue is written to `{out_path}/pipes/cats/{run}.fits`. Additional keyword arguments, matching `bagpipes`, include `load_line_fluxes` for joint emission-line fitting, `vary_filt_list=True` for per-object filter subsets or orderings, `make_plots=True`, and `analysis_function`.

### 4. Fast Spectrum and Emission-Line Synthesis

For fast repeated spectrum evaluation from a parameter vector matching `fit_instructions`:

```python
import numpy as np
from bagpipes_extended import BagpipesSpecGenerator

spec_wavs = np.linspace(1000.0, 25000.0, 2000)
spec_gen = BagpipesSpecGenerator(
    fit_instructions,
    spec_wavs=spec_wavs,
    filt_list=filt_list,
)

# Pass cont_only=True to omit nebular emission, or rm_line=[...] to drop specific lines
wavs, fluxes = spec_gen.sample_spec(param_vector, cont_only=False)
```

To synthesise emission-line-only spectra directly from integrated line fluxes (in erg/s/cm$^2$) without instantiating stellar or Cloudy nebular grids, use `spec_gen.gen_emline_spectra(...)`.

### Explicit `bagpipes` Extensions

Importing `bagpipes_extended` on its own does not patch upstream `bagpipes`. If you use `contvz`, the extra SFH derived quantities (`sfr10`, `sfr100`, `tform10`, `tform50`, `tform90`), or blended emission-line flux fitting directly through upstream `bagpipes` classes, call `register_extensions()` (or `register_contvz()` / `register_derived_quantities()`) explicitly first. `AtlasGenerator`, `AtlasFitter`, `ExtendedFitCatalogue`, and `generate_fit_params` will automatically call these functions to register what they need.


## Caveats

- **Grid density and dimensionality**: atlas fitting relies on importance weighting and Monte Carlo resampling over a discrete set of prior draws. Accurate posteriors and marginal evidences therefore require dense coverage of the parameter space (typically $\gtrsim 10^5$–$10^6$ models, depending on the number of free parameters and the width of the redshift window). In general, `sampling="sobol"` or `"lhs"` are preferred over pseudorandom sampling (`"random"`). Models with a single unmirrored linear `massformed` parameter (and no `agn` component) factor out mass analytically, reducing the sampled dimensionality by one. However, any fixed-mass, multi-component `massformed`, mirrored `massformed`, or AGN models will fall back to unscaled direct sampling and generally require denser grids.
- **Effective sample size (`n_eff`)**: `AtlasFitter` records the Kish effective sample size `n_eff` in the output catalogue and emits a summary warning when any object falls below `min_n_eff` (default `10.0`). Low `n_eff` indicates sparse atlas coverage or a mismatch between the data and the prior volume. For many science cases, this indicates that the number of samples in the atlas should be increased.
- **Memory and storage footprint**: `model_atlas` is held in RAM (and in POSIX shared memory when `parallel != 0`), scaling as `8 * N * B` bytes in `float64` (plus parameter, derived-quantity, and optional line-flux arrays). Writing with `atlas_dtype=np.float32` and loading with `atlas_dtype=None` (or `np.float32`) halves disk and RAM usage while retaining `float64` accumulation inside the Cython kernels. Always use context managers (`with ...:`) or call `.close()` explicitly to release shared memory blocks and worker pools.
- **Observables supported in atlas mode**: `AtlasGenerator` and `AtlasFitter` currently support broadband photometry (including subsets and reordered filter lists) and optional integrated Cloudy emission-line fluxes. Full 1D spectra (`spec_wavs`) and spectral indices (`index_list`) are not yet supported in atlas mode (and are not a priority for development). As such, use upstream `bagpipes` or `ExtendedFitCatalogue` for full spectroscopic fitting.

---

## Citation

`bagpipes-extended` builds directly on [bagpipes](https://github.com/ACCarnall/bagpipes) and adapts parts of its documentation and interfaces. Any publication using `bagpipes-extended` must cite [**Carnall et al. (2018)**](https://scixplorer.org/abs/2018MNRAS.480.4379C/abstract).

When applicable, please also cite Leja et al. (2019) when using the `continuity` or `contvz` star formation history priors, and the underlying stellar population and Cloudy models as detailed in the [bagpipes documentation](https://bagpipes.readthedocs.io/en/latest).

As it was primarily developed alongside the larger `wfss-tools` package, there are two main references for acknowledging `bagpipes-extended` itself: [**Watson et al. (2026)**](https://scixplorer.org/abs/2026A%26A...714A.479W/abstract), which covers the background, concept, and implementation, as well as [**Benotto et al. (2026)**](https://scixplorer.org/abs/2026A%26A...706A.300B/abstract), which demonstrates the application to 2D SED fitting.

---

## Licence

`bagpipes-extended` is distributed under the GNU General Public License v3.0 (GPLv3). See [LICENCE](LICENCE) for the full terms.
