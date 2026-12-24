"""
A module for fitting objects using a grid search sampling of bagpipes.

Parts of the documentation here are copied from
`ACCarnall/bagpipes <https://github.com/ACCarnall/bagpipes>`__, for
clarity, and any use of this module should cite
`Carnall+18 <https://ui.adsabs.harvard.edu/abs/2018MNRAS.480.4379C>`__.
"""

import atexit
import contextlib
import multiprocessing
import os
import zlib
from copy import deepcopy
from itertools import repeat
from multiprocessing import cpu_count, shared_memory
from multiprocessing.managers import SharedMemoryManager
from os import PathLike
from pathlib import Path
from types import TracebackType
from typing import Callable, Self

import bagpipes
import h5py
import numpy as np
from astropy.table import Table
from bagpipes import filters
from bagpipes.utils import parse_fit_instructions
from numpy.typing import ArrayLike, DTypeLike, NDArray
from tqdm import tqdm

from bagpipes_extended.c_utils import calc_scaling_and_chisq
from bagpipes_extended.sed import (
    _DERIVED_VAR_TO_IDX,
    _SFH_DERIVED_SET,
    _SFH_DERIVED_VARS,
    _VALID_PHOT_UNITS,
)
from bagpipes_extended.sed.specgen import (
    BagpipesSpecGenerator,
    ExtendedModelGalaxy,
    ExtendedSFH,
)

__all__ = ["AtlasFitter"]


default_min_errs = {
    "continuity:massformed": 0.01,
    "continuity:metallicity": 0.01,
    "continuity:dsfr": 0.01,
}


# Worker-process globals initialized by init_worker()
shm_param_samples = None
shared_param_samples: NDArray[np.float64] | None = None
shm_model_atlas = None
shared_model_atlas: NDArray[np.floating] | None = None
shm_derived_atlas = None
shared_derived_atlas: NDArray[np.float64] | None = None
worker_spec_gen: BagpipesSpecGenerator | None = None
_worker_cfg: dict = {}
_threadpool_limiter = None


@contextlib.contextmanager
def temp_chdir(path: PathLike) -> None:
    """
    Temporarily change directory using a context manager.

    Parameters
    ----------
    path : os.PathLike
        The target directory.
    """
    _oldCWD = os.getcwd()
    os.chdir(os.path.abspath(path))

    try:
        yield
    finally:
        os.chdir(_oldCWD)


class _FastPhotGalaxy:
    """
    Stand-in for `bagpipes.galaxy`, avoiding per-object filter I/O.

    Parameters
    ----------
    ID : str
        The unique identifier for the galaxy in the catalogue.
    photometry : ndarray of float, shape (n_bands, 3)
        The observed photometric data, with columns of filter effective
        wavelength in Angstroms, flux in ``out_units``, and flux error in
        the same units.
    out_units : str, optional
        Units of the photometric fluxes and errors (``"ergscma"`` or
        ``"mujy"``). By default ``"ergscma"``.

    Attributes
    ----------
    ID : str
        The unique identifier for the galaxy.
    photometry : ndarray of float, shape (n_bands, 3)
        The observed photometric data array.
    photometry_exists : bool
        Always ``True`` for photometric-only galaxies.
    spectrum_exists : bool
        Always ``False`` for photometric-only galaxies.
    index_list : None
        Always ``None`` (spectral indices are not loaded).
    out_units : str
        Units of the stored photometric fluxes and errors (``"ergscma"``
        or ``"mujy"``).
    """

    __slots__ = (
        "ID",
        "photometry",
        "photometry_exists",
        "spectrum_exists",
        "index_list",
        "out_units",
    )

    def __init__(
        self,
        ID: str,
        photometry: NDArray[np.floating],
        out_units: str = "ergscma",
    ) -> None:
        self.ID = str(ID)
        self.photometry = photometry
        self.photometry_exists = True
        self.spectrum_exists = False
        self.index_list = None
        self.out_units = out_units


def _load_fast_phot_galaxy(
    ID: str,
    load_data: Callable[[str], ArrayLike],
    eff_wavs: NDArray[np.floating],
    phot_units: str = "mujy",
    out_units: str = "ergscma",
) -> _FastPhotGalaxy:
    """
    Load photometry via ``load_data(ID)`` and convert to ``out_units``.

    Parameters
    ----------
    ID : str
        The unique identifier for the galaxy in the catalogue.
    load_data : callable
        A function which takes ``ID`` as an argument and returns a 2D array
        of photometric fluxes and flux errors in ``phot_units``.
    eff_wavs : ndarray of float, shape (n_bands,)
        The effective wavelengths of the photometric filters in Angstroms.
    phot_units : str, optional
        Units of the observed photometry returned by ``load_data``
        (``"mujy"`` or ``"ergscma"``). By default ``"mujy"``.
    out_units : str, optional
        Target photometry units matching the atlas (``"ergscma"`` or
        ``"mujy"``). By default ``"ergscma"``.

    Returns
    -------
    _FastPhotGalaxy
        A lightweight container holding the converted photometry.

    Raises
    ------
    ValueError
        If ``phot_units`` or ``out_units`` is not ``"ergscma"`` or
        ``"mujy"``.
    """
    if phot_units not in _VALID_PHOT_UNITS:
        raise ValueError(
            f"Unsupported phot_units {phot_units!r}. Expected one of {_VALID_PHOT_UNITS}."
        )
    if out_units not in _VALID_PHOT_UNITS:
        raise ValueError(
            f"Unsupported out_units {out_units!r}. Expected one of {_VALID_PHOT_UNITS}."
        )

    phot_nowavs = np.asarray(load_data(str(ID)), dtype=float)
    photometry = np.empty((eff_wavs.size, 3), dtype=float)
    photometry[:, 0] = eff_wavs

    if phot_units == out_units:
        photometry[:, 1] = phot_nowavs[:, 0]
        photometry[:, 2] = phot_nowavs[:, 1]
    else:
        conv = (1e-29 * 2.9979e18) / (eff_wavs**2)
        if phot_units == "mujy" and out_units == "ergscma":
            photometry[:, 1] = phot_nowavs[:, 0] * conv
            photometry[:, 2] = phot_nowavs[:, 1] * conv
        else:
            photometry[:, 1] = phot_nowavs[:, 0] / conv
            photometry[:, 2] = phot_nowavs[:, 1] / conv

    return _FastPhotGalaxy(ID=ID, photometry=photometry, out_units=out_units)


def _derive_object_seed(base_seed: int | None, ID: str) -> int | None:
    """
    Deterministically combine a base RNG seed with an object ID.

    Parameters
    ----------
    base_seed : int or None
        The base random number generator seed. If ``None``, returns
        ``None``.
    ID : str
        The unique identifier for the object. Integer-convertible strings
        are added directly; arbitrary strings are hashed via CRC32.

    Returns
    -------
    int or None
        The derived object-specific seed, or ``None`` if ``base_seed`` is
        ``None``.
    """
    if base_seed is None:
        return None
    try:
        return base_seed + int(ID)
    except (ValueError, TypeError):
        return base_seed + zlib.crc32(str(ID).encode("utf-8"))


def _compute_posterior_derived(
    spec_gen: BagpipesSpecGenerator,
    samples2d: NDArray[np.floating],
    params: list[str],
    vars: list[str],
    photometry: NDArray[np.floating] | None = None,
    full_catalogue: bool = False,
    precomputed_chisq: NDArray[np.floating] | None = None,
) -> dict[str, NDArray[np.float64]]:
    """
    Evaluate derived SFH quantities on posterior samples.

    Parameters
    ----------
    spec_gen : `BagpipesSpecGenerator`
        The spectrum and SFH generator instance used to evaluate model
        components.
    samples2d : ndarray of float, shape (n_posterior, ndim)
        The 2D array of posterior parameter samples.
    params : list of str
        The ordered list of fitted parameter names corresponding to columns
        of ``samples2d``.
    vars : list of str
        The list of variable names to evaluate and include in the returned
        dictionary.
    photometry : ndarray of float, shape (n_bands, 3), optional
        The observed photometry array with columns of effective wavelength,
        flux, and flux error in erg/s/cm^2/A. Required if ``full_catalogue``
        is ``True`` and ``precomputed_chisq`` is ``None``. By default
        ``None``.
    full_catalogue : bool, optional
        If ``True``, also evaluate rest-frame UVJ colours and photometric
        :math:`{\\chi^2}` values. By default ``False``.
    precomputed_chisq : ndarray of float, shape (n_posterior,), optional
        Precomputed photometric :math:`{\\chi^2}` values for each posterior
        sample, avoiding full SED re-evaluation when available. By default
        ``None``.

    Returns
    -------
    dict of {str: ndarray of float, shape (n_posterior,)}
        A dictionary mapping each requested variable name in ``vars`` (plus
        ``"chisq_phot"`` when ``full_catalogue`` is ``True`` and ``photometry``
        is provided) to its 1D array of posterior sample values.
    """

    param_to_idx = {name: i for i, name in enumerate(params)}

    need_full_sed = full_catalogue or any(v in ("UV_colour", "VJ_colour") for v in vars)
    need_chisq = full_catalogue and photometry is not None and precomputed_chisq is None
    sfh_vars = [v for v in vars if v in _SFH_DERIVED_SET and v not in param_to_idx]

    # Deduplicate posterior samples (grid sampling with replacement often repeats models)
    uniq_samples, inv = np.unique(samples2d, axis=0, return_inverse=True)
    n_uniq = uniq_samples.shape[0]

    uniq_derived: dict[str, NDArray[np.float64]] = {
        v: np.empty(n_uniq, dtype=float) for v in sfh_vars
    }
    if need_full_sed:
        uniq_uvj = np.empty((n_uniq, 3), dtype=float)
    if need_chisq:
        uniq_chisq = np.empty(n_uniq, dtype=float)
        obs_flux = photometry[:, 1]
        inv_var = 1.0 / photometry[:, 2] ** 2

    if need_full_sed:
        if spec_gen.model_gal is None:
            init_comps = spec_gen.update_model_components(uniq_samples[0])
            spec_gen.model_gal = ExtendedModelGalaxy(
                init_comps, spec_wavs=spec_gen.spec_wavs, **spec_gen.model_kwargs
            )
        gal = spec_gen.model_gal
        for j in range(n_uniq):
            comps = spec_gen.update_model_components(uniq_samples[j])
            gal.update(comps, fast_spec_only=False)
            uniq_uvj[j] = gal.uvj
            if need_chisq:
                uniq_chisq[j] = np.sum((obs_flux - gal.photometry) ** 2 * inv_var)

            if gal.sfh.unphysical:
                for v in sfh_vars:
                    uniq_derived[v][j] = np.nan
            else:
                for v in sfh_vars:
                    uniq_derived[v][j] = getattr(gal.sfh, v)
    elif sfh_vars:
        # Lightweight path: instantiate ExtendedSFH directly without SPS/nebular/filter grids
        if spec_gen.model_gal is not None:
            sfh = spec_gen.model_gal.sfh
        else:
            sfh = getattr(spec_gen, "_sfh_only", None)
            if sfh is None:
                init_comps = spec_gen.update_model_components(uniq_samples[0])
                sfh = ExtendedSFH(init_comps)
                spec_gen._sfh_only = sfh

        for j in range(n_uniq):
            comps = spec_gen.update_model_components(uniq_samples[j])
            sfh.update(comps, fast_spec_only=False)
            if sfh.unphysical:
                for v in sfh_vars:
                    uniq_derived[v][j] = np.nan
            else:
                for v in sfh_vars:
                    uniq_derived[v][j] = getattr(sfh, v)

    # Map unique evaluations back to the full posterior sample array
    derived: dict[str, NDArray[np.float64]] = {
        v: arr[inv] for v, arr in uniq_derived.items()
    }

    # Populate fitted parameter columns directly from samples2d
    for v, idx in param_to_idx.items():
        if v in vars:
            derived[v] = samples2d[:, idx]

    if need_full_sed:
        uvj = uniq_uvj[inv]
        if "UV_colour" in vars:
            derived["UV_colour"] = uvj[:, 0] - uvj[:, 1]
        if "VJ_colour" in vars:
            derived["VJ_colour"] = uvj[:, 1] - uvj[:, 2]

    if full_catalogue and photometry is not None:
        derived["chisq_phot"] = (
            precomputed_chisq if precomputed_chisq is not None else uniq_chisq[inv]
        )

    return derived


def init_worker(
    shared_param_samples_name: str,
    shared_param_samples_shape: tuple[int, ...],
    shared_model_atlas_name: str,
    shared_model_atlas_shape: tuple[int, ...],
    shared_model_atlas_dtype: str = "float64",
    shared_derived_atlas_name: str | None = None,
    shared_derived_atlas_shape: tuple[int, ...] | None = None,
    fit_instructions: dict | None = None,
    model_kwargs: dict | None = None,
    worker_cfg: dict | None = None,
):
    """
    Initialise global objects within an isolated worker process.

    Attaches the worker to existing shared memory blocks and caches static
    catalogue-level configuration so per-object IPC only transmits lightweight
    object identifiers and redshifts.

    Parameters
    ----------
    shared_param_samples_name : str
        The name of the shared memory block holding the sampled parameter
        grid.
    shared_param_samples_shape : tuple of int
        The shape of the shared parameter samples array,
        ``(ndim, n_samples)``.
    shared_model_atlas_name : str
        The name of the shared memory block holding the model photometry
        atlas.
    shared_model_atlas_shape : tuple of int
        The shape of the shared model photometry atlas array,
        ``(n_samples, n_bands)``.
    shared_model_atlas_dtype : str, optional
        The NumPy dtype string of the shared model photometry atlas.
        By default ``"float64"``.
    shared_derived_atlas_name : str, optional
        The name of the shared memory block holding precomputed derived
        SFH quantities. By default ``None``.
    shared_derived_atlas_shape : tuple of int, optional
        The shape of the shared derived SFH atlas array,
        ``(n_samples, n_derived)``. Required if
        ``shared_derived_atlas_name`` is provided. By default ``None``.
    fit_instructions : dict, optional
        A dictionary containing the details of the model, as well as any
        constraints and priors on the parameters. Stored in the worker
        configuration if not already present in ``worker_cfg``. By default
        ``None``.
    model_kwargs : dict, optional
        Keyword arguments passed to `BagpipesSpecGenerator` when fallback
        SED evaluation is required. Stored in the worker configuration if
        not already present in ``worker_cfg``. By default ``None``.
    worker_cfg : dict, optional
        Static catalogue-level configuration cached in the worker process
        for use by `_fit_object_task`. By default ``None``.
    """
    global _threadpool_limiter
    try:
        from threadpoolctl import threadpool_limits

        _threadpool_limiter = threadpool_limits(limits=1)
    except ImportError:
        _threadpool_limiter = None

    global shm_param_samples, shared_param_samples
    shm_param_samples = shared_memory.SharedMemory(
        name=shared_param_samples_name, create=False
    )
    atexit.register(shm_param_samples.close)
    shared_param_samples = np.ndarray(
        shared_param_samples_shape, dtype=float, buffer=shm_param_samples.buf
    )

    global shm_model_atlas, shared_model_atlas
    shm_model_atlas = shared_memory.SharedMemory(
        name=shared_model_atlas_name, create=False
    )
    atexit.register(shm_model_atlas.close)
    shared_model_atlas = np.ndarray(
        shared_model_atlas_shape,
        dtype=np.dtype(shared_model_atlas_dtype),
        buffer=shm_model_atlas.buf,
    )

    global shm_derived_atlas, shared_derived_atlas
    if shared_derived_atlas_name is not None and shared_derived_atlas_shape is not None:
        shm_derived_atlas = shared_memory.SharedMemory(
            name=shared_derived_atlas_name, create=False
        )
        atexit.register(shm_derived_atlas.close)
        shared_derived_atlas = np.ndarray(
            shared_derived_atlas_shape, dtype=float, buffer=shm_derived_atlas.buf
        )
    else:
        shm_derived_atlas = None
        shared_derived_atlas = None

    global _worker_cfg, worker_spec_gen
    _worker_cfg = dict(worker_cfg) if worker_cfg is not None else {}
    _worker_cfg.setdefault("fit_instructions", fit_instructions)
    _worker_cfg.setdefault("model_kwargs", model_kwargs)

    # Lazily instantiate BagpipesSpecGenerator only if/when fallback evaluation is needed
    worker_spec_gen = None


def fit_single(
    galaxy: bagpipes.galaxy | _FastPhotGalaxy,
    z_range: ArrayLike | None = None,
    n_posterior: int = 500,
    rng_seed: int | None = None,
    params: list[str] | None = None,
    z_param_idx: int | None = None,
    massformed_idxs: tuple[int, ...] | None = None,
    model_atlas: NDArray[np.floating] | None = None,
    param_samples: NDArray[np.floating] | None = None,
    derived_atlas: NDArray[np.floating] | None = None,
    return_derived: bool = False,
    atlas_phot_units: str | None = None,
) -> dict | tuple[dict, dict[str, NDArray[np.float64]] | None]:
    """
    Fit a single `bagpipes.galaxy` (or `_FastPhotGalaxy`) object.

    Parameters
    ----------
    galaxy : `bagpipes.galaxy` or `_FastPhotGalaxy`
        A galaxy object containing the photometric data to be fitted.
        Note that fitting spectroscopic data is currently not supported.
    z_range : array_like of float, shape (2,), optional
        The redshift range of the galaxy to be fitted. By default
        ``None``, meaning the entire atlas will be used.
    n_posterior : int, optional
        How many equally weighted samples should be generated from the
        posterior once fitting is complete. By default 500.
    rng_seed : int, optional
        The seed for the RNG generator. By default ``None``.
    params : list of str, optional
        A list of the parameter names used in the fit. By default ``None``.
    z_param_idx : int, optional
        Precomputed index of ``"redshift"`` in ``params`` (or ``None`` if
        redshift is fixed). By default ``None``.
    massformed_idxs : tuple of int, optional
        Precomputed indices of ``"massformed"`` parameters in ``params``.
        By default ``None``.
    model_atlas : ndarray of float, shape (n_samples, n_bands), optional
        Model photometry grid. If ``None`` (default), the worker global
        ``shared_model_atlas`` is used.
    param_samples : ndarray of float, shape (ndim, n_samples), optional
        Parameter grid. If ``None`` (default), the worker global
        ``shared_param_samples`` is used.
    derived_atlas : ndarray of float, shape (n_samples, 8), optional
        Precomputed SFH derived quantities. If ``None`` (default), the
        worker global ``shared_derived_atlas`` is used.
    return_derived : bool, optional
        If ``True``, return ``(results, derived_samples)`` where
        ``derived_samples`` is a dict of scaled SFH derived quantities (or
        ``None`` if ``derived_atlas`` is unavailable). By default ``False``.
    atlas_phot_units : str, optional
        Photometry units of ``model_atlas`` (``"ergscma"`` or ``"mujy"``).
        If provided and ``galaxy`` defines ``out_units``, verify that
        ``galaxy.out_units`` matches ``atlas_phot_units`` before computing
        likelihoods. By default ``None`` (no unit check is performed).

    Returns
    -------
    results : dict
        The results dictionary containing posterior samples and summary
        statistics.
    derived_samples : dict of {str: ndarray of float, shape (n_posterior,)} or None
        Precomputed scaled SFH derived posterior samples, or ``None`` if
        ``derived_atlas`` is unavailable. Only returned when
        ``return_derived=True``.

    Raises
    ------
    ValueError
        If ``galaxy`` does not contain photometric data, if photometry
        units do not match ``atlas_phot_units``, if ``z_range`` is not
        covered by the model atlas, or if no atlas samples fall within
        ``z_range``.
    """
    rng = np.random.default_rng(seed=rng_seed)

    if model_atlas is None:
        model_atlas = shared_model_atlas
    if param_samples is None:
        param_samples = shared_param_samples
    if derived_atlas is None:
        derived_atlas = shared_derived_atlas

    if z_param_idx is None and params is not None and "redshift" in params:
        z_param_idx = params.index("redshift")
    if massformed_idxs is None and params is not None:
        massformed_idxs = tuple(
            i for i, name in enumerate(params) if "massformed" in name
        )

    if atlas_phot_units is not None and hasattr(galaxy, "out_units"):
        if galaxy.out_units != atlas_phot_units:
            raise ValueError(
                f"Photometry unit mismatch: galaxy photometry is in "
                f"{galaxy.out_units!r}, but model atlas is in {atlas_phot_units!r}."
            )

    if galaxy.photometry_exists:
        sigma_sq_phot = np.asarray(galaxy.photometry[:, 2], dtype=np.float64) ** 2
        K_phot = -0.5 * np.sum(np.log(2.0 * np.pi * sigma_sq_phot))
        inv_sigma_sq_phot = 1.0 / sigma_sq_phot
    else:
        raise ValueError("Photometric data is required for AtlasFitter.")

    if z_range is None or z_param_idx is None:
        atlas_slice = model_atlas
        param2d = param_samples
        derived_slice = derived_atlas
    else:
        z_col = param_samples[z_param_idx]
        z_lo = int(np.searchsorted(z_col, z_range[0], side="left"))
        z_hi = int(np.searchsorted(z_col, z_range[1], side="right"))
        if z_lo == z_col.size or z_hi == 0:
            raise ValueError("Redshift range not covered by model atlas.")
        if z_lo >= z_hi:
            raise ValueError(f"No atlas samples fall within redshift range {z_range}.")

        atlas_slice = model_atlas[z_lo:z_hi]
        param2d = param_samples[:, z_lo:z_hi]
        derived_slice = derived_atlas[z_lo:z_hi] if derived_atlas is not None else None

    obs_flux = np.ascontiguousarray(galaxy.photometry[:, 1], dtype=np.float64)
    obs_inv_var = np.ascontiguousarray(inv_sigma_sq_phot, dtype=np.float64)
    scaling, chisq_arr = calc_scaling_and_chisq(atlas_slice, obs_flux, obs_inv_var)

    pos_mask = (scaling > 0.0) & np.isfinite(scaling) & np.isfinite(chisq_arr)
    chisq_min = float(np.min(chisq_arr, where=pos_mask, initial=np.inf))

    n_params = param2d.shape[0]
    if np.isfinite(chisq_min):
        lnz = K_phot - 0.5 * chisq_min
        shift_chisq = chisq_arr - chisq_min
        # Anything above delta chi2 > 700 underflows to 0 even in float64
        valid_idx = np.flatnonzero(pos_mask & (shift_chisq < 700.0))
        unnorm_weights = np.exp(-0.5 * shift_chisq[valid_idx])
        weight_sum = float(np.sum(unnorm_weights))
    else:
        finite_chisq = np.isfinite(chisq_arr)
        fallback_min = float(np.min(chisq_arr, where=finite_chisq, initial=np.inf))
        lnz = K_phot - 0.5 * fallback_min if np.isfinite(fallback_min) else np.nan
        valid_idx = np.empty(0, dtype=np.intp)
        weight_sum = 0.0

    derived_samples: dict[str, NDArray[np.float64]] | None = None

    if weight_sum > 0.0:
        p = unnorm_weights / weight_sum
        chosen_idx = rng.choice(valid_idx, size=n_posterior, p=p)

        # Slice ONLY the n_posterior models instead of the entire atlas
        samples_params = param2d[:, chosen_idx].T.copy()  # (n_posterior, n_params)
        chosen_scaling = scaling[chosen_idx]
        log_scaling = np.log10(chosen_scaling)

        for i in massformed_idxs or ():
            # Log of the scaling factor since massformed is already log10
            samples_params[:, i] += log_scaling

        samples_lnlike = K_phot - 0.5 * chisq_arr[chosen_idx]
        samples_chisq = chisq_arr[chosen_idx]

        if return_derived and derived_slice is not None:
            # Uniform SFH scaling shifts stellar/formed mass by +log10(S) and
            # scales SFR by *S; ssfr, nsfr, age, tform, tquench are invariant.
            d_sub = derived_slice[chosen_idx].copy()
            if massformed_idxs:
                d_sub[:, _DERIVED_VAR_TO_IDX["stellar_mass"]] += log_scaling
                d_sub[:, _DERIVED_VAR_TO_IDX["formed_mass"]] += log_scaling
                d_sub[:, _DERIVED_VAR_TO_IDX["sfr"]] *= chosen_scaling
            derived_samples = {
                name: d_sub[:, j] for j, name in enumerate(_SFH_DERIVED_VARS)
            }
    else:
        samples_params = np.zeros((n_posterior, n_params), dtype=float)
        samples_lnlike = np.zeros(n_posterior, dtype=float)
        samples_chisq = np.full(n_posterior, np.nan, dtype=float)
        if return_derived and derived_slice is not None:
            derived_samples = {
                name: np.full(n_posterior, np.nan, dtype=float)
                for name in _SFH_DERIVED_VARS
            }

    results = {
        "samples2d": samples_params,
        "lnlike": samples_lnlike,
        "chisq_phot": samples_chisq,
        "lnz": lnz,
        "lnz_err": np.nan,
        "median": np.append(
            np.median(samples_params, axis=0), np.median(samples_lnlike)
        ),
        "conf_int": np.percentile(samples_params, (16, 84), axis=0),
    }

    if return_derived:
        return results, derived_samples
    return results


def fit_object(
    ID: str,
    filt_list: ArrayLike | None = None,
    z: float | None = None,
    load_data: Callable | None = None,
    posterior_parent_path: Path | None = None,
    out_path: Path | None = None,
    spectrum_exists: bool = False,
    photometry_exists: bool = True,
    load_indices: Callable | str | None = None,
    index_list: list | None = None,
    redshift_range: float = 0.01,
    fit_instructions: dict | None = None,
    run: str = ".",
    n_posterior: int = 500,
    full_catalogue: bool = False,
    vars: list[str] | None = None,
    rng_seed: int | None = None,
    params: list[str] | None = None,
    vary_filt_list: bool = False,
    *,
    fit_instructions_str: str | None = None,
    eff_wavs: NDArray[np.floating] | None = None,
    z_param_idx: int | None = None,
    massformed_idxs: tuple[int, ...] | None = None,
    model_atlas: NDArray[np.floating] | None = None,
    param_samples: NDArray[np.floating] | None = None,
    derived_atlas: NDArray[np.floating] | None = None,
    spec_gen: BagpipesSpecGenerator | None = None,
    phot_units: str = "mujy",
    atlas_phot_units: str = "ergscma",
) -> dict:
    """
    Fit a single object from the catalogue.

    The posterior output is saved to the corresponding directory, and
    the row of the results table is returned.

    Parameters
    ----------
    ID : str
        The unique identifier for the galaxy in the catalogue.
    filt_list : array_like of str, optional
        A list of paths to filter curve files, which should contain a
        column of wavelengths in Angstroms followed by a column of
        transmitted fraction values. Only needed for photometric data.
        By default ``None``.
    z : float, optional
        The central redshift of the object. If ``None`` (default), the
        entire model atlas will be used for the fit.
    load_data : callable, optional
        A function which takes ``ID`` as an argument and returns the model
        spectrum and photometry. Spectrum should come first and be an
        array with a column of wavelengths in Angstroms, a column of
        fluxes in erg/s/cm^2/A and a column of flux errors in the same
        units. Photometry should come second and be an array with a
        column of fluxes in ``phot_units`` (microjanskys by default) and
        a column of flux errors in the same units. By default ``None``.
    posterior_parent_path : Path, optional
        The output directory for the posterior ``*.h5`` files. By default
        ``None``.
    out_path : PathLike, optional
        The location to which all output files will be saved. This will be
        created if it does not already exist. By default ``None``.
    spectrum_exists : bool, optional
        If the objects do not have spectroscopic data, set this to
        ``False``. In this case, ``load_data()`` should only return
        photometry. By default ``False``.
    photometry_exists : bool, optional
        If the objects do not have photometric data, set this to
        ``False``. In this case, ``load_data()`` should only return a
        spectrum. By default ``True``.
    load_indices : callable or str, optional
        Load spectral index information for the galaxy. This can
        either be a function which takes the galaxy ``ID`` and returns
        index values in the same order as they are defined in
        ``index_list``, or the str ``"from_spectrum"``, in which case
        the code will measure the indices from the observed spectrum
        for the galaxy. By default ``None``.
    index_list : list of dict, optional
        A list of dicts containing definitions for spectral indices.
        By default ``None``.
    redshift_range : float, optional
        If this is set, the redshift for each object will be assigned
        a uniform prior centred on ``z``, within the range
        :math:`{\\pm 0.5\\times z_{\\rm{range}}}`. By default, this is
        set to 0.01.
    fit_instructions : dict, optional
        A dictionary containing the details of the model, as well as any
        constraints and priors on the parameters. By default ``None``.
    run : str, optional
        The subfolder into which outputs will be saved, useful e.g.
        for fitting more than one model configuration to the same
        data. Note that the posterior outputs are already saved into a
        subfolder following the `bagpipes` convention of
        ``{out_path} / pipes``. By default ``"."``.
    n_posterior : int, optional
        How many equally weighted samples should be generated from the
        posterior once fitting is complete. By default 500.
    full_catalogue : bool, optional
        This adds minimum :math:`{\\chi^2}` values and rest-frame UVJ
        magnitudes to the output catalogue. However, as this requires
        the model spectrum to be calculated, it can significantly
        increase the time taken. By default ``False``.
    vars : list of str, optional
        A list of variables to be included in the output catalogue.
        By default ``None``.
    rng_seed : int, optional
        The seed for the RNG generator. By default ``None``.
    params : list of str, optional
        A list of the parameter names used in the fit. By default ``None``.
    vary_filt_list : bool, optional
        If ``True``, each object has a different filter list. By default
        ``False``.
    fit_instructions_str : str, optional
        Pre-formatted string representation of ``fit_instructions`` to
        write to the output HDF5 posterior file. If ``None`` (default),
        ``fit_instructions`` is stringified per object.
    eff_wavs : ndarray of float, shape (n_bands,), optional
        Precomputed effective wavelengths of the photometric filters in
        Angstroms. By default ``None``.
    z_param_idx : int, optional
        Precomputed index of ``"redshift"`` in ``params`` (or ``None`` if
        redshift is fixed). By default ``None``.
    massformed_idxs : tuple of int, optional
        Precomputed indices of ``"massformed"`` parameters in ``params``.
        By default ``None``.
    model_atlas : ndarray of float, shape (n_samples, n_bands), optional
        Model photometry grid passed to `fit_single`. If ``None``
        (default), the worker global ``shared_model_atlas`` is used.
    param_samples : ndarray of float, shape (ndim, n_samples), optional
        Parameter grid of shape ``(ndim, n_samples)`` passed to
        `fit_single`. If ``None`` (default), the worker global
        ``shared_param_samples`` is used.
    derived_atlas : ndarray of float, shape (n_samples, 8), optional
        Optional precomputed SFH derived array of shape ``(n_samples, 8)``
        passed to `fit_single`. If ``None`` (default), the worker global
        ``shared_derived_atlas`` is used.
    spec_gen : `BagpipesSpecGenerator`, optional
        Pre-initialised spectrum generator used when fallback SFH or full
        SED evaluation is needed. If ``None`` (default), the worker global
        ``worker_spec_gen`` is used or lazily created.
    phot_units : str, optional
        Units of the observed photometry returned by ``load_data``
        (``"mujy"`` or ``"ergscma"``). By default ``"mujy"``.
    atlas_phot_units : str, optional
        Photometry units stored in ``model_atlas`` (``"ergscma"`` or
        ``"mujy"``). Used as ``out_units`` when loading observed
        photometry, as ``phot_units`` when constructing a fallback
        `BagpipesSpecGenerator`, and verified for consistency in
        `fit_single`. By default ``"ergscma"``.

    Returns
    -------
    dict
        The row data for the results table.
    """
    galaxy = bagpipes.galaxy(
        ID,
        load_data,
        filt_list=filt_list,  # if vary_filt_list else None,
        spectrum_exists=spectrum_exists,
        photometry_exists=photometry_exists,
        load_indices=load_indices,
        index_list=index_list,
        phot_units=phot_units,
        out_units=atlas_phot_units,
    )

    posterior_path = posterior_parent_path / f"{ID}.h5"
    precomputed_derived: dict[str, NDArray[np.float64]] | None = None

    if not posterior_path.is_file():
        z_range = (
            [z - redshift_range / 2.0, z + redshift_range / 2.0]
            if z is not None
            else None
        )
        results, precomputed_derived = fit_single(
            galaxy,
            z_range,
            n_posterior=n_posterior,
            params=params,
            rng_seed=_derive_object_seed(rng_seed, ID),
            z_param_idx=z_param_idx,
            massformed_idxs=massformed_idxs,
            model_atlas=model_atlas,
            param_samples=param_samples,
            derived_atlas=derived_atlas,
            return_derived=True,
            atlas_phot_units=atlas_phot_units,
        )

        if fit_instructions_str is None:
            np.set_printoptions(threshold=10**7)
            fit_instructions_str = str(fit_instructions)
            np.set_printoptions(threshold=10**4)

        with h5py.File(posterior_path, "w") as file:
            file.attrs["fit_instructions"] = fit_instructions_str
            for k, val in results.items():
                file.create_dataset(k, data=val)
    else:
        with h5py.File(posterior_path, "r") as file:
            results = {
                "samples2d": file["samples2d"][()],
                "lnz": file["lnz"][()],
                "lnz_err": file["lnz_err"][()],
            }
            if "chisq_phot" in file:
                results["chisq_phot"] = file["chisq_phot"][()]

    need_full_sed = full_catalogue or any(v in ("UV_colour", "VJ_colour") for v in vars)

    if precomputed_derived is not None and not need_full_sed:
        # Fast path: populate all variables directly from precomputed atlas derived arrays
        samples = dict(precomputed_derived)
        for idx, p_name in enumerate(params):
            if p_name in vars:
                samples[p_name] = results["samples2d"][:, idx]
        if full_catalogue and photometry_exists and "chisq_phot" in results:
            samples["chisq_phot"] = results["chisq_phot"]
    else:
        # Fallback: evaluate SFH / full SED on deduplicated posterior samples
        active_spec_gen = spec_gen if spec_gen is not None else worker_spec_gen
        if active_spec_gen is None or vary_filt_list:
            model_kwargs = _worker_cfg.get("model_kwargs")
            if model_kwargs is not None and not vary_filt_list:
                active_spec_gen = BagpipesSpecGenerator(
                    fit_instructions=fit_instructions, **model_kwargs
                )
            else:
                active_spec_gen = BagpipesSpecGenerator(
                    fit_instructions=fit_instructions,
                    filt_list=filt_list,
                    phot_units=atlas_phot_units,
                )
            if spec_gen is None and not vary_filt_list:
                worker_spec_gen = active_spec_gen

        samples = _compute_posterior_derived(
            spec_gen=active_spec_gen,
            samples2d=results["samples2d"],
            params=params,
            vars=vars,
            photometry=galaxy.photometry if photometry_exists else None,
            full_catalogue=full_catalogue,
            precomputed_chisq=results.get("chisq_phot"),
        )

    row_data = {"#ID": ID}
    for v in vars:
        p16, p50, p84 = np.percentile(samples[v], (16, 50, 84))
        row_data[f"{v}_16"] = p16
        row_data[f"{v}_50"] = p50
        row_data[f"{v}_84"] = p84

    row_data["input_redshift"] = z if z is not None else np.nan
    row_data["log_evidence"] = results["lnz"]
    row_data["log_evidence_err"] = results["lnz_err"]

    if full_catalogue and photometry_exists:
        row_data["chisq_phot"] = np.min(samples["chisq_phot"])
        row_data["n_bands"] = int(np.sum(galaxy.photometry[:, 1] != 0.0))

    return row_data


def _fit_object_task(task: tuple) -> dict:
    """
    Unpack per-object task arguments and fit a single object.

    Acts as the worker pool entry point, reading static catalogue-level
    arguments from the worker global ``_worker_cfg`` and delegating to
    `fit_object`.

    Parameters
    ----------
    task : tuple
        A 3-tuple of ``(ID, filt_list, z)`` containing the galaxy
        identifier, optional per-object filter list, and central redshift.

    Returns
    -------
    dict
        The row data for the results table.
    """
    ID, filt_list, z = task
    cfg = _worker_cfg
    return fit_object(
        ID=ID,
        filt_list=filt_list if cfg["vary_filt_list"] else cfg["cat_filt_list"],
        z=z,
        load_data=cfg["load_data"],
        posterior_parent_path=cfg["posterior_parent_path"],
        out_path=cfg["out_path"],
        spectrum_exists=cfg["spectrum_exists"],
        photometry_exists=cfg["photometry_exists"],
        load_indices=cfg["load_indices"],
        index_list=cfg["index_list"],
        redshift_range=cfg["redshift_range"],
        fit_instructions=cfg["fit_instructions"],
        run=cfg["run"],
        n_posterior=cfg["n_posterior"],
        full_catalogue=cfg["full_catalogue"],
        vars=cfg["vars"],
        rng_seed=cfg["rng_seed"],
        params=cfg["params"],
        vary_filt_list=cfg["vary_filt_list"],
        fit_instructions_str=cfg["fit_instructions_str"],
        eff_wavs=cfg["eff_wavs"],
        z_param_idx=cfg["z_param_idx"],
        massformed_idxs=cfg["massformed_idxs"],
        phot_units=cfg["phot_units"],
        atlas_phot_units=cfg["atlas_phot_units"],
    )


class AtlasFitter:
    """
    A class to fit models to observational data.

    This class relies on a sampled grid produced by `AtlasGenerator`.
    In all other aspects, the functionality should be the same as using
    `bagpipes.fit_catalogue()`.

    Parameters
    ----------
    fit_instructions : dict
        A dictionary containing instructions on the kind of model which
        should be fitted to the data. This should match the previously
        generated model grid.
    atlas_path : PathLike
        The location of the previously generated model grid.
    out_path : PathLike
        The location to which all output files will be saved. This will be
        created if it does not already exist.
    seed : int, optional
        The seed for the random sampling, by default 2744. If ``None``,
        then a new seed will be generated each time this class is
        initialised.
    overwrite : bool, optional
        If ``True``, then any existing posterior distributions and output
        catalogues will be overwritten. By default ``False``.
    atlas_dtype : dtype_like, optional
        Target floating-point dtype (``np.float32`` or ``np.float64``) for
        the in-memory ``model_atlas`` passed to ``calc_scaling_and_chisq``.
        The Cython kernels natively accept both ``float32`` and ``float64``
        model arrays while accumulating in ``float64``. By default
        ``np.float64``. Pass ``None`` to keep on-disk ``float32``/``float64``
        dtypes unchanged (other floating dtypes are upcast to ``np.float64``).
    """

    def __init__(
        self,
        fit_instructions: dict,
        atlas_path: PathLike,
        out_path: PathLike,
        seed: int | None = 2744,
        overwrite: bool = False,
        atlas_dtype: DTypeLike | None = np.float64,
    ):
        if atlas_dtype is not None and np.dtype(atlas_dtype) not in (
            np.dtype(np.float32),
            np.dtype(np.float64),
        ):
            raise ValueError(
                f"Unsupported atlas_dtype {atlas_dtype!r}. "
                "Expected np.float32, np.float64, or None."
            )

        self.smm: SharedMemoryManager | None = None
        self._process_pool: multiprocessing.pool.Pool | None = None
        self.shm_model_atlas = None
        self.shm_param_samples = None
        self.shm_derived_atlas = None
        self.shared_model_atlas: NDArray[np.floating] | None = None
        self.shared_param_samples: NDArray[np.float64] | None = None
        self.shared_derived_atlas: NDArray[np.float64] | None = None
        self._local_spec_gen: BagpipesSpecGenerator | None = None

        self.run = "."
        self.fit_instructions = deepcopy(fit_instructions)
        self.n_posterior = 500
        self._atlas_dtype = atlas_dtype
        self.atlas_phot_units: str = "ergscma"

        self.seed = seed
        self.rng = np.random.default_rng(seed=seed)
        self.out_path = Path(out_path)

        self._process_fit_instructions()

        self.overwrite = overwrite
        self.full_catalogue = False
        self.photometry_exists = False

        # # If a posterior file already exists load it.
        if Path(atlas_path).exists():
            self._load_atlas(atlas_path)

    def __enter__(self) -> Self:
        """
        Enter the runtime context for the `AtlasFitter` instance.

        Returns
        -------
        Self
            The current `AtlasFitter` instance.
        """
        return self

    def _close_process_pool(self) -> None:
        """Close and join any active worker pool."""
        if getattr(self, "_process_pool", None) is not None:
            try:
                self._process_pool.close()
                self._process_pool.join()
            except Exception:
                pass
            finally:
                self._process_pool = None

    def __del__(self) -> None:
        """Ensure that the Pool and SharedMemoryManager are terminated correctly."""
        self._close_process_pool()

        if getattr(self, "smm", None) is not None:
            try:
                self.smm.shutdown()
            except Exception:
                pass
            finally:
                self.smm = None

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """
        Exit the runtime context and release background resources.

        Closes any active worker pool and shuts down the shared memory
        manager.

        Parameters
        ----------
        exc_type : type[BaseException] | None
            The exception class if an exception was raised within the
            context block, otherwise ``None``.
        exc_value : BaseException | None
            The exception instance if an exception was raised within the
            context block, otherwise ``None``.
        traceback : TracebackType | None
            The traceback object if an exception was raised within the
            context block, otherwise ``None``.
        """
        self.__del__()

    def close(self) -> None:
        """Release any active worker pool and shared memory resources."""
        self.__del__()

    def _ensure_shared_memory(self) -> None:
        """Move loaded atlas arrays into shared memory lazily for multi-process runs."""
        if self.shm_model_atlas is not None:
            return

        if self.smm is None:
            self.smm = SharedMemoryManager()
            self.smm.start()

        model_atlas = self.shared_model_atlas
        self.shm_model_atlas = self.smm.SharedMemory(size=model_atlas.nbytes)
        shm_atlas_view = np.ndarray(
            model_atlas.shape,
            dtype=model_atlas.dtype,
            buffer=self.shm_model_atlas.buf,
        )
        shm_atlas_view[:] = model_atlas
        self.shared_model_atlas = shm_atlas_view

        param_samples = self.shared_param_samples
        self.shm_param_samples = self.smm.SharedMemory(size=param_samples.nbytes)
        shm_params_view = np.ndarray(
            param_samples.shape,
            dtype=param_samples.dtype,
            buffer=self.shm_param_samples.buf,
        )
        shm_params_view[:] = param_samples
        self.shared_param_samples = shm_params_view

        if self.shared_derived_atlas is not None:
            derived_atlas = self.shared_derived_atlas
            self.shm_derived_atlas = self.smm.SharedMemory(size=derived_atlas.nbytes)
            shm_derived_view = np.ndarray(
                derived_atlas.shape,
                dtype=derived_atlas.dtype,
                buffer=self.shm_derived_atlas.buf,
            )
            shm_derived_view[:] = derived_atlas
            self.shared_derived_atlas = shm_derived_view

    def initialise_process_pool(
        self,
        cpu_count: int,
        worker_cfg: dict | None = None,
    ) -> None:
        """
        Initialise a pool of worker processes attached to shared atlas memory.

        Any existing pool on this instance is closed before creating a new one.

        Parameters
        ----------
        cpu_count : int
            The number of processes to create.
        worker_cfg : dict, optional
            Static catalogue-level configuration cached in each worker
            process. By default ``None``.
        """
        self._close_process_pool()
        self._ensure_shared_memory()

        derived_name = (
            self.shm_derived_atlas.name if self.shm_derived_atlas is not None else None
        )
        derived_shape = (
            self.shared_derived_atlas.shape
            if self.shared_derived_atlas is not None
            else None
        )

        self._process_pool = multiprocessing.Pool(
            processes=cpu_count,
            initializer=init_worker,
            initargs=(
                self.shm_param_samples.name,
                self.shared_param_samples.shape,
                self.shm_model_atlas.name,
                self.shared_model_atlas.shape,
                self.shared_model_atlas.dtype.str,
                derived_name,
                derived_shape,
                self.fit_instructions,
                self.model_kwargs,
                worker_cfg,
            ),
        )

    @property
    def process_pool(self) -> multiprocessing.pool.Pool | None:
        """The pool of workers for all multiprocessing (`~multiprocessing.Pool`, read-only)."""
        return self._process_pool

    @process_pool.setter
    def process_pool(self, value: None = None):  # numpydoc ignore=GL08
        raise AttributeError(
            "`self.process_pool` cannot be set directly. Initialise this "
            "attribute using `self.initialise_process_pool(cpu_count)` instead."
        )

    def _process_fit_instructions(self):
        """
        Load the fit instructions and populate the class attributes.

        Originally from `bagpipes.fitting.fitted_model`.
        """
        all_keys = []  # All keys in fit_instructions and subs
        all_vals = []  # All vals in fit_instructions and subs

        self.params = []  # Parameters to be fitted
        self.limits = []  # Limits for fitted parameter values
        self.pdfs = []  # Probability densities within lims
        self.hyper_params = []  # Hyperparameters of prior distributions
        self.mirror_pars = {}  # Params which mirror a fitted param

        # Flatten the input fit_instructions dictionary.
        for key, val in self.fit_instructions.items():
            if not isinstance(val, dict):
                all_keys.append(key)
                all_vals.append(val)
            else:
                for sub_key, sub_val in val.items():
                    all_keys.append(f"{key}:{sub_key}")
                    all_vals.append(sub_val)

        # Sort the resulting lists alphabetically by parameter name.
        indices = np.argsort(all_keys)
        all_vals = [all_vals[i] for i in indices]
        all_keys.sort()

        # Find parameters to be fitted and extract their priors.
        for i in range(len(all_vals)):
            # R_curve cannot be fitted and is either unset or must be a 2D numpy array
            if all_keys[i] != "R_curve":
                if isinstance(all_vals[i], tuple):
                    self.params.append(all_keys[i])
                    self.limits.append(all_vals[i])

                    # Prior probability densities between these limits.
                    prior_key = all_keys[i] + "_prior"
                    if prior_key in all_keys:
                        self.pdfs.append(all_vals[all_keys.index(prior_key)])

                    else:
                        self.pdfs.append("uniform")

                    # Any hyper-parameters of these prior distributions.
                    self.hyper_params.append({})
                    prefix = prior_key + "_"
                    for j in range(len(all_keys)):
                        if all_keys[j].startswith(prefix):
                            hyp_key = all_keys[j][len(prefix) :]
                            self.hyper_params[-1][hyp_key] = all_vals[j]

                # Find any parameters which mirror the value of a fit param.
                if all_vals[i] in all_keys:
                    self.mirror_pars[all_keys[i]] = all_vals[i]

                if all_vals[i] == "dirichlet":
                    n = all_vals[all_keys.index(all_keys[i][:-6])]
                    comp = all_keys[i].split(":")[0]
                    for k in range(1, n):
                        self.params.append(f"{comp}:dirichletr{k}")
                        self.pdfs.append("uniform")
                        self.limits.append((0.0, 1.0))
                        self.hyper_params.append({})

        # Find the dimensionality of the fit
        self.ndim = len(self.params)
        self._z_param_idx: int | None = (
            self.params.index("redshift") if "redshift" in self.params else None
        )
        self._massformed_idxs: tuple[int, ...] = tuple(
            i for i, name in enumerate(self.params) if "massformed" in name
        )

    def _load_atlas(self, atlas_path: PathLike) -> None:
        """
        Load the generated grid from an HDF5 file.

        Parameters
        ----------
        atlas_path : PathLike
            The path to the model grid.

        Raises
        ------
        ValueError
            If the fit instructions stored in the atlas file do not match
            ``self.fit_instructions``, or if the atlas's stored
            ``phot_units`` is not ``"ergscma"`` or ``"mujy"``.
        """
        with h5py.File(atlas_path, "r") as file:
            fit_info_str = file.attrs["fit_instructions"]
            fit_info = parse_fit_instructions(fit_info_str)
            if fit_info != self.fit_instructions:
                err_text = ""
                for k, v in fit_info.items():
                    if isinstance(v, dict):
                        for kk, vv in v.items():
                            if not vv == self.fit_instructions.get(k, {}).get(kk):
                                err_text += f"KEY: {kk}\t ATLAS: {vv}\t "
                                err_text += f"FIT_INSTR: {self.fit_instructions.get(k, {}).get(kk)}\n"
                    else:
                        if not v == self.fit_instructions.get(k):
                            err_text += f"KEY: {k}\t ATLAS: {v}\t "
                            err_text += f"FIT_INSTR: {self.fit_instructions.get(k)}\n"

                raise ValueError(f"Fit instructions do not match:\n{err_text}")

            self.model_kwargs = parse_fit_instructions(file.attrs["model_kwargs"])
            atlas_phot_units = self.model_kwargs.get("phot_units", "ergscma")
            if atlas_phot_units not in _VALID_PHOT_UNITS:
                raise ValueError(
                    f"Unsupported atlas phot_units {atlas_phot_units!r}. "
                    f"Expected one of {_VALID_PHOT_UNITS}."
                )
            self.atlas_phot_units = atlas_phot_units

            prefiltered = bool(file.attrs.get("prefiltered", False))
            presorted_z = bool(file.attrs.get("presorted_redshift", False))
            has_flag_col = bool(file.attrs.get("has_unphysical_flag", True))

            raw_atlas = file["model_atlas"][:]

            if not prefiltered:
                if has_flag_col:
                    physical_idx = np.flatnonzero(
                        (raw_atlas[:, -1] != 1.0)
                        & np.all(np.isfinite(raw_atlas), axis=-1)
                    )
                    model_atlas = np.ascontiguousarray(raw_atlas[physical_idx, :-1])
                else:
                    physical_idx = np.flatnonzero(
                        np.all(np.isfinite(raw_atlas), axis=-1)
                    )
                    model_atlas = np.ascontiguousarray(raw_atlas[physical_idx])
            else:
                physical_idx = None
                model_atlas = (
                    np.ascontiguousarray(raw_atlas[:, :-1])
                    if has_flag_col
                    else np.ascontiguousarray(raw_atlas)
                )

            del raw_atlas
            n_valid = model_atlas.shape[0]

            param_samples = np.empty((len(self.params), n_valid), dtype=float)
            for i, k in enumerate(self.params):
                # Read full contiguous 1D dataset into RAM before slicing (faster than HDF5 mask I/O)
                col = file[k][:]
                param_samples[i] = col if physical_idx is None else col[physical_idx]

            derived_atlas: NDArray[np.float64] | None = None
            if "derived" in file:
                derived_grp = file["derived"]
                if all(var in derived_grp for var in _SFH_DERIVED_VARS):
                    derived_atlas = np.empty(
                        (n_valid, len(_SFH_DERIVED_VARS)), dtype=float
                    )
                    for j, var in enumerate(_SFH_DERIVED_VARS):
                        col = derived_grp[var][:]
                        derived_atlas[:, j] = (
                            col if physical_idx is None else col[physical_idx]
                        )

        if not presorted_z and self._z_param_idx is not None:
            # Reuse already-loaded redshift row instead of re-reading HDF5
            z_order = np.argsort(param_samples[self._z_param_idx])
            model_atlas = np.ascontiguousarray(model_atlas[z_order])
            param_samples = np.ascontiguousarray(param_samples[:, z_order])
            if derived_atlas is not None:
                derived_atlas = np.ascontiguousarray(derived_atlas[z_order])

        if self._atlas_dtype is not None:
            target_dtype = np.dtype(self._atlas_dtype)
            if model_atlas.dtype != target_dtype:
                model_atlas = np.ascontiguousarray(model_atlas, dtype=target_dtype)
        elif model_atlas.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
            model_atlas = np.ascontiguousarray(model_atlas, dtype=np.float64)

        self.shared_model_atlas = model_atlas
        self.shared_param_samples = param_samples
        self.shared_derived_atlas = derived_atlas
        self.n_samples = model_atlas.shape[0]

    def _setup_vars(self):
        """Set up a list of variables to go in the output catalogue."""
        self.vars = self.params.copy()
        self.vars += list(_SFH_DERIVED_VARS)

        if self.full_catalogue:
            self.vars += ["UV_colour", "VJ_colour"]

    def _setup_colnames(self):
        """
        Set up the column names for the output catalogue.

        Returns
        -------
        list[str]
            The ordered list of column names for the output catalogue
            table.
        """

        cols = ["#ID"]
        for var in self.vars:
            cols += [var + "_16", var + "_50", var + "_84"]

        cols += ["input_redshift", "log_evidence", "log_evidence_err"]

        if self.full_catalogue and self.photometry_exists:
            cols += ["chisq_phot", "n_bands"]

        return cols

    def check_errs_dict(self, min_uncertainties: dict | None = None) -> None:
        """
        Initialise an optional additional uncertainty for the posterior.

        This aims to reduce discretisation effects where the n-dimensional
        parameter space is undersampled, and is equivalent to a
        convolution of the posterior distribution with a Gaussian
        distribution.

        Parameters
        ----------
        min_uncertainties : dict, optional
            A dictionary containing the (partial) names of the parameters
            as keys, and the standard deviation of the additional
            uncertainty. If ``None`` (default), the posterior samples will
            not be modified.
        """

        if min_uncertainties is None:
            self.add_errs = None
        else:
            self.add_errs = np.zeros((self.n_posterior, len(self.params)))
            for k, v in min_uncertainties.items():
                for i in [j for j, n in enumerate(self.params) if k in n]:
                    self.add_errs[:, i] = self.rng.normal(
                        loc=0.0, scale=v, size=self.n_posterior
                    )

    def fit_catalogue(
        self,
        IDs: list[str],
        load_data: Callable,
        spectrum_exists: bool = False,
        photometry_exists: bool = True,
        make_plots: bool = False,
        cat_filt_list: ArrayLike | None = None,
        vary_filt_list: bool = False,
        redshifts: ArrayLike | None = None,
        redshift_range: float = 0.01,
        run: str = ".",
        analysis_function: Callable | None = None,
        n_posterior: int = 500,
        full_catalogue: bool = False,
        load_indices: Callable | str | None = None,
        index_list: list | None = None,
        parallel: int = 0,
        min_uncertainties: dict | None = None,
        phot_units: str = "mujy",
    ):
        """
        Fit a catalogue of sources using the model grid.

        Parameters
        ----------
        IDs : list of str
            A list of unique identifiers for the objects in the catalogue.
        load_data : callable
            A function which takes ``ID`` as an argument and returns the
            model spectrum and photometry. Spectrum should come first and
            be an array with a column of wavelengths in Angstroms, a column
            of fluxes in erg/s/cm^2/A and a column of flux errors in the
            same units. Photometry should come second and be an array with
            a column of fluxes in ``phot_units`` (microjanskys by default)
            and a column of flux errors in the same units.
        spectrum_exists : bool, optional
            If the objects do not have spectroscopic data, set this to
            ``False``. In this case, ``load_data()`` should only return
            photometry. By default ``False``.
        photometry_exists : bool, optional
            If the objects do not have photometric data, set this to
            ``False``. In this case, ``load_data()`` should only return a
            spectrum. By default ``True``.
        make_plots : bool, optional
            Whether to make output plots for each object. By default
            ``False``.
        cat_filt_list : array_like, optional
            The ``filt_list``, or a list of ``filt_list`` for the
            catalogue. By default ``None``.
        vary_filt_list : bool, optional
            If ``True``, each object has a different filter list, as
            described in ``cat_filt_list``, which must have
            ``len(cat_filt_list) == len(IDs)``. By default ``False``.
        redshifts : array_like of float, optional
            A list of values of redshift for each object to be fixed to.
            By default ``None``.
        redshift_range : float, optional
            If this is set, the redshift for each object will be assigned
            a uniform prior centred on the value in ``redshifts``, within
            the range
            :math:`{\\pm 0.5\\times z_{\\rm{range}}}`. By default, this is
            set to 0.01.
        run : str, optional
            The subfolder into which outputs will be saved, useful e.g.
            for fitting more than one model configuration to the same
            data. Note that the posterior outputs are already saved into a
            subfolder following the `bagpipes` convention of
            ``{out_path} / pipes``. By default ``"."``.
        analysis_function : callable, optional
            A function to be run on each completed fit. This function must
            take the fit object as its only argument. By default ``None``.
        n_posterior : int, optional
            How many equally weighted samples should be generated from the
            posterior once fitting is complete. By default 500.
        full_catalogue : bool, optional
            This adds minimum :math:`{\\chi^2}` values and rest-frame UVJ
            magnitudes to the output catalogue. However, as this requires
            the model spectrum to be calculated, it can significantly
            increase the time taken. By default ``False``.
        load_indices : callable or str, optional
            Load spectral index information for the galaxy. This can
            either be a function which takes the galaxy ``ID`` and returns
            index values in the same order as they are defined in
            ``index_list``, or the str ``"from_spectrum"``, in which case
            the code will measure the indices from the observed spectrum
            for the galaxy. By default ``None``.
        index_list : list of dict, optional
            A list of dicts containing definitions for spectral indices.
            By default ``None``.
        parallel : int, optional
            The number of processes to use when fitting the catalogue.
            By default this is 0, and the code will run on a single
            process. If set to an integer less than 0, this will run on
            the number of cores returned by `multiprocessing.cpu_count`.
        min_uncertainties : dict, optional
            A dictionary containing the (partial) names of the parameters
            as keys, and the standard deviation of the additional
            uncertainty. If ``None`` (default), the posterior samples will
            not be modified (see ``default_min_errs`` for suggested values).
        phot_units : str, optional
            Units of the observed photometry returned by ``load_data``
            (``"mujy"`` or ``"ergscma"``). By default ``"mujy"``.

        Raises
        ------
        ValueError
            If ``phot_units`` is not ``"ergscma"`` or ``"mujy"``.
        """
        if phot_units not in _VALID_PHOT_UNITS:
            raise ValueError(
                f"Unsupported phot_units {phot_units!r}. "
                f"Expected one of {_VALID_PHOT_UNITS}."
            )
        self.IDs = np.array(IDs).astype(str)
        self.load_data = load_data
        self.spectrum_exists = spectrum_exists
        self.photometry_exists = photometry_exists
        if vary_filt_list:
            assert len(cat_filt_list) == len(
                self.IDs
            ), "A variable filter list must have the same number of elements as the list of IDs."
        self.redshifts = redshifts
        self.redshift_range = redshift_range
        self.run = run
        self.analysis_function = analysis_function
        self.n_posterior = n_posterior
        self.full_catalogue = full_catalogue
        self.load_indices = load_indices
        self.index_list = index_list

        self.n_objects = len(self.IDs)
        self.done = np.zeros(self.IDs.shape[0], dtype=bool)
        self.cat = None
        self.vars = None

        posterior_parent_path = self.out_path / "pipes" / "posterior" / self.run
        posterior_parent_path.mkdir(exist_ok=True, parents=True)
        if self.overwrite:
            for file in posterior_parent_path.iterdir():
                file.unlink()

        self._setup_vars()
        col_names = self._setup_colnames()

        self.check_errs_dict(min_uncertainties)

        if parallel < 0:
            n_proc = cpu_count()
        elif parallel == 0:
            n_proc = 1
        else:
            n_proc = parallel

        print(
            f"Fitting {self.n_objects} objects using {n_proc} process"
            f"{'es' if n_proc > 1 else ''}."
        )

        # Pre-stringify fit_instructions once instead of once per object
        np.set_printoptions(threshold=10**7)
        fit_instructions_str = str(self.fit_instructions)
        np.set_printoptions(threshold=10**4)

        # Precompute filter effective wavelengths once to avoid per-object filter I/O
        eff_wavs: NDArray[np.float64] | None = None
        if (
            photometry_exists
            and not spectrum_exists
            and load_indices is None
            and not vary_filt_list
            and cat_filt_list is not None
        ):
            eff_wavs = np.asarray(
                filters.filter_set(cat_filt_list).eff_wavs, dtype=float
            )

        z_iter = (
            self.redshifts
            if hasattr(self.redshifts, "__iter__")
            else repeat(self.redshifts if self.redshifts is not None else None)
        )

        # Fast in-process path when n_proc == 1 (no Pool or SharedMemory overhead)
        if n_proc == 1:
            need_full_sed = self.full_catalogue or any(
                v in ("UV_colour", "VJ_colour") for v in self.vars
            )
            local_spec_gen: BagpipesSpecGenerator | None = None
            if (
                self.shared_derived_atlas is None or need_full_sed
            ) and not vary_filt_list:
                if self._local_spec_gen is None:
                    self._local_spec_gen = BagpipesSpecGenerator(
                        fit_instructions=self.fit_instructions, **self.model_kwargs
                    )
                local_spec_gen = self._local_spec_gen

            filt_iter = cat_filt_list if vary_filt_list else repeat(cat_filt_list)
            fit_data = [
                fit_object(
                    ID=obj_id,
                    filt_list=fl,
                    z=z_val,
                    load_data=self.load_data,
                    posterior_parent_path=posterior_parent_path,
                    out_path=self.out_path,
                    spectrum_exists=self.spectrum_exists,
                    photometry_exists=self.photometry_exists,
                    load_indices=self.load_indices,
                    index_list=self.index_list,
                    redshift_range=self.redshift_range,
                    fit_instructions=self.fit_instructions,
                    run=self.run,
                    n_posterior=self.n_posterior,
                    full_catalogue=self.full_catalogue,
                    vars=self.vars,
                    rng_seed=self.seed,
                    params=self.params,
                    vary_filt_list=vary_filt_list,
                    fit_instructions_str=fit_instructions_str,
                    eff_wavs=eff_wavs,
                    z_param_idx=self._z_param_idx,
                    massformed_idxs=self._massformed_idxs,
                    model_atlas=self.shared_model_atlas,
                    param_samples=self.shared_param_samples,
                    derived_atlas=self.shared_derived_atlas,
                    spec_gen=local_spec_gen,
                    phot_units=phot_units,
                    atlas_phot_units=self.atlas_phot_units,
                )
                for obj_id, fl, z_val in tqdm(
                    zip(self.IDs, filt_iter, z_iter), total=self.n_objects
                )
            ]
        else:
            worker_cfg = {
                "load_data": self.load_data,
                "posterior_parent_path": posterior_parent_path,
                "out_path": self.out_path,
                "spectrum_exists": self.spectrum_exists,
                "photometry_exists": self.photometry_exists,
                "load_indices": self.load_indices,
                "index_list": self.index_list,
                "redshift_range": self.redshift_range,
                "fit_instructions": self.fit_instructions,
                "fit_instructions_str": fit_instructions_str,
                "model_kwargs": self.model_kwargs,
                "run": self.run,
                "n_posterior": self.n_posterior,
                "full_catalogue": self.full_catalogue,
                "vars": self.vars,
                "rng_seed": self.seed,
                "params": self.params,
                "vary_filt_list": vary_filt_list,
                "cat_filt_list": None if vary_filt_list else cat_filt_list,
                "eff_wavs": eff_wavs,
                "z_param_idx": self._z_param_idx,
                "massformed_idxs": self._massformed_idxs,
                "phot_units": phot_units,
                "atlas_phot_units": self.atlas_phot_units,
            }

            self.initialise_process_pool(n_proc, worker_cfg=worker_cfg)

            tasks = zip(
                self.IDs,
                cat_filt_list if vary_filt_list else repeat(None),
                z_iter,
            )
            chunksize = max(1, min(32, self.n_objects // (n_proc * 8) or 1))
            fit_data = list(
                tqdm(
                    self.process_pool.imap(
                        _fit_object_task, tasks, chunksize=chunksize
                    ),
                    total=self.n_objects,
                )
            )

        self.cat = Table(names=col_names, data=fit_data)
        self.cat.write(self.out_path / f"{self.run}.fits", overwrite=self.overwrite)
