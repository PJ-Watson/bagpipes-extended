"""
A module for fitting objects using a grid search sampling of bagpipes.

Parts of the documentation here are copied from
`ACCarnall/bagpipes <https://github.com/ACCarnall/bagpipes>`__, for
clarity, and any use of this module should cite
`Carnall+18 <https://ui.adsabs.harvard.edu/abs/2018MNRAS.480.4379C>`__.
"""

import ast
import atexit
import multiprocessing
import os
import warnings
import zlib
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from itertools import repeat
from multiprocessing import cpu_count, shared_memory
from multiprocessing.managers import SharedMemoryManager
from os import PathLike
from pathlib import Path
from types import TracebackType
from typing import Any, Callable, Self

import bagpipes
import h5py
import numpy as np
from astropy.table import Table
from bagpipes import filters
from bagpipes.utils import parse_fit_instructions
from numpy.typing import ArrayLike, DTypeLike, NDArray
from scipy.special import erf, erfcx
from scipy.stats import expon
from scipy.stats import t as student_t
from tqdm import tqdm

from bagpipes_extended._utils import (
    _ALL_SFH_DERIVED_SET,
    _ALL_SFH_DERIVED_VARS,
    _EXTRA_SFH_DERIVED_VARS,
    _FLUX_LINEAR_SCALED_VARS,
    _MASS_LOG_SCALED_VARS,
    _SFH_DERIVED_VARS,
    _VALID_PHOT_UNITS,
    _get_smm_context,
    _process_fit_instructions,
)
from bagpipes_extended.c_utils import calc_linear_stats, calc_scaling_and_chisq
from bagpipes_extended.sfh import register_contvz, register_derived_quantities
from bagpipes_extended.specgen import (
    BagpipesSpecGenerator,
    ExtendedModelGalaxy,
    ExtendedSFH,
)

__all__ = ["AtlasFitter", "inspect_atlas"]

_EXTRA_SFH_DERIVED_SET = frozenset(_EXTRA_SFH_DERIVED_VARS)


def _parse_line_list_attr(raw_attr: Any) -> tuple[str, ...]:
    """
    Parse the HDF5 ``line_list`` attribute into a tuple of line names.

    Parameters
    ----------
    raw_attr : str or bytes
        Serialised Python sequence stored in the atlas ``line_list``
        attribute.

    Returns
    -------
    tuple of str
        Ordered Cloudy emission-line names.

    Raises
    ------
    ValueError
        If the parsed attribute is not a list or tuple.
    """
    if isinstance(raw_attr, bytes):
        raw_attr = raw_attr.decode("utf-8")
    parsed = ast.literal_eval(raw_attr)
    if not isinstance(parsed, (list, tuple)):
        raise ValueError("Atlas `line_list` attribute must be a list or tuple.")
    return tuple(str(x) for x in parsed)


def _coerce_atlas_dtype(
    arr: NDArray[np.floating], target_dtype: np.dtype | None
) -> NDArray[np.floating]:
    """
    Ensure an atlas array is C-contiguous with a supported floating dtype.

    Parameters
    ----------
    arr : ndarray of float
        Input atlas array loaded from HDF5.
    target_dtype : numpy.dtype or None
        Requested target dtype, or ``None`` to preserve ``float32`` /
        ``float64`` and upcast other dtypes to ``float64``.

    Returns
    -------
    ndarray of float
        C-contiguous array with the resolved floating dtype.
    """
    if target_dtype is not None:
        if arr.dtype != target_dtype:
            return np.ascontiguousarray(arr, dtype=target_dtype)
        return arr
    if arr.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        return np.ascontiguousarray(arr, dtype=np.float64)
    return arr


def _solve_joint_scaling_and_chisq(
    atlas_slice: NDArray[np.floating],
    obs_flux: NDArray[np.float64],
    obs_inv_var: NDArray[np.float64],
    line_models: NDArray[np.float64],
    line_obs_flux: NDArray[np.float64],
    inv_sigma_sq_lines: NDArray[np.float64],
    a_lo: float,
    a_hi: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """
    Compute bounded optimal scaling and joint chi2 for photometry and lines.

    Parameters
    ----------
    atlas_slice : ndarray of float, shape (n_slice, n_bands)
        Photometry model slice.
    obs_flux : ndarray of float64, shape (n_bands,)
        Observed photometric fluxes.
    obs_inv_var : ndarray of float64, shape (n_bands,)
        Inverse variance weights for photometry.
    line_models : ndarray of float64, shape (n_slice, n_obs_lines)
        Model emission-line fluxes.
    line_obs_flux : ndarray of float64, shape (n_obs_lines,)
        Observed emission-line fluxes.
    inv_sigma_sq_lines : ndarray of float64, shape (n_obs_lines,)
        Inverse variance weights for emission lines.
    a_lo : float
        Lower bound on the allowed scaling factor.
    a_hi : float
        Upper bound on the allowed scaling factor.

    Returns
    -------
    a_star : ndarray of float64, shape (n_slice,)
        Unconstrained non-negative optimal scaling factor (``0.0`` when
        inactive).
    chisq_eff : ndarray of float64, shape (n_slice,)
        Joint chi-squared evaluated at the clamped scaling factor.
    denom : ndarray of float64, shape (n_slice,)
        Combined weighted model norm across photometry and emission lines.
    """
    num_p, denom_p, obs_norm_p = calc_linear_stats(atlas_slice, obs_flux, obs_inv_var)
    num_l, denom_l, obs_norm_l = calc_linear_stats(
        line_models, line_obs_flux, inv_sigma_sq_lines
    )
    num_tot = num_p + num_l
    denom = denom_p + denom_l
    obs_norm_tot = obs_norm_p + obs_norm_l

    n_slice = int(atlas_slice.shape[0])
    a_star = np.zeros(n_slice, dtype=np.float64)
    chisq_eff = np.full(n_slice, obs_norm_tot, dtype=np.float64)
    active_mask = (num_tot > 0.0) & (denom > 0.0)
    if np.any(active_mask):
        a_val = num_tot[active_mask] / denom[active_mask]
        a_star[active_mask] = a_val
        chi2_val = np.maximum(obs_norm_tot - a_val * num_tot[active_mask], 0.0)
        a_c = np.clip(a_val, a_lo, a_hi)
        d_a = a_c - a_val
        chisq_eff[active_mask] = chi2_val + denom[active_mask] * (d_a * d_a)
    return a_star, chisq_eff, denom


def _sample_scaled_chisq(
    models: NDArray[np.floating],
    obs: NDArray[np.float64],
    inv_var: NDArray[np.float64],
    scaling: NDArray[np.float64],
) -> NDArray[np.float64]:
    """
    Evaluate weighted chi-squared for scaled model rows in float64.

    Parameters
    ----------
    models : ndarray of float, shape (n_posterior, n_obs)
        Selected model rows.
    obs : ndarray of float64, shape (n_obs,)
        Observed values.
    inv_var : ndarray of float64, shape (n_obs,)
        Inverse variance weights.
    scaling : ndarray of float64, shape (n_posterior,)
        Per-sample multiplicative scaling factors.

    Returns
    -------
    ndarray of float64, shape (n_posterior,)
        Per-sample chi-squared values.
    """
    scaled = models.astype(np.float64, copy=False) * scaling[:, np.newaxis]
    return np.sum(
        (scaled - obs[np.newaxis, :]) ** 2 * inv_var[np.newaxis, :],
        axis=1,
    )


def inspect_atlas(atlas_path: PathLike) -> dict[str, Any]:
    """
    Read metadata and schema summary from an HDF5 model atlas.

    Inspects HDF5 attributes, dataset shapes/dtypes, and the 1D
    ``"redshift"`` bounds without loading ``model_atlas`` into memory.

    Parameters
    ----------
    atlas_path : PathLike
        Path to the HDF5 model atlas file produced by `AtlasGenerator`.

    Returns
    -------
    dict of {str: Any}
        Summary dictionary containing ``"path"``, ``"n_samples"``,
        ``"n_bands"``, ``"atlas_dtype"``, ``"atlas_nbytes"``,
        ``"fit_instructions"``, ``"model_kwargs"``, ``"phot_units"``,
        ``"filt_list"``, ``"params"``, ``"sampled_params"``,
        ``"massformed_factored"``, ``"massformed_ref"``,
        ``"massformed_param"``, ``"n_generated"``, ``"n_physical"``,
        ``"physical_fraction"``, ``"z_range"``, ``"has_derived"``,
        ``"has_extra_derived"``, ``"derived_vars"``, ``"has_lines"``,
        ``"line_list"``, and ``"n_lines"``.

    Raises
    ------
    FileNotFoundError
        If ``atlas_path`` does not exist.
    IsADirectoryError
        If ``atlas_path`` points to a directory rather than an HDF5 file.
    """
    atlas_file = Path(atlas_path)
    if not atlas_file.exists():
        raise FileNotFoundError(f"Atlas file not found: {atlas_file}")
    if atlas_file.is_dir():
        raise IsADirectoryError(
            f"Expected an HDF5 atlas file, got directory: {atlas_file}"
        )

    with h5py.File(atlas_file, "r") as h5f:
        fit_instructions = parse_fit_instructions(h5f.attrs["fit_instructions"])
        model_kwargs = parse_fit_instructions(h5f.attrs["model_kwargs"])
        params, _, _, _, _ = _process_fit_instructions(fit_instructions)

        model_ds = h5f["model_atlas"]
        n_samples = int(model_ds.shape[0])
        n_bands = int(model_ds.shape[1])
        atlas_dtype = model_ds.dtype
        atlas_nbytes = int(model_ds.size * model_ds.dtype.itemsize)

        raw_filt_list = model_kwargs.get("filt_list")
        filt_list = (
            tuple(str(f) for f in raw_filt_list) if raw_filt_list is not None else None
        )
        phot_units = model_kwargs.get("phot_units", "ergscma")

        massformed_factored = bool(h5f.attrs.get("massformed_factored", False))
        massformed_ref = (
            float(h5f.attrs["massformed_ref"])
            if massformed_factored and "massformed_ref" in h5f.attrs
            else None
        )
        massformed_param = (
            str(h5f.attrs["massformed_param"])
            if "massformed_param" in h5f.attrs
            else None
        )
        n_generated = (
            int(h5f.attrs["n_generated"]) if "n_generated" in h5f.attrs else None
        )
        n_physical = (
            int(h5f.attrs["n_physical"]) if "n_physical" in h5f.attrs else n_samples
        )
        physical_fraction = (
            float(h5f.attrs["physical_fraction"])
            if "physical_fraction" in h5f.attrs
            else None
        )

        ordered_sampled = [p for p in params if p in h5f]
        extra_sampled = [
            k
            for k in h5f.keys()
            if k not in ("model_atlas", "derived") and k not in ordered_sampled
        ]
        sampled_params = tuple(ordered_sampled + extra_sampled)

        if "redshift" in h5f and h5f["redshift"].shape[0] > 0:
            z_vals = h5f["redshift"][:]
            z_range: tuple[float, float] | None = (
                float(np.min(z_vals)),
                float(np.max(z_vals)),
            )
        else:
            z_range = None

        derived_vars = tuple(h5f["derived"].keys()) if "derived" in h5f else ()
        has_derived = all(v in derived_vars for v in _SFH_DERIVED_VARS)
        has_extra_derived = all(v in derived_vars for v in _EXTRA_SFH_DERIVED_VARS)

        if "line_atlas" in h5f and "line_list" in h5f.attrs:
            line_list: tuple[str, ...] | None = _parse_line_list_attr(
                h5f.attrs["line_list"]
            )
            n_lines = int(h5f["line_atlas"].shape[1])
            has_lines = True
        else:
            line_list = None
            n_lines = 0
            has_lines = False

    return {
        "path": atlas_file,
        "n_samples": n_samples,
        "n_bands": n_bands,
        "atlas_dtype": atlas_dtype,
        "atlas_nbytes": atlas_nbytes,
        "fit_instructions": fit_instructions,
        "model_kwargs": model_kwargs,
        "phot_units": phot_units,
        "filt_list": filt_list,
        "params": tuple(params),
        "sampled_params": sampled_params,
        "massformed_factored": massformed_factored,
        "massformed_ref": massformed_ref,
        "massformed_param": massformed_param,
        "n_generated": n_generated,
        "n_physical": n_physical,
        "physical_fraction": physical_fraction,
        "z_range": z_range,
        "has_derived": has_derived,
        "has_extra_derived": has_extra_derived,
        "derived_vars": derived_vars,
        "has_lines": has_lines,
        "line_list": line_list,
        "n_lines": n_lines,
    }


# Worker-process globals initialised by init_worker()
shm_param_samples = None
shared_param_samples: NDArray[np.float64] | None = None
shm_model_atlas = None
shared_model_atlas: NDArray[np.floating] | None = None
shm_derived_atlas = None
shared_derived_atlas: NDArray[np.float64] | None = None
shm_line_atlas = None
shared_line_atlas: NDArray[np.floating] | None = None
worker_spec_gen: BagpipesSpecGenerator | None = None
_worker_cfg: dict = {}
_threadpool_limiter = None


@dataclass(frozen=True)
class _AtlasConfig:
    """
    Immutable atlas metadata shared across `fit_single` and `fit_object`.

    Parameters
    ----------
    params : tuple of str
        Full ordered list of free parameter names matching `bagpipes`.
    sampled_params : tuple of str
        Names of parameters stored as rows in ``shared_param_samples``.
    z_sampled_idx : int or None
        Row index of ``"redshift"`` inside ``sampled_params``, or ``None``
        if redshift is fixed.
    massformed_idx : int or None
        Column index of the factored ``massformed`` parameter in
        ``params``, or ``None`` when ``scale_models=False``.
    massformed_ref : float or None
        Reference ``log10`` mass used during atlas generation when
        ``scale_models=True``.
    massformed_limits : tuple of float or None
        Prior bounds ``(lo, hi)`` on the factored ``massformed`` parameter.
    massformed_pdf : str
        Prior PDF name for the factored ``massformed`` parameter.
    massformed_hyper_params : dict
        Prior hyperparameters for the factored ``massformed`` parameter.
    scale_models : bool
        If ``True``, analytically scale and Laplace-marginalise over the
        single factored ``massformed`` parameter. If ``False``, evaluate
        unscaled chi-squared values.
    physical_fraction : float
        Fraction of prior-drawn models retained after filtering unphysical
        SFHs (used to correct the Monte Carlo marginal log-evidence).
    atlas_phot_units : str
        Photometry units stored in ``model_atlas`` (``"ergscma"`` or
        ``"mujy"``).
    atlas_line_list : tuple of str or None
        Ordered Cloudy emission-line names stored in ``line_atlas``, or
        ``None`` when no line atlas is present.
    derived_vars : tuple of str
        Ordered names of SFH derived quantities stored as columns in
        ``derived_atlas``. By default the 9 standard `bagpipes` quantities.
    """

    params: tuple[str, ...]
    sampled_params: tuple[str, ...]
    z_sampled_idx: int | None = None
    massformed_idx: int | None = None
    massformed_ref: float | None = None
    massformed_limits: tuple[float, float] | None = None
    massformed_pdf: str = "uniform"
    massformed_hyper_params: dict | None = None
    scale_models: bool = False
    physical_fraction: float = 1.0
    atlas_phot_units: str = "ergscma"
    atlas_line_list: tuple[str, ...] | None = None
    derived_vars: tuple[str, ...] = _SFH_DERIVED_VARS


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


def _normalise_filt_path(path: PathLike | str) -> str:
    """
    Normalise a filter curve path for reliable matching.

    Parameters
    ----------
    path : str or os.PathLike
        Path to a filter curve file.

    Returns
    -------
    str
        Resolved absolute path when the file exists on disk, otherwise a
        normalised path string.

    Raises
    ------
    ValueError
        If ``path`` is not a ``str`` or ``os.PathLike`` object.
    """
    if not isinstance(path, (str, PathLike)):
        raise ValueError(
            f"Expected filter path to be a str or PathLike, got {type(path).__name__}."
        )
    p = Path(path)
    if p.exists():
        return str(p.resolve())
    return os.path.normpath(str(p))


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


_LN10 = float(np.log(10.0))
_SQRT2 = float(np.sqrt(2.0))
_SQRT_PI_OVER_2 = float(np.sqrt(0.5 * np.pi))
_SQRT_2_PI = float(np.sqrt(2.0 * np.pi))


def _log_prior_pdf(
    x: NDArray[np.floating],
    pdf_name: str,
    limits: tuple[float, float],
    hyper_params: dict | None = None,
) -> NDArray[np.float64]:
    """
    Evaluate the normalised log-prior probability density as in `bagpipes`.

    Parameters
    ----------
    x : ndarray of float
        Parameter values at which to evaluate the log-prior density.
    pdf_name : str
        Prior distribution name as used in `bagpipes.fitting.prior`.
    limits : tuple of float
        Lower and upper truncation bounds ``(lo, hi)``.
    hyper_params : dict, optional
        Prior distribution hyperparameters. By default ``None``.

    Returns
    -------
    ndarray of float64
        Normalised log-prior densities with the same shape as ``x``.
        Values outside ``[lo, hi]`` are assigned ``-np.inf``.
    """
    lo, hi = float(limits[0]), float(limits[1])
    x_arr = np.asarray(x, dtype=np.float64)
    out = np.full(x_arr.shape, -np.inf, dtype=np.float64)
    if hi <= lo:
        return out

    in_bounds = (x_arr >= lo) & (x_arr <= hi)
    if not np.any(in_bounds):
        return out

    xv = x_arr[in_bounds]
    hp = hyper_params or {}
    name = pdf_name.lower()

    if name == "uniform":
        val = np.full(xv.shape, -np.log(hi - lo), dtype=np.float64)
    elif name == "gaussian":
        mu = float(hp["mu"])
        sigma = float(hp["sigma"])
        z_norm = 0.5 * (
            erf((hi - mu) / (_SQRT2 * sigma)) - erf((lo - mu) / (_SQRT2 * sigma))
        )
        if z_norm <= 0.0:
            val = np.full(xv.shape, -np.inf, dtype=np.float64)
        else:
            val = -0.5 * ((xv - mu) / sigma) ** 2 - np.log(sigma * _SQRT_2_PI * z_norm)
    elif name in ("log_10", "log_e"):
        val = -np.log(xv) - np.log(np.log(hi / lo))
    elif name == "pow_10":
        val = xv * _LN10 + np.log(_LN10) - np.log(10.0**hi - 10.0**lo)
    elif name == "recip":
        val = -2.0 * np.log(xv) - np.log(1.0 / lo - 1.0 / hi)
    elif name == "recipsq":
        val = np.log(2.0) - 3.0 * np.log(xv) - np.log(1.0 / (lo * lo) - 1.0 / (hi * hi))
    elif name == "exponential":
        scale = float(hp["scale"])
        z_norm = expon.cdf(hi, scale=scale) - expon.cdf(lo, scale=scale)
        val = expon.logpdf(xv, scale=scale) - np.log(z_norm)
    elif name == "student_t":
        df = float(hp.get("df", 2.0))
        loc = float(hp.get("loc", 0.0))
        scale = float(hp.get("scale", 0.3))
        z_norm = student_t.cdf(hi, df=df, loc=loc, scale=scale) - student_t.cdf(
            lo, df=df, loc=loc, scale=scale
        )
        val = student_t.logpdf(xv, df=df, loc=loc, scale=scale) - np.log(z_norm)
    else:
        raise ValueError(f"Unsupported prior pdf {pdf_name!r}.")

    out[in_bounds] = val
    return out


def _trunc_gauss_rel_integral(
    a_star: NDArray[np.float64],
    a_lo: NDArray[np.float64],
    a_hi: NDArray[np.float64],
    sigma_a: NDArray[np.float64],
) -> NDArray[np.float64]:
    """
    Compute the truncated-Gaussian integral relative to its clamped peak.

    Evaluates ``exp(0.5 * ((a_c - a_star) / sigma_a)**2) *
    integral_{a_lo}^{a_hi} exp(-0.5 * ((a - a_star) / sigma_a)**2) da``
    where ``a_c = clip(a_star, a_lo, a_hi)``, avoiding overflow and
    cancellation across interior and far-tail regimes.

    Parameters
    ----------
    a_star : ndarray of float64, shape (n,)
        Unconstrained optimal scaling factors.
    a_lo : ndarray of float64, shape (n,)
        Lower allowed scaling bounds.
    a_hi : ndarray of float64, shape (n,)
        Upper allowed scaling bounds.
    sigma_a : ndarray of float64, shape (n,)
        Standard deviation of the Gaussian likelihood in scaling space
        (``1 / sqrt(denom)``).

    Returns
    -------
    ndarray of float64, shape (n,)
        Stabilised integral values.
    """
    inv_sqrt2_sig = 1.0 / (_SQRT2 * sigma_a)
    u_lo = (a_lo - a_star) * inv_sqrt2_sig
    u_hi = (a_hi - a_star) * inv_sqrt2_sig
    pref = _SQRT_PI_OVER_2 * sigma_a

    out = np.zeros(a_star.shape, dtype=np.float64)

    interior = (u_lo <= 0.0) & (u_hi >= 0.0)
    if np.any(interior):
        out[interior] = pref[interior] * (erf(u_hi[interior]) - erf(u_lo[interior]))

    right = u_lo > 0.0
    if np.any(right):
        ul = u_lo[right]
        uh = u_hi[right]
        diff_sq = np.minimum(0.0, ul * ul - uh * uh)
        out[right] = pref[right] * (erfcx(ul) - np.exp(diff_sq) * erfcx(uh))

    left = u_hi < 0.0
    if np.any(left):
        vl = -u_hi[left]
        vh = -u_lo[left]
        diff_sq = np.minimum(0.0, vl * vl - vh * vh)
        out[left] = pref[left] * (erfcx(vl) - np.exp(diff_sq) * erfcx(vh))

    return out


def _sample_conditional_log_scaling(
    rng: np.random.Generator,
    a_star: NDArray[np.float64],
    denom: NDArray[np.float64],
    m_ref: float,
    dm_lo: float,
    dm_hi: float,
    pdf: str,
    limits: tuple[float, float],
    hyper_params: dict | None,
    n_grid: int = 65,
) -> NDArray[np.float64]:
    """
    Draw exact 1D conditional ``log10`` scaling samples for some templates.

    Evaluates
    ``log p(dm) = log pi(m_ref + dm) - 0.5 * D * (10**dm - a_star)**2``
    on a local vectorised grid clipped to ``[dm_lo, dm_hi]`` and samples
    via inverse-CDF interpolation.

    Parameters
    ----------
    rng : numpy.random.Generator
        Random number generator used to draw uniform quantiles.
    a_star : ndarray of float64, shape (n,)
        Unconstrained optimal scaling factors for each selected template.
    denom : ndarray of float64, shape (n,)
        Weighted model norms ``sum_j m_ij**2 / sigma_j**2``.
    m_ref : float
        Reference ``log10`` mass used when generating the atlas.
    dm_lo : float
        Lower allowed ``log10`` scaling shift (``limits[0] - m_ref``).
    dm_hi : float
        Upper allowed ``log10`` scaling shift (``limits[1] - m_ref``).
    pdf : str
        Prior PDF name for ``massformed``.
    limits : tuple of float
        Prior bounds ``(lo, hi)`` for ``massformed``.
    hyper_params : dict or None
        Prior hyperparameter dict for ``massformed``.
    n_grid : int, optional
        Number of grid points per template for numerical inverse-CDF
        sampling. By default 65.

    Returns
    -------
    ndarray of float64, shape (n,)
        Sampled ``log10`` scaling shifts lying within ``[dm_lo, dm_hi]``.
    """
    dm_c = np.clip(np.log10(a_star), dm_lo, dm_hi)
    if dm_hi <= dm_lo:
        return dm_c

    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        sigma_m = 1.0 / (np.power(10.0, dm_c) * _LN10 * np.sqrt(denom))
    half_width = np.where(np.isfinite(sigma_m), 6.0 * sigma_m, dm_hi - dm_lo)
    g_lo = np.maximum(dm_lo, dm_c - half_width)
    g_hi = np.minimum(dm_hi, dm_c + half_width)

    t_frac = np.linspace(0.0, 1.0, n_grid, dtype=np.float64)[np.newaxis, :]
    grid = g_lo[:, np.newaxis] + (g_hi - g_lo)[:, np.newaxis] * t_frac

    a_grid = np.power(10.0, grid)
    log_p = -0.5 * denom[:, np.newaxis] * (a_grid - a_star[:, np.newaxis]) ** 2
    log_p += _log_prior_pdf(m_ref + grid, pdf, limits, hyper_params)

    row_max = np.max(log_p, axis=1, keepdims=True)
    finite_max = np.isfinite(row_max[:, 0])
    if not np.any(finite_max):
        return dm_c

    p = np.zeros_like(log_p)
    p[finite_max] = np.exp(log_p[finite_max] - row_max[finite_max])
    areas = 0.5 * (p[:, :-1] + p[:, 1:]) * np.diff(grid, axis=1)
    cdf = np.empty_like(grid)
    cdf[:, 0] = 0.0
    np.cumsum(areas, axis=1, out=cdf[:, 1:])

    totals = cdf[:, -1]
    u = rng.random(a_star.shape[0])
    sampled = dm_c.copy()
    for r in np.flatnonzero(totals > 0.0):
        sampled[r] = np.interp(u[r], cdf[r] / totals[r], grid[r])

    return np.clip(sampled, dm_lo, dm_hi)


def _compute_evidence_and_weights(
    log_w: NDArray[np.float64],
    k_phot: float,
    chisq_min: float,
    n_slice: int,
    physical_fraction: float,
) -> tuple[NDArray[np.bool_], NDArray[np.float64], float, float, float, float]:
    """
    Compute stabilised importance weights, ``n_eff``, and log-evidence.

    Parameters
    ----------
    log_w : ndarray of float64
        Unnormalised log-weights relative to ``k_phot - 0.5 * chisq_min``.
    k_phot : float
        Gaussian likelihood normalization constant.
    chisq_min : float
        Minimum chi-squared value across valid models.
    n_slice : int
        Total number of physical models in the evaluated atlas slice.
    physical_fraction : float
        Fraction of prior-drawn models retained after unphysical filtering.

    Returns
    -------
    fin_mask : ndarray of bool
        Mask identifying entries of ``log_w`` with finite weights.
    unnorm_weights : ndarray of float64
        Stabilised non-negative weights for entries where ``fin_mask`` is
        ``True``.
    weight_sum : float
        Sum of ``unnorm_weights``.
    n_eff : float
        Kish effective sample size.
    lnz : float
        Estimated marginal log-evidence.
    lnz_err : float
        Approximate Monte Carlo standard error on ``lnz`` (or ``np.nan``).
    """
    fin_mask = np.isfinite(log_w)
    if not np.any(fin_mask) or n_slice <= 0:
        return fin_mask, np.empty(0, dtype=np.float64), 0.0, 0.0, np.nan, np.nan

    log_w_fin = log_w[fin_mask]
    max_log_w = float(np.max(log_w_fin))
    unnorm_weights = np.exp(log_w_fin - max_log_w)
    weight_sum = float(np.sum(unnorm_weights))
    if weight_sum <= 0.0:
        return fin_mask, unnorm_weights, 0.0, 0.0, np.nan, np.nan

    w_sq_sum = float(np.sum(unnorm_weights * unnorm_weights))
    n_eff = (weight_sum * weight_sum) / w_sq_sum if w_sq_sum > 0.0 else 0.0
    log_phys_frac = (
        float(np.log(physical_fraction)) if physical_fraction > 0.0 else -np.inf
    )
    lnz = (
        k_phot
        - 0.5 * chisq_min
        + max_log_w
        + float(np.log(weight_sum))
        - float(np.log(n_slice))
        + log_phys_frac
    )
    lnz_err = (
        float(np.sqrt(max(0.0, 1.0 / n_eff - 1.0 / float(n_slice))))
        if n_eff > 1.0
        else np.nan
    )
    return fin_mask, unnorm_weights, weight_sum, n_eff, lnz, lnz_err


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
        are added directly, arbitrary strings are hashed via CRC32.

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


def _build_line_models_and_obs(
    line_slice: NDArray[np.floating],
    atlas_line_list: tuple[str, ...],
    line_labels: Sequence[str | Sequence[str]],
    line_fluxes: ArrayLike,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """
    Construct (possibly blended) model line-flux columns and obs vectors.

    Parameters
    ----------
    line_slice : ndarray of float, shape (n_slice, n_atlas_lines)
        Atlas emission-line fluxes in erg/s/cm^2 for the active redshift
        slice.
    atlas_line_list : tuple of str
        Ordered Cloudy line names corresponding to columns of
        ``line_slice``.
    line_labels : sequence of str or sequence of str
        Observed line identifiers in Cloudy format. Each element may be a
        single line name or a sequence of line names to sum (blended).
    line_fluxes : array_like of float, shape (n_obs_lines, 2)
        Observed line fluxes and uncertainties in erg/s/cm^2.

    Returns
    -------
    line_models : ndarray of float64, shape (n_slice, n_obs_lines)
        C-contiguous model line-flux array matching ``line_labels``.
    obs_flux_lines : ndarray of float64, shape (n_obs_lines,)
        Observed emission-line fluxes.
    obs_err_lines : ndarray of float64, shape (n_obs_lines,)
        Observed emission-line flux uncertainties.

    Raises
    ------
    ValueError
        If ``line_labels`` contains an empty entry or a line name absent
        from ``atlas_line_list``, or if ``line_fluxes`` does not have shape
        ``(len(line_labels), 2)``.
    """
    n_slice = int(line_slice.shape[0])
    labels_list = list(line_labels)
    n_obs = len(labels_list)

    if n_obs == 0:
        empty_1d = np.empty(0, dtype=np.float64)
        return np.empty((n_slice, 0), dtype=np.float64), empty_1d, empty_1d

    flux_arr = np.asarray(line_fluxes, dtype=np.float64)
    if flux_arr.shape != (n_obs, 2):
        raise ValueError(
            f"Expected `line_fluxes` with shape ({n_obs}, 2), got {flux_arr.shape}."
        )

    line_to_col = {name: idx for idx, name in enumerate(atlas_line_list)}
    line_models = np.zeros((n_slice, n_obs), dtype=np.float64)
    for j, entry in enumerate(labels_list):
        group = (entry,) if isinstance(entry, str) else tuple(str(x) for x in entry)
        if not group:
            raise ValueError(f"`line_labels[{j}]` must not be empty.")
        missing = [name for name in group if name not in line_to_col]
        if missing:
            raise ValueError(
                f"Emission line(s) {missing} in `line_labels[{j}]` are not present "
                f"in the atlas `line_list`: {list(atlas_line_list)}."
            )
        for name in group:
            line_models[:, j] += line_slice[:, line_to_col[name]]

    return (
        np.ascontiguousarray(line_models, dtype=np.float64),
        np.ascontiguousarray(flux_arr[:, 0], dtype=np.float64),
        np.ascontiguousarray(flux_arr[:, 1], dtype=np.float64),
    )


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
        flux, and flux error in erg/s/cm^2/A. Required if
        ``full_catalogue`` is ``True`` and ``precomputed_chisq`` is
        ``None``. By default ``None``.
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
        ``"chisq_phot"`` when ``full_catalogue`` is ``True`` and
        ``photometry`` is provided) to its 1D array of posterior sample
        values.
    """

    param_to_idx = {name: i for i, name in enumerate(params)}

    need_full_sed = full_catalogue or any(v in ("UV_colour", "VJ_colour") for v in vars)
    need_chisq = full_catalogue and photometry is not None and precomputed_chisq is None
    sfh_vars = [v for v in vars if v in _ALL_SFH_DERIVED_SET and v not in param_to_idx]
    if any(v in _EXTRA_SFH_DERIVED_SET for v in sfh_vars):
        register_derived_quantities()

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
            sfh.update(comps)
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
    shared_line_atlas_name: str | None = None,
    shared_line_atlas_shape: tuple[int, ...] | None = None,
    shared_line_atlas_dtype: str = "float64",
):
    """
    Initialise global objects within an isolated worker process.

    Attaches the worker to existing shared memory blocks and caches static
    catalogue-level configuration so per-object IPC only transmits
    lightweight object identifiers and redshifts.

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
    shared_line_atlas_name : str, optional
        The name of the shared memory block holding precomputed
        emission-line fluxes. By default ``None``.
    shared_line_atlas_shape : tuple of int, optional
        The shape of the shared emission-line atlas array,
        ``(n_samples, n_lines)``. By default ``None``.
    shared_line_atlas_dtype : str, optional
        The NumPy dtype string of the shared emission-line atlas. By
        default ``"float64"``.
    """
    global _threadpool_limiter
    try:
        from threadpoolctl import threadpool_limits

        _threadpool_limiter = threadpool_limits(limits=1)
    except ImportError:
        _threadpool_limiter = None

    global shm_param_samples, shared_param_samples
    if shared_param_samples_name is not None:
        shm_param_samples = shared_memory.SharedMemory(
            name=shared_param_samples_name, create=False
        )
        atexit.register(shm_param_samples.close)
        shared_param_samples = np.ndarray(
            shared_param_samples_shape, dtype=float, buffer=shm_param_samples.buf
        )
    else:
        shm_param_samples = None
        shared_param_samples = np.empty(shared_param_samples_shape, dtype=float)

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

    global shm_line_atlas, shared_line_atlas
    if shared_line_atlas_name is not None and shared_line_atlas_shape is not None:
        shm_line_atlas = shared_memory.SharedMemory(
            name=shared_line_atlas_name, create=False
        )
        atexit.register(shm_line_atlas.close)
        shared_line_atlas = np.ndarray(
            shared_line_atlas_shape,
            dtype=np.dtype(shared_line_atlas_dtype),
            buffer=shm_line_atlas.buf,
        )
    else:
        shm_line_atlas = None
        shared_line_atlas = None

    global _worker_cfg, worker_spec_gen
    _worker_cfg = dict(worker_cfg) if worker_cfg is not None else {}
    _worker_cfg.setdefault("fit_instructions", fit_instructions)
    _worker_cfg.setdefault("model_kwargs", model_kwargs)

    active_fi = _worker_cfg.get("fit_instructions") or {}
    if "contvz" in active_fi:
        register_contvz()
    if any(v in _EXTRA_SFH_DERIVED_SET for v in _worker_cfg.get("vars") or ()):
        register_derived_quantities()

    # Lazily instantiate BagpipesSpecGenerator only if/when fallback evaluation is needed
    worker_spec_gen = None


def fit_single(
    galaxy: bagpipes.galaxy | _FastPhotGalaxy,
    atlas_cfg: _AtlasConfig,
    z_range: ArrayLike | None = None,
    n_posterior: int = 500,
    rng_seed: int | None = None,
    model_atlas: NDArray[np.floating] | None = None,
    param_samples: NDArray[np.floating] | None = None,
    derived_atlas: NDArray[np.floating] | None = None,
    return_derived: bool = False,
    band_indices: Sequence[int] | None = None,
    line_atlas: NDArray[np.floating] | None = None,
    line_labels: Sequence[str | Sequence[str]] | None = None,
    line_fluxes: ArrayLike | None = None,
) -> dict | tuple[dict, dict[str, NDArray[np.float64]] | None]:
    """
    Fit a single `bagpipes.galaxy` (or `_FastPhotGalaxy`) object.

    Uses either analytical bounded Laplace marginalization over a single
    factored ``massformed`` parameter (``atlas_cfg.scale_models=True``) or
    unscaled Monte Carlo evaluation (``atlas_cfg.scale_models=False``).

    Parameters
    ----------
    galaxy : `bagpipes.galaxy` or `_FastPhotGalaxy`
        A galaxy object containing the photometric data to be fitted.
        Note that fitting spectroscopic data is currently not supported.
    atlas_cfg : `_AtlasConfig`
        Immutable metadata describing the loaded model atlas and priors.
    z_range : array_like of float, shape (2,), optional
        The redshift range of the galaxy to be fitted. By default
        ``None``, meaning the entire atlas will be used.
    n_posterior : int, optional
        How many equally weighted samples should be generated from the
        posterior once fitting is complete. By default 500.
    rng_seed : int, optional
        The seed for the RNG generator. By default ``None``.
    model_atlas : ndarray of float, shape (n_samples, n_bands), optional
        Model photometry grid. If ``None`` (default), the worker global
        ``shared_model_atlas`` is used.
    param_samples : ndarray of float, shape (n_sampled, n_samples), optional
        Sampled parameter grid. If ``None`` (default), the worker global
        ``shared_param_samples`` is used.
    derived_atlas : ndarray of float, shape (n_samples, 9), optional
        Precomputed SFH derived quantities. If ``None`` (default), the
        worker global ``shared_derived_atlas`` is used.
    return_derived : bool, optional
        If ``True``, return ``(results, derived_samples)`` where
        ``derived_samples`` is a dict of scaled SFH derived quantities (or
        ``None`` if ``derived_atlas`` is unavailable). By default ``False``.
    band_indices : sequence of int, optional
        Indices mapping each observed band in ``galaxy.photometry`` to its
        corresponding column in ``model_atlas``. When ``None`` (default),
        ``galaxy.photometry`` must match all columns of ``model_atlas`` in
        order.
    line_atlas : ndarray of float, shape (n_samples, n_atlas_lines), optional
        Precomputed emission-line flux atlas in erg/s/cm^2. If ``None``
        (default), the worker global ``shared_line_atlas`` is used.
    line_labels : sequence of str or sequence of str, optional
        Observed Cloudy emission-line identifiers (single names or groups
        of blended lines to sum). Must be provided together with
        ``line_fluxes``. By default ``None``.
    line_fluxes : array_like of float, shape (n_obs_lines, 2), optional
        Observed emission-line fluxes and uncertainties in erg/s/cm^2.
        Must be provided together with ``line_labels``. By default ``None``.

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
        units do not match ``atlas_cfg.atlas_phot_units``, if the observed
        band count or ``band_indices`` do not match ``model_atlas``, if
        ``z_range`` is not covered by the model atlas, or if no atlas
        samples fall within ``z_range``.
    """
    rng = np.random.default_rng(seed=rng_seed)

    if model_atlas is None:
        model_atlas = shared_model_atlas
    if param_samples is None:
        param_samples = shared_param_samples
    if derived_atlas is None:
        derived_atlas = shared_derived_atlas
    if line_atlas is None:
        line_atlas = shared_line_atlas

    use_lines = (line_labels is not None) or (line_fluxes is not None)
    if use_lines:
        if line_labels is None or line_fluxes is None:
            raise ValueError(
                "Both `line_labels` and `line_fluxes` must be provided for "
                "emission-line fitting."
            )
        if line_atlas is None or atlas_cfg.atlas_line_list is None:
            raise ValueError(
                "Emission-line fitting requires an atlas with `line_atlas` and "
                "`line_list` metadata."
            )

    if hasattr(galaxy, "out_units") and galaxy.out_units != atlas_cfg.atlas_phot_units:
        raise ValueError(
            f"Photometry unit mismatch: galaxy photometry is in "
            f"{galaxy.out_units!r}, but model atlas is in "
            f"{atlas_cfg.atlas_phot_units!r}."
        )

    if not galaxy.photometry_exists:
        raise ValueError("Photometric data is required for AtlasFitter.")

    sigma_sq_phot = np.asarray(galaxy.photometry[:, 2], dtype=np.float64) ** 2
    K_phot = -0.5 * np.sum(np.log(2.0 * np.pi * sigma_sq_phot))
    inv_sigma_sq_phot = 1.0 / sigma_sq_phot

    if z_range is None or atlas_cfg.z_sampled_idx is None:
        atlas_slice = model_atlas
        param2d = param_samples
        derived_slice = derived_atlas
        line_slice = line_atlas if use_lines else None
    else:
        z_col = param_samples[atlas_cfg.z_sampled_idx]
        z_lo = int(np.searchsorted(z_col, z_range[0], side="left"))
        z_hi = int(np.searchsorted(z_col, z_range[1], side="right"))
        if z_lo == z_col.size or z_hi == 0:
            raise ValueError("Redshift range not covered by model atlas.")
        if z_lo >= z_hi:
            raise ValueError(f"No atlas samples fall within redshift range {z_range}.")

        atlas_slice = model_atlas[z_lo:z_hi]
        param2d = param_samples[:, z_lo:z_hi]
        derived_slice = derived_atlas[z_lo:z_hi] if derived_atlas is not None else None
        line_slice = line_atlas[z_lo:z_hi] if use_lines else None

    n_obs_bands = int(galaxy.photometry.shape[0])
    n_atlas_bands = int(atlas_slice.shape[1])
    if band_indices is None:
        if n_obs_bands != n_atlas_bands:
            raise ValueError(
                f"Photometry band count mismatch: galaxy has {n_obs_bands} bands, "
                f"but model atlas has {n_atlas_bands} bands."
            )
        obs_flux = np.ascontiguousarray(galaxy.photometry[:, 1], dtype=np.float64)
        obs_inv_var = np.ascontiguousarray(inv_sigma_sq_phot, dtype=np.float64)
    else:
        idx_arr = np.asarray(band_indices, dtype=np.intp)
        if idx_arr.ndim != 1 or idx_arr.size == 0:
            raise ValueError(
                "`band_indices` must be a non-empty 1D sequence of integer indices."
            )
        if idx_arr.size != n_obs_bands:
            raise ValueError(
                f"`band_indices` length ({idx_arr.size}) does not match "
                f"galaxy photometry band count ({n_obs_bands})."
            )
        if np.any(idx_arr < 0) or np.any(idx_arr >= n_atlas_bands):
            raise ValueError(f"`band_indices` values must lie in [0, {n_atlas_bands}).")
        if np.unique(idx_arr).size != idx_arr.size:
            raise ValueError("`band_indices` must not contain duplicate indices.")
        obs_flux = np.zeros(n_atlas_bands, dtype=np.float64)
        obs_inv_var = np.zeros(n_atlas_bands, dtype=np.float64)
        obs_flux[idx_arr] = galaxy.photometry[:, 1]
        obs_inv_var[idx_arr] = inv_sigma_sq_phot
    n_slice = int(atlas_slice.shape[0])
    n_params = len(atlas_cfg.params)

    has_active_lines = False
    line_models: NDArray[np.float64] | None = None
    line_obs_flux: NDArray[np.float64] | None = None
    inv_sigma_sq_lines: NDArray[np.float64] | None = None
    K_tot = K_phot
    if use_lines:
        line_models, line_obs_flux, line_obs_err = _build_line_models_and_obs(
            line_slice, atlas_cfg.atlas_line_list, line_labels, line_fluxes
        )
        if line_obs_flux.size > 0:
            has_active_lines = True
            sigma_sq_lines = line_obs_err**2
            K_lines = float(-0.5 * np.sum(np.log(2.0 * np.pi * sigma_sq_lines)))
            inv_sigma_sq_lines = np.ascontiguousarray(
                1.0 / sigma_sq_lines, dtype=np.float64
            )
            K_tot = K_phot + K_lines

    lnz = np.nan
    lnz_err = np.nan
    n_eff = 0.0
    weight_sum = 0.0
    valid_idx = np.empty(0, dtype=np.intp)
    unnorm_weights = np.empty(0, dtype=np.float64)

    if atlas_cfg.scale_models:
        m_ref = float(atlas_cfg.massformed_ref)
        m_lim = atlas_cfg.massformed_limits
        dm_lo = float(m_lim[0]) - m_ref
        dm_hi = float(m_lim[1]) - m_ref
        a_lo = 10.0**dm_lo
        a_hi = 10.0**dm_hi

        if has_active_lines:
            a_star, chisq_eff, denom = _solve_joint_scaling_and_chisq(
                atlas_slice,
                obs_flux,
                obs_inv_var,
                line_models,
                line_obs_flux,
                inv_sigma_sq_lines,
                a_lo,
                a_hi,
            )
        else:
            a_star, chisq_eff, denom = calc_scaling_and_chisq(
                atlas_slice,
                obs_flux,
                obs_inv_var,
                scale_models=True,
                a_lo=a_lo,
                a_hi=a_hi,
            )
        pos_mask = (
            (a_star > 0.0)
            & np.isfinite(a_star)
            & np.isfinite(chisq_eff)
            & (denom > 0.0)
        )
        chisq_min = float(np.min(chisq_eff, where=pos_mask, initial=np.inf))

        if np.isfinite(chisq_min) and n_slice > 0:
            valid_idx = np.flatnonzero(pos_mask & ((chisq_eff - chisq_min) < 700.0))
            if valid_idx.size > 0:
                a_s_v = a_star[valid_idx]
                a_c_v = np.clip(a_s_v, a_lo, a_hi)
                sig_a_v = 1.0 / np.sqrt(denom[valid_idx])

                j_rel = _trunc_gauss_rel_integral(
                    a_s_v,
                    np.full(valid_idx.size, a_lo, dtype=np.float64),
                    np.full(valid_idx.size, a_hi, dtype=np.float64),
                    sig_a_v,
                )
                log_pi = _log_prior_pdf(
                    m_ref + np.log10(a_c_v),
                    atlas_cfg.massformed_pdf,
                    m_lim,
                    atlas_cfg.massformed_hyper_params,
                )
                with np.errstate(divide="ignore"):
                    log_laplace = log_pi + np.log(j_rel) - np.log(a_c_v * _LN10)
                log_w = -0.5 * (chisq_eff[valid_idx] - chisq_min) + log_laplace
                fin_mask, unnorm_weights, weight_sum, n_eff, lnz, lnz_err = (
                    _compute_evidence_and_weights(
                        log_w, K_tot, chisq_min, n_slice, atlas_cfg.physical_fraction
                    )
                )
                valid_idx = valid_idx[fin_mask]
        else:
            finite_chisq = np.isfinite(chisq_eff)
            fallback_min = float(np.min(chisq_eff, where=finite_chisq, initial=np.inf))
            lnz = K_tot - 0.5 * fallback_min if np.isfinite(fallback_min) else np.nan
    else:
        _, chisq_phot_all, _ = calc_scaling_and_chisq(
            atlas_slice, obs_flux, obs_inv_var, scale_models=False
        )
        if has_active_lines:
            _, chisq_lines_all, _ = calc_scaling_and_chisq(
                line_models, line_obs_flux, inv_sigma_sq_lines, scale_models=False
            )
            chisq_eff = chisq_phot_all + chisq_lines_all
        else:
            chisq_lines_all = None
            chisq_eff = chisq_phot_all
        valid_mask = np.isfinite(chisq_eff)
        chisq_min = float(np.min(chisq_eff, where=valid_mask, initial=np.inf))
        if np.isfinite(chisq_min) and n_slice > 0:
            shift_chisq = chisq_eff - chisq_min
            valid_idx = np.flatnonzero(valid_mask & (shift_chisq < 700.0))
            log_w = -0.5 * shift_chisq[valid_idx]
            fin_mask, unnorm_weights, weight_sum, n_eff, lnz, lnz_err = (
                _compute_evidence_and_weights(
                    log_w, K_tot, chisq_min, n_slice, atlas_cfg.physical_fraction
                )
            )
            valid_idx = valid_idx[fin_mask]

    derived_samples: dict[str, NDArray[np.float64]] | None = None
    samples_chisq_lines: NDArray[np.float64] | None = None
    samples_chisq_tot: NDArray[np.float64] | None = None

    if weight_sum > 0.0:
        p = unnorm_weights / weight_sum
        chosen_idx = rng.choice(valid_idx, size=n_posterior, p=p)

        if atlas_cfg.scale_models:
            mf_idx = atlas_cfg.massformed_idx
            sampled_idxs = [i for i in range(n_params) if i != mf_idx]
            a_star_c = a_star[chosen_idx]
            denom_c = denom[chosen_idx]
            log_scaling = _sample_conditional_log_scaling(
                rng,
                a_star_c,
                denom_c,
                m_ref,
                dm_lo,
                dm_hi,
                atlas_cfg.massformed_pdf,
                m_lim,
                atlas_cfg.massformed_hyper_params,
            )
            chosen_scaling = np.power(10.0, log_scaling)

            samples_params = np.empty((n_posterior, n_params), dtype=np.float64)
            samples_params[:, mf_idx] = m_ref + log_scaling
            if sampled_idxs:
                samples_params[:, sampled_idxs] = param2d[:, chosen_idx].T

            if has_active_lines:
                samples_chisq = _sample_scaled_chisq(
                    atlas_slice[chosen_idx], obs_flux, obs_inv_var, chosen_scaling
                )
                samples_chisq_lines = _sample_scaled_chisq(
                    line_models[chosen_idx],
                    line_obs_flux,
                    inv_sigma_sq_lines,
                    chosen_scaling,
                )
            else:
                a_c_c = np.clip(a_star_c, a_lo, a_hi)
                samples_chisq = np.maximum(
                    chisq_eff[chosen_idx]
                    + denom_c
                    * ((chosen_scaling - a_star_c) ** 2 - (a_c_c - a_star_c) ** 2),
                    0.0,
                )
        else:
            chosen_scaling = None
            log_scaling = None
            samples_params = param2d[:, chosen_idx].T.copy()
            samples_chisq = chisq_phot_all[chosen_idx]
            if has_active_lines:
                samples_chisq_lines = chisq_lines_all[chosen_idx]

        if use_lines:
            if samples_chisq_lines is None:
                samples_chisq_lines = np.zeros(n_posterior, dtype=np.float64)
            samples_chisq_tot = samples_chisq + samples_chisq_lines

        samples_lnlike = K_tot - 0.5 * (
            samples_chisq_tot if use_lines else samples_chisq
        )

        if return_derived and derived_slice is not None:
            # Uniform SFH scaling shifts stellar/formed mass by +log10(S) and
            # scales SFR quantities (sfr, sfr10, sfr100) by *S; all other SFH
            # derived quantities are scale-invariant.
            d_sub = derived_slice[chosen_idx].copy()
            if atlas_cfg.scale_models:
                for j, name in enumerate(atlas_cfg.derived_vars):
                    if name in _MASS_LOG_SCALED_VARS:
                        d_sub[:, j] += log_scaling
                    elif name in _FLUX_LINEAR_SCALED_VARS:
                        d_sub[:, j] *= chosen_scaling
            derived_samples = {
                name: d_sub[:, j] for j, name in enumerate(atlas_cfg.derived_vars)
            }
    else:
        samples_params = np.zeros((n_posterior, n_params), dtype=float)
        samples_lnlike = np.zeros(n_posterior, dtype=float)
        samples_chisq = np.full(n_posterior, np.nan, dtype=float)
        if use_lines:
            samples_chisq_lines = np.full(n_posterior, np.nan, dtype=float)
            samples_chisq_tot = np.full(n_posterior, np.nan, dtype=float)
        if return_derived and derived_slice is not None:
            derived_samples = {
                name: np.full(n_posterior, np.nan, dtype=float)
                for name in atlas_cfg.derived_vars
            }

    results = {
        "samples2d": samples_params,
        "lnlike": samples_lnlike,
        "chisq_phot": samples_chisq,
        "lnz": lnz,
        "lnz_err": lnz_err,
        "n_eff": n_eff,
        "median": np.append(
            np.median(samples_params, axis=0), np.median(samples_lnlike)
        ),
        "conf_int": np.percentile(samples_params, (16, 84), axis=0),
    }
    if use_lines:
        results["chisq_lines"] = samples_chisq_lines
        results["chisq_tot"] = samples_chisq_tot

    if return_derived:
        return results, derived_samples
    return results


@contextmanager
def _chdir_bagpipes(target_dir: Path) -> Iterator[None]:
    """
    Temporarily change both the OS cwd and ``bagpipes.utils.working_dir``.

    Parameters
    ----------
    target_dir : pathlib.Path
        Directory to enter for upstream `bagpipes` I/O.
    """
    prev_cwd = os.getcwd()
    prev_working_dir = bagpipes.utils.working_dir
    try:
        os.chdir(target_dir)
        bagpipes.utils.working_dir = str(target_dir)
        yield
    finally:
        os.chdir(prev_cwd)
        bagpipes.utils.working_dir = prev_working_dir


def _run_post_fit_hooks(
    *,
    ID: str,
    galaxy: bagpipes.galaxy,
    load_data: Callable | None,
    filt_list: ArrayLike | None,
    fit_instructions: dict | None,
    out_path: Path | None,
    run: str,
    n_posterior: int,
    spectrum_exists: bool,
    photometry_exists: bool,
    load_indices: Callable | str | None,
    index_list: list | None,
    phot_units: str,
    atlas_phot_units: str,
    make_plots: bool,
    analysis_function: Callable | None,
) -> None:
    """
    Run upstream-compatible ``analysis_function`` and ``make_plots`` hooks.

    Constructs a `bagpipes.fit` instance backed by the saved posterior
    ``.h5`` file under ``out_path`` (switching working directories safely
    and resolving filter paths beforehand), invokes ``analysis_function``
    first, and then generates the standard upstream `bagpipes` posterior
    plots when requested.

    Parameters
    ----------
    ID : str
        Unique identifier for the galaxy.
    galaxy : `bagpipes.galaxy`
        Observed galaxy object created by `fit_object`.
    load_data : callable or None
        Catalogue data loader function.
    filt_list : array_like of str or None
        Filter curve paths for this object.
    fit_instructions : dict or None
        Model specification dictionary.
    out_path : pathlib.Path or None
        Base output directory containing ``pipes/``.
    run : str
        Run subfolder name under ``pipes/``.
    n_posterior : int
        Number of posterior samples to load into `bagpipes.fit`.
    spectrum_exists : bool
        Whether spectroscopic data is returned by ``load_data``.
    photometry_exists : bool
        Whether photometric data is returned by ``load_data``.
    load_indices : callable, str, or None
        Spectral index loader function or ``"from_spectrum"``.
    index_list : list of dict or None
        Spectral index definitions.
    phot_units : str
        Units of observed photometry returned by ``load_data``.
    atlas_phot_units : str
        Units stored on ``galaxy`` (``"ergscma"`` or ``"mujy"``).
    make_plots : bool
        Whether to generate the standard `bagpipes` PDF plots.
    analysis_function : callable or None
        Optional callable receiving the `bagpipes.fit` object.
    """
    target_dir = Path(out_path).resolve() if out_path is not None else Path.cwd()
    resolved_filts = (
        [str(Path(f).resolve()) if Path(f).exists() else str(f) for f in filt_list]
        if filt_list is not None
        else None
    )

    # Pre-create directories (including nested `run` paths)
    # before bagpipes.utils.make_dirs
    (target_dir / "pipes" / "posterior" / run).mkdir(parents=True, exist_ok=True)
    (target_dir / "pipes" / "cats").mkdir(parents=True, exist_ok=True)
    (target_dir / "pipes" / "plots" / run).mkdir(parents=True, exist_ok=True)

    restore_filt_list = False
    prev_filt_list = None
    if atlas_phot_units != "ergscma":
        fit_galaxy = bagpipes.galaxy(
            ID,
            load_data,
            filt_list=resolved_filts,
            spectrum_exists=spectrum_exists,
            photometry_exists=photometry_exists,
            load_indices=load_indices,
            index_list=index_list,
            phot_units=phot_units,
            out_units="ergscma",
        )
    else:
        fit_galaxy = galaxy
        if resolved_filts is not None and hasattr(galaxy, "filt_list"):
            prev_filt_list = galaxy.filt_list
            galaxy.filt_list = resolved_filts
            restore_filt_list = True

    try:
        with _chdir_bagpipes(target_dir):
            obj_fit = bagpipes.fit(
                fit_galaxy, fit_instructions, run=run, n_posterior=n_posterior
            )
            if analysis_function is not None:
                analysis_function(obj_fit)

            if make_plots:
                obj_fit.plot_spectrum_posterior()
                obj_fit.plot_corner()
                obj_fit.plot_1d_posterior()
                obj_fit.plot_sfh_posterior()
                if "calib" in obj_fit.fitted_model.fit_instructions:
                    obj_fit.plot_calibration()
    finally:
        if restore_filt_list:
            galaxy.filt_list = prev_filt_list


def fit_object(
    ID: str,
    atlas_cfg: _AtlasConfig,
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
    vary_filt_list: bool = False,
    *,
    fit_instructions_str: str | None = None,
    eff_wavs: NDArray[np.floating] | None = None,
    model_atlas: NDArray[np.floating] | None = None,
    param_samples: NDArray[np.floating] | None = None,
    derived_atlas: NDArray[np.floating] | None = None,
    spec_gen: BagpipesSpecGenerator | None = None,
    phot_units: str = "mujy",
    band_indices: Sequence[int] | None = None,
    make_plots: bool = False,
    analysis_function: Callable | None = None,
    load_line_fluxes: Callable | None = None,
    line_atlas: NDArray[np.floating] | None = None,
) -> dict:
    """
    Fit a single object from the catalogue.

    The posterior output is saved to the corresponding directory, and
    the row of the results table is returned.

    Parameters
    ----------
    ID : str
        The unique identifier for the galaxy in the catalogue.
    atlas_cfg : `_AtlasConfig`
        Immutable metadata describing the loaded model atlas and priors.
    filt_list : array_like of str, optional
        A list of paths to filter curve files. Only needed for photometric
        data. By default ``None``.
    z : float, optional
        The central redshift of the object. If ``None`` (default), the
        entire model atlas will be used for the fit.
    load_data : callable, optional
        A function taking ``ID`` and returning spectrum and/or photometry.
        Photometry fluxes and errors must be in ``phot_units``
        (microjanskys by default). By default ``None``.
    posterior_parent_path : Path, optional
        The output directory for the posterior ``*.h5`` files. By default
        ``None``.
    out_path : PathLike, optional
        The location to which all output files will be saved. By default
        ``None``.
    spectrum_exists : bool, optional
        Whether spectroscopic data is returned by ``load_data``. By default
        ``False``.
    photometry_exists : bool, optional
        Whether photometric data is returned by ``load_data``. By default
        ``True``.
    load_indices : callable or str, optional
        Spectral index loader function or ``"from_spectrum"``. By default
        ``None``.
    index_list : list of dict, optional
        Definitions for spectral indices. By default ``None``.
    redshift_range : float, optional
        Full width of the uniform redshift window centred on ``z``. By
        default ``0.01``.
    fit_instructions : dict, optional
        Model specification dictionary. By default ``None``.
    run : str, optional
        Output subfolder name. By default ``"."``.
    n_posterior : int, optional
        Number of equally weighted posterior samples to generate. By
        default ``500``.
    full_catalogue : bool, optional
        If ``True``, compute minimum chi-squared values and rest-frame UVJ
        colours. By default ``False``.
    vars : list of str, optional
        Catalogue variable names to summarise. By default ``None``.
    rng_seed : int, optional
        Base RNG seed combined deterministically with ``ID``. By default
        ``None``.
    vary_filt_list : bool, optional
        If ``True``, each object uses a different filter list. By default
        ``False``.
    fit_instructions_str : str, optional
        Pre-formatted string representation of ``fit_instructions`` to
        store in the HDF5 posterior file. By default ``None``.
    eff_wavs : ndarray of float, shape (n_bands,), optional
        Precomputed effective wavelengths of the photometric filters in
        Angstroms. By default ``None``.
    model_atlas : ndarray of float, shape (n_samples, n_bands), optional
        Model photometry grid passed to `fit_single`. By default ``None``.
    param_samples : ndarray of float, shape (n_sampled, n_samples), optional
        Sampled parameter grid passed to `fit_single`. By default ``None``.
    derived_atlas : ndarray of float, shape (n_samples, 9), optional
        Precomputed SFH derived array passed to `fit_single`. By default
        ``None``.
    spec_gen : `BagpipesSpecGenerator`, optional
        Pre-initialised spectrum generator used when fallback evaluation is
        needed. By default ``None``.
    phot_units : str, optional
        Units of the observed photometry returned by ``load_data``
        (``"mujy"`` or ``"ergscma"``). By default ``"mujy"``.
    band_indices : sequence of int, optional
        Indices mapping each observed band in ``filt_list`` to its
        corresponding column in ``model_atlas``. By default ``None``.
    make_plots : bool, optional
        If ``True``, generate the standard upstream `bagpipes` posterior
        plots under ``{out_path}/pipes/plots/{run}``. By default ``False``.
    analysis_function : callable, optional
        Optional function invoked on the completed `bagpipes.fit` object
        before plotting. By default ``None``.
    load_line_fluxes : callable, optional
        Optional function taking ``ID`` and returning
        ``(line_labels, line_fluxes)`` in Cloudy format and erg/s/cm^2. By
        default ``None``.
    line_atlas : ndarray of float, shape (n_samples, n_atlas_lines), optional
        Precomputed emission-line flux grid passed to `fit_single`. By
        default ``None``.

    Returns
    -------
    dict
        The row data for the results table.
    """
    atlas_phot_units = atlas_cfg.atlas_phot_units
    params = list(atlas_cfg.params)

    galaxy = bagpipes.galaxy(
        ID,
        load_data,
        filt_list=filt_list,
        spectrum_exists=spectrum_exists,
        photometry_exists=photometry_exists,
        load_indices=load_indices,
        index_list=index_list,
        phot_units=phot_units,
        out_units=atlas_phot_units,
    )

    line_labels = None
    line_fluxes = None
    if load_line_fluxes is not None:
        line_labels, line_fluxes = load_line_fluxes(str(ID))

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
            atlas_cfg=atlas_cfg,
            z_range=z_range,
            n_posterior=n_posterior,
            rng_seed=_derive_object_seed(rng_seed, ID),
            model_atlas=model_atlas,
            param_samples=param_samples,
            derived_atlas=derived_atlas,
            return_derived=True,
            band_indices=band_indices,
            line_atlas=line_atlas,
            line_labels=line_labels,
            line_fluxes=line_fluxes,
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
                "n_eff": float(file["n_eff"][()]) if "n_eff" in file else np.nan,
            }
            if "chisq_phot" in file:
                results["chisq_phot"] = file["chisq_phot"][()]
            if "chisq_lines" in file:
                results["chisq_lines"] = file["chisq_lines"][()]
            if "chisq_tot" in file:
                results["chisq_tot"] = file["chisq_tot"][()]

    if make_plots or analysis_function is not None:
        _run_post_fit_hooks(
            ID=ID,
            galaxy=galaxy,
            load_data=load_data,
            filt_list=filt_list,
            fit_instructions=fit_instructions,
            out_path=out_path,
            run=run,
            n_posterior=n_posterior,
            spectrum_exists=spectrum_exists,
            photometry_exists=photometry_exists,
            load_indices=load_indices,
            index_list=index_list,
            phot_units=phot_units,
            atlas_phot_units=atlas_phot_units,
            make_plots=make_plots,
            analysis_function=analysis_function,
        )

    need_full_sed = full_catalogue or any(v in ("UV_colour", "VJ_colour") for v in vars)

    if (
        precomputed_derived is not None
        and not need_full_sed
        and all(v in precomputed_derived or v in params for v in vars)
    ):
        # Fast path: populate all variables directly from precomputed atlas derived arrays
        samples = dict(precomputed_derived)
        for idx, p_name in enumerate(params):
            if p_name in vars:
                samples[p_name] = results["samples2d"][:, idx]
        if full_catalogue and photometry_exists and "chisq_phot" in results:
            samples["chisq_phot"] = results["chisq_phot"]
    else:
        # Fallback: evaluate SFH / full SED on deduplicated posterior samples
        if spec_gen is not None and not vary_filt_list:
            active_spec_gen = spec_gen
        else:
            active_spec_gen = BagpipesSpecGenerator(
                fit_instructions=fit_instructions,
                filt_list=filt_list,
                phot_units=atlas_phot_units,
            )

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
    row_data["n_eff"] = float(results.get("n_eff", np.nan))

    if full_catalogue and photometry_exists:
        if load_line_fluxes is not None:
            if "chisq_lines" not in results:
                raise ValueError(
                    f"Existing posterior {posterior_path} does not contain "
                    "`chisq_lines`; re-fit with `overwrite=True` when using "
                    "`load_line_fluxes`."
                )
            chisq_phot_arr = samples["chisq_phot"]
            chisq_lines_arr = results["chisq_lines"]
            chisq_tot_arr = results.get("chisq_tot", chisq_phot_arr + chisq_lines_arr)
            min_idx = int(np.argmin(chisq_tot_arr))
            row_data["chisq_tot"] = chisq_tot_arr[min_idx]
            row_data["chisq_lines"] = chisq_lines_arr[min_idx]
            row_data["n_lines"] = (
                int(np.sum(np.asarray(line_fluxes)[:, 0] != 0.0))
                if line_fluxes is not None and len(line_fluxes) > 0
                else 0
            )
            row_data["chisq_phot"] = chisq_phot_arr[min_idx]
        else:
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
        A 4-tuple of ``(ID, filt_list, z, band_indices)`` containing the
        galaxy identifier, optional per-object filter list, central
        redshift, and optional atlas band-index mapping.

    Returns
    -------
    dict
        The row data for the results table.
    """
    global worker_spec_gen
    cfg = _worker_cfg
    ID, filt_list, z, band_indices = task
    task_spec_gen: BagpipesSpecGenerator | None = None
    if not cfg["vary_filt_list"]:
        if worker_spec_gen is None:
            model_kwargs = cfg.get("model_kwargs")
            if model_kwargs is not None:
                worker_spec_gen = BagpipesSpecGenerator(
                    fit_instructions=cfg["fit_instructions"], **model_kwargs
                )
            else:
                worker_spec_gen = BagpipesSpecGenerator(
                    fit_instructions=cfg["fit_instructions"],
                    filt_list=cfg["cat_filt_list"],
                    phot_units=cfg["atlas_cfg"].atlas_phot_units,
                )
        task_spec_gen = worker_spec_gen

    return fit_object(
        ID=ID,
        atlas_cfg=cfg["atlas_cfg"],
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
        vary_filt_list=cfg["vary_filt_list"],
        fit_instructions_str=cfg["fit_instructions_str"],
        eff_wavs=cfg["eff_wavs"],
        spec_gen=task_spec_gen,
        phot_units=cfg["phot_units"],
        band_indices=band_indices,
        make_plots=cfg.get("make_plots", False),
        analysis_function=cfg.get("analysis_function"),
        load_line_fluxes=cfg.get("load_line_fluxes"),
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
        ``np.float64``. Pass ``None`` to keep on-disk
        ``float32``/``float64`` dtypes unchanged (other floating dtypes are
        upcast to ``np.float64``).
    extra_derived : bool or None, optional
        Controls the extended SFH derived quantities (``sfr10``,
        ``sfr100``, ``tform10``, ``tform50``, ``tform90``). When ``None``
        (default), they are auto-detected from the atlas ``derived`` group.
        When ``True``, they are always included in the output catalogue
        (reading from the atlas if stored, otherwise evaluating them on
        unique posterior samples). When ``False``, only the 9 standard
        `bagpipes` quantities are included even if the atlas stores extra
        quantities.

    Raises
    ------
    FileNotFoundError
        If ``atlas_path`` does not exist.
    IsADirectoryError
        If ``atlas_path`` points to a directory rather than an HDF5 file.
    ValueError
        If ``atlas_dtype`` is unsupported, if the atlas
        ``fit_instructions`` or ``massformed_factored`` metadata do not
        match, or if the stored ``phot_units`` is unsupported.
    """

    def __init__(
        self,
        fit_instructions: dict,
        atlas_path: PathLike,
        out_path: PathLike,
        seed: int | None = 2744,
        overwrite: bool = False,
        atlas_dtype: DTypeLike | None = np.float64,
        extra_derived: bool | None = None,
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
        self.shm_line_atlas = None
        self.shared_model_atlas: NDArray[np.floating] | None = None
        self.shared_param_samples: NDArray[np.float64] | None = None
        self.shared_derived_atlas: NDArray[np.float64] | None = None
        self.shared_line_atlas: NDArray[np.floating] | None = None
        self._local_spec_gen: BagpipesSpecGenerator | None = None

        self.run = "."
        self.fit_instructions = deepcopy(fit_instructions)
        self.n_posterior = 500
        self._atlas_dtype = atlas_dtype
        self._extra_derived = extra_derived
        self.derived_vars: tuple[str, ...] = ()
        self.atlas_phot_units: str = "ergscma"
        self.atlas_filt_list: tuple[str, ...] | None = None
        self._atlas_filt_lookup: dict[str, int] | None = None
        self.atlas_line_list: tuple[str, ...] | None = None
        self.load_line_fluxes: Callable | None = None
        self.physical_fraction: float = 1.0
        self._atlas_cfg: _AtlasConfig | None = None

        self.seed = seed
        self.rng = np.random.default_rng(seed=seed)
        self.out_path = Path(out_path)
        self.cat_path: Path | None = None

        self._process_fit_instructions()
        if "contvz" in self.fit_instructions:
            register_contvz()
        if self._extra_derived is True:
            register_derived_quantities()

        self.overwrite = overwrite
        self.full_catalogue = False
        self.photometry_exists = False

        atlas_file = Path(atlas_path)
        if not atlas_file.exists():
            raise FileNotFoundError(f"Atlas file not found: {atlas_file}")
        if atlas_file.is_dir():
            raise IsADirectoryError(
                f"Expected an HDF5 atlas file, got directory: {atlas_file}"
            )
        self._load_atlas(atlas_file)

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
            self.smm = SharedMemoryManager(ctx=_get_smm_context())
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
        if param_samples.nbytes > 0:
            self.shm_param_samples = self.smm.SharedMemory(size=param_samples.nbytes)
            shm_params_view = np.ndarray(
                param_samples.shape,
                dtype=param_samples.dtype,
                buffer=self.shm_param_samples.buf,
            )
            shm_params_view[:] = param_samples
            self.shared_param_samples = shm_params_view
        else:
            self.shm_param_samples = None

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

        if self.shared_line_atlas is not None:
            line_atlas = self.shared_line_atlas
            self.shm_line_atlas = self.smm.SharedMemory(size=line_atlas.nbytes)
            shm_line_view = np.ndarray(
                line_atlas.shape,
                dtype=line_atlas.dtype,
                buffer=self.shm_line_atlas.buf,
            )
            shm_line_view[:] = line_atlas
            self.shared_line_atlas = shm_line_view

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
        line_name = (
            self.shm_line_atlas.name if self.shm_line_atlas is not None else None
        )
        line_shape = (
            self.shared_line_atlas.shape if self.shared_line_atlas is not None else None
        )
        line_dtype = (
            self.shared_line_atlas.dtype.str
            if self.shared_line_atlas is not None
            else "float64"
        )

        params_name = (
            self.shm_param_samples.name if self.shm_param_samples is not None else None
        )
        self._process_pool = multiprocessing.Pool(
            processes=cpu_count,
            initializer=init_worker,
            initargs=(
                params_name,
                self.shared_param_samples.shape,
                self.shm_model_atlas.name,
                self.shared_model_atlas.shape,
                self.shared_model_atlas.dtype.str,
                derived_name,
                derived_shape,
                self.fit_instructions,
                self.model_kwargs,
                worker_cfg,
                line_name,
                line_shape,
                line_dtype,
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

    def _process_fit_instructions(self) -> None:
        """
        Load the fit instructions and populate the class attributes.

        Delegates parsing to
        `bagpipes_extended._utils._process_fit_instructions`.
        """
        (
            self.params,
            self.limits,
            self.pdfs,
            self.hyper_params,
            self.mirror_pars,
        ) = _process_fit_instructions(self.fit_instructions)
        self.ndim = len(self.params)

        massformed_idxs = [
            i for i, name in enumerate(self.params) if "massformed" in name
        ]
        mirrored_targets = set(self.mirror_pars.values())
        self._scale_models: bool = (
            len(massformed_idxs) == 1
            and ("agn" not in self.fit_instructions)
            and (self.params[massformed_idxs[0]] not in mirrored_targets)
        )
        self._massformed_idx: int | None = (
            massformed_idxs[0] if self._scale_models else None
        )
        self.sampled_params: list[str] = [
            name for i, name in enumerate(self.params) if i != self._massformed_idx
        ]
        self._z_sampled_idx: int | None = (
            self.sampled_params.index("redshift")
            if "redshift" in self.sampled_params
            else None
        )

    def _load_atlas(self, atlas_path: PathLike) -> None:
        """
        Load the prefiltered, redshift-sorted model grid from an HDF5 file.

        Parameters
        ----------
        atlas_path : PathLike
            The path to the model grid.

        Raises
        ------
        ValueError
            If the fit instructions stored in the atlas file do not match
            ``self.fit_instructions``, if the stored ``phot_units`` is
            unsupported, if ``massformed_factored`` does not match the
            model configuration, or if the stored ``filt_list`` contains
            duplicates or does not match the atlas band count.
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

            factored = bool(file.attrs["massformed_factored"])
            if factored != self._scale_models:
                raise ValueError(
                    f"Atlas massformed_factored={factored} does not match "
                    f"expected scale_models={self._scale_models}."
                )
            massformed_ref = float(file.attrs["massformed_ref"]) if factored else None
            self.physical_fraction = float(file.attrs["physical_fraction"])

            model_atlas = np.ascontiguousarray(file["model_atlas"][:])
            n_valid = model_atlas.shape[0]

            param_samples = np.empty((len(self.sampled_params), n_valid), dtype=float)
            for i, k in enumerate(self.sampled_params):
                param_samples[i] = file[k][:]

            derived_atlas: NDArray[np.float64] | None = None
            derived_vars: tuple[str, ...] = ()
            if "derived" in file:
                derived_grp = file["derived"]
                if self._extra_derived is not False and all(
                    var in derived_grp for var in _ALL_SFH_DERIVED_VARS
                ):
                    derived_vars = _ALL_SFH_DERIVED_VARS
                elif all(var in derived_grp for var in _SFH_DERIVED_VARS):
                    derived_vars = _SFH_DERIVED_VARS
                if derived_vars:
                    derived_atlas = np.empty((n_valid, len(derived_vars)), dtype=float)
                    for j, var in enumerate(derived_vars):
                        derived_atlas[:, j] = derived_grp[var][:]

            line_atlas: NDArray[np.floating] | None = None
            atlas_line_list: tuple[str, ...] | None = None
            if "line_atlas" in file or "line_list" in file.attrs:
                if "line_atlas" not in file or "line_list" not in file.attrs:
                    raise ValueError(
                        "Atlas must contain both `line_atlas` dataset and "
                        "`line_list` attribute."
                    )
                atlas_line_list = _parse_line_list_attr(file.attrs["line_list"])
                if len(set(atlas_line_list)) != len(atlas_line_list):
                    raise ValueError(
                        "Atlas `line_list` contains duplicate line entries."
                    )
                line_atlas = np.ascontiguousarray(file["line_atlas"][:])
                if line_atlas.ndim != 2:
                    raise ValueError("Atlas `line_atlas` must be a 2D array.")
                if line_atlas.shape[0] != n_valid:
                    raise ValueError(
                        f"Atlas `line_atlas` row count ({line_atlas.shape[0]}) does "
                        f"not match `model_atlas` ({n_valid})."
                    )
                if line_atlas.shape[1] != len(atlas_line_list):
                    raise ValueError(
                        f"Atlas `line_atlas` column count ({line_atlas.shape[1]}) "
                        f"does not match `line_list` length ({len(atlas_line_list)})."
                    )

        target_dtype = (
            np.dtype(self._atlas_dtype) if self._atlas_dtype is not None else None
        )
        model_atlas = _coerce_atlas_dtype(model_atlas, target_dtype)
        if line_atlas is not None:
            line_atlas = _coerce_atlas_dtype(line_atlas, target_dtype)

        self.shared_model_atlas = model_atlas
        self.shared_param_samples = param_samples
        self.shared_derived_atlas = derived_atlas
        self.derived_vars = derived_vars
        self.shared_line_atlas = line_atlas
        self.atlas_line_list = atlas_line_list
        self.n_samples = model_atlas.shape[0]

        raw_filt_list = self.model_kwargs.get("filt_list")
        if raw_filt_list is not None:
            atlas_filt_list = tuple(str(f) for f in raw_filt_list)
            if len(atlas_filt_list) != model_atlas.shape[1]:
                raise ValueError(
                    f"Atlas `filt_list` length ({len(atlas_filt_list)}) does not match "
                    f"`model_atlas` band count ({model_atlas.shape[1]})."
                )
            atlas_filt_lookup = {
                _normalise_filt_path(f): idx for idx, f in enumerate(atlas_filt_list)
            }
            if len(atlas_filt_lookup) != len(atlas_filt_list):
                raise ValueError("Atlas `filt_list` contains duplicate filter entries.")
            self.atlas_filt_list = atlas_filt_list
            self._atlas_filt_lookup = atlas_filt_lookup
        else:
            self.atlas_filt_list = None
            self._atlas_filt_lookup = None

        if self._scale_models:
            mf_idx = self._massformed_idx
            mf_limits: tuple[float, float] | None = tuple(self.limits[mf_idx])
            mf_pdf = self.pdfs[mf_idx]
            mf_hp = self.hyper_params[mf_idx]
        else:
            mf_limits = None
            mf_pdf = "uniform"
            mf_hp = None

        self._atlas_cfg = _AtlasConfig(
            params=tuple(self.params),
            sampled_params=tuple(self.sampled_params),
            z_sampled_idx=self._z_sampled_idx,
            massformed_idx=self._massformed_idx,
            massformed_ref=massformed_ref,
            massformed_limits=mf_limits,
            massformed_pdf=mf_pdf,
            massformed_hyper_params=mf_hp,
            scale_models=self._scale_models,
            physical_fraction=self.physical_fraction,
            atlas_phot_units=self.atlas_phot_units,
            atlas_line_list=self.atlas_line_list,
            derived_vars=self.derived_vars,
        )

    def _resolve_single_filt_list(
        self,
        filt_list: ArrayLike,
        context: str = "cat_filt_list",
        norm_cache: dict[PathLike | str, str] | None = None,
    ) -> tuple[list[str], tuple[int, ...] | None]:
        """
        Validate a filter list against the atlas and map band indices.

        Parameters
        ----------
        filt_list : array_like of str or os.PathLike
            Filter curve paths for a catalogue or individual object.
        context : str, optional
            Label used in error messages to identify the offending input.
            By default ``"cat_filt_list"``.
        norm_cache : dict, optional
            Optional cache mapping raw filter paths to normalised path
            strings to avoid repeated filesystem lookups across objects.
            By default ``None``.

        Returns
        -------
        str_items : list of str
            Filter paths normalised to ``str``.
        band_indices : tuple of int or None
            Indices into the atlas photometry columns corresponding to
            ``str_items``, or ``None`` when the filter list is an exact
            ordered match for the full atlas.

        Raises
        ------
        ValueError
            If ``filt_list`` is not a non-empty sequence of valid filter
            paths, contains duplicate entries, references filters absent
            from the atlas, or mismatches the atlas band count when the
            atlas does not record ``filt_list``.
        """
        if isinstance(filt_list, (str, bytes, PathLike)):
            raise ValueError(
                f"{context} must be a sequence of filter paths, not a single "
                f"{type(filt_list).__name__}."
            )
        try:
            raw_items = list(filt_list)
        except TypeError as exc:
            raise ValueError(f"{context} must be an iterable of filter paths.") from exc

        if not raw_items:
            raise ValueError(f"{context} must not be empty.")

        str_items: list[str] = []
        norm_items: list[str] = []
        seen: set[str] = set()
        duplicates: list[str] = []
        for item in raw_items:
            if norm_cache is not None and item in norm_cache:
                norm = norm_cache[item]
            else:
                norm = _normalise_filt_path(item)
                if norm_cache is not None:
                    norm_cache[item] = norm
            str_items.append(str(item))
            if norm in seen:
                duplicates.append(str(item))
            else:
                seen.add(norm)
            norm_items.append(norm)

        if duplicates:
            raise ValueError(
                f"{context} contains duplicate filter entries: {duplicates}."
            )

        n_atlas_bands = int(self.shared_model_atlas.shape[1])
        if self.atlas_filt_list is None or self._atlas_filt_lookup is None:
            if len(str_items) != n_atlas_bands:
                raise ValueError(
                    f"{context} has {len(str_items)} filters, which does not match "
                    f"the atlas band count ({n_atlas_bands})."
                )
            return str_items, None

        missing = [
            raw
            for raw, norm in zip(str_items, norm_items)
            if norm not in self._atlas_filt_lookup
        ]
        if missing:
            raise ValueError(
                f"{context} contains filter(s) not present in the atlas: {missing}. "
                f"Available atlas filters: {list(self.atlas_filt_list)}."
            )

        indices = tuple(self._atlas_filt_lookup[norm] for norm in norm_items)
        if indices == tuple(range(n_atlas_bands)):
            return str_items, None
        return str_items, indices

    def _setup_vars(self):
        """Set up a list of variables to go in the output catalogue."""
        self.vars = self.params.copy()
        use_extra = self._extra_derived is True or (
            self._extra_derived is None
            and all(v in self.derived_vars for v in _EXTRA_SFH_DERIVED_VARS)
        )
        self.vars += list(_ALL_SFH_DERIVED_VARS if use_extra else _SFH_DERIVED_VARS)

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

        cols += ["input_redshift", "log_evidence", "log_evidence_err", "n_eff"]

        if self.full_catalogue and self.photometry_exists:
            if self.load_line_fluxes is not None:
                cols += ["chisq_tot", "chisq_lines", "n_lines"]
            cols += ["chisq_phot", "n_bands"]

        return cols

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
        phot_units: str = "mujy",
        min_n_eff: float | None = 10.0,
        load_line_fluxes: Callable | None = None,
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
            Whether to make the standard upstream `bagpipes` posterior
            plots for each object under ``{out_path}/pipes/plots/{run}``.
            By default ``False``.
        cat_filt_list : array_like, optional
            The ``filt_list``, or a list of ``filt_list`` for the
            catalogue. Each requested filter must exist in the atlas's
            stored ``filt_list``. Any subsets and reordered lists are
            mapped automatically onto the matching atlas columns. When
            ``None`` and ``vary_filt_list=False``, this defaults to the
            atlas's stored ``filt_list``. By default ``None``.
        vary_filt_list : bool, optional
            If ``True``, each object has a different filter list, as
            described in ``cat_filt_list``, which must have
            ``len(cat_filt_list) == len(IDs)`` and contain only subsets
            (in any order) of the atlas's stored ``filt_list``. By default
            ``False``.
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
            data. Posterior files are saved under
            ``{out_path}/pipes/posterior/{run}`` and the summary catalogue
            is written to ``{out_path}/pipes/cats/{run}.fits``, matching
            the `bagpipes` convention. By default ``"."``.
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
        phot_units : str, optional
            Units of the observed photometry returned by ``load_data``
            (``"mujy"`` or ``"ergscma"``). By default ``"mujy"``.
        min_n_eff : float or None, optional
            Threshold below which a single summary warning is emitted if
            any fitted object has a finite Kish effective sample size
            ``n_eff < min_n_eff``. Pass ``None`` (or ``<= 0``) to disable
            the warning. By default ``10.0``.
        load_line_fluxes : callable, optional
            Optional function taking ``ID`` and returning
            ``(line_labels, line_fluxes)`` where ``line_labels`` is a
            sequence of Cloudy line names (or sequences of blended line
            names) and ``line_fluxes`` has shape ``(len(line_labels), 2)``
            with fluxes and uncertainties in erg/s/cm^2. Requires an atlas
            containing ``line_atlas`` and ``line_list``. By default
            ``None``.

        Raises
        ------
        TypeError
            If ``analysis_function`` or ``load_line_fluxes`` is provided
            and is not callable.
        ValueError
            If ``phot_units`` is not ``"ergscma"`` or ``"mujy"``, if
            ``photometry_exists`` is ``False``, if ``load_line_fluxes`` is
            provided without an atlas ``line_atlas``, or if
            ``cat_filt_list`` is missing, malformed, contains duplicates,
            or references filters absent from the atlas.
        """
        if phot_units not in _VALID_PHOT_UNITS:
            raise ValueError(
                f"Unsupported phot_units {phot_units!r}. "
                f"Expected one of {_VALID_PHOT_UNITS}."
            )
        if not photometry_exists:
            raise ValueError("Photometric data is required for AtlasFitter.")
        if analysis_function is not None and not callable(analysis_function):
            raise TypeError("`analysis_function` must be callable or None.")
        if load_line_fluxes is not None:
            if not callable(load_line_fluxes):
                raise TypeError("`load_line_fluxes` must be callable or None.")
            if self.shared_line_atlas is None or self.atlas_line_list is None:
                raise ValueError(
                    "`load_line_fluxes` requires an atlas with `line_atlas` and "
                    "`line_list` metadata."
                )
        self.load_line_fluxes = load_line_fluxes

        self.IDs = np.array(IDs).astype(str)
        self.load_data = load_data
        self.spectrum_exists = spectrum_exists
        self.photometry_exists = photometry_exists
        self.make_plots = make_plots
        if vary_filt_list:
            if self.atlas_filt_list is None:
                raise ValueError(
                    "`vary_filt_list=True` requires an atlas with `filt_list` "
                    "recorded in `model_kwargs`."
                )
            if cat_filt_list is None:
                raise ValueError(
                    "`cat_filt_list` must be provided when `vary_filt_list=True`."
                )
            if isinstance(cat_filt_list, (str, bytes, PathLike)):
                raise ValueError(
                    "`cat_filt_list` must be a sequence of per-object filter lists "
                    "when `vary_filt_list=True`."
                )
            raw_cat_filts = list(cat_filt_list)
            if len(raw_cat_filts) != len(self.IDs):
                raise ValueError(
                    "A variable filter list must have the same number of elements "
                    "as the list of IDs."
                )
            resolved_cat_filt_list: list[list[str]] | None = []
            per_obj_band_indices: list[tuple[int, ...] | None] | None = []
            path_norm_cache: dict[PathLike | str, str] = {}
            for obj_idx, (obj_id, obj_fl) in enumerate(zip(self.IDs, raw_cat_filts)):
                fl_strs, b_idx = self._resolve_single_filt_list(
                    obj_fl,
                    context=f"cat_filt_list[{obj_idx}] (ID={obj_id!r})",
                    norm_cache=path_norm_cache,
                )
                resolved_cat_filt_list.append(fl_strs)
                per_obj_band_indices.append(b_idx)
            fixed_filt_list: list[str] | None = None
            fixed_band_indices: tuple[int, ...] | None = None
        else:
            if cat_filt_list is None:
                if self.atlas_filt_list is None:
                    raise ValueError(
                        "`cat_filt_list` must be provided when the atlas does not "
                        "record `filt_list`."
                    )
                fixed_filt_list = list(self.atlas_filt_list)
                fixed_band_indices = None
            else:
                fixed_filt_list, fixed_band_indices = self._resolve_single_filt_list(
                    cat_filt_list, context="cat_filt_list"
                )
            resolved_cat_filt_list = None
            per_obj_band_indices = None

        self.redshifts = redshifts
        self.redshift_range = redshift_range
        self.run = run
        self.analysis_function = analysis_function
        self.n_posterior = n_posterior
        self.full_catalogue = full_catalogue
        self.load_indices = load_indices
        self.index_list = index_list

        self.n_objects = len(self.IDs)
        self.cat = None
        self.vars = None

        posterior_parent_path = self.out_path / "pipes" / "posterior" / self.run
        posterior_parent_path.mkdir(exist_ok=True, parents=True)
        if self.overwrite:
            for file in posterior_parent_path.iterdir():
                if file.is_file():
                    file.unlink()

        self._setup_vars()
        col_names = self._setup_colnames()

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
            and fixed_filt_list is not None
        ):
            eff_wavs = np.asarray(
                filters.filter_set(fixed_filt_list).eff_wavs, dtype=float
            )

        spec_gen_model_kwargs = dict(self.model_kwargs)
        if not vary_filt_list and fixed_filt_list is not None:
            spec_gen_model_kwargs["filt_list"] = list(fixed_filt_list)

        z_iter = (
            self.redshifts
            if hasattr(self.redshifts, "__iter__")
            else repeat(self.redshifts if self.redshifts is not None else None)
        )

        # Fast in-process path when n_proc == 1 (no Pool or SharedMemory overhead)
        if n_proc == 1:
            local_spec_gen: BagpipesSpecGenerator | None = None
            if not vary_filt_list:
                if (
                    self._local_spec_gen is None
                    or self._local_spec_gen.model_kwargs.get("filt_list")
                    != spec_gen_model_kwargs.get("filt_list")
                ):
                    self._local_spec_gen = BagpipesSpecGenerator(
                        fit_instructions=self.fit_instructions, **spec_gen_model_kwargs
                    )
                local_spec_gen = self._local_spec_gen

            filt_iter = (
                resolved_cat_filt_list if vary_filt_list else repeat(fixed_filt_list)
            )
            band_idx_iter = (
                per_obj_band_indices if vary_filt_list else repeat(fixed_band_indices)
            )
            fit_data = [
                fit_object(
                    ID=obj_id,
                    atlas_cfg=self._atlas_cfg,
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
                    vary_filt_list=vary_filt_list,
                    fit_instructions_str=fit_instructions_str,
                    eff_wavs=eff_wavs,
                    model_atlas=self.shared_model_atlas,
                    param_samples=self.shared_param_samples,
                    derived_atlas=self.shared_derived_atlas,
                    spec_gen=local_spec_gen,
                    phot_units=phot_units,
                    band_indices=b_idx,
                    make_plots=self.make_plots,
                    analysis_function=self.analysis_function,
                    load_line_fluxes=self.load_line_fluxes,
                    line_atlas=self.shared_line_atlas,
                )
                for obj_id, fl, z_val, b_idx in tqdm(
                    zip(self.IDs, filt_iter, z_iter, band_idx_iter),
                    total=self.n_objects,
                )
            ]
        else:
            worker_cfg = {
                "atlas_cfg": self._atlas_cfg,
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
                "model_kwargs": spec_gen_model_kwargs,
                "run": self.run,
                "n_posterior": self.n_posterior,
                "full_catalogue": self.full_catalogue,
                "vars": self.vars,
                "rng_seed": self.seed,
                "vary_filt_list": vary_filt_list,
                "cat_filt_list": None if vary_filt_list else fixed_filt_list,
                "eff_wavs": eff_wavs,
                "phot_units": phot_units,
                "make_plots": self.make_plots,
                "analysis_function": self.analysis_function,
                "load_line_fluxes": self.load_line_fluxes,
            }

            self.initialise_process_pool(n_proc, worker_cfg=worker_cfg)

            tasks = zip(
                self.IDs,
                resolved_cat_filt_list if vary_filt_list else repeat(None),
                z_iter,
                per_obj_band_indices if vary_filt_list else repeat(fixed_band_indices),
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
        if min_n_eff is not None and min_n_eff > 0.0 and self.n_objects > 0:
            n_eff_vals = np.asarray(self.cat["n_eff"], dtype=float)
            low_mask = np.isfinite(n_eff_vals) & (n_eff_vals < min_n_eff)
            n_low = int(np.sum(low_mask))
            if n_low > 0:
                min_obs = float(np.min(n_eff_vals[low_mask]))
                warnings.warn(
                    f"{n_low}/{self.n_objects} object(s) have low effective "
                    f"sample size n_eff < {min_n_eff:g} (minimum n_eff = "
                    f"{min_obs:.2f}); consider increasing atlas density or "
                    "widening priors.",
                    UserWarning,
                    stacklevel=2,
                )

        cat_path = self.out_path / "pipes" / "cats" / f"{self.run}.fits"
        cat_path.parent.mkdir(parents=True, exist_ok=True)
        self.cat_path = cat_path
        self.cat.write(cat_path, overwrite=self.overwrite)
