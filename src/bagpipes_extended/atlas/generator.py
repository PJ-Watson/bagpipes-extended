"""
A module for generating a grid of bagpipes model outputs.

Parts of the documentation here are copied from
`ACCarnall/bagpipes <https://github.com/ACCarnall/bagpipes>`__, for
clarity, and any use of this module should cite
`Carnall+18 <https://ui.adsabs.harvard.edu/abs/2018MNRAS.480.4379C>`__.
"""

import atexit
import multiprocessing
from collections.abc import Sequence
from copy import deepcopy
from multiprocessing import cpu_count, shared_memory
from multiprocessing.managers import SharedMemoryManager
from os import PathLike
from types import TracebackType
from typing import Self

import h5py
import numpy as np
import psutil
from bagpipes.fitting.prior import prior
from numpy.typing import ArrayLike, DTypeLike
from tqdm import tqdm

from bagpipes_extended._utils import (
    _ALL_SFH_DERIVED_VARS,
    _EXTRA_SFH_DERIVED_VARS,
    _SFH_DERIVED_VARS,
    _VALID_PHOT_UNITS,
    _get_smm_context,
    _process_fit_instructions,
)
from bagpipes_extended.sfh import register_contvz, register_derived_quantities
from bagpipes_extended.specgen import BagpipesSpecGenerator, _resolve_line_indices

__all__ = ["AtlasGenerator"]

_EXTRA_SFH_DERIVED_SET = frozenset(_EXTRA_SFH_DERIVED_VARS)
_derived_vars: tuple[str, ...] = _SFH_DERIVED_VARS


def _extract_sfh_derived(
    sfh,
    out_row: np.ndarray,
    derived_vars: Sequence[str] = _SFH_DERIVED_VARS,
) -> None:
    """
    Populate ``out_row`` with SFH derived quantities (NaN if unphysical).

    Parameters
    ----------
    sfh : `ExtendedSFH`
        Evaluated star formation history instance.
    out_row : ndarray
        The row in the output array to be populated with the derived
        quantities.
    derived_vars : sequence of str, optional
        Ordered names of SFH derived attributes to extract. By default
        the 9 standard `bagpipes` quantities.
    """
    if sfh.unphysical:
        out_row[:] = np.nan
        return

    for j, var in enumerate(derived_vars):
        out_row[j] = getattr(sfh, var)


def _extract_line_fluxes(
    model_gal, line_indices: np.ndarray, out_row: np.ndarray
) -> None:
    """
    Populate ``out_row`` with integrated line fluxes (NaN if invalid).

    Parameters
    ----------
    model_gal : `ExtendedModelGalaxy`
        Evaluated model galaxy instance.
    line_indices : ndarray of intp, shape (n_lines,)
        Indices into `bagpipes.config.line_names` / ``model_gal._em_lines``.
    out_row : ndarray of float, shape (n_lines,)
        Destination row buffer to populate in-place.
    """
    if model_gal.sfh.unphysical or model_gal._em_lines is None:
        out_row[:] = np.nan
        return

    out_row[:] = model_gal._em_lines[line_indices]


def _build_full_param_vector(
    sampled_vec: np.ndarray,
    full_buf: np.ndarray,
    factored_idx: int | None,
    factored_ref: float | None,
    sample_idxs: list[int],
) -> np.ndarray:
    """
    Populate ``full_buf`` with ``sampled_vec`` and any factored mass.

    Parameters
    ----------
    sampled_vec : ndarray of float, shape (sampled_ndim,)
        Physical parameter values for the sampled dimensions.
    full_buf : ndarray of float, shape (ndim,)
        Preallocated output buffer matching the full model parameter list.
    factored_idx : int or None
        Index of the factored ``massformed`` parameter in ``full_buf``.
    factored_ref : float or None
        Reference ``log10`` mass placed at ``factored_idx`` when set.
    sample_idxs : list of int
        Target indices in ``full_buf`` corresponding to ``sampled_vec``.

    Returns
    -------
    ndarray of float, shape (ndim,)
        The updated ``full_buf`` array.
    """
    if factored_idx is None:
        full_buf[:] = sampled_vec
    else:
        full_buf[factored_idx] = factored_ref
        if sample_idxs:
            full_buf[sample_idxs] = sampled_vec
    return full_buf


def init_worker(
    shared_init_params_name: str | None,
    shared_init_params_shape: tuple[int, ...],
    shared_model_atlas_name: str,
    shared_model_atlas_shape: tuple[int, ...],
    fit_instructions: dict,
    model_kwargs: dict,
    prior_args: tuple,
    shared_derived_atlas_name: str | None = None,
    shared_derived_atlas_shape: tuple[int, ...] | None = None,
    full_ndim: int | None = None,
    factored_mass_idx: int | None = None,
    factored_mass_ref: float | None = None,
    shared_line_atlas_name: str | None = None,
    shared_line_atlas_shape: tuple[int, ...] | None = None,
    line_indices: np.ndarray | None = None,
    derived_vars: Sequence[str] = _SFH_DERIVED_VARS,
):
    """
    Initialise global objects within an isolated worker process.

    This function attaches the running process to existing system shared
    memory blocks and creates local instances of the
    `~bagpipes.fitting.prior` and
    `~bagpipes_extended.specgen.BagpipesSpecGenerator` objects.

    Parameters
    ----------
    shared_init_params_name : str
        The unique system name for the shared memory block of parameters.
    shared_init_params_shape : tuple of int
        The shape of the parameters array.
    shared_model_atlas_name : str
        The unique system name for the shared memory block of the model
        atlas.
    shared_model_atlas_shape : tuple of int
        The shape of the model atlas.
    fit_instructions : dict
        A dictionary containing the details of the model, as well as any
        constraints and priors on the parameters.
    model_kwargs : dict
        Any additional keyword arguments to pass to
        `~bagpipes_extended.specgen.ExtendedModelGalaxy`.
    prior_args : tuple
        Arguments required to initialise `~bagpipes.fitting.prior`.
    shared_derived_atlas_name : str | None, optional
        Optional shared memory block name for precomputed SFH derived
        values.
    shared_derived_atlas_shape : tuple of int | None, optional
        Shape of the optional derived-quantities array.
    full_ndim : int | None, optional
        Full number of model parameters including any factored
        ``massformed`` parameter.
    factored_mass_idx : int | None, optional
        Column index of a factored ``massformed`` parameter fixed to
        ``factored_mass_ref`` during atlas generation.
    factored_mass_ref : float | None, optional
        Reference ``log10`` mass used when ``factored_mass_idx`` is set.
    shared_line_atlas_name : str | None, optional
        Optional shared memory block name for precomputed emission-line
        fluxes.
    shared_line_atlas_shape : tuple of int | None, optional
        Shape of the optional emission-line atlas array.
    line_indices : ndarray of intp | None, optional
        Indices into `bagpipes.config.line_names` corresponding to columns
        of ``shared_line_atlas``.
    derived_vars : sequence of str, optional
        Ordered names of SFH derived quantities to store in
        ``shared_derived_atlas``. By default the 9 standard `bagpipes`
        quantities.
    """

    global _threadpool_limiter
    try:
        from threadpoolctl import threadpool_limits

        _threadpool_limiter = threadpool_limits(limits=1)
    except ImportError:
        _threadpool_limiter = None

    global shm_init_params, shared_init_params
    if shared_init_params_name is not None:
        shm_init_params = shared_memory.SharedMemory(
            name=shared_init_params_name, create=False
        )
        atexit.register(shm_init_params.close)
        shared_init_params = np.ndarray(
            shared_init_params_shape, dtype=float, buffer=shm_init_params.buf
        )
    else:
        shm_init_params = None
        shared_init_params = np.empty(shared_init_params_shape, dtype=float)

    global shm_model_atlas, shared_model_atlas
    shm_model_atlas = shared_memory.SharedMemory(
        name=shared_model_atlas_name, create=False
    )
    atexit.register(shm_model_atlas.close)
    shared_model_atlas = np.ndarray(
        shared_model_atlas_shape, dtype=float, buffer=shm_model_atlas.buf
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

    global shm_line_atlas, shared_line_atlas, _line_indices
    if shared_line_atlas_name is not None and shared_line_atlas_shape is not None:
        shm_line_atlas = shared_memory.SharedMemory(
            name=shared_line_atlas_name, create=False
        )
        atexit.register(shm_line_atlas.close)
        shared_line_atlas = np.ndarray(
            shared_line_atlas_shape, dtype=float, buffer=shm_line_atlas.buf
        )
        _line_indices = np.asarray(line_indices, dtype=np.intp)
    else:
        shm_line_atlas = None
        shared_line_atlas = None
        _line_indices = None

    global _derived_vars
    _derived_vars = tuple(derived_vars)
    if "contvz" in fit_instructions:
        register_contvz()
    if any(var in _EXTRA_SFH_DERIVED_SET for var in _derived_vars):
        register_derived_quantities()

    global spec_generator
    spec_generator = BagpipesSpecGenerator(
        fit_instructions=fit_instructions, **model_kwargs
    )

    global prior_inst
    prior_inst = prior(*prior_args)

    global _factored_mass_idx, _factored_mass_ref, _sample_idxs, _full_param_buf
    _factored_mass_idx = factored_mass_idx
    _factored_mass_ref = factored_mass_ref
    ndim = full_ndim if full_ndim is not None else shared_init_params_shape[1]
    _sample_idxs = [i for i in range(ndim) if i != factored_mass_idx]
    _full_param_buf = np.empty(ndim, dtype=float)


def worker_process_batch(bounds: tuple[int, int]) -> int:
    """
    Process a batch of model galaxies and fill in the shared arrays.

    Transforms the unit cube-sampled parameters to physical parameters,
    and updates the process instance of
    `~bagpipes_extended.specgen.BagpipesSpecGenerator`. The output
    values are placed directly into the shared model atlas.

    Parameters
    ----------
    bounds : tuple[int, int]
        The row indices (start, stop) corresponding to the batch being
        processed.

    Returns
    -------
    int
        The number of samples processed.
    """

    start, stop = bounds

    for idx in range(start, stop):
        sampled_vec = prior_inst.transform(shared_init_params[idx])
        shared_init_params[idx] = sampled_vec
        full_vec = _build_full_param_vector(
            sampled_vec,
            _full_param_buf,
            _factored_mass_idx,
            _factored_mass_ref,
            _sample_idxs,
        )
        spec_generator.sample_phot(
            full_vec,
            out=shared_model_atlas[idx],
            compute_lines=shared_line_atlas is not None,
        )

        if shared_derived_atlas is not None:
            _extract_sfh_derived(
                spec_generator.model_gal.sfh,
                shared_derived_atlas[idx],
                derived_vars=_derived_vars,
            )
        if shared_line_atlas is not None:
            _extract_line_fluxes(
                spec_generator.model_gal, _line_indices, shared_line_atlas[idx]
            )

    return stop - start


class AtlasGenerator:
    """
    An extension to ACCarnall/bagpipes, optimised for speed.

    The original sampling technique used by
    `bagpipes <https://bagpipes.readthedocs.io>`__ is the MultiNest code
    (`Feroz+08 <https://ui.adsabs.harvard.edu/abs/2008MNRAS.384..449F>`__).
    Whilst accurate, it is computationally expensive. This code implements
    a Bayesian grid search method instead, trading off speed against
    storage space and accuracy. Rather than calculating or updating the
    model spectra on the fly, we pre-generate a large grid of model
    observables (i.e. flux density in a set of photometric filters). For
    each source, the sampling is thus reduced to a simple array
    evaluation. This method is best-suited to spatially-resolved studies,
    whereby a large number of sources are expected to lie in a similar
    region of the parameter space.

    Parameters
    ----------
    fit_instructions : dict
        A dictionary containing the details of the model, as well as any
        constraints and priors on the parameters.
    filt_list : list, optional
        A list of paths to filter curve files, which should contain a
        column of wavelengths in angstroms followed by a column of
        transmitted fraction values. Only needed for photometric data.
    spec_wavs : `ArrayLike`, optional
        An array of wavelengths at which spectral fluxes should be
        returned. Only required if spectroscopic output is desired.
    spec_units : str, optional
        The units the output spectrum will be returned in. The default
        is “ergscma” for ergs per second per centimetre squared per
        angstrom, but it can also be set to “mujy” for microjanskys.
    phot_units : str, optional
        The output units of the generated model photometry: ``"ergscma"``
        (default) for ergs per second per centimetre squared per angstrom,
        or ``"mujy"`` for microjanskys.
    index_list : list | None, optional
        A list of ``dict`` containing definitions for spectral indices,
        by default ``None``.
    line_list : sequence of str, optional
        Optional sequence of unique Cloudy emission-line names (from
        `bagpipes.config.line_names`) whose integrated fluxes are stored in
        ``line_atlas``. Requires ``"nebular"`` in ``fit_instructions``.
        By default ``None``.
    extra_derived : bool, optional
        If ``True``, register and store the extended SFH derived quantities
        (``sfr10``, ``sfr100``, ``tform10``, ``tform50``, ``tform90``) in
        addition to the 9 standard `bagpipes` quantities. By default
        ``False``.

    Attributes
    ----------
    model_components : dict
        A dictionary containing information about the model to be
        generated.
    prior : `bagpipes.fitting.prior`
        An object containing the joint prior distribution of the
        model parameters.
    params : list
        The model parameters to be varied.
    limits : list
        The limits for varying parameters.
    pdfs : list
        The probability densities of parameters within their limits.
    hyper_params : list
        The hyperparameters of prior distributions.
    mirror_pars : dict
        Parameters which mirror another parameter.
    ndim : int
        The dimensionality of the fit, i.e. ``len(params)``.
    param_vectors : ArrayLike
        A 2D array containing N samples of ``ndim`` parameters.
    model_atlas : ArrayLike
        A 2D array, containing for each of the N samples the expected
        photometry for each of the filters in ``filt_list``.
    derived_atlas : ArrayLike | None
        Optional 2D array of shape ``(N, len(derived_vars))`` populated
        when ``gen_samples(..., store_derived=True)`` is called.
    derived_vars : tuple of str
        Ordered names of SFH derived quantities stored in
        ``derived_atlas`` (9 standard quantities by default, or 14 when
        ``extra_derived=True``).
    line_atlas : ArrayLike | None
        Optional 2D array of shape ``(N, len(line_list))`` holding
        integrated emission-line fluxes in erg/s/cm^2 when ``line_list``
        is provided.

    Warnings
    --------
    Currently, only photometric data is supported. Generating a model grid
    for spectroscopic data will not work.

    Notes
    -----
    For this method to provide an accurate estimate of the posterior
    distribution, the N-dimensional parameter space must be well-sampled.
    Increasing the sampling density comes with a corresponding increase in
    storage space, and can lead to memory errors if not careful.
    """

    def __init__(
        self,
        fit_instructions: dict,
        filt_list: list | None = None,
        spec_wavs: ArrayLike | None = None,
        spec_units: str = "ergscma",
        phot_units: str = "ergscma",
        index_list: str | None = None,
        line_list: Sequence[str] | None = None,
        extra_derived: bool = False,
    ):
        if phot_units not in _VALID_PHOT_UNITS:
            raise ValueError(
                f"Unsupported phot_units {phot_units!r}. "
                f"Expected one of {_VALID_PHOT_UNITS}."
            )

        self.smm: SharedMemoryManager | None = None
        self._process_pool: multiprocessing.pool.Pool | None = None
        self.shm_init_params = None
        self.shm_model_atlas = None
        self.shm_derived_atlas = None
        self.shm_line_atlas = None

        self.fit_instructions = deepcopy(fit_instructions)
        self.model_components = deepcopy(fit_instructions)
        self.extra_derived = bool(extra_derived)
        self.derived_vars: tuple[str, ...] = (
            _ALL_SFH_DERIVED_VARS if self.extra_derived else _SFH_DERIVED_VARS
        )
        if "contvz" in self.fit_instructions:
            register_contvz()
        if self.extra_derived:
            register_derived_quantities()

        if line_list is not None:
            if isinstance(line_list, (str, bytes)):
                raise ValueError(
                    "`line_list` must be a sequence of Cloudy line names, "
                    f"not a single {type(line_list).__name__}."
                )
            raw_lines = [str(name) for name in line_list]
            if not raw_lines:
                raise ValueError("`line_list` must not be empty.")
            if "nebular" not in self.fit_instructions:
                raise ValueError(
                    "`line_list` requires a 'nebular' component in `fit_instructions`."
                )
            indices = _resolve_line_indices(raw_lines)
            if len(indices) != len(raw_lines):
                raise ValueError("`line_list` must not contain duplicate line names.")
            self.line_list: tuple[str, ...] | None = tuple(raw_lines)
            self._line_indices: np.ndarray | None = np.asarray(indices, dtype=np.intp)
        else:
            self.line_list = None
            self._line_indices = None

        self._process_fit_instructions()

        massformed_idxs = [
            i for i, name in enumerate(self.params) if "massformed" in name
        ]
        mirrored_targets = set(self.mirror_pars.values())
        can_factor = (
            len(massformed_idxs) == 1
            and "agn" not in self.fit_instructions
            and self.params[massformed_idxs[0]] not in mirrored_targets
        )
        if can_factor:
            mf_idx = massformed_idxs[0]
            self._factored_mass_idx: int | None = mf_idx
            self._factored_mass_ref: float | None = 0.5 * (
                float(self.limits[mf_idx][0]) + float(self.limits[mf_idx][1])
            )
        else:
            self._factored_mass_idx = None
            self._factored_mass_ref = None

        self._sample_idxs: list[int] = [
            i for i in range(self.ndim) if i != self._factored_mass_idx
        ]
        self.sampled_params: list[str] = [self.params[i] for i in self._sample_idxs]
        self.sampled_ndim: int = len(self.sampled_params)
        self._sampled_limits = [self.limits[i] for i in self._sample_idxs]
        self._sampled_pdfs = [self.pdfs[i] for i in self._sample_idxs]
        self._sampled_hyper_params = [self.hyper_params[i] for i in self._sample_idxs]

        self.prior = prior(
            self._sampled_limits, self._sampled_pdfs, self._sampled_hyper_params
        )

        self._model_kwargs = {
            "filt_list": filt_list,
            "spec_wavs": spec_wavs,
            "index_list": index_list,
            "spec_units": spec_units,
            "phot_units": phot_units,
        }

        self.param_vectors = None
        self.model_atlas = None
        self.derived_atlas = None
        self.line_atlas = None

    def __enter__(self) -> Self:
        """
        Enter the runtime context manager framework.

        Returns
        -------
        Self
            The current class instance.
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
        """
        Ensure that any shared objects are terminated correctly.
        """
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
        Exit the runtime context manager framework.

        Cleans up and tears down background resources safely.
        """
        self.__del__()

    def close(self) -> None:
        """
        A method to explicitly destroy the object.
        """
        self.__del__()

    def initialise_process_pool(self, cpu_count: int) -> None:
        """
        Initialise a pool of processes.

        Any existing pool on this instance is closed before creating a new
        one.

        Parameters
        ----------
        cpu_count : int
            The number of processes to create.
        """
        self._close_process_pool()

        derived_name = (
            self.shm_derived_atlas.name if self.shm_derived_atlas is not None else None
        )
        derived_shape = (
            self.derived_atlas.shape if self.derived_atlas is not None else None
        )
        line_name = (
            self.shm_line_atlas.name if self.shm_line_atlas is not None else None
        )
        line_shape = self.line_atlas.shape if self.line_atlas is not None else None

        params_name = (
            self.shm_init_params.name if self.shm_init_params is not None else None
        )
        self._process_pool = multiprocessing.Pool(
            processes=cpu_count,
            initializer=init_worker,
            initargs=(
                params_name,
                self.param_vectors.shape,
                self.shm_model_atlas.name,
                self.model_atlas.shape,
                self.fit_instructions,
                self._model_kwargs,
                (self._sampled_limits, self._sampled_pdfs, self._sampled_hyper_params),
                derived_name,
                derived_shape,
                self.ndim,
                self._factored_mass_idx,
                self._factored_mass_ref,
                line_name,
                line_shape,
                self._line_indices,
                self.derived_vars,
            ),
        )

    @property
    def process_pool(self) -> multiprocessing.pool.Pool | None:
        """
        The pool of workers for all multiprocessing (read-only).

        Returns
        -------
        multiprocessing.Pool
            The pool of workers.
        """
        return self._process_pool

    @process_pool.setter
    def process_pool(self, value: None = None):  # numpydoc ignore=GL08
        raise AttributeError(
            "`self.process_pool` cannot be set directly. Initialise this "
            "attribute using `self.initialise_process_pool(cpu_count)` instead."
        )

    def _check_memory(
        self, n_samples: int, n_output: int, n_derived: int = 0, n_lines: int = 0
    ) -> None:
        """
        Check that there is sufficient free RAM available.

        This should be done before any array allocation.

        Parameters
        ----------
        n_samples : int
            The number of models to be generated.
        n_output : int
            The number of output variables, e.g. the number of photometric
            bands and a flag to indicate an unphysical SFH.
        n_derived : int, optional
            The number of derived parameters to store, by default ``0``.
        n_lines : int, optional
            The number of emission lines to store, by default ``0``.

        Raises
        ------
        MemoryError
            If the amount of memory requested exceeds the current amount
            available.
        """
        itemsize = np.dtype(float).itemsize
        total_req = (
            n_samples * (self.sampled_ndim + n_output + n_derived + n_lines) * itemsize
        )
        total_avail = psutil.virtual_memory().available

        if total_req > total_avail:
            raise MemoryError(
                "The required memory would exceed the amount available. "
                "Try reducing the number of samples."
            )

    def _fill_unit_cube(
        self, target: np.ndarray[np.floating], sampling: str = "random"
    ) -> None:
        """
        Populate `target` with samples in [0, 1)^ndim.

        Parameters
        ----------
        target : ndarray of floats, shape (n_samples, ndim)
            The array in which the samples will be stored, updated
            in-place.
        sampling : {"random", "lhs", "sobol"}, optional
            Unit-hypercube sampling strategy, by default ``"random"``.

        Raises
        ------
        ValueError
            If the sampling method is not recognised.
        """
        n_samples = target.shape[0]
        d_eff = target.shape[1]
        if d_eff == 0:
            return

        if sampling == "random":
            self.rng.random(dtype=float, out=target)
            return

        from scipy.stats import qmc

        if sampling == "lhs":
            try:
                sampler = qmc.LatinHypercube(d=d_eff, rng=self.rng)
            except TypeError:
                sampler = qmc.LatinHypercube(d=d_eff, seed=self.rng)
            target[:] = sampler.random(n=n_samples)
        elif sampling == "sobol":
            try:
                sampler = qmc.Sobol(d=d_eff, scramble=True, rng=self.rng)
            except TypeError:
                sampler = qmc.Sobol(d=d_eff, scramble=True, seed=self.rng)
            target[:] = sampler.random(n=n_samples)
        else:
            raise ValueError(
                f"Unknown sampling method {sampling!r}. "
                "Expected one of 'random', 'lhs', or 'sobol'."
            )

    def initialise_shared_memory(
        self,
        n_samples: int,
        n_output: int,
        sampling: str = "random",
        store_derived: bool = False,
    ) -> None:
        """
        Initialise the shared memory arrays for multiprocessing.

        Constructs one array for the sampled parameter vectors, one to hold
        the model photometry, and optionally one for derived SFH
        quantities.

        Parameters
        ----------
        n_samples : int
            The number of models to be generated.
        n_output : int
            The number of output variables, e.g. the number of photometric
            bands and a flag to indicate an unphysical SFH.
        sampling : {"random", "lhs", "sobol"}, optional
            Unit-hypercube sampling strategy, by default ``"random"``.
        store_derived : bool, optional
            If ``True``, allocate a shared array for SFH derived
            quantities.

        Raises
        ------
        MemoryError
            If the amount of memory requested exceeds the current amount
            available.
        """
        n_derived = len(self.derived_vars) if store_derived else 0
        n_lines = len(self.line_list) if self.line_list is not None else 0
        self._check_memory(n_samples, n_output, n_derived, n_lines)

        if self.smm is None:
            self.smm = SharedMemoryManager(ctx=_get_smm_context())
            self.smm.start()

        itemsize = np.dtype(float).itemsize

        if n_samples * self.sampled_ndim > 0:
            self.shm_init_params = self.smm.SharedMemory(
                size=n_samples * self.sampled_ndim * itemsize
            )
            self.param_vectors = np.ndarray(
                (n_samples, self.sampled_ndim),
                dtype=float,
                buffer=self.shm_init_params.buf,
            )
            self._fill_unit_cube(self.param_vectors, sampling=sampling)
        else:
            self.shm_init_params = None
            self.param_vectors = np.empty((n_samples, self.sampled_ndim), dtype=float)

        self.shm_model_atlas = self.smm.SharedMemory(
            size=n_samples * n_output * itemsize
        )
        self.model_atlas = np.ndarray(
            (n_samples, n_output), dtype=float, buffer=self.shm_model_atlas.buf
        )

        if store_derived:
            self.shm_derived_atlas = self.smm.SharedMemory(
                size=n_samples * n_derived * itemsize
            )
            self.derived_atlas = np.ndarray(
                (n_samples, n_derived), dtype=float, buffer=self.shm_derived_atlas.buf
            )
        else:
            self.shm_derived_atlas = None
            self.derived_atlas = None

        if n_lines > 0:
            self.shm_line_atlas = self.smm.SharedMemory(
                size=n_samples * n_lines * itemsize
            )
            self.line_atlas = np.ndarray(
                (n_samples, n_lines), dtype=float, buffer=self.shm_line_atlas.buf
            )
        else:
            self.shm_line_atlas = None
            self.line_atlas = None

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

    def gen_samples(
        self,
        n_samples: int = 10,
        seed: int | None = 2744,
        parallel: int = 0,
        sampling: str = "random",
        store_derived: bool = True,
    ) -> None:
        """
        Generate a model grid from a sampling of the joint prior volume.

        Parameters
        ----------
        n_samples : int, optional
            The number of samples to generate. By default 10, although a
            useful number will typically be > 10^5.
        seed : int | None, optional
            The seed for the random sampling, by default 2744. If None,
            then a new seed will be generated each time this method is
            called.
        parallel : int, optional
            The number of processes to use when generating the model grid.
            By default this is 0, and the code will run on a single
            process. If set to an integer less than 0, this will run on
            the number of cores returned by `multiprocessing.cpu_count`.
        sampling : {"random", "lhs", "sobol"}, optional
            Unit-hypercube sampling strategy. ``"lhs"`` (Latin Hypercube)
            or ``"sobol"`` provide lower-discrepancy coverage than
            pseudorandom sampling. Default is ``"random"``.
        store_derived : bool, optional
            If ``True``, compute and retain the SFH derived quantities
            listed in ``self.derived_vars`` for every model in
            ``self.derived_atlas``. Default is ``True``.

        Notes
        -----
        If ``spec_wavs`` or ``index_list`` were passed as arguments during
        class initialisation, an error will be raised (until I get around
        to implementing them).
        """

        n_samples = int(n_samples)

        if self._model_kwargs["filt_list"] is not None:
            n_output = len(self._model_kwargs["filt_list"]) + 1
        elif self._model_kwargs["spec_wavs"] is not None:
            raise NotImplementedError(
                "Spectroscopic sampling is currently unsupported. "
                "This is more complicated than photometry (see `noise' and `calib' "
                "keys), and may be implemented at a later stage."
            )
        elif self._model_kwargs["index_list"] is not None:
            raise NotImplementedError(
                "Line index sampling is currently unsupported. "
                "This seems to be a rarely used part of bagpipes, and is unlikely "
                "to be implemented."
            )
        else:
            raise ValueError(
                "No `filt_list` provided for photometric atlas generation."
            )

        self.rng = np.random.default_rng(seed=seed)

        if parallel < 0:
            self.n_proc = cpu_count()
        elif parallel == 0:
            self.n_proc = 1
        else:
            self.n_proc = parallel

        print(
            f"Generating {n_samples} samples using {self.n_proc} process"
            f"{'es' if self.n_proc > 1 else ''}, "
            f"with {self.ndim} free parameters."
        )

        # Path for single-core runs (no Pool or SharedMemoryManager)
        if self.n_proc == 1:
            n_derived = len(self.derived_vars) if store_derived else 0
            n_lines = len(self.line_list) if self.line_list is not None else 0
            self._check_memory(n_samples, n_output, n_derived, n_lines)

            self.param_vectors = np.empty((n_samples, self.sampled_ndim), dtype=float)
            self._fill_unit_cube(self.param_vectors, sampling=sampling)
            self.model_atlas = np.empty((n_samples, n_output), dtype=float)
            self.derived_atlas = (
                np.empty((n_samples, n_derived), dtype=float) if store_derived else None
            )
            self.line_atlas = (
                np.empty((n_samples, n_lines), dtype=float) if n_lines > 0 else None
            )

            local_spec_gen = BagpipesSpecGenerator(
                fit_instructions=self.fit_instructions, **self._model_kwargs
            )
            full_buf = np.empty(self.ndim, dtype=float)
            update_step = max(1, min(250, n_samples // 100 or 1))
            with tqdm(total=n_samples, mininterval=0.1) as pbar:
                for start in range(0, n_samples, update_step):
                    stop = min(start + update_step, n_samples)
                    for idx in range(start, stop):
                        sampled_vec = self.prior.transform(self.param_vectors[idx])
                        self.param_vectors[idx] = sampled_vec
                        full_vec = _build_full_param_vector(
                            sampled_vec,
                            full_buf,
                            self._factored_mass_idx,
                            self._factored_mass_ref,
                            self._sample_idxs,
                        )
                        self.model_atlas[idx] = local_spec_gen.sample_phot(
                            full_vec, compute_lines=self.line_atlas is not None
                        )
                        if self.derived_atlas is not None:
                            _extract_sfh_derived(
                                local_spec_gen.model_gal.sfh,
                                self.derived_atlas[idx],
                                derived_vars=self.derived_vars,
                            )
                        if self.line_atlas is not None:
                            _extract_line_fluxes(
                                local_spec_gen.model_gal,
                                self._line_indices,
                                self.line_atlas[idx],
                            )
                    pbar.update(stop - start)
            return

        self.initialise_shared_memory(
            n_samples,
            n_output,
            sampling=sampling,
            store_derived=store_derived,
        )

        self.initialise_process_pool(self.n_proc)

        batch_size = max(1, n_samples // (self.n_proc * 40))
        batches = [
            (i, min(i + batch_size, n_samples)) for i in range(0, n_samples, batch_size)
        ]
        with tqdm(total=n_samples, mininterval=0.1) as pbar:
            for count in self.process_pool.imap_unordered(
                worker_process_batch, batches
            ):
                pbar.update(count)

    def write_samples(
        self,
        filepath: PathLike,
        atlas_dtype: DTypeLike | None = None,
    ) -> None:
        """
        Write the prefiltered, redshift-sorted grid to an HDF5 file.

        Unphysical and non-finite models are dropped, the trailing flag
        column is stripped, and surviving rows are sorted by ascending
        ``"redshift"`` when redshift is a sampled parameter. Only the
        sampled parameter columns are written. When a single linear
        ``massformed`` parameter was factored out, its reference value and
        name are stored in HDF5 attributes.

        Parameters
        ----------
        filepath : PathLike
            The path to which the grid will be written.
        atlas_dtype : DTypeLike | None, optional
            Optional dtype cast for ``model_atlas`` on disk (e.g.
            ``np.float32`` to halve file size). Default is ``None``
            (preserve native ``float64``).
        """

        if self.param_vectors is None or self.model_atlas is None:
            return

        valid_mask = (self.model_atlas[:, -1] != 1.0) & np.all(
            np.isfinite(self.model_atlas), axis=-1
        )
        if self.line_atlas is not None:
            valid_mask &= np.all(np.isfinite(self.line_atlas), axis=-1)
        valid_idx = np.flatnonzero(valid_mask)

        if "redshift" in self.sampled_params:
            z_col = self.sampled_params.index("redshift")
            valid_idx = valid_idx[np.argsort(self.param_vectors[valid_idx, z_col])]

        atlas_out = np.ascontiguousarray(self.model_atlas[valid_idx, :-1])
        if atlas_dtype is not None:
            atlas_out = atlas_out.astype(atlas_dtype, copy=False)

        line_atlas_out = None
        if self.line_atlas is not None:
            line_atlas_out = np.ascontiguousarray(self.line_atlas[valid_idx])
            if atlas_dtype is not None:
                line_atlas_out = line_atlas_out.astype(atlas_dtype, copy=False)

        n_generated = int(self.model_atlas.shape[0])
        n_physical = int(valid_idx.size)

        with h5py.File(filepath, "w") as file:
            # Necessary for converting large arrays to strings
            np.set_printoptions(threshold=10**7)
            file.attrs["fit_instructions"] = str(self.fit_instructions)
            file.attrs["model_kwargs"] = str(self._model_kwargs)
            np.set_printoptions(threshold=10**4)

            file.attrs["n_generated"] = n_generated
            file.attrs["n_physical"] = n_physical
            file.attrs["physical_fraction"] = (
                float(n_physical / n_generated) if n_generated > 0 else 0.0
            )
            file.attrs["massformed_factored"] = bool(
                self._factored_mass_idx is not None
            )
            if self._factored_mass_idx is not None:
                file.attrs["massformed_ref"] = float(self._factored_mass_ref)
                file.attrs["massformed_param"] = self.params[self._factored_mass_idx]

            for i, k in enumerate(self.sampled_params):
                # Fancy indexing yields a contiguous 1D array for fast HDF5 writes
                file.create_dataset(k, data=self.param_vectors[valid_idx, i])

            file.create_dataset("model_atlas", data=atlas_out)

            if self.derived_atlas is not None:
                derived_grp = file.create_group("derived")
                for j, var in enumerate(self.derived_vars):
                    derived_grp.create_dataset(
                        var, data=self.derived_atlas[valid_idx, j]
                    )

            if line_atlas_out is not None and self.line_list is not None:
                file.attrs["line_list"] = str(list(self.line_list))
                file.create_dataset("line_atlas", data=line_atlas_out)
