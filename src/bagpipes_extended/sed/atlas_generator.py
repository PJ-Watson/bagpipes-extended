"""
A module for generating a grid of bagpipes model outputs.

Parts of the documentation here are copied from
`ACCarnall/bagpipes <https://github.com/ACCarnall/bagpipes>`__, for
clarity, and any use of this module should cite
`Carnall+18 <https://ui.adsabs.harvard.edu/abs/2018MNRAS.480.4379C>`__.
"""

import atexit
import multiprocessing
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

from bagpipes_extended.sed import _SFH_DERIVED_VARS, _VALID_PHOT_UNITS
from bagpipes_extended.sed.specgen import BagpipesSpecGenerator

__all__ = ["AtlasGenerator"]


def _extract_sfh_derived(sfh, out_row: np.ndarray) -> None:
    """
    Populate `out_row` with SFH derived quantities (NaN if unphysical).

    Parameters
    ----------
    out_row : ndarray
        The row in the shared memory array to be populated with the derived
        quantities.
    """
    if sfh.unphysical:
        out_row[:] = np.nan
        return

    # Bagpipes 1.5.0 computes derived quantities lazily on attribute access;
    # Bagpipes 1.3.6 requires calling _calculate_derived_quantities() explicitly.
    if not hasattr(type(sfh), "derived_quantities"):
        sfh._calculate_derived_quantities()

    for j, var in enumerate(_SFH_DERIVED_VARS):
        out_row[j] = getattr(sfh, var)


def init_worker(
    shared_init_params_name: str,
    shared_init_params_shape: tuple[int, ...],
    shared_model_atlas_name: str,
    shared_model_atlas_shape: tuple[int, ...],
    fit_instructions: dict,
    model_kwargs: dict,
    prior_args: tuple,
    shared_derived_atlas_name: str | None = None,
    shared_derived_atlas_shape: tuple[int, ...] | None = None,
):
    """
    Initialize global objects within an isolated worker process.

    This function attaches the running process to existing system shared
    memory blocks and creates local instances of the
    `~bagpipes.fitting.prior` and
    `~bagpipes_extended.sed.specgen.BagpipesSpecGenerator` objects.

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
        `~bagpipes_extended.sed.specgen.ExtendedModelGalaxy`.
    prior_args : tuple
        Arguments required to initialise `~bagpipes.fitting.prior`.
    shared_derived_atlas_name : str | None, optional
        Optional shared memory block name for precomputed SFH derived values.
    shared_derived_atlas_shape : tuple of int | None, optional
        Shape of the optional derived-quantities array.
    """

    global _threadpool_limiter
    try:
        from threadpoolctl import threadpool_limits

        _threadpool_limiter = threadpool_limits(limits=1)
    except ImportError:
        _threadpool_limiter = None

    global shm_init_params, shared_init_params
    shm_init_params = shared_memory.SharedMemory(
        name=shared_init_params_name, create=False
    )
    atexit.register(shm_init_params.close)
    shared_init_params = np.ndarray(
        shared_init_params_shape, dtype=float, buffer=shm_init_params.buf
    )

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

    global spec_generator
    spec_generator = BagpipesSpecGenerator(
        fit_instructions=fit_instructions, **model_kwargs
    )

    global prior_inst
    prior_inst = prior(*prior_args)


def worker_process_batch(bounds: tuple[int, int]) -> int:
    """
    Process a batch of model galaxies and fill in the shared arrays.

    Transforms the unit cube-sampled parameters to physical parameters,
    and updates the process instance of
    `~bagpipes_extended.sed.specgen.BagpipesSpecGenerator`. The output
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
        # Transform the unit cube to physical parameters
        param_vector = prior_inst.transform(shared_init_params[idx])

        # Update the shared memory array of parameters
        shared_init_params[idx] = param_vector
        # shared_model_atlas[idx] = spec_generator.sample_phot(param_vector)
        spec_generator.sample_phot(param_vector, out=shared_model_atlas[idx])

        if shared_derived_atlas is not None:
            _extract_sfh_derived(
                spec_generator.model_gal.sfh, shared_derived_atlas[idx]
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
        Optional 2D array of shape ``(N, len(_SFH_DERIVED_VARS))`` populated
        when ``gen_samples(..., store_derived=True)`` is called.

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

        self.fit_instructions = deepcopy(fit_instructions)
        self.model_components = deepcopy(fit_instructions)

        self._process_fit_instructions()

        self.prior = prior(self.limits, self.pdfs, self.hyper_params)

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

        self._process_pool = multiprocessing.Pool(
            processes=cpu_count,
            initializer=init_worker,
            initargs=(
                self.shm_init_params.name,
                self.param_vectors.shape,
                self.shm_model_atlas.name,
                self.model_atlas.shape,
                self.fit_instructions,
                self._model_kwargs,
                (self.limits, self.pdfs, self.hyper_params),
                derived_name,
                derived_shape,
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

    def _check_memory(self, n_samples: int, n_output: int, n_derived: int = 0) -> None:
        """
        Check that there is sufficient free RAM available.

        This should be done beforea any array allocation.

        Parameters
        ----------
        n_samples : int
            The number of models to be generated.
        n_output : int
            The number of output variables, e.g. the number of photometric
            bands and a flag to indicate an unphysical SFH.
        n_derived : int
            The number of derived parameters to store, by default ``0``.

        Raises
        ------
        MemoryError
            If the amount of memory requested exceeds the current amount
            available.
        """
        itemsize = np.dtype(float).itemsize
        total_req = n_samples * (self.ndim + n_output + n_derived) * itemsize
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
        if sampling == "random":
            self.rng.random(dtype=float, out=target)
            return

        from scipy.stats import qmc

        if sampling == "lhs":
            try:
                sampler = qmc.LatinHypercube(d=self.ndim, rng=self.rng)
            except TypeError:
                sampler = qmc.LatinHypercube(d=self.ndim, seed=self.rng)
            target[:] = sampler.random(n=n_samples)
        elif sampling == "sobol":
            try:
                sampler = qmc.Sobol(d=self.ndim, scramble=True, rng=self.rng)
            except TypeError:
                sampler = qmc.Sobol(d=self.ndim, scramble=True, seed=self.rng)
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
        n_derived = len(_SFH_DERIVED_VARS) if store_derived else 0
        self._check_memory(n_samples, n_output, n_derived)

        if self.smm is None:
            self.smm = SharedMemoryManager()
            self.smm.start()

        itemsize = np.dtype(float).itemsize

        self.shm_init_params = self.smm.SharedMemory(
            size=n_samples * self.ndim * itemsize
        )
        self.param_vectors = np.ndarray(
            (n_samples, self.ndim), dtype=float, buffer=self.shm_init_params.buf
        )
        self._fill_unit_cube(self.param_vectors, sampling=sampling)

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

    def _process_fit_instructions(self) -> None:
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
                    self.limits.append(all_vals[i])  # Limits on prior.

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
            Unit-hypercube sampling strategy. ``"lhs"`` (Latin Hypercube) or
            ``"sobol"`` provide lower-discrepancy coverage than pseudorandom
            sampling. Default is ``"random"``.
        store_derived : bool, optional
            If ``True``, compute and retain the 8 standard SFH derived
            quantities for every model in ``self.derived_atlas``. Default
            is ``True``.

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
            n_derived = len(_SFH_DERIVED_VARS) if store_derived else 0
            self._check_memory(n_samples, n_output, n_derived)

            self.param_vectors = np.empty((n_samples, self.ndim), dtype=float)
            self._fill_unit_cube(self.param_vectors, sampling=sampling)
            self.model_atlas = np.empty((n_samples, n_output), dtype=float)
            self.derived_atlas = (
                np.empty((n_samples, n_derived), dtype=float) if store_derived else None
            )

            local_spec_gen = BagpipesSpecGenerator(
                fit_instructions=self.fit_instructions, **self._model_kwargs
            )
            update_step = max(1, min(250, n_samples // 100 or 1))
            with tqdm(total=n_samples, mininterval=0.1) as pbar:
                for start in range(0, n_samples, update_step):
                    stop = min(start + update_step, n_samples)
                    for idx in range(start, stop):
                        param_vector = self.prior.transform(self.param_vectors[idx])
                        self.param_vectors[idx] = param_vector
                        self.model_atlas[idx] = local_spec_gen.sample_phot(param_vector)
                        if self.derived_atlas is not None:
                            _extract_sfh_derived(
                                local_spec_gen.model_gal.sfh, self.derived_atlas[idx]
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
        filter_unphysical: bool = True,
        sort_by_redshift: bool = True,
        keep_flag_col: bool = False,
        atlas_dtype: DTypeLike | None = None,
    ) -> None:
        """
        Write the generated grid to an HDF5 file.

        By default, unphysical and non-finite models are removed and the
        remaining models are sorted by redshift once at write time, so that
        downstream fitting avoids repeating this work on every load.

        Parameters
        ----------
        filepath : PathLike
            The path to which the grid will be written.
        filter_unphysical : bool, optional
            Drop models flagged as unphysical or containing non-finite
            photometry before writing. Default is ``True``.
        sort_by_redshift : bool, optional
            Sort saved models by ascending ``"redshift"`` when redshift is
            a free parameter. Default is ``True``.
        keep_flag_col : bool, optional
            Retain the trailing unphysical-flag column in ``model_atlas``
            for backward compatibility with existing
            ``AtlasFitter._load_atlas`` implementations. Default is
            ``False``.
        atlas_dtype : DTypeLike | None, optional
            Optional dtype cast for ``model_atlas`` on disk (e.g.
            ``np.float32`` to halve file size). Default is ``None``
            (preserve native ``float64``).
        """

        if self.param_vectors is None or self.model_atlas is None:
            return

        if filter_unphysical:
            valid_mask = (self.model_atlas[:, -1] != 1.0) & np.all(
                np.isfinite(self.model_atlas), axis=-1
            )
            valid_idx = np.flatnonzero(valid_mask)
        else:
            valid_idx = np.arange(self.model_atlas.shape[0])

        presorted_z = False
        if sort_by_redshift and "redshift" in self.params:
            z_col = self.params.index("redshift")
            valid_idx = valid_idx[np.argsort(self.param_vectors[valid_idx, z_col])]
            presorted_z = True

        if keep_flag_col:
            atlas_out = self.model_atlas[valid_idx]
        else:
            atlas_out = np.ascontiguousarray(self.model_atlas[valid_idx, :-1])

        if atlas_dtype is not None:
            atlas_out = atlas_out.astype(atlas_dtype, copy=False)

        with h5py.File(filepath, "w") as file:
            # Necessary for converting large arrays to strings
            np.set_printoptions(threshold=10**7)
            file.attrs["fit_instructions"] = str(self.fit_instructions)
            file.attrs["model_kwargs"] = str(self._model_kwargs)
            np.set_printoptions(threshold=10**4)

            file.attrs["prefiltered"] = filter_unphysical
            file.attrs["presorted_redshift"] = presorted_z
            file.attrs["has_unphysical_flag"] = keep_flag_col

            for i, k in enumerate(self.params):
                # Fancy indexing yields a contiguous 1D array for fast HDF5 writes
                file.create_dataset(k, data=self.param_vectors[valid_idx, i])

            file.create_dataset("model_atlas", data=atlas_out)

            if self.derived_atlas is not None:
                derived_grp = file.create_group("derived")
                for j, var in enumerate(_SFH_DERIVED_VARS):
                    derived_grp.create_dataset(
                        var, data=self.derived_atlas[valid_idx, j]
                    )
