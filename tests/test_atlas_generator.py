"""
Unit tests for `bagpipes_extended.atlas.generator`.
"""

from collections.abc import Callable, Generator
from multiprocessing.managers import SharedMemoryManager
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import h5py
import numpy as np
import pytest
from bagpipes.fitting.prior import prior

from bagpipes_extended._utils import _SFH_DERIVED_VARS, _get_smm_context
from bagpipes_extended.atlas import generator as atlas_gen_mod
from bagpipes_extended.atlas.generator import (
    AtlasGenerator,
    _build_full_param_vector,
    _extract_sfh_derived,
    init_worker,
    worker_process_batch,
)

_WORKER_GLOBALS = (
    "_threadpool_limiter",
    "shm_init_params",
    "shared_init_params",
    "shm_model_atlas",
    "shared_model_atlas",
    "shm_derived_atlas",
    "shared_derived_atlas",
    "spec_generator",
    "prior_inst",
    "_factored_mass_idx",
    "_factored_mass_ref",
    "_sample_idxs",
    "_full_param_buf",
)


def _make_mock_sfh(unphysical: bool = False, offset: float = 0.0) -> SimpleNamespace:
    """
    Build a lightweight SFH stand-in with deterministic derived values.
    """
    attrs: dict[str, Any] = {"unphysical": unphysical}
    for j, name in enumerate(_SFH_DERIVED_VARS):
        attrs[name] = float(10.0 + j + offset)
    return SimpleNamespace(**attrs)


def _make_mock_spec_gen(
    n_filters: int = 2,
    unphysical_fn: Callable[[np.ndarray], bool] | None = None,
    nonfinite_fn: Callable[[np.ndarray], float | None] | None = None,
) -> MagicMock:
    """
    Build a mock `BagpipesSpecGenerator` matching ``sample_phot(..., out=)``.
    """
    spec_gen = MagicMock()
    spec_gen.model_gal = SimpleNamespace(sfh=_make_mock_sfh(False))
    spec_gen.recorded_params = []
    spec_gen.recorded_out_used = []

    def _sample_phot(
        param_vector: np.ndarray,
        return_sfh_unphysical: bool = True,
        fast_spec_only: bool = True,
        out: np.ndarray | None = None,
        compute_lines: bool = False,
    ) -> np.ndarray:
        vec = np.array(param_vector, dtype=float, copy=True)
        spec_gen.recorded_params.append(vec)
        spec_gen.recorded_out_used.append(out is not None)

        is_unphys = bool(unphysical_fn(vec)) if unphysical_fn is not None else False
        offset = float(np.sum(vec)) if vec.size > 0 else 0.0
        spec_gen.model_gal.sfh = _make_mock_sfh(unphysical=is_unphys, offset=offset)

        band_fluxes = np.array(
            [1.0 + i + 0.1 * offset for i in range(n_filters)], dtype=float
        )
        if nonfinite_fn is not None:
            bad_val = nonfinite_fn(vec)
            if bad_val is not None:
                band_fluxes[0] = bad_val

        if return_sfh_unphysical:
            result = np.empty(n_filters + 1, dtype=float)
            result[:-1] = band_fluxes
            result[-1] = 1.0 if is_unphys else 0.0
        else:
            result = band_fluxes

        if out is not None:
            out[:] = result
            return out
        return result

    spec_gen.sample_phot.side_effect = _sample_phot
    return spec_gen


def _close_worker_handles() -> None:
    """
    Restore threadpool limits and close shared memory attached by `init_worker`.
    """
    limiter = getattr(atlas_gen_mod, "_threadpool_limiter", None)
    if limiter is not None and hasattr(limiter, "restore_original_limits"):
        try:
            limiter.restore_original_limits()
        except Exception:
            pass
    atlas_gen_mod._threadpool_limiter = None

    for shm_attr in ("shm_init_params", "shm_model_atlas", "shm_derived_atlas"):
        shm = getattr(atlas_gen_mod, shm_attr, None)
        if shm is not None:
            try:
                shm.close()
            except Exception:
                pass
            setattr(atlas_gen_mod, shm_attr, None)


class _SynchronousPool:
    """
    Deterministic in-process stand-in for `multiprocessing.Pool`.

    Exercises real `SharedMemoryManager`, `SharedMemory`, `init_worker`, and
    `worker_process_batch` without relying on ``fork``.
    """

    def __init__(
        self,
        processes: int | None = None,
        initializer: Callable[..., Any] | None = None,
        initargs: tuple[Any, ...] = (),
    ) -> None:
        self.processes = processes
        if initializer is not None:
            initializer(*initargs)

    def imap_unordered(
        self, func: Callable[[Any], Any], iterable: Any
    ) -> Generator[Any, None, None]:
        for item in iterable:
            yield func(item)

    def close(self) -> None:
        _close_worker_handles()

    def join(self) -> None:
        pass


@pytest.fixture
def base_fit_instructions() -> dict[str, Any]:
    """
    Provide basic fit instructions with a single free non-mass parameter.

    Returns
    -------
    dict
        Configuration dictionary with fixed redshift and mass, and free
        ``exponential:age``.
    """
    return {
        "redshift": 0.2,
        "exponential": {
            "age": (0.1, 15.0),
            "age_prior": "uniform",
            "tau": 1.2,
            "massformed": 11.0,
        },
        "dust": {
            "type": "Calzetti",
            "Av": 0.4,
        },
    }


@pytest.fixture
def factored_fit_instructions() -> dict[str, Any]:
    """
    Provide fit instructions eligible for automatic mass factoring.

    Returns
    -------
    dict
        Configuration dictionary with free ``redshift``, ``exponential:age``,
        and a single free linear ``exponential:massformed`` in ``(8.0, 12.0)``.
    """
    return {
        "redshift": (0.5, 2.5),
        "redshift_prior": "uniform",
        "exponential": {
            "age": (0.1, 10.0),
            "age_prior": "uniform",
            "tau": 1.2,
            "massformed": (8.0, 12.0),
        },
        "dust": {
            "type": "Calzetti",
            "Av": 0.4,
        },
    }


@pytest.fixture
def clean_worker_state() -> Generator[None, None, None]:
    """
    Snapshot and restore module-level worker globals around a test.

    Yields
    ------
    None
        Control returns to the test with isolated teardown cleanup.
    """
    sentinel = object()
    saved = {name: getattr(atlas_gen_mod, name, sentinel) for name in _WORKER_GLOBALS}
    try:
        yield
    finally:
        _close_worker_handles()
        for name, value in saved.items():
            if value is sentinel:
                if hasattr(atlas_gen_mod, name):
                    delattr(atlas_gen_mod, name)
            else:
                setattr(atlas_gen_mod, name, value)


@pytest.fixture
def mock_spec_gen_cls() -> Generator[tuple[MagicMock, list[MagicMock]], None, None]:
    """
    Patch `BagpipesSpecGenerator` inside `atlas_generator` with mock instances.

    Yields
    ------
    mock_cls : unittest.mock.MagicMock
        The patched `BagpipesSpecGenerator` class.
    instances : list of unittest.mock.MagicMock
        All mock generator instances created while the fixture is active.
    """
    instances: list[MagicMock] = []

    def _factory(*args: Any, **kwargs: Any) -> MagicMock:
        filt_list = kwargs.get("filt_list")
        n_filters = len(filt_list) if filt_list is not None else 2
        inst = _make_mock_spec_gen(n_filters=n_filters)
        instances.append(inst)
        return inst

    with patch(
        "bagpipes_extended.atlas.generator.BagpipesSpecGenerator",
        side_effect=_factory,
    ) as mock_cls:
        yield mock_cls, instances


class TestAtlasGeneratorInitAndFactoring:
    """
    Verify `AtlasGenerator` initialisation, validation, and mass factoring.
    """

    def test_initialisation_and_parsing(
        self, base_fit_instructions: dict[str, Any]
    ) -> None:
        """
        Verify fit instructions parse into expected attributes and defaults.

        Parameters
        ----------
        base_fit_instructions : dict of str to Any
            Baseline configuration fixture with one free age parameter.
        """
        with AtlasGenerator(
            fit_instructions=base_fit_instructions, filt_list=["f1", "f2"]
        ) as gen:
            assert gen.ndim == 1
            assert gen.sampled_ndim == 1
            assert gen.params == ["exponential:age"]
            assert gen.sampled_params == ["exponential:age"]
            assert gen.limits == [(0.1, 15.0)]
            assert gen.pdfs == ["uniform"]
            assert gen._factored_mass_idx is None
            assert gen._factored_mass_ref is None
            assert gen._model_kwargs["phot_units"] == "ergscma"
            assert gen.param_vectors is None
            assert gen.model_atlas is None
            assert gen.derived_atlas is None

    def test_phot_units_validation(self, base_fit_instructions: dict[str, Any]) -> None:
        """
        Ensure unsupported ``phot_units`` raise ``ValueError`` and ``mujy`` passes.

        Parameters
        ----------
        base_fit_instructions : dict of str to Any
            Baseline configuration fixture with one free age parameter.
        """
        with pytest.raises(ValueError, match="Unsupported phot_units"):
            AtlasGenerator(
                fit_instructions=base_fit_instructions,
                filt_list=["f1", "f2"],
                phot_units="jy",
            )

        with AtlasGenerator(
            fit_instructions=base_fit_instructions,
            filt_list=["f1", "f2"],
            phot_units="mujy",
        ) as gen:
            assert gen._model_kwargs["phot_units"] == "mujy"

    def test_single_free_massformed_is_factored(
        self, factored_fit_instructions: dict[str, Any]
    ) -> None:
        """
        Verify a single unmirrored linear ``massformed`` parameter is factored out.

        Parameters
        ----------
        factored_fit_instructions : dict of str to Any
            Configuration fixture eligible for automatic mass factoring.
        """
        with AtlasGenerator(
            fit_instructions=factored_fit_instructions, filt_list=["f1", "f2"]
        ) as gen:
            assert gen.ndim == 3
            assert gen.sampled_ndim == 2
            assert "exponential:massformed" in gen.params
            assert "exponential:massformed" not in gen.sampled_params
            assert gen._factored_mass_idx == gen.params.index("exponential:massformed")
            assert gen._factored_mass_ref == pytest.approx(10.0)

    def test_massformed_not_factored_for_agn_multi_component_or_mirrored(
        self,
    ) -> None:
        """
        Ensure mass factoring is disabled for AGN, multi-mass, and mirrored cases.
        """
        agn_instructions = {
            "redshift": 0.5,
            "exponential": {"age": (0.1, 5.0), "tau": 1.0, "massformed": (8.0, 12.0)},
            "agn": {"alphalam": -1.5, "f5100": 1e-18},
        }
        multi_mass_instructions = {
            "redshift": 0.5,
            "exponential": {"age": 1.0, "tau": 1.0, "massformed": (8.0, 12.0)},
            "burst": {"age": 0.2, "massformed": (7.0, 10.0)},
        }
        mirrored_instructions = {
            "redshift": 0.5,
            "exponential": {"age": 1.0, "tau": 1.0, "massformed": (8.0, 12.0)},
            "burst": {"age": 0.2, "massformed": "exponential:massformed"},
        }

        for instructions in (
            agn_instructions,
            multi_mass_instructions,
            mirrored_instructions,
        ):
            with AtlasGenerator(
                fit_instructions=instructions, filt_list=["f1", "f2"]
            ) as gen:
                assert gen._factored_mass_idx is None
                assert gen._factored_mass_ref is None
                assert gen.sampled_params == gen.params

    def test_only_massformed_free_sets_zero_sampled_ndim(self) -> None:
        """
        Verify models with only ``massformed`` free yield ``sampled_ndim == 0``.
        """
        instructions = {
            "redshift": 0.5,
            "exponential": {"age": 1.0, "tau": 1.0, "massformed": (7.0, 11.0)},
        }
        with AtlasGenerator(
            fit_instructions=instructions, filt_list=["f1", "f2"]
        ) as gen:
            assert gen.ndim == 1
            assert gen.sampled_ndim == 0
            assert gen.sampled_params == []
            assert gen._factored_mass_idx == 0
            assert gen._factored_mass_ref == pytest.approx(9.0)

    def test_process_pool_read_only_restriction(
        self, base_fit_instructions: dict[str, Any]
    ) -> None:
        """
        Ensure assigning directly to ``process_pool`` raises ``AttributeError``.

        Parameters
        ----------
        base_fit_instructions : dict of str to Any
            Baseline configuration fixture with one free age parameter.
        """
        with AtlasGenerator(
            fit_instructions=base_fit_instructions, filt_list=["f1", "f2"]
        ) as gen:
            with pytest.raises(AttributeError, match="cannot be set directly"):
                gen.process_pool = None


class TestAtlasGeneratorMemoryAndSampling:
    """
    Verify unsupported input errors, shared memory allocation, and QMC sampling.
    """

    def test_unsupported_or_missing_data_types_raise_error(
        self, base_fit_instructions: dict[str, Any]
    ) -> None:
        """
        Ensure spectroscopic, index, and empty configs raise clear exceptions.

        Parameters
        ----------
        base_fit_instructions : dict of str to Any
            Baseline configuration fixture with one free age parameter.
        """
        with AtlasGenerator(
            fit_instructions=base_fit_instructions, spec_wavs=[5000.0]
        ) as gen:
            with pytest.raises(
                NotImplementedError,
                match="Spectroscopic sampling is currently unsupported.*",
            ):
                gen.gen_samples(n_samples=4)

        with AtlasGenerator(
            fit_instructions=base_fit_instructions, index_list=["index1"]
        ) as gen:
            with pytest.raises(
                NotImplementedError,
                match="Line index sampling is currently unsupported.*",
            ):
                gen.gen_samples(n_samples=4)

        with AtlasGenerator(fit_instructions=base_fit_instructions) as gen:
            with pytest.raises(ValueError, match="No `filt_list` provided"):
                gen.gen_samples(n_samples=4)

    def test_memory_limit_exhaustion_raises_error(
        self, base_fit_instructions: dict[str, Any]
    ) -> None:
        """
        Ensure excessive requested atlas dimensions raise ``MemoryError``.

        Parameters
        ----------
        base_fit_instructions : dict of str to Any
            Baseline configuration fixture with one free age parameter.
        """
        with AtlasGenerator(
            fit_instructions=base_fit_instructions, filt_list=["f1", "f2"]
        ) as gen:
            gen.rng = np.random.default_rng(seed=42)
            with pytest.raises(
                MemoryError,
                match="The required memory would exceed the amount available",
            ):
                gen.initialise_shared_memory(n_samples=10**15, n_output=2)

    def test_shared_memory_allocation_with_and_without_derived(
        self, base_fit_instructions: dict[str, Any]
    ) -> None:
        """
        Verify shared memory array shapes and bounds with optional derived storage.

        Parameters
        ----------
        base_fit_instructions : dict of str to Any
            Baseline configuration fixture with one free age parameter.
        """
        with AtlasGenerator(
            fit_instructions=base_fit_instructions, filt_list=["f1", "f2"]
        ) as gen:
            gen.rng = np.random.default_rng(seed=123)
            gen.initialise_shared_memory(n_samples=4, n_output=3, store_derived=False)
            assert gen.param_vectors.shape == (4, 1)
            assert gen.model_atlas.shape == (4, 3)
            assert gen.derived_atlas is None
            assert np.all((gen.param_vectors >= 0.0) & (gen.param_vectors < 1.0))

            gen.initialise_shared_memory(n_samples=4, n_output=3, store_derived=True)
            assert gen.derived_atlas is not None
            assert gen.derived_atlas.shape == (4, len(_SFH_DERIVED_VARS))
            assert gen.shm_derived_atlas is not None

    def test_shared_memory_allocation_zero_sampled_ndim(self) -> None:
        """
        Verify shared memory allocation skips ``shm_init_params`` for 0D sampling.
        """
        instructions = {
            "redshift": 0.5,
            "exponential": {"age": 1.0, "tau": 1.0, "massformed": (8.0, 12.0)},
        }
        with AtlasGenerator(
            fit_instructions=instructions, filt_list=["f1", "f2"]
        ) as gen:
            gen.rng = np.random.default_rng(seed=7)
            gen.initialise_shared_memory(n_samples=4, n_output=3)
            assert gen.shm_init_params is None
            assert gen.param_vectors.shape == (4, 0)
            assert gen.model_atlas.shape == (4, 3)

    def test_sampling_strategies_and_invalid_method(
        self, factored_fit_instructions: dict[str, Any]
    ) -> None:
        """
        Verify ``random``, ``lhs``, and ``sobol`` fill ``[0, 1)`` and reject invalid.

        Parameters
        ----------
        factored_fit_instructions : dict of str to Any
            Configuration fixture with two sampled parameters.
        """
        with AtlasGenerator(
            fit_instructions=factored_fit_instructions, filt_list=["f1", "f2"]
        ) as gen:
            gen.rng = np.random.default_rng(seed=101)
            target = np.empty((8, 2), dtype=float)
            for method in ("random", "lhs", "sobol"):
                gen._fill_unit_cube(target, sampling=method)
                assert np.all((target >= 0.0) & (target < 1.0))

            with pytest.raises(ValueError, match="Unknown sampling method"):
                gen._fill_unit_cube(target, sampling="invalid")


class TestAtlasGeneratorGenerationAndWriteSamples:
    """
    Verify single-process generation, parallel worker runs, and HDF5 serialisation.
    """

    def test_single_process_generation_and_hdf5_schema_unfactored(
        self,
        base_fit_instructions: dict[str, Any],
        mock_spec_gen_cls: tuple[MagicMock, list[MagicMock]],
        tmp_path: Path,
    ) -> None:
        """
        Verify unfactored single-process generation writes the expected HDF5 schema.

        Parameters
        ----------
        base_fit_instructions : dict of str to Any
            Baseline configuration fixture with one free age parameter.
        mock_spec_gen_cls : tuple of MagicMock and list
            Fixture exposing the patched `BagpipesSpecGenerator` class and instances.
        tmp_path : pathlib.Path
            Temporary directory for output HDF5 files.
        """
        _, instances = mock_spec_gen_cls
        out_path = tmp_path / "unfactored.h5"

        with AtlasGenerator(
            fit_instructions=base_fit_instructions, filt_list=["f1", "f2"]
        ) as gen:
            gen.gen_samples(n_samples=4, seed=99, parallel=0, store_derived=True)
            assert gen.param_vectors is not None
            assert gen.model_atlas is not None
            assert gen.derived_atlas is not None
            assert len(instances) == 1
            assert len(instances[0].recorded_params) == 4
            gen.write_samples(out_path)

            with h5py.File(out_path, "r") as h5_file:
                assert "exponential:age" in h5_file
                assert "model_atlas" in h5_file
                assert "derived" in h5_file
                assert "fit_instructions" in h5_file.attrs
                assert "model_kwargs" in h5_file.attrs
                assert int(h5_file.attrs["n_generated"]) == 4
                assert int(h5_file.attrs["n_physical"]) == 4
                assert float(h5_file.attrs["physical_fraction"]) == pytest.approx(1.0)
                assert bool(h5_file.attrs["massformed_factored"]) is False
                assert "massformed_ref" not in h5_file.attrs
                assert "massformed_param" not in h5_file.attrs

                saved_atlas = h5_file["model_atlas"][:]
                assert saved_atlas.shape == (4, 2)
                assert saved_atlas.dtype == np.float64
                np.testing.assert_allclose(
                    h5_file["exponential:age"][:], gen.param_vectors[:, 0]
                )
                np.testing.assert_allclose(saved_atlas, gen.model_atlas[:, :-1])

                for j, var in enumerate(_SFH_DERIVED_VARS):
                    assert var in h5_file["derived"]
                    np.testing.assert_allclose(
                        h5_file["derived"][var][:], gen.derived_atlas[:, j]
                    )

    def test_store_derived_false_omits_derived_group(
        self,
        base_fit_instructions: dict[str, Any],
        mock_spec_gen_cls: tuple[MagicMock, list[MagicMock]],
        tmp_path: Path,
    ) -> None:
        """
        Ensure ``store_derived=False`` omits ``derived`` from memory and HDF5.

        Parameters
        ----------
        base_fit_instructions : dict of str to Any
            Baseline configuration fixture with one free age parameter.
        mock_spec_gen_cls : tuple of MagicMock and list
            Fixture exposing the patched `BagpipesSpecGenerator` class and instances.
        tmp_path : pathlib.Path
            Temporary directory for output HDF5 files.
        """
        out_path = tmp_path / "no_derived.h5"

        with AtlasGenerator(
            fit_instructions=base_fit_instructions, filt_list=["f1", "f2"]
        ) as gen:
            gen.gen_samples(n_samples=3, seed=7, parallel=0, store_derived=False)
            assert gen.derived_atlas is None
            gen.write_samples(out_path)

        with h5py.File(out_path, "r") as h5_file:
            assert "derived" not in h5_file

    def test_factored_mass_generation_passes_ref_and_writes_metadata(
        self,
        factored_fit_instructions: dict[str, Any],
        mock_spec_gen_cls: tuple[MagicMock, list[MagicMock]],
        tmp_path: Path,
    ) -> None:
        """
        Verify factored mass uses ``massformed_ref`` and writes sorted ``float32`` output.

        Parameters
        ----------
        factored_fit_instructions : dict of str to Any
            Configuration fixture eligible for automatic mass factoring.
        mock_spec_gen_cls : tuple of MagicMock and list
            Fixture exposing the patched `BagpipesSpecGenerator` class and instances.
        tmp_path : pathlib.Path
            Temporary directory for output HDF5 files.
        """
        _, instances = mock_spec_gen_cls
        out_path = tmp_path / "factored.h5"

        with AtlasGenerator(
            fit_instructions=factored_fit_instructions, filt_list=["f1", "f2"]
        ) as gen:
            gen.gen_samples(n_samples=5, seed=12, parallel=0, store_derived=True)
            mf_idx = gen.params.index("exponential:massformed")
            assert len(instances) == 1
            for rec in instances[0].recorded_params:
                assert rec[mf_idx] == pytest.approx(10.0)

            gen.write_samples(out_path, atlas_dtype=np.float32)

            z_col = gen.sampled_params.index("redshift")
            age_col = gen.sampled_params.index("exponential:age")
            order = np.argsort(gen.param_vectors[:, z_col])

            with h5py.File(out_path, "r") as h5_file:
                assert bool(h5_file.attrs["massformed_factored"]) is True
                assert float(h5_file.attrs["massformed_ref"]) == pytest.approx(10.0)
                assert h5_file.attrs["massformed_param"] == "exponential:massformed"
                assert "exponential:massformed" not in h5_file

                saved_z = h5_file["redshift"][:]
                assert np.all(np.diff(saved_z) >= 0.0)
                np.testing.assert_allclose(saved_z, gen.param_vectors[order, z_col])
                np.testing.assert_allclose(
                    h5_file["exponential:age"][:], gen.param_vectors[order, age_col]
                )

                saved_atlas = h5_file["model_atlas"][:]
                assert saved_atlas.dtype == np.float32
                assert saved_atlas.shape == (5, 2)
                np.testing.assert_allclose(
                    saved_atlas,
                    gen.model_atlas[order, :-1].astype(np.float32),
                )

                for j, var in enumerate(_SFH_DERIVED_VARS):
                    np.testing.assert_allclose(
                        h5_file["derived"][var][:], gen.derived_atlas[order, j]
                    )

    def test_write_samples_filters_unphysical_and_nonfinite_and_sorts_by_redshift(
        self,
        factored_fit_instructions: dict[str, Any],
        tmp_path: Path,
    ) -> None:
        """
        Verify ``write_samples`` drops invalid rows and sorts survivors by redshift.

        Parameters
        ----------
        factored_fit_instructions : dict of str to Any
            Configuration fixture with ``redshift`` and ``exponential:age`` sampled.
        tmp_path : pathlib.Path
            Temporary directory for output HDF5 files.
        """
        out_path = tmp_path / "filtered.h5"

        with AtlasGenerator(
            fit_instructions=factored_fit_instructions, filt_list=["f1", "f2"]
        ) as gen:
            assert gen.sampled_params == ["exponential:age", "redshift"]
            gen.param_vectors = np.array(
                [
                    [1.0, 2.0],  # valid (largest z)
                    [2.0, 0.8],  # unphysical
                    [3.0, 0.6],  # valid (smallest z)
                    [4.0, 1.0],  # NaN flux
                    [5.0, 1.5],  # Inf flux
                    [6.0, 1.3],  # valid (middle z)
                ],
                dtype=float,
            )
            gen.model_atlas = np.array(
                [
                    [10.0, 11.0, 0.0],
                    [20.0, 21.0, 1.0],
                    [30.0, 31.0, 0.0],
                    [np.nan, 41.0, 0.0],
                    [50.0, np.inf, 0.0],
                    [60.0, 61.0, 0.0],
                ],
                dtype=float,
            )
            gen.derived_atlas = np.arange(
                6 * len(_SFH_DERIVED_VARS), dtype=float
            ).reshape(6, len(_SFH_DERIVED_VARS))
            gen.write_samples(out_path)

            expected_order = [2, 5, 0]
            with h5py.File(out_path, "r") as h5_file:
                assert int(h5_file.attrs["n_generated"]) == 6
                assert int(h5_file.attrs["n_physical"]) == 3
                assert float(h5_file.attrs["physical_fraction"]) == pytest.approx(0.5)
                np.testing.assert_allclose(h5_file["redshift"][:], [0.6, 1.3, 2.0])
                np.testing.assert_allclose(
                    h5_file["exponential:age"][:], [3.0, 6.0, 1.0]
                )
                np.testing.assert_allclose(
                    h5_file["model_atlas"][:],
                    gen.model_atlas[expected_order, :-1],
                )
                for j, var in enumerate(_SFH_DERIVED_VARS):
                    np.testing.assert_allclose(
                        h5_file["derived"][var][:],
                        gen.derived_atlas[expected_order, j],
                    )

    def test_write_samples_noop_before_generation(
        self, base_fit_instructions: dict[str, Any], tmp_path: Path
    ) -> None:
        """
        Ensure calling ``write_samples`` before generation creates no file.

        Parameters
        ----------
        base_fit_instructions : dict of str to Any
            Baseline configuration fixture with one free age parameter.
        tmp_path : pathlib.Path
            Temporary directory for output HDF5 files.
        """
        out_path = tmp_path / "should_not_exist.h5"
        with AtlasGenerator(
            fit_instructions=base_fit_instructions, filt_list=["f1", "f2"]
        ) as gen:
            gen.write_samples(out_path)
        assert not out_path.exists()

    @pytest.mark.parametrize("parallel_arg,expected_nproc", [(2, 2), (-1, 3)])
    def test_parallel_generation_uses_shared_memory_and_out_buffer(
        self,
        parallel_arg: int,
        expected_nproc: int,
        factored_fit_instructions: dict[str, Any],
        mock_spec_gen_cls: tuple[MagicMock, list[MagicMock]],
        clean_worker_state: None,
        tmp_path: Path,
    ) -> None:
        """
        Verify parallel generation uses shared memory, ``out=``, and valid HDF5 output.

        Parameters
        ----------
        parallel_arg : int
            Value passed to ``gen_samples(..., parallel=...)``.
        expected_nproc : int
            Expected resolved worker count stored on ``gen.n_proc``.
        factored_fit_instructions : dict of str to Any
            Configuration fixture eligible for automatic mass factoring.
        mock_spec_gen_cls : tuple of MagicMock and list
            Fixture exposing the patched `BagpipesSpecGenerator` class and instances.
        clean_worker_state : None
            Fixture restoring module-level worker globals on teardown.
        tmp_path : pathlib.Path
            Temporary directory for output HDF5 files.
        """
        _, instances = mock_spec_gen_cls
        out_path = tmp_path / f"parallel_{parallel_arg}.h5"

        with (
            patch(
                "bagpipes_extended.atlas.generator.multiprocessing.Pool",
                _SynchronousPool,
            ),
            patch(
                "bagpipes_extended.atlas.generator.cpu_count",
                return_value=3,
            ),
            AtlasGenerator(
                fit_instructions=factored_fit_instructions, filt_list=["f1", "f2"]
            ) as gen,
        ):
            gen.gen_samples(
                n_samples=6,
                seed=55,
                parallel=parallel_arg,
                store_derived=True,
            )
            assert gen.n_proc == expected_nproc
            assert len(instances) == 1
            worker_sg = instances[0]
            assert len(worker_sg.recorded_params) == 6
            assert all(worker_sg.recorded_out_used)

            mf_idx = gen.params.index("exponential:massformed")
            for rec in worker_sg.recorded_params:
                assert rec[mf_idx] == pytest.approx(10.0)

            assert np.all(np.isfinite(gen.model_atlas))
            assert gen.derived_atlas is not None
            assert np.all(np.isfinite(gen.derived_atlas))
            gen.write_samples(out_path)

        with h5py.File(out_path, "r") as h5_file:
            assert int(h5_file.attrs["n_generated"]) == 6
            assert int(h5_file.attrs["n_physical"]) == 6
            assert bool(h5_file.attrs["massformed_factored"]) is True
            assert h5_file["model_atlas"].shape == (6, 2)
            assert "derived" in h5_file

    def test_parallel_generation_zero_sampled_ndim(
        self,
        mock_spec_gen_cls: tuple[MagicMock, list[MagicMock]],
        clean_worker_state: None,
    ) -> None:
        """
        Verify parallel generation handles ``sampled_ndim == 0`` cleanly.

        Parameters
        ----------
        mock_spec_gen_cls : tuple of MagicMock and list
            Fixture exposing the patched `BagpipesSpecGenerator` class and instances.
        clean_worker_state : None
            Fixture restoring module-level worker globals on teardown.
        """
        _, instances = mock_spec_gen_cls
        instructions = {
            "redshift": 0.5,
            "exponential": {"age": 1.0, "tau": 1.0, "massformed": (8.0, 12.0)},
        }

        with (
            patch(
                "bagpipes_extended.atlas.generator.multiprocessing.Pool",
                _SynchronousPool,
            ),
            AtlasGenerator(
                fit_instructions=instructions, filt_list=["f1", "f2"]
            ) as gen,
        ):
            gen.gen_samples(n_samples=3, seed=19, parallel=2, store_derived=False)
            assert gen.shm_init_params is None
            assert gen.param_vectors.shape == (3, 0)
            assert gen.model_atlas.shape == (3, 3)
            assert np.all(np.isfinite(gen.model_atlas))
            assert len(instances) == 1
            assert all(instances[0].recorded_out_used)
            for rec in instances[0].recorded_params:
                assert rec[0] == pytest.approx(10.0)


class TestWorkerHelpers:
    """
    Verify standalone helper functions and worker batch execution.
    """

    def test_build_full_param_vector_unfactored_and_factored(self) -> None:
        """
        Verify ``_build_full_param_vector`` for unfactored, factored, and 0D inputs.
        """
        buf = np.empty(2, dtype=float)
        res = _build_full_param_vector(
            np.array([1.0, 2.0]),
            buf,
            factored_idx=None,
            factored_ref=None,
            sample_idxs=[0, 1],
        )
        assert res is buf
        np.testing.assert_allclose(res, [1.0, 2.0])

        buf3 = np.empty(3, dtype=float)
        res3 = _build_full_param_vector(
            np.array([3.0, 0.8]),
            buf3,
            factored_idx=1,
            factored_ref=10.0,
            sample_idxs=[0, 2],
        )
        assert res3 is buf3
        np.testing.assert_allclose(res3, [3.0, 10.0, 0.8])

        buf1 = np.empty(1, dtype=float)
        res1 = _build_full_param_vector(
            np.empty(0, dtype=float),
            buf1,
            factored_idx=0,
            factored_ref=9.5,
            sample_idxs=[],
        )
        assert res1 is buf1
        np.testing.assert_allclose(res1, [9.5])

    def test_extract_sfh_derived_physical_and_unphysical(self) -> None:
        """
        Verify ``_extract_sfh_derived`` copies values or fills ``NaN`` when unphysical.
        """
        row = np.empty(len(_SFH_DERIVED_VARS), dtype=float)
        sfh_phys = _make_mock_sfh(unphysical=False, offset=2.0)
        _extract_sfh_derived(sfh_phys, row)
        expected = [getattr(sfh_phys, var) for var in _SFH_DERIVED_VARS]
        np.testing.assert_allclose(row, expected)

        sfh_unphys = _make_mock_sfh(unphysical=True, offset=5.0)
        _extract_sfh_derived(sfh_unphys, row)
        assert np.all(np.isnan(row))

    def test_worker_process_batch_execution(self, clean_worker_state: None) -> None:
        """
        Verify ``worker_process_batch`` processes only the requested row slice.

        Parameters
        ----------
        clean_worker_state : None
            Fixture restoring module-level worker globals on teardown.
        """
        mock_sg = _make_mock_spec_gen(
            n_filters=2,
            unphysical_fn=lambda vec: bool(vec[0] > 5.0),
        )
        real_prior = prior([(0.0, 10.0)], ["uniform"], [{}])

        init_params = np.array([[0.1], [0.2], [0.8], [0.9]], dtype=float)
        model_atlas = np.full((4, 3), -1.0, dtype=float)
        derived_atlas = np.full((4, len(_SFH_DERIVED_VARS)), -2.0, dtype=float)

        atlas_gen_mod.shared_init_params = init_params
        atlas_gen_mod.shared_model_atlas = model_atlas
        atlas_gen_mod.shared_derived_atlas = derived_atlas
        atlas_gen_mod.spec_generator = mock_sg
        atlas_gen_mod.prior_inst = real_prior
        atlas_gen_mod._factored_mass_idx = 1
        atlas_gen_mod._factored_mass_ref = 10.0
        atlas_gen_mod._sample_idxs = [0]
        atlas_gen_mod._full_param_buf = np.empty(2, dtype=float)

        count = worker_process_batch((1, 3))
        assert count == 2
        assert all(mock_sg.recorded_out_used)

        # Untouched rows
        assert init_params[0, 0] == pytest.approx(0.1)
        assert init_params[3, 0] == pytest.approx(0.9)
        assert np.all(model_atlas[0] == -1.0)
        assert np.all(model_atlas[3] == -1.0)
        assert np.all(derived_atlas[0] == -2.0)
        assert np.all(derived_atlas[3] == -2.0)

        # Processed rows: index 1 physical (2.0), index 2 unphysical (8.0)
        assert init_params[1, 0] == pytest.approx(2.0)
        assert init_params[2, 0] == pytest.approx(8.0)
        assert model_atlas[1, -1] == pytest.approx(0.0)
        assert model_atlas[2, -1] == pytest.approx(1.0)
        assert np.all(np.isfinite(derived_atlas[1]))
        assert np.all(np.isnan(derived_atlas[2]))

    def test_init_worker_attaches_shared_memory(
        self,
        factored_fit_instructions: dict[str, Any],
        mock_spec_gen_cls: tuple[MagicMock, list[MagicMock]],
        clean_worker_state: None,
    ) -> None:
        """
        Verify ``init_worker`` attaches real shared memory blocks and updates them.

        Parameters
        ----------
        factored_fit_instructions : dict of str to Any
            Configuration fixture eligible for automatic mass factoring.
        mock_spec_gen_cls : tuple of MagicMock and list
            Fixture exposing the patched `BagpipesSpecGenerator` class and instances.
        clean_worker_state : None
            Fixture restoring module-level worker globals on teardown.
        """
        n_samples = 2
        n_sampled = 2
        n_output = 3
        n_derived = len(_SFH_DERIVED_VARS)
        itemsize = np.dtype(float).itemsize

        with SharedMemoryManager(ctx=_get_smm_context()) as smm:
            shm_params = smm.SharedMemory(size=n_samples * n_sampled * itemsize)
            shm_model = smm.SharedMemory(size=n_samples * n_output * itemsize)
            shm_derived = smm.SharedMemory(size=n_samples * n_derived * itemsize)

            parent_params = np.ndarray(
                (n_samples, n_sampled), dtype=float, buffer=shm_params.buf
            )
            parent_params[:] = np.array([[0.25, 0.5], [0.75, 0.1]], dtype=float)
            parent_model = np.ndarray(
                (n_samples, n_output), dtype=float, buffer=shm_model.buf
            )
            parent_derived = np.ndarray(
                (n_samples, n_derived), dtype=float, buffer=shm_derived.buf
            )

            try:
                init_worker(
                    shared_init_params_name=shm_params.name,
                    shared_init_params_shape=(n_samples, n_sampled),
                    shared_model_atlas_name=shm_model.name,
                    shared_model_atlas_shape=(n_samples, n_output),
                    fit_instructions=factored_fit_instructions,
                    model_kwargs={"filt_list": ["f1", "f2"], "phot_units": "ergscma"},
                    prior_args=(
                        [(0.1, 10.0), (0.5, 2.5)],
                        ["uniform", "uniform"],
                        [{}, {}],
                    ),
                    shared_derived_atlas_name=shm_derived.name,
                    shared_derived_atlas_shape=(n_samples, n_derived),
                    full_ndim=3,
                    factored_mass_idx=1,
                    factored_mass_ref=10.0,
                )
                assert worker_process_batch((0, 2)) == 2
                np.testing.assert_allclose(parent_params[:, 0], [2.575, 7.525])
                np.testing.assert_allclose(parent_params[:, 1], [1.5, 0.7])
                assert np.all(np.isfinite(parent_model))
                assert np.all(np.isfinite(parent_derived))
            finally:
                _close_worker_handles()


class TestLineAtlasGeneration:
    """
    Tests for ``line_list`` and ``line_atlas`` generation in `AtlasGenerator`.

    Covers validation errors, single-process and worker-process line-flux
    storage, unphysical-row filtering, HDF5 schema, and ``float32`` dtype
    casting.
    """

    @staticmethod
    def _nebular_fit_instructions() -> dict[str, Any]:
        """
        Return minimal fit instructions containing a ``nebular`` component.

        Returns
        -------
        dict
            Fit instructions dictionary with free ``exponential:age`` and
            fixed ``nebular:logU``.
        """
        return {
            "redshift": 1.0,
            "exponential": {
                "age": (0.1, 2.0),
                "tau": 0.5,
                "metallicity": 0.5,
                "massformed": 9.5,
            },
            "nebular": {"logU": -2.5},
        }

    def test_line_list_validation(self) -> None:
        """
        Verify ``AtlasGenerator`` rejects invalid ``line_list`` arguments.
        """
        ha = "H  1  6562.80A"
        oiii = "O  3  5006.84A"
        fi_neb = self._nebular_fit_instructions()
        fi_no_neb = {
            "redshift": 1.0,
            "exponential": {"age": (0.1, 2.0), "massformed": 9.5},
        }

        with pytest.raises(ValueError, match="must be a sequence"):
            AtlasGenerator(fi_neb, filt_list=["f1"], line_list=ha)
        with pytest.raises(ValueError, match="must not be empty"):
            AtlasGenerator(fi_neb, filt_list=["f1"], line_list=[])
        with pytest.raises(ValueError, match="nebular"):
            AtlasGenerator(fi_no_neb, filt_list=["f1"], line_list=[ha])
        with pytest.raises(ValueError, match="Unknown emission line"):
            AtlasGenerator(fi_neb, filt_list=["f1"], line_list=["NO_SUCH_LINE"])
        with pytest.raises(ValueError, match="duplicate"):
            AtlasGenerator(fi_neb, filt_list=["f1"], line_list=[ha, ha])

        with AtlasGenerator(fi_neb, filt_list=["f1"], line_list=[ha, oiii]) as gen:
            assert gen.line_list == (ha, oiii)
            assert "line_list" not in gen._model_kwargs

    def test_single_process_line_atlas_and_write_samples(self, tmp_path: Path) -> None:
        """
        Verify single-process ``line_atlas`` capture, filtering, and casting.

        Parameters
        ----------
        tmp_path : pathlib.Path
            The built-in pytest temporary directory fixture path.
        """
        from bagpipes import config

        ha = "H  1  6562.80A"
        oiii = "O  3  5006.84A"
        ha_idx = list(config.line_names).index(ha)
        oiii_idx = list(config.line_names).index(oiii)
        n_all = len(config.line_names)

        fi = self._nebular_fit_instructions()
        fake_lines = [
            np.arange(n_all, dtype=np.float64) * 1e-19 + 1e-17,
            np.arange(n_all, dtype=np.float64) * 1e-19 + 2e-17,
            np.arange(n_all, dtype=np.float64) * 1e-19 + 3e-17,
        ]
        call_state = {"i": 0}

        with (
            patch(
                "bagpipes_extended.atlas.generator.BagpipesSpecGenerator"
            ) as mock_sg_cls,
            AtlasGenerator(fi, filt_list=["f1", "f2"], line_list=[ha, oiii]) as gen,
        ):
            mock_sg = mock_sg_cls.return_value

            def _fake_sample_phot(vec: np.ndarray, **kwargs: Any) -> np.ndarray:
                assert kwargs.get("compute_lines") is True
                i = call_state["i"]
                call_state["i"] += 1
                mock_sg.model_gal = SimpleNamespace(
                    sfh=SimpleNamespace(unphysical=(i == 1)),
                    _em_lines=fake_lines[i],
                )
                return np.array([1e-18, 2e-18, float(i == 1)], dtype=np.float64)

            mock_sg.sample_phot.side_effect = _fake_sample_phot
            gen.gen_samples(n_samples=3, seed=5, parallel=0, store_derived=False)

            assert gen.line_atlas is not None
            assert gen.line_atlas.shape == (3, 2)
            assert np.all(np.isnan(gen.line_atlas[1]))

            out_path = tmp_path / "line_atlas_f32.h5"
            gen.write_samples(out_path, atlas_dtype=np.float32)

        with h5py.File(out_path, "r") as h5f:
            assert h5f.attrs["line_list"] == str([ha, oiii])
            assert "line_atlas" in h5f
            ds = h5f["line_atlas"][:]
            assert ds.dtype == np.float32
            assert ds.shape == (2, 2)
            expected = np.array(
                [
                    [fake_lines[0][ha_idx], fake_lines[0][oiii_idx]],
                    [fake_lines[2][ha_idx], fake_lines[2][oiii_idx]],
                ],
                dtype=np.float32,
            )
            np.testing.assert_allclose(ds, expected)

    def test_worker_process_batch_populates_line_atlas(self) -> None:
        """
        Verify ``init_worker`` and ``worker_process_batch`` fill ``line_atlas``.
        """
        from bagpipes import config

        ha = "H  1  6562.80A"
        oiii = "O  3  5006.84A"
        ha_idx = list(config.line_names).index(ha)
        oiii_idx = list(config.line_names).index(oiii)
        n_all = len(config.line_names)
        fake_em = np.full(n_all, 5.0e-18, dtype=np.float64)
        fake_em[ha_idx] = 1.2e-16
        fake_em[oiii_idx] = 2.4e-16

        fi = self._nebular_fit_instructions()
        n_samples = 2
        n_sampled = 1
        n_output = 3
        n_lines = 2
        itemsize = np.dtype(float).itemsize

        with (
            SharedMemoryManager(ctx=_get_smm_context()) as smm,
            patch(
                "bagpipes_extended.atlas.generator.BagpipesSpecGenerator"
            ) as mock_sg_cls,
        ):
            mock_sg = mock_sg_cls.return_value
            mock_sg.model_gal = SimpleNamespace(
                sfh=SimpleNamespace(unphysical=False),
                _em_lines=fake_em,
            )

            def _fake_sample_phot(
                vec: np.ndarray, out: np.ndarray, compute_lines: bool = False
            ) -> np.ndarray:
                assert compute_lines is True
                out[:] = [1e-18, 2e-18, 0.0]
                return out

            mock_sg.sample_phot.side_effect = _fake_sample_phot

            shm_params = smm.SharedMemory(size=n_samples * n_sampled * itemsize)
            shm_model = smm.SharedMemory(size=n_samples * n_output * itemsize)
            shm_lines = smm.SharedMemory(size=n_samples * n_lines * itemsize)
            parent_params = np.ndarray(
                (n_samples, n_sampled), dtype=float, buffer=shm_params.buf
            )
            parent_params[:] = [[0.25], [0.75]]
            parent_lines = np.ndarray(
                (n_samples, n_lines), dtype=float, buffer=shm_lines.buf
            )
            try:
                init_worker(
                    shared_init_params_name=shm_params.name,
                    shared_init_params_shape=(n_samples, n_sampled),
                    shared_model_atlas_name=shm_model.name,
                    shared_model_atlas_shape=(n_samples, n_output),
                    fit_instructions=fi,
                    model_kwargs={"filt_list": ["f1", "f2"], "phot_units": "ergscma"},
                    prior_args=([(0.1, 2.0)], ["uniform"], [{}]),
                    full_ndim=2,
                    factored_mass_idx=1,
                    factored_mass_ref=9.5,
                    shared_line_atlas_name=shm_lines.name,
                    shared_line_atlas_shape=(n_samples, n_lines),
                    line_indices=np.array([ha_idx, oiii_idx], dtype=np.intp),
                )
                assert worker_process_batch((0, 2)) == 2
                np.testing.assert_allclose(
                    parent_lines,
                    np.array([[1.2e-16, 2.4e-16], [1.2e-16, 2.4e-16]]),
                )
            finally:
                _close_worker_handles()


def test_atlas_generator_extra_derived_single_and_parallel(tmp_path: Path) -> None:
    """
    Verify ``extra_derived=True`` writes all 14 SFH derived datasets in HDF5.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Built-in pytest temporary directory fixture.
    """
    from bagpipes_extended._utils import _ALL_SFH_DERIVED_VARS

    fi = {
        "redshift": 0.5,
        "exponential": {
            "massformed": (8.0, 10.0),
            "age": (0.2, 1.0),
            "tau": 0.4,
            "metallicity": 0.5,
        },
    }
    dummy_sfh = SimpleNamespace(
        unphysical=False,
        **{var: float(i + 1) for i, var in enumerate(_ALL_SFH_DERIVED_VARS)},
    )

    with AtlasGenerator(
        fi,
        filt_list=["f1.txt", "f2.txt"],
        phot_units="ergscma",
        extra_derived=True,
    ) as gen:
        assert gen.derived_vars == _ALL_SFH_DERIVED_VARS
        with patch(
            "bagpipes_extended.atlas.generator.BagpipesSpecGenerator"
        ) as mock_sg_cls:
            mock_sg = mock_sg_cls.return_value
            mock_sg.model_gal = SimpleNamespace(sfh=dummy_sfh)
            mock_sg.sample_phot.return_value = np.array([1.0e-18, 2.0e-18, 0.0])
            gen.gen_samples(n_samples=4, seed=11, parallel=0, store_derived=True)
        out_path = tmp_path / "extra_derived.h5"
        gen.write_samples(out_path)

    with h5py.File(out_path, "r") as h5f:
        assert "derived" in h5f
        for i, var in enumerate(_ALL_SFH_DERIVED_VARS):
            assert var in h5f["derived"]
            np.testing.assert_allclose(h5f["derived"][var][:], float(i + 1))

    # Verify init_worker registers extra derived quantities and contvz when needed
    with (
        SharedMemoryManager(ctx=_get_smm_context()) as smm,
        patch("bagpipes_extended.atlas.generator.BagpipesSpecGenerator"),
        patch("bagpipes_extended.atlas.generator.register_contvz") as mock_reg_cvz,
        patch(
            "bagpipes_extended.atlas.generator.register_derived_quantities"
        ) as mock_reg_dq,
    ):
        shm_p = smm.SharedMemory(size=2 * 8)
        shm_m = smm.SharedMemory(size=2 * 3 * 8)
        shm_d = smm.SharedMemory(size=2 * len(_ALL_SFH_DERIVED_VARS) * 8)
        try:
            init_worker(
                shared_init_params_name=shm_p.name,
                shared_init_params_shape=(2, 1),
                shared_model_atlas_name=shm_m.name,
                shared_model_atlas_shape=(2, 3),
                fit_instructions={"redshift": 0.5, "contvz": {"n_bins": 5}},
                model_kwargs={"filt_list": ["f1", "f2"], "phot_units": "ergscma"},
                prior_args=([(0.1, 1.0)], ["uniform"], [{}]),
                shared_derived_atlas_name=shm_d.name,
                shared_derived_atlas_shape=(2, len(_ALL_SFH_DERIVED_VARS)),
                derived_vars=_ALL_SFH_DERIVED_VARS,
            )
            mock_reg_cvz.assert_called_once()
            mock_reg_dq.assert_called_once()
        finally:
            _close_worker_handles()
