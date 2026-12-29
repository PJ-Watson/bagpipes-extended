"""
Unit tests for the AtlasFitter module using pytest.
"""

from pathlib import Path
from typing import Any, Generator
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from numpy.typing import NDArray

from bagpipes_extended.atlas.fitter import (
    AtlasFitter,
    _AtlasConfig,
    fit_object,
    fit_single,
    init_worker,
)


class TestAtlasFitterSuite:
    """
    Tests for `bagpipes_extended.atlas.fitter.AtlasFitter`.

    Checks instantiation, configurations, and core logic of AtlasFitter.
    """

    @pytest.fixture
    def sample_fit_instructions(self) -> dict[str, Any]:
        """
        Provide a standard set of fit instructions.

        Returns
        -------
        dict
            A dictionary containing nested priors and parameter
            bounds for physical modeling.
        """
        return {
            "redshift": (0.1, 2.0),
            "redshift_prior": "uniform",
            "continuity": {
                "massformed": (8.0, 12.0),
                "massformed_prior": "gaussian",
                "massformed_prior_mu": 10.0,
                "massformed_prior_sigma": 0.5,
            },
            "dust": {"type": "Calzetti", "Av": (0.0, 4.0)},
        }

    @pytest.fixture
    def mock_fitter_dependencies(self) -> Generator[None, None, None]:
        """
        Mock the shared memory manager and process initialization systems.

        Yields
        ------
        None
            Yields control back to the test block while mocking backend
            multiprocessing managers and process pools.
        """
        with (
            patch("multiprocessing.managers.SharedMemoryManager.start"),
            patch("multiprocessing.managers.SharedMemoryManager.shutdown", create=True),
            patch("multiprocessing.Pool"),
        ):
            yield

    @pytest.fixture
    def base_fitter(
        self,
        sample_fit_instructions: dict,
        mock_fitter_dependencies: None,
        tmp_path: Path,
    ) -> AtlasFitter:
        """
        Construct an AtlasFitter instance with mocked paths and memory.

        Parameters
        ----------
        sample_fit_instructions : dict
            The base prior limits and distribution configurations fixture.
        mock_fitter_dependencies : None
            The fixture mocking multiprocessing backends.
        tmp_path : pathlib.Path
            The built-in Pytest temporary directory fixture path.

        Returns
        -------
        AtlasFitter
            An initialized instance of AtlasFitter with a dummy atlas.
        """
        atlas_file = tmp_path / "dummy_atlas.h5"
        atlas_file.touch()
        with patch.object(AtlasFitter, "_load_atlas") as mock_load:
            fitter = AtlasFitter(
                fit_instructions=sample_fit_instructions,
                atlas_path=atlas_file,
                out_path=tmp_path / "output",
                seed=42,
                overwrite=True,
            )
            mock_load.assert_called_once_with(atlas_file)
            return fitter

    def test_init_and_parameter_flattening(self, base_fitter: AtlasFitter) -> None:
        """
        Validate that the fit instructions are correctly parsed.

        Parameters
        ----------
        base_fitter : AtlasFitter
            The base initialized AtlasFitter fixture under test.
        """
        # Top level parameter tuple check
        assert "redshift" in base_fitter.params
        assert base_fitter.limits[base_fitter.params.index("redshift")] == (0.1, 2.0)

        # Nested dictionary parameter check
        assert "continuity:massformed" in base_fitter.params
        assert "dust:Av" in base_fitter.params

        # Verify hyperparameters assignment for non-uniform prior
        mass_idx = base_fitter.params.index("continuity:massformed")
        assert base_fitter.pdfs[mass_idx] == "gaussian"
        assert base_fitter.hyper_params[mass_idx] == {"mu": 10.0, "sigma": 0.5}

        # Context configurations
        assert base_fitter.ndim == 3
        assert base_fitter.overwrite is True
        assert isinstance(base_fitter.out_path, Path)

    def test_setup_vars_and_colnames(self, base_fitter: AtlasFitter) -> None:
        """
        Verify that the target catalogue columns match expectations.

        The output columns should depend on the `full_catalogue` flag and
        the presence of photometry in the observations.

        Parameters
        ----------
        base_fitter : AtlasFitter
            The base initialized AtlasFitter fixture under test.
        """
        # Baseline variables
        base_fitter._setup_vars()
        assert "stellar_mass" in base_fitter.vars
        assert "mass_weighted_zmet" in base_fitter.vars
        assert "redshift" in base_fitter.vars
        assert "UV_colour" not in base_fitter.vars  # Requires full_catalogue flag

        colnames = base_fitter._setup_colnames()
        assert "#ID" in colnames
        assert "redshift_16" in colnames
        assert "redshift_50" in colnames
        assert "redshift_84" in colnames
        assert "mass_weighted_zmet_50" in colnames
        assert "log_evidence" in colnames
        assert "n_eff" in colnames

        # Full catalogue enabled tracking, no photometry
        base_fitter.full_catalogue = True
        base_fitter._setup_vars()
        colnames_full = base_fitter._setup_colnames()
        assert "UV_colour" in base_fitter.vars
        assert "chisq_phot" not in colnames_full

        # Full catalogue enabled tracking
        base_fitter.photometry_exists = True
        base_fitter._setup_vars()
        colnames_full = base_fitter._setup_colnames()
        assert "UV_colour" in base_fitter.vars
        assert "chisq_phot" in colnames_full

    def test_context_manager_cleanup(
        self,
        sample_fit_instructions: dict,
        mock_fitter_dependencies: None,
        tmp_path: Path,
    ) -> None:
        """
        Test that the context manager functions correctly.

        Parameters
        ----------
        sample_fit_instructions : dict
            The base prior limits and distribution configurations fixture.
        mock_fitter_dependencies : None
            The fixture mocking multiprocessing backends.
        tmp_path : pathlib.Path
            The built-in Pytest temporary directory fixture path.
        """
        atlas_file = tmp_path / "a.h5"
        atlas_file.touch()
        with patch.object(AtlasFitter, "_load_atlas"):
            with AtlasFitter(
                sample_fit_instructions, atlas_file, tmp_path / "out"
            ) as fitter:
                fitter._process_pool = MagicMock()
                fitter.smm = MagicMock()
                mock_pool = fitter._process_pool
                mock_smm = fitter.smm

            # Once context closes, methods must invoke pool termination safely
            mock_pool.close.assert_called_once()
            mock_pool.join.assert_called_once()
            mock_smm.shutdown.assert_called_once()

    def test_process_pool_read_only_restriction(self, base_fitter: AtlasFitter) -> None:
        """
        Test if the read-only property prevents manual overwriting.

        Parameters
        ----------
        base_fitter : AtlasFitter
            The base initialized AtlasFitter fixture under test.

        Raises
        ------
        AttributeError
            If an attempt is made to directly overwrite the process pool
            property.
        """
        with pytest.raises(AttributeError, match="cannot be set directly"):
            base_fitter.process_pool = None

    @patch("h5py.File")
    def test_load_atlas_instruction_mismatch(
        self, mock_h5: MagicMock, base_fitter: AtlasFitter, tmp_path: Path
    ) -> None:
        """
        Check that fit instructions mismatches are correctly caught.

        Parameters
        ----------
        mock_h5 : unittest.mock.MagicMock
            Mock configuration wrapping the h5py File handler system.
        base_fitter : AtlasFitter
            The base initialized AtlasFitter fixture under test.
        tmp_path : pathlib.Path
            The built-in Pytest temporary directory fixture path.
        """
        # Simulated HDF5 contents carrying mismatched parameters
        mock_file = MagicMock()
        mock_file.attrs = {
            "fit_instructions": (
                "{'redshift': (5.0, 10.0)}"
            ),  # Incompatible range vs fixture
            "model_kwargs": "{}",
        }
        mock_h5.return_value.__enter__.return_value = mock_file

        with pytest.raises(ValueError, match="Fit instructions do not match"):
            base_fitter._load_atlas(tmp_path / "mismatch.h5")


class TestFunctionalFitHelpers:
    """
    Isolated checks wrapping the methods outside the object classes.

    This class groups functional verification procedures testing the
    isolated methods that run outside the `AtlasFitter` class environment.
    """

    @patch("bagpipes.galaxy")
    @patch("h5py.File")
    @patch("bagpipes_extended.atlas.fitter.fit_single")
    @patch("bagpipes.fitting.posterior")
    def test_fit_object_saves_new_h5_and_returns_row(
        self,
        mock_post: MagicMock,
        mock_fit_single: MagicMock,
        mock_h5: MagicMock,
        mock_galaxy: MagicMock,
        tmp_path: Path,
    ) -> None:
        """
        Verify workflow orchestration inside fit_object including filesystem calls and formatting.

        Parameters
        ----------
        mock_post : unittest.mock.MagicMock
            Mocked object wrapping the bagpipes posterior function path.
        mock_fit_single : unittest.mock.MagicMock
            Mocked object wrapping the target execution step inside fit_single.
        mock_h5 : unittest.mock.MagicMock
            Mock tracking standard h5py file open routines.
        mock_galaxy : unittest.mock.MagicMock
            Mock tracking bagpipes galaxy building setups.
        tmp_path : pathlib.Path
            The built-in Pytest temporary directory fixture path.
        """
        # Setup mock behavior outputs (fit_object calls return_derived=True)
        mock_fit_single.return_value = (
            {
                "samples2d": np.array([[1.1], [1.2], [1.3]]),
                "lnlike": np.zeros(3),
                "lnz": 12.5,
                "lnz_err": 0.2,
                "median": [1.2],
                "conf_int": [[1.1], [1.3]],
            },
            {"redshift": np.array([1.1, 1.2, 1.3])},
        )
        # Mock structural components needed by posterior_obj.samples
        mock_post_instance = MagicMock()
        mock_post_instance.samples = {"redshift": np.array([1.1, 1.2, 1.3])}
        mock_post.return_value = mock_post_instance

        parent_path = tmp_path / "posterior"
        parent_path.mkdir()
        out_path = tmp_path / "out"
        out_path.mkdir()

        atlas_cfg = _AtlasConfig(
            params=("redshift",),
            sampled_params=("redshift",),
            z_sampled_idx=0,
        )
        row = fit_object(
            ID="1234",
            atlas_cfg=atlas_cfg,
            load_data=MagicMock(),
            posterior_parent_path=parent_path,
            out_path=out_path,
            vars=["redshift"],
            z=1.0,
            rng_seed=42,
        )

        # Confirm the data structures map perfectly into row catalogues
        assert row["#ID"] == "1234"
        assert row["log_evidence"] == 12.5
        assert row["redshift_50"] == 1.2  # Median calculation check

    @patch("bagpipes_extended.atlas.fitter.shared_memory.SharedMemory")
    @patch("bagpipes_extended.atlas.fitter.np.ndarray")
    def test_init_worker(
        self, mock_ndarray: MagicMock, mock_shared_memory: MagicMock
    ) -> None:
        """
        Ensure worker processes map shared memory segments correctly.

        This test verifies that the worker initialization routine attaches to
        pre-existing shared memory segments by name without triggering new
        allocations, and wraps those backing buffers into NumPy array structures.

        Parameters
        ----------
        mock_ndarray : unittest.mock.MagicMock
            Mock tracking standard numpy array buffer-wrapping instantiations.
        mock_shared_memory : unittest.mock.MagicMock
            Mock tracking underlying OS shared memory initialization handles.
        """
        mock_shm_instance = MagicMock()
        mock_shm_instance.buf = b"dummy_buffer"
        mock_shared_memory.return_value = mock_shm_instance

        init_worker(
            shared_param_samples_name="param_shm",
            shared_param_samples_shape=(2, 10),
            shared_model_atlas_name="atlas_shm",
            shared_model_atlas_shape=(10, 100),
        )

        # Verify both memory segments attach
        assert mock_shared_memory.call_count == 2
        mock_shared_memory.assert_any_call(name="param_shm", create=False)
        mock_shared_memory.assert_any_call(name="atlas_shm", create=False)

        # Verify numpy arrays are wrapped over buffers
        assert mock_ndarray.call_count == 2


class TestUnitsScalingAndDtypeFixes:
    """
    Tests for unit consistency, flux scaling, and ``float32`` atlases.

    Verifies photometry unit handling across `AtlasGenerator` and
    `AtlasFitter`, exclusion of non-positive flux scaling factors in
    `fit_single`, and native ``float32`` atlas support when
    ``atlas_dtype=None``.
    """

    @staticmethod
    def _write_test_atlas(
        path: Path,
        fit_instructions: dict[str, Any],
        model_atlas: NDArray[np.floating],
        param_dict: dict[str, NDArray[np.floating]],
        phot_units: str = "ergscma",
        massformed_factored: bool = False,
        massformed_ref: float | None = None,
        massformed_param: str | None = None,
        physical_fraction: float = 1.0,
    ) -> None:
        """
        Write a minimal streamlined HDF5 atlas for unit tests.

        Parameters
        ----------
        path : pathlib.Path
            Destination path for the HDF5 atlas file.
        fit_instructions : dict
            Model fit instructions dictionary stored as an HDF5 attribute.
        model_atlas : ndarray of float, shape (n_samples, n_bands)
            Simulated model photometry grid to store in the atlas.
        param_dict : dict of {str: ndarray of float}
            Mapping from sampled parameter names to 1D arrays of shape
            ``(n_samples,)`` containing the corresponding parameter values.
        phot_units : str, optional
            Photometry units recorded in ``model_kwargs`` (``"ergscma"``
            or ``"mujy"``). By default ``"ergscma"``.
        massformed_factored : bool, optional
            Whether a single free ``massformed`` parameter was factored out
            at ``massformed_ref``. By default ``False``.
        massformed_ref : float, optional
            Reference ``log10`` mass used when ``massformed_factored=True``.
            By default ``None``.
        massformed_param : str, optional
            Name of the factored ``massformed`` parameter. By default
            ``None``.
        physical_fraction : float, optional
            Fraction of generated models retained after filtering. By
            default ``1.0``.
        """
        import h5py

        with h5py.File(path, "w") as h5f:
            h5f.attrs["fit_instructions"] = str(fit_instructions)
            h5f.attrs["model_kwargs"] = str({"phot_units": phot_units})
            h5f.attrs["massformed_factored"] = bool(massformed_factored)
            h5f.attrs["physical_fraction"] = float(physical_fraction)
            if massformed_factored:
                h5f.attrs["massformed_ref"] = float(massformed_ref)
                if massformed_param is not None:
                    h5f.attrs["massformed_param"] = massformed_param
            for k, arr in param_dict.items():
                h5f.create_dataset(k, data=arr)
            h5f.create_dataset("model_atlas", data=model_atlas)

    def test_atlas_generator_default_phot_units_and_validation(self) -> None:
        """
        Verify that AtlasGenerator defaults to ergscma and rejects invalid units.

        Checks that the default ``phot_units`` stored in
        ``_model_kwargs`` is ``"ergscma"`` and that passing an unsupported
        unit string raises a ``ValueError``.
        """
        from bagpipes_extended.atlas.generator import AtlasGenerator

        fit_instructions = {
            "redshift": 0.5,
            "dust": {"type": "Calzetti", "Av": (0.0, 1.0)},
        }
        with AtlasGenerator(fit_instructions=fit_instructions, filt_list=["f1"]) as gen:
            assert gen._model_kwargs["phot_units"] == "ergscma"

        with pytest.raises(ValueError, match="Unsupported phot_units"):
            AtlasGenerator(
                fit_instructions=fit_instructions,
                filt_list=["f1"],
                phot_units="jy",
            )

    def test_load_fast_phot_galaxy_unit_conversions(self) -> None:
        """
        Verify all four ``(phot_units, out_units)`` conversion combinations.

        Checks identity and cross-unit conversions between ``"mujy"`` and
        ``"ergscma"`` in `_load_fast_phot_galaxy`, and verifies that
        unsupported input or output unit strings raise ``ValueError``.
        """
        from bagpipes_extended.atlas.fitter import _load_fast_phot_galaxy

        eff_wavs = np.array([10000.0, 20000.0], dtype=float)
        conv = (1e-29 * 2.9979e18) / (eff_wavs**2)
        raw_mujy = np.array([[2.0, 0.2], [5.0, 0.5]], dtype=float)
        raw_erg = np.column_stack([raw_mujy[:, 0] * conv, raw_mujy[:, 1] * conv])

        g_mm = _load_fast_phot_galaxy(
            "1", lambda _: raw_mujy, eff_wavs, phot_units="mujy", out_units="mujy"
        )
        assert g_mm.out_units == "mujy"
        np.testing.assert_allclose(g_mm.photometry[:, 1:], raw_mujy)

        g_ee = _load_fast_phot_galaxy(
            "1", lambda _: raw_erg, eff_wavs, phot_units="ergscma", out_units="ergscma"
        )
        assert g_ee.out_units == "ergscma"
        np.testing.assert_allclose(g_ee.photometry[:, 1:], raw_erg)

        g_me = _load_fast_phot_galaxy(
            "1", lambda _: raw_mujy, eff_wavs, phot_units="mujy", out_units="ergscma"
        )
        assert g_me.out_units == "ergscma"
        np.testing.assert_allclose(g_me.photometry[:, 1:], raw_erg)

        g_em = _load_fast_phot_galaxy(
            "1", lambda _: raw_erg, eff_wavs, phot_units="ergscma", out_units="mujy"
        )
        assert g_em.out_units == "mujy"
        np.testing.assert_allclose(g_em.photometry[:, 1:], raw_mujy)

        with pytest.raises(ValueError, match="Unsupported phot_units"):
            _load_fast_phot_galaxy("1", lambda _: raw_mujy, eff_wavs, phot_units="jy")
        with pytest.raises(ValueError, match="Unsupported out_units"):
            _load_fast_phot_galaxy("1", lambda _: raw_mujy, eff_wavs, out_units="jy")

    def test_photometry_unit_mismatch_and_equivalence(self, tmp_path: Path) -> None:
        """
        Verify that AtlasFitter tracks atlas units and rejects mismatches.

        Confirms that fitting equivalent ``"ergscma"`` and ``"mujy"``
        atlases yields identical posterior samples and chi-squared values,
        that mismatched galaxy/atlas units raise ``ValueError`` in
        `fit_single`, and that unsupported on-disk atlas units raise
        ``ValueError`` on load.

        Parameters
        ----------
        tmp_path : pathlib.Path
            The built-in pytest temporary directory fixture path.
        """
        from bagpipes_extended.atlas.fitter import _load_fast_phot_galaxy

        fit_instructions = {"redshift": 0.5, "continuity": {"massformed": (8.0, 12.0)}}
        eff_wavs = np.array([10000.0, 20000.0, 30000.0], dtype=float)
        conv = (1e-29 * 2.9979e18) / (eff_wavs**2)

        atlas_mujy = np.array([[1.0, 2.0, 3.0], [2.0, 1.0, 0.5]], dtype=np.float64)
        atlas_erg = atlas_mujy * conv[np.newaxis, :]

        path_erg = tmp_path / "atlas_erg.h5"
        path_mujy = tmp_path / "atlas_mujy.h5"
        self._write_test_atlas(
            path_erg,
            fit_instructions,
            atlas_erg,
            {},
            phot_units="ergscma",
            massformed_factored=True,
            massformed_ref=10.0,
            massformed_param="continuity:massformed",
        )
        self._write_test_atlas(
            path_mujy,
            fit_instructions,
            atlas_mujy,
            {},
            phot_units="mujy",
            massformed_factored=True,
            massformed_ref=10.0,
            massformed_param="continuity:massformed",
        )

        obs_mujy = np.column_stack([atlas_mujy[0] * 1.5, np.array([0.1, 0.2, 0.3])])
        gal_erg = _load_fast_phot_galaxy(
            "1", lambda _: obs_mujy, eff_wavs, phot_units="mujy", out_units="ergscma"
        )
        gal_mujy = _load_fast_phot_galaxy(
            "1", lambda _: obs_mujy, eff_wavs, phot_units="mujy", out_units="mujy"
        )

        with (
            AtlasFitter(fit_instructions, path_erg, tmp_path / "out_erg") as fitter_erg,
            AtlasFitter(
                fit_instructions, path_mujy, tmp_path / "out_mujy"
            ) as fitter_mujy,
        ):
            assert fitter_erg.atlas_phot_units == "ergscma"
            assert fitter_mujy.atlas_phot_units == "mujy"

            with pytest.raises(ValueError, match="Photometry unit mismatch"):
                fit_single(
                    gal_mujy,
                    atlas_cfg=fitter_erg._atlas_cfg,
                    model_atlas=fitter_erg.shared_model_atlas,
                    param_samples=fitter_erg.shared_param_samples,
                )

            res_erg = fit_single(
                gal_erg,
                atlas_cfg=fitter_erg._atlas_cfg,
                n_posterior=20,
                rng_seed=123,
                model_atlas=fitter_erg.shared_model_atlas,
                param_samples=fitter_erg.shared_param_samples,
            )
            res_mujy = fit_single(
                gal_mujy,
                atlas_cfg=fitter_mujy._atlas_cfg,
                n_posterior=20,
                rng_seed=123,
                model_atlas=fitter_mujy.shared_model_atlas,
                param_samples=fitter_mujy.shared_param_samples,
            )
            np.testing.assert_allclose(res_erg["samples2d"], res_mujy["samples2d"])
            np.testing.assert_allclose(
                res_erg["chisq_phot"], res_mujy["chisq_phot"], atol=1e-12
            )

        bad_units_path = tmp_path / "atlas_bad_units.h5"
        self._write_test_atlas(
            bad_units_path,
            fit_instructions,
            atlas_erg,
            {},
            phot_units="jy",
            massformed_factored=True,
            massformed_ref=10.0,
            massformed_param="continuity:massformed",
        )
        with pytest.raises(ValueError, match="Unsupported atlas phot_units"):
            AtlasFitter(fit_instructions, bad_units_path, tmp_path / "out_bad")

    def test_fit_single_excludes_non_positive_scaling(self) -> None:
        """
        Verify that fit_single excludes non-positive scaling factors cleanly.

        Checks both partially negative observations (where only models with
        positive optimal scaling enter the posterior) and all-negative
        observations (where no model qualifies and finite ``lnz`` is
        returned with ``NaN`` chi-squared values), ensuring no runtime
        warnings are emitted.
        """
        import warnings

        from bagpipes_extended.atlas.fitter import _FastPhotGalaxy

        # Model 0 yields negative numerator (scaling=0), model 1 yields positive scaling
        atlas = np.array([[0.0, 10.0], [10.0, 0.0]], dtype=np.float64)
        param_samples = np.array([[0.1, 1.5]], dtype=np.float64)
        atlas_cfg = _AtlasConfig(
            params=("continuity:massformed", "dust:Av"),
            sampled_params=("dust:Av",),
            massformed_idx=0,
            massformed_ref=9.0,
            massformed_limits=(0.0, 20.0),
            scale_models=True,
        )
        phot_partial = np.array([[5000.0, 2.0, 0.01], [8000.0, -5.0, 0.01]])
        gal_partial = _FastPhotGalaxy("p", phot_partial, out_units="ergscma")

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = fit_single(
                gal_partial,
                atlas_cfg=atlas_cfg,
                n_posterior=30,
                rng_seed=1,
                model_atlas=atlas,
                param_samples=param_samples,
            )
        assert not caught
        assert np.all(np.isfinite(res["samples2d"]))
        # Only model 1 (dust:Av=1.5, scaling=0.2) should be selected
        assert np.all(res["samples2d"][:, 1] == 1.5)
        expected_mass = 9.0 + np.log10(0.2)
        np.testing.assert_allclose(res["samples2d"][:, 0], expected_mass, atol=0.02)

        # All-negative observations -> no positive-scaling model exists
        phot_neg = np.array([[5000.0, -2.0, 0.5], [8000.0, -3.0, 0.5]])
        gal_neg = _FastPhotGalaxy("n", phot_neg, out_units="ergscma")
        with warnings.catch_warnings(record=True) as caught_neg:
            warnings.simplefilter("always")
            res_neg = fit_single(
                gal_neg,
                atlas_cfg=atlas_cfg,
                n_posterior=10,
                rng_seed=1,
                model_atlas=atlas,
                param_samples=param_samples,
            )
        assert not caught_neg
        assert np.all(res_neg["samples2d"] == 0.0)
        assert np.all(np.isnan(res_neg["chisq_phot"]))
        assert np.isfinite(res_neg["lnz"])

    def test_atlas_dtype_none_supports_float32_atlas(self, tmp_path: Path) -> None:
        """
        Verify that atlas_dtype=None preserves float32 atlases and matches float64.

        Loads a ``float32`` atlas at physical ``"ergscma"`` flux scales
        (~1e-20) with both ``atlas_dtype=None`` and
        ``atlas_dtype=np.float64``, verifying that the in-memory dtype is
        preserved and fitting produces matching results. Also checks that
        unsupported dtypes raise ``ValueError``.

        Parameters
        ----------
        tmp_path : pathlib.Path
            The built-in pytest temporary directory fixture path.
        """
        from bagpipes_extended.atlas.fitter import _FastPhotGalaxy

        fit_instructions = {"redshift": 0.5, "continuity": {"massformed": (8.0, 12.0)}}
        rng = np.random.default_rng(seed=99)
        atlas_f32 = rng.uniform(1e-21, 5e-20, size=(20, 5)).astype(np.float32)
        atlas_path = tmp_path / "atlas_f32.h5"
        self._write_test_atlas(
            atlas_path,
            fit_instructions,
            atlas_f32,
            {},
            phot_units="ergscma",
            massformed_factored=True,
            massformed_ref=10.0,
            massformed_param="continuity:massformed",
        )

        wavs = np.linspace(10000.0, 40000.0, 5)
        flux = atlas_f32[7].astype(np.float64) * 3.0
        err = np.full(5, 1e-21, dtype=np.float64)
        gal = _FastPhotGalaxy("1", np.column_stack([wavs, flux, err]), "ergscma")

        with (
            AtlasFitter(
                fit_instructions, atlas_path, tmp_path / "out32", atlas_dtype=None
            ) as f32,
            AtlasFitter(
                fit_instructions, atlas_path, tmp_path / "out64", atlas_dtype=np.float64
            ) as f64,
        ):
            assert f32.shared_model_atlas.dtype == np.float32
            assert f64.shared_model_atlas.dtype == np.float64

            r32 = fit_single(
                gal,
                atlas_cfg=f32._atlas_cfg,
                n_posterior=25,
                rng_seed=42,
                model_atlas=f32.shared_model_atlas,
                param_samples=f32.shared_param_samples,
            )
            r64 = fit_single(
                gal,
                atlas_cfg=f64._atlas_cfg,
                n_posterior=25,
                rng_seed=42,
                model_atlas=f64.shared_model_atlas,
                param_samples=f64.shared_param_samples,
            )
            np.testing.assert_allclose(r32["samples2d"], r64["samples2d"])
            np.testing.assert_allclose(r32["chisq_phot"], r64["chisq_phot"])

        with pytest.raises(ValueError, match="Unsupported atlas_dtype"):
            AtlasFitter(
                fit_instructions, atlas_path, tmp_path / "out16", atlas_dtype=np.float16
            )


class TestEvidenceMassBoundsAndFactoring:
    """
    Tests for marginal log-evidence, mass bounds, and mass factoring.

    Verifies Monte Carlo ``lnz`` / ``lnz_err`` / ``n_eff`` estimation,
    ``massformed`` prior-bound enforcement and Laplace marginalization,
    unscaled handling for fixed-mass, AGN, and multi-component models, and
    `AtlasGenerator` mass factoring.
    """

    def test_lnz_lnz_err_n_eff_and_physical_fraction(self) -> None:
        """
        Verify marginal log-evidence, error, and effective sample size.

        Compares `fit_single` outputs against direct Monte Carlo
        integration over unscaled models, including the
        ``physical_fraction`` prior-volume correction.
        """
        from bagpipes_extended.atlas.fitter import _FastPhotGalaxy

        rng = np.random.default_rng(seed=17)
        atlas = rng.uniform(1.0, 3.0, size=(200, 4)).astype(np.float64)
        param_samples = rng.uniform(0.5, 2.0, size=(1, 200)).astype(np.float64)
        obs = atlas[12].copy()
        err = np.full(4, 0.25, dtype=np.float64)
        gal = _FastPhotGalaxy(
            "mc", np.column_stack([np.linspace(1e4, 4e4, 4), obs, err]), "ergscma"
        )

        chisq = np.sum(((atlas - obs) / err) ** 2, axis=1)
        k_phot = -0.5 * np.sum(np.log(2.0 * np.pi * err**2))
        c_min = float(np.min(chisq))
        w = np.exp(-0.5 * (chisq - c_min))
        w_sum = float(np.sum(w))
        expected_n_eff = (w_sum**2) / float(np.sum(w**2))
        expected_lnz = k_phot - 0.5 * c_min + np.log(w_sum / atlas.shape[0])
        expected_err = np.sqrt(1.0 / expected_n_eff - 1.0 / atlas.shape[0])

        cfg = _AtlasConfig(
            params=("dust:Av",),
            sampled_params=("dust:Av",),
            scale_models=False,
        )
        res = fit_single(
            gal,
            atlas_cfg=cfg,
            n_posterior=100,
            rng_seed=5,
            model_atlas=atlas,
            param_samples=param_samples,
        )
        np.testing.assert_allclose(res["lnz"], expected_lnz, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(res["lnz_err"], expected_err, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(res["n_eff"], expected_n_eff, rtol=1e-12, atol=1e-12)

        cfg_pf = _AtlasConfig(
            params=("dust:Av",),
            sampled_params=("dust:Av",),
            scale_models=False,
            physical_fraction=0.6,
        )
        res_pf = fit_single(
            gal,
            atlas_cfg=cfg_pf,
            n_posterior=100,
            rng_seed=5,
            model_atlas=atlas,
            param_samples=param_samples,
        )
        np.testing.assert_allclose(
            res_pf["lnz"], expected_lnz + np.log(0.6), rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(res_pf["lnz_err"], expected_err, rtol=1e-12)

    def test_massformed_bounds_and_non_uniform_prior(self) -> None:
        """
        Verify ``massformed`` bound enforcement and Gaussian prior weighting.

        Confirms that posterior samples never leave the declared
        ``massformed`` prior bounds even when the unconstrained scaling
        lies far outside them, that clamped chi-squared values include the
        exact boundary penalty, and that a Gaussian ``massformed`` prior
        shifts the posterior toward its mean.
        """
        from bagpipes_extended.atlas.fitter import _FastPhotGalaxy

        # Reference mass = 9.0, prior = (8.5, 9.5); unconstrained scaling = 100 (+2 dex)
        atlas = np.array([[1.0, 1.0, 1.0]], dtype=np.float64)
        param_samples = np.empty((0, 1), dtype=np.float64)
        obs = np.array([100.0, 100.0, 100.0], dtype=np.float64)
        err = np.full(3, 5.0, dtype=np.float64)
        gal = _FastPhotGalaxy(
            "b", np.column_stack([np.array([1e4, 2e4, 3e4]), obs, err]), "ergscma"
        )

        cfg_hi = _AtlasConfig(
            params=("continuity:massformed",),
            sampled_params=(),
            massformed_idx=0,
            massformed_ref=9.0,
            massformed_limits=(8.5, 9.5),
            scale_models=True,
        )
        res_hi = fit_single(
            gal,
            atlas_cfg=cfg_hi,
            n_posterior=200,
            rng_seed=11,
            model_atlas=atlas,
            param_samples=param_samples,
        )
        assert np.all(res_hi["samples2d"][:, 0] >= 8.5)
        assert np.all(res_hi["samples2d"][:, 0] <= 9.5)
        assert np.median(res_hi["samples2d"][:, 0]) > 9.4
        expected_chisq = np.sum(
            (
                (atlas[0] * 10.0 ** (res_hi["samples2d"][:, 0] - 9.0)[:, None] - obs)
                / err
            )
            ** 2,
            axis=1,
        )
        np.testing.assert_allclose(res_hi["chisq_phot"], expected_chisq, rtol=1e-10)

        # Gaussian prior with wide photometric uncertainty pulls mass toward mu
        obs_faint = np.array([1.0, 1.0, 1.0], dtype=np.float64)
        err_faint = np.array([0.8, 0.8, 0.8], dtype=np.float64)
        gal_faint = _FastPhotGalaxy(
            "g",
            np.column_stack([np.array([1e4, 2e4, 3e4]), obs_faint, err_faint]),
            "ergscma",
        )
        cfg_u = _AtlasConfig(
            params=("continuity:massformed",),
            sampled_params=(),
            massformed_idx=0,
            massformed_ref=9.0,
            massformed_limits=(7.0, 11.0),
            massformed_pdf="uniform",
            massformed_hyper_params={},
            scale_models=True,
        )
        cfg_g = _AtlasConfig(
            params=("continuity:massformed",),
            sampled_params=(),
            massformed_idx=0,
            massformed_ref=9.0,
            massformed_limits=(7.0, 11.0),
            massformed_pdf="Gaussian",
            massformed_hyper_params={"mu": 8.0, "sigma": 0.2},
            scale_models=True,
        )
        res_u = fit_single(
            gal_faint,
            atlas_cfg=cfg_u,
            n_posterior=2000,
            rng_seed=19,
            model_atlas=atlas,
            param_samples=param_samples,
        )
        res_g = fit_single(
            gal_faint,
            atlas_cfg=cfg_g,
            n_posterior=2000,
            rng_seed=19,
            model_atlas=atlas,
            param_samples=param_samples,
        )
        assert np.median(res_g["samples2d"][:, 0]) < np.median(res_u["samples2d"][:, 0])
        assert abs(np.median(res_g["samples2d"][:, 0]) - 8.0) < 0.3

    def test_fixed_mass_agn_multi_and_factored_mismatch(self, tmp_path: Path) -> None:
        """
        Verify unscaled mode for fixed-mass, AGN, and multi-component models.

        Confirms that `AtlasFitter` sets ``_scale_models = False`` when no
        free ``massformed`` parameter is present, when an ``"agn"``
        component is included, or when multiple free ``massformed``
        parameters exist, and raises ``ValueError`` when an atlas's
        ``massformed_factored`` flag disagrees with the model configuration.

        Parameters
        ----------
        tmp_path : pathlib.Path
            The built-in pytest temporary directory fixture path.
        """
        from bagpipes_extended.atlas.fitter import _FastPhotGalaxy

        # Fixed massformed
        fixed_fi = {
            "redshift": 0.5,
            "exponential": {"massformed": 9.5, "age": (0.1, 2.0)},
        }
        atlas = np.array([[1.0, 2.0], [3.0, 6.0]], dtype=np.float64)
        fixed_path = tmp_path / "atlas_fixed.h5"
        TestUnitsScalingAndDtypeFixes._write_test_atlas(
            fixed_path,
            fixed_fi,
            atlas,
            {"exponential:age": np.array([0.5, 1.5])},
            massformed_factored=False,
        )

        # AGN component present with free massformed
        agn_fi = {
            "redshift": 0.5,
            "exponential": {"massformed": (8.0, 11.0), "age": 1.0},
            "agn": {"alphalam": 1.0, "f5100A": (1e-20, 1e-18)},
        }
        agn_path = tmp_path / "atlas_agn.h5"
        TestUnitsScalingAndDtypeFixes._write_test_atlas(
            agn_path,
            agn_fi,
            atlas,
            {
                "agn:f5100A": np.array([1e-19, 2e-19]),
                "exponential:massformed": np.array([9.0, 10.0]),
            },
            massformed_factored=False,
        )

        # Multi-component free massformed
        multi_fi = {
            "redshift": 0.5,
            "exponential": {"massformed": (8.0, 11.0), "age": 1.0},
            "burst": {"massformed": (6.0, 10.0), "age": 0.5},
        }
        multi_path = tmp_path / "atlas_multi.h5"
        TestUnitsScalingAndDtypeFixes._write_test_atlas(
            multi_path,
            multi_fi,
            atlas,
            {
                "burst:massformed": np.array([7.0, 8.0]),
                "exponential:massformed": np.array([9.0, 10.0]),
            },
            massformed_factored=False,
        )

        gal = _FastPhotGalaxy(
            "u", np.array([[1e4, 3.0, 0.2], [2e4, 6.0, 0.2]]), "ergscma"
        )

        with (
            AtlasFitter(fixed_fi, fixed_path, tmp_path / "out_fixed") as f_fixed,
            AtlasFitter(agn_fi, agn_path, tmp_path / "out_agn") as f_agn,
            AtlasFitter(multi_fi, multi_path, tmp_path / "out_multi") as f_multi,
        ):
            assert f_fixed._scale_models is False
            assert f_agn._scale_models is False
            assert f_multi._scale_models is False

            res_fixed = fit_single(
                gal,
                atlas_cfg=f_fixed._atlas_cfg,
                n_posterior=20,
                rng_seed=3,
                model_atlas=f_fixed.shared_model_atlas,
                param_samples=f_fixed.shared_param_samples,
            )
            assert np.all(res_fixed["samples2d"][:, 0] == 1.5)
            np.testing.assert_allclose(res_fixed["chisq_phot"], 0.0, atol=1e-12)

            res_agn = fit_single(
                gal,
                atlas_cfg=f_agn._atlas_cfg,
                n_posterior=20,
                rng_seed=3,
                model_atlas=f_agn.shared_model_atlas,
                param_samples=f_agn.shared_param_samples,
            )
            # Model 1 matches exactly unscaled, so massformed must remain 10.0
            mf_col = f_agn.params.index("exponential:massformed")
            assert np.all(res_agn["samples2d"][:, mf_col] == 10.0)
            np.testing.assert_allclose(res_agn["chisq_phot"], 0.0, atol=1e-12)

        # Mismatched massformed_factored flag must raise ValueError on load
        bad_factored_path = tmp_path / "atlas_bad_factored.h5"
        TestUnitsScalingAndDtypeFixes._write_test_atlas(
            bad_factored_path,
            fixed_fi,
            atlas,
            {"exponential:age": np.array([0.5, 1.5])},
            massformed_factored=True,
            massformed_ref=9.5,
        )
        with pytest.raises(ValueError, match="massformed_factored"):
            AtlasFitter(fixed_fi, bad_factored_path, tmp_path / "out_bad_factored")

    def test_atlas_generator_mass_factoring_and_metadata(self, tmp_path: Path) -> None:
        """
        Verify ``AtlasGenerator`` mass factoring and HDF5 metadata attributes.

        Checks that single-component free-``massformed`` models are always
        factored out at the prior midpoint and omitted from the stored
        sampled parameter datasets, with ``massformed_factored=True``,
        ``massformed_ref``, ``massformed_param``, and
        ``physical_fraction`` written to HDF5, while AGN and
        multi-component mass models automatically disable factoring.

        Parameters
        ----------
        tmp_path : pathlib.Path
            The built-in pytest temporary directory fixture path.
        """
        import h5py

        from bagpipes_extended.atlas.generator import AtlasGenerator

        fi_single = {
            "redshift": 0.5,
            "exponential": {"massformed": (8.0, 12.0), "age": (0.1, 2.0)},
        }
        with (
            patch("bagpipes_extended.atlas.generator.BagpipesSpecGenerator") as mock_sg,
            AtlasGenerator(fi_single, filt_list=["f1", "f2"]) as gen,
        ):
            mock_sg.return_value.sample_phot.side_effect = [
                np.array([1.0, 2.0, 0.0]),
                np.array([1.0, 2.0, 1.0]),
                np.array([2.0, 4.0, 0.0]),
                np.array([3.0, 6.0, 0.0]),
            ]
            assert gen._factored_mass_idx == gen.params.index("exponential:massformed")
            assert gen._factored_mass_ref == 10.0
            assert "exponential:massformed" not in gen.sampled_params

            gen.gen_samples(n_samples=4, seed=42, sampling="sobol", store_derived=False)
            assert gen.param_vectors.shape == (4, len(gen.sampled_params))

            out_path = tmp_path / "factored.h5"
            gen.write_samples(out_path)

        with h5py.File(out_path, "r") as h5f:
            assert bool(h5f.attrs["massformed_factored"]) is True
            assert float(h5f.attrs["massformed_ref"]) == 10.0
            assert str(h5f.attrs["massformed_param"]) == "exponential:massformed"
            assert int(h5f.attrs["n_generated"]) == 4
            assert int(h5f.attrs["n_physical"]) == 3
            np.testing.assert_allclose(float(h5f.attrs["physical_fraction"]), 0.75)
            assert "exponential:massformed" not in h5f
            assert "exponential:age" in h5f

        fi_agn = {
            "redshift": 0.5,
            "exponential": {"massformed": (8.0, 12.0), "age": (0.1, 2.0)},
            "agn": {"f5100A": (1e-20, 1e-18)},
        }
        with AtlasGenerator(fi_agn, filt_list=["f1"]) as gen_agn:
            assert gen_agn._factored_mass_idx is None

        fi_multi = {
            "redshift": 0.5,
            "exponential": {"massformed": (8.0, 12.0), "age": (0.1, 2.0)},
            "burst": {"massformed": (6.0, 10.0), "age": 0.5},
        }
        with AtlasGenerator(fi_multi, filt_list=["f1"]) as gen_multi:
            assert gen_multi._factored_mass_idx is None


class TestAtlasFitterEdgeCases:
    """
    Regression tests for `AtlasFitter` edge cases and worker state handling.

    Covers validation of missing or directory ``atlas_path`` inputs,
    ``overwrite=True`` preservation of sibling run subdirectories under
    ``run="."``, resuming existing ``.h5`` posteriors in single-process
    mode without mutating module globals, and lazy caching of
    ``worker_spec_gen`` inside `_fit_object_task`.
    """

    @staticmethod
    def _write_tophat_filters(tmp_path: Path) -> list[str]:
        """
        Create two minimal top-hat filter transmission files.

        Parameters
        ----------
        tmp_path : pathlib.Path
            Temporary directory in which filter files are created.

        Returns
        -------
        list of str
            Absolute paths to the two filter curve files.
        """
        filt_paths: list[str] = []
        for idx, (lo, hi) in enumerate(((4000.0, 5000.0), (6000.0, 7000.0)), start=1):
            wavs = np.array([lo - 10.0, lo, hi, hi + 10.0])
            trans = np.array([0.0, 1.0, 1.0, 0.0])
            fpath = tmp_path / f"filter_{idx}.txt"
            np.savetxt(fpath, np.column_stack([wavs, trans]))
            filt_paths.append(str(fpath))
        return filt_paths

    @staticmethod
    def _write_atlas_with_derived(
        path: Path,
        fit_instructions: dict[str, Any],
        filt_list: list[str],
        model_atlas: NDArray[np.floating],
        param_dict: dict[str, NDArray[np.floating]],
        derived_dict: dict[str, NDArray[np.floating]],
        phot_units: str = "ergscma",
        massformed_factored: bool = False,
        massformed_ref: float | None = None,
        massformed_param: str | None = None,
    ) -> None:
        """
        Write a minimal HDF5 atlas including a ``derived`` group.

        Parameters
        ----------
        path : pathlib.Path
            Destination path for the HDF5 atlas file.
        fit_instructions : dict
            Model fit instructions dictionary stored as an HDF5 attribute.
        filt_list : list of str
            Filter curve paths stored in ``model_kwargs``.
        model_atlas : ndarray of float, shape (n_samples, n_bands)
            Simulated model photometry grid.
        param_dict : dict of {str: ndarray of float}
            Sampled parameter datasets stored at the HDF5 root.
        derived_dict : dict of {str: ndarray of float}
            Precomputed derived SFH quantities stored under ``derived/``.
        phot_units : str, optional
            Photometry units recorded in ``model_kwargs``. By default
            ``"ergscma"``.
        massformed_factored : bool, optional
            Whether a single free ``massformed`` parameter was factored out.
            By default ``False``.
        massformed_ref : float, optional
            Reference ``log10`` mass used when ``massformed_factored=True``.
            By default ``None``.
        massformed_param : str, optional
            Name of the factored ``massformed`` parameter. By default
            ``None``.
        """
        import h5py

        with h5py.File(path, "w") as h5f:
            h5f.attrs["fit_instructions"] = str(fit_instructions)
            h5f.attrs["model_kwargs"] = str(
                {"phot_units": phot_units, "filt_list": filt_list}
            )
            h5f.attrs["massformed_factored"] = bool(massformed_factored)
            h5f.attrs["physical_fraction"] = 1.0
            if massformed_factored:
                h5f.attrs["massformed_ref"] = float(massformed_ref)
                if massformed_param is not None:
                    h5f.attrs["massformed_param"] = massformed_param
            for key, arr in param_dict.items():
                h5f.create_dataset(key, data=arr)
            h5f.create_dataset("model_atlas", data=model_atlas)
            derived_grp = h5f.create_group("derived")
            for key, arr in derived_dict.items():
                derived_grp.create_dataset(key, data=arr)

    def test_init_missing_and_directory_atlas_path_raise(self, tmp_path: Path) -> None:
        """
        Verify ``AtlasFitter`` rejects missing and directory atlas paths.

        Parameters
        ----------
        tmp_path : pathlib.Path
            The built-in pytest temporary directory fixture path.
        """
        fit_instructions = {
            "redshift": 0.5,
            "exponential": {"massformed": 9.5, "age": (0.1, 2.0)},
        }

        missing = tmp_path / "does_not_exist.h5"
        with pytest.raises(FileNotFoundError, match="Atlas file not found"):
            AtlasFitter(fit_instructions, missing, tmp_path / "out_missing")

        atlas_dir = tmp_path / "atlas_dir"
        atlas_dir.mkdir()
        with pytest.raises(IsADirectoryError, match="got directory"):
            AtlasFitter(fit_instructions, atlas_dir, tmp_path / "out_dir")

    def test_fit_catalogue_overwrite_default_run_preserves_subdirectories(
        self, tmp_path: Path
    ) -> None:
        """
        Verify ``overwrite=True`` with ``run="."`` preserves subdirectories.

        Ensures `AtlasFitter.fit_catalogue` removes stale files in the
        posterior directory without raising ``IsADirectoryError`` or touching
        sibling run subdirectories.

        Parameters
        ----------
        tmp_path : pathlib.Path
            The built-in pytest temporary directory fixture path.
        """
        from astropy.table import Table

        from bagpipes_extended._utils import _SFH_DERIVED_VARS

        filt_list = self._write_tophat_filters(tmp_path)
        fit_instructions = {
            "redshift": 0.5,
            "exponential": {"massformed": 9.5, "age": (0.1, 2.0)},
        }
        atlas = np.array([[1e-18, 2e-18], [2e-18, 1e-18]], dtype=np.float64)
        param_dict = {"exponential:age": np.array([0.5, 1.5], dtype=np.float64)}
        derived_dict = {
            var: np.array([1.0, 2.0], dtype=np.float64) for var in _SFH_DERIVED_VARS
        }

        atlas_path = tmp_path / "atlas_overwrite.h5"
        self._write_atlas_with_derived(
            atlas_path, fit_instructions, filt_list, atlas, param_dict, derived_dict
        )

        out_path = tmp_path / "out_overwrite"
        post_root = out_path / "pipes" / "posterior"
        post_root.mkdir(parents=True)
        stale_file = post_root / "stale.h5"
        stale_file.write_bytes(b"stale")
        sibling_dir = post_root / "other_run"
        sibling_dir.mkdir()
        keep_file = sibling_dir / "keep.h5"
        keep_file.write_bytes(b"keep")

        def _load_data(obj_id: str) -> NDArray[np.float64]:
            return np.array([[1e-18, 1e-19], [2e-18, 1e-19]], dtype=np.float64)

        with AtlasFitter(
            fit_instructions,
            atlas_path,
            out_path,
            seed=7,
            overwrite=True,
        ) as fitter:
            fitter.fit_catalogue(
                IDs=["1"],
                load_data=_load_data,
                cat_filt_list=filt_list,
                n_posterior=10,
                parallel=0,
                phot_units="ergscma",
            )

        assert not stale_file.exists()
        assert keep_file.exists()
        assert keep_file.read_bytes() == b"keep"
        assert (post_root / "1.h5").is_file()

        cat_path = out_path / "pipes" / "cats" / "..fits"
        assert cat_path.is_file()
        cat = Table.read(cat_path)
        assert list(cat["#ID"]) == ["1"]

    def test_fit_catalogue_resume_existing_h5_single_proc_no_global_leak(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """
        Verify single-process resume does not fail or leak module globals.

        Runs an initial fit to produce a posterior ``.h5`` file, deletes the
        catalogue table, resets ``atlas_fitter.worker_spec_gen``, and resumes
        with a new `AtlasFitter` instance using ``overwrite=False``.

        Parameters
        ----------
        tmp_path : pathlib.Path
            The built-in pytest temporary directory fixture path.
        monkeypatch : pytest.MonkeyPatch
            Pytest fixture used to reset module-level worker globals.
        """
        from astropy.table import Table

        from bagpipes_extended._utils import _SFH_DERIVED_VARS
        from bagpipes_extended.atlas import fitter as af_mod

        filt_list = self._write_tophat_filters(tmp_path)
        fit_instructions = {
            "redshift": 0.5,
            "exponential": {
                "age": (0.2, 2.0),
                "tau": 0.5,
                "metallicity": 0.5,
                "massformed": 9.5,
            },
            "dust": {"type": "Calzetti", "Av": 0.2},
        }
        atlas = np.array([[1e-18, 2e-18], [2e-18, 1e-18]], dtype=np.float64)
        param_dict = {"exponential:age": np.array([0.5, 1.5], dtype=np.float64)}
        derived_dict = {
            var: np.array([9.0, 9.2], dtype=np.float64) for var in _SFH_DERIVED_VARS
        }

        atlas_path = tmp_path / "atlas_resume.h5"
        self._write_atlas_with_derived(
            atlas_path, fit_instructions, filt_list, atlas, param_dict, derived_dict
        )
        out_path = tmp_path / "out_resume"

        def _load_data(obj_id: str) -> NDArray[np.float64]:
            return np.array([[1e-18, 1e-19], [2e-18, 1e-19]], dtype=np.float64)

        with AtlasFitter(
            fit_instructions,
            atlas_path,
            out_path,
            seed=11,
            overwrite=True,
        ) as fitter1:
            fitter1.fit_catalogue(
                IDs=["1"],
                load_data=_load_data,
                cat_filt_list=filt_list,
                run="resume_run",
                n_posterior=10,
                full_catalogue=False,
                parallel=0,
                phot_units="ergscma",
            )

        cat_path = out_path / "pipes" / "cats" / "resume_run.fits"
        assert cat_path.is_file()
        cat_path.unlink()
        monkeypatch.setattr(af_mod, "worker_spec_gen", None)

        with AtlasFitter(
            fit_instructions,
            atlas_path,
            out_path,
            seed=11,
            overwrite=False,
        ) as fitter2:
            fitter2.fit_catalogue(
                IDs=["1"],
                load_data=_load_data,
                cat_filt_list=filt_list,
                run="resume_run",
                n_posterior=10,
                full_catalogue=False,
                parallel=0,
                phot_units="ergscma",
            )
            assert fitter2._local_spec_gen is not None
            assert af_mod.worker_spec_gen is None

        cat = Table.read(cat_path)
        assert len(cat) == 1
        assert np.isfinite(cat["stellar_mass_50"][0])
        assert np.isfinite(cat["sfr_50"][0])

    def test_fit_object_direct_resume_and_worker_task_caching(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """
        Verify direct ``fit_object`` resume and ``_fit_object_task`` caching.

        Checks that calling `fit_object` directly with ``spec_gen=None`` on
        an existing posterior ``.h5`` file does not raise
        ``UnboundLocalError`` or populate ``worker_spec_gen``, and that
        `_fit_object_task` lazily caches ``worker_spec_gen`` once for fixed
        filter lists while passing ``spec_gen=None`` when
        ``vary_filt_list=True``.

        Parameters
        ----------
        tmp_path : pathlib.Path
            The built-in pytest temporary directory fixture path.
        monkeypatch : pytest.MonkeyPatch
            Pytest fixture used to isolate module-level worker globals.
        """
        import h5py

        from bagpipes_extended.atlas import fitter as af_mod

        monkeypatch.setattr(af_mod, "worker_spec_gen", None)

        post_dir = tmp_path / "post"
        post_dir.mkdir()
        h5_path = post_dir / "obj1.h5"
        with h5py.File(h5_path, "w") as h5f:
            h5f.create_dataset("samples2d", data=np.array([[1.0], [1.2], [1.4]]))
            h5f.create_dataset("lnz", data=5.0)
            h5f.create_dataset("lnz_err", data=0.1)

        atlas_cfg = _AtlasConfig(
            params=("redshift",),
            sampled_params=("redshift",),
            z_sampled_idx=0,
        )
        with (
            patch("bagpipes.galaxy"),
            patch("bagpipes_extended.atlas.fitter.BagpipesSpecGenerator") as mock_sg,
            patch(
                "bagpipes_extended.atlas.fitter._compute_posterior_derived",
                return_value={"redshift": np.array([1.0, 1.2, 1.4])},
            ),
        ):
            row = fit_object(
                ID="obj1",
                atlas_cfg=atlas_cfg,
                filt_list=["f1"],
                z=1.2,
                load_data=MagicMock(),
                posterior_parent_path=post_dir,
                out_path=tmp_path,
                fit_instructions={"redshift": (0.5, 2.0)},
                vars=["redshift"],
                spec_gen=None,
            )

        assert row["#ID"] == "obj1"
        assert row["redshift_50"] == 1.2
        mock_sg.assert_called_once()
        assert af_mod.worker_spec_gen is None

        # Fixed filter list: _fit_object_task lazily caches worker_spec_gen once
        base_cfg = {
            "atlas_cfg": atlas_cfg,
            "load_data": MagicMock(),
            "posterior_parent_path": post_dir,
            "out_path": tmp_path,
            "spectrum_exists": False,
            "photometry_exists": True,
            "load_indices": None,
            "index_list": None,
            "redshift_range": 0.01,
            "fit_instructions": {"redshift": (0.5, 2.0)},
            "model_kwargs": {"filt_list": ["f1"], "phot_units": "ergscma"},
            "run": ".",
            "n_posterior": 10,
            "full_catalogue": False,
            "vars": ["redshift"],
            "rng_seed": 42,
            "vary_filt_list": False,
            "cat_filt_list": ["f1"],
            "fit_instructions_str": "{}",
            "eff_wavs": None,
            "phot_units": "ergscma",
        }
        monkeypatch.setattr(af_mod, "_worker_cfg", base_cfg)
        monkeypatch.setattr(af_mod, "worker_spec_gen", None)

        with (
            patch("bagpipes_extended.atlas.fitter.BagpipesSpecGenerator") as mock_sg,
            patch("bagpipes_extended.atlas.fitter.fit_object") as mock_fit_obj,
        ):
            sentinel_gen = MagicMock()
            mock_sg.return_value = sentinel_gen

            af_mod._fit_object_task(("a", None, 1.0, None))
            af_mod._fit_object_task(("b", None, 1.1, None))

            mock_sg.assert_called_once_with(
                fit_instructions=base_cfg["fit_instructions"],
                filt_list=["f1"],
                phot_units="ergscma",
            )
            assert af_mod.worker_spec_gen is sentinel_gen
            assert mock_fit_obj.call_count == 2
            for call in mock_fit_obj.call_args_list:
                assert call.kwargs["spec_gen"] is sentinel_gen

        # Variable filter list: _fit_object_task passes spec_gen=None
        vary_cfg = dict(base_cfg, vary_filt_list=True, cat_filt_list=None)
        monkeypatch.setattr(af_mod, "_worker_cfg", vary_cfg)
        monkeypatch.setattr(af_mod, "worker_spec_gen", None)

        with (
            patch("bagpipes_extended.atlas.fitter.BagpipesSpecGenerator") as mock_sg,
            patch("bagpipes_extended.atlas.fitter.fit_object") as mock_fit_obj,
        ):
            af_mod._fit_object_task(("c", ["f2"], 1.2, (1,)))
            mock_sg.assert_not_called()
            assert af_mod.worker_spec_gen is None
            assert mock_fit_obj.call_args.kwargs["spec_gen"] is None


class TestFilterListValidation:
    """
    Tests for filter-list validation and subset/reordered band mapping.

    Verifies atlas ``filt_list`` metadata checks, upfront validation of
    ``cat_filt_list`` (including ``vary_filt_list=True`` and
    ``cat_filt_list=None`` defaults), exact equivalence for subset and
    reordered filter lists via zero-weight band masking, and
    ``band_indices`` validation and worker forwarding.
    """

    @staticmethod
    def _write_three_tophat_filters(tmp_path: Path) -> list[str]:
        """
        Create three minimal non-overlapping top-hat filter files.

        Parameters
        ----------
        tmp_path : pathlib.Path
            Temporary directory in which filter files are created.

        Returns
        -------
        list of str
            Absolute paths to the three filter curve files.
        """
        filt_paths: list[str] = []
        windows = ((4000.0, 5000.0), (6000.0, 7000.0), (8000.0, 9000.0))
        for idx, (lo, hi) in enumerate(windows, start=1):
            wavs = np.array([lo - 10.0, lo, hi, hi + 10.0])
            trans = np.array([0.0, 1.0, 1.0, 0.0])
            fpath = tmp_path / f"band_{idx}.txt"
            np.savetxt(fpath, np.column_stack([wavs, trans]))
            filt_paths.append(str(fpath))
        return filt_paths

    @staticmethod
    def _default_fit_instructions() -> dict[str, Any]:
        """
        Return a minimal fixed-mass exponential model specification.

        Returns
        -------
        dict
            Fit instructions with a single free ``exponential:age``
            parameter.
        """
        return {
            "redshift": 0.5,
            "exponential": {
                "age": (0.2, 2.0),
                "tau": 0.5,
                "metallicity": 0.5,
                "massformed": 9.5,
            },
            "dust": {"type": "Calzetti", "Av": 0.2},
        }

    @staticmethod
    def _sample_atlas_arrays() -> tuple[
        NDArray[np.float64],
        dict[str, NDArray[np.float64]],
        dict[str, NDArray[np.float64]],
    ]:
        """
        Build deterministic 3-band atlas, parameter, and derived arrays.

        Returns
        -------
        model_atlas : ndarray of float64, shape (4, 3)
            Model photometry values across three bands.
        param_dict : dict of {str: ndarray of float64}
            Sampled parameter column dictionary.
        derived_dict : dict of {str: ndarray of float64}
            Derived SFH quantity dictionary.
        """
        from bagpipes_extended._utils import _SFH_DERIVED_VARS

        model_atlas = np.array(
            [
                [1.0e-18, 2.0e-18, 4.0e-18],
                [2.0e-18, 1.5e-18, 3.0e-18],
                [3.5e-18, 3.0e-18, 1.2e-18],
                [0.8e-18, 2.5e-18, 2.0e-18],
            ],
            dtype=np.float64,
        )
        param_dict = {
            "exponential:age": np.array([0.4, 0.8, 1.2, 1.6], dtype=np.float64)
        }
        derived_dict = {
            var: np.linspace(9.0, 9.6, 4, dtype=np.float64) for var in _SFH_DERIVED_VARS
        }
        return model_atlas, param_dict, derived_dict

    def test_load_atlas_validates_filt_list_metadata(self, tmp_path: Path) -> None:
        """
        Verify ``_load_atlas`` validates stored ``filt_list`` metadata.

        Checks that valid atlases populate ``atlas_filt_list``, while
        length mismatches and duplicate filter entries raise
        ``ValueError``.

        Parameters
        ----------
        tmp_path : pathlib.Path
            The built-in pytest temporary directory fixture path.
        """
        filt_list = self._write_three_tophat_filters(tmp_path)
        fi = self._default_fit_instructions()
        atlas, params, derived = self._sample_atlas_arrays()

        valid_path = tmp_path / "atlas_valid.h5"
        TestAtlasFitterEdgeCases._write_atlas_with_derived(
            valid_path, fi, filt_list, atlas, params, derived
        )
        with AtlasFitter(fi, valid_path, tmp_path / "out_valid") as fitter:
            assert fitter.atlas_filt_list == tuple(filt_list)

        mismatch_path = tmp_path / "atlas_len_mismatch.h5"
        TestAtlasFitterEdgeCases._write_atlas_with_derived(
            mismatch_path, fi, filt_list[:2], atlas, params, derived
        )
        with pytest.raises(ValueError, match="length"):
            AtlasFitter(fi, mismatch_path, tmp_path / "out_mismatch")

        dup_path = tmp_path / "atlas_dup_filt.h5"
        TestAtlasFitterEdgeCases._write_atlas_with_derived(
            dup_path,
            fi,
            [filt_list[0], filt_list[1], filt_list[0]],
            atlas,
            params,
            derived,
        )
        with pytest.raises(ValueError, match="duplicate"):
            AtlasFitter(fi, dup_path, tmp_path / "out_dup")

    def test_fit_catalogue_validates_cat_filt_list_and_defaults_to_atlas(
        self, tmp_path: Path
    ) -> None:
        """
        Verify upfront ``cat_filt_list`` validation and atlas default fallback.

        Ensures invalid filter lists and ``photometry_exists=False`` raise
        ``ValueError`` before removing existing posterior files under
        ``overwrite=True``, and confirms ``cat_filt_list=None`` defaults to
        ``atlas_filt_list`` while ``Path`` entries resolve cleanly.

        Parameters
        ----------
        tmp_path : pathlib.Path
            The built-in pytest temporary directory fixture path.
        """
        from astropy.table import Table

        filt_list = self._write_three_tophat_filters(tmp_path)
        extra_filt = tmp_path / "band_extra.txt"
        np.savetxt(
            extra_filt,
            np.column_stack(
                [[10000.0, 10010.0, 11000.0, 11010.0], [0.0, 1.0, 1.0, 0.0]]
            ),
        )
        fi = self._default_fit_instructions()
        atlas, params, derived = self._sample_atlas_arrays()
        atlas_path = tmp_path / "atlas_3b.h5"
        TestAtlasFitterEdgeCases._write_atlas_with_derived(
            atlas_path, fi, filt_list, atlas, params, derived
        )

        out_path = tmp_path / "out_val"
        post_dir = out_path / "pipes" / "posterior" / "val_run"
        post_dir.mkdir(parents=True)
        existing_h5 = post_dir / "existing.h5"
        existing_h5.write_bytes(b"keep")

        def _load_data(obj_id: str) -> NDArray[np.float64]:
            return np.column_stack([atlas[1], np.full(3, 1.0e-19)])

        with AtlasFitter(fi, atlas_path, out_path, seed=13, overwrite=True) as fitter:
            for bad_filts, pattern in (
                ([filt_list[0], str(extra_filt)], "not present in the atlas"),
                ([filt_list[0], filt_list[0]], "duplicate"),
                ([], "must not be empty"),
                (filt_list[0], "must be a sequence"),
            ):
                with pytest.raises(ValueError, match=pattern):
                    fitter.fit_catalogue(
                        IDs=["1"],
                        load_data=_load_data,
                        cat_filt_list=bad_filts,
                        run="val_run",
                        n_posterior=10,
                        phot_units="ergscma",
                    )

            with pytest.raises(ValueError, match="Photometric data is required"):
                fitter.fit_catalogue(
                    IDs=["1"],
                    load_data=_load_data,
                    photometry_exists=False,
                    cat_filt_list=filt_list,
                    run="val_run",
                    n_posterior=10,
                    phot_units="ergscma",
                )

            assert existing_h5.is_file()
            assert existing_h5.read_bytes() == b"keep"

            # Default cat_filt_list=None falls back to atlas_filt_list
            fitter.fit_catalogue(
                IDs=["1"],
                load_data=_load_data,
                cat_filt_list=None,
                run="default_run",
                n_posterior=20,
                phot_units="ergscma",
            )
            cat_default = Table.read(out_path / "pipes" / "cats" / "default_run.fits")

            # Path objects match the string entries stored in the atlas
            fitter.fit_catalogue(
                IDs=["1"],
                load_data=_load_data,
                cat_filt_list=[Path(f) for f in filt_list],
                run="path_run",
                n_posterior=20,
                phot_units="ergscma",
            )
            cat_paths = Table.read(out_path / "pipes" / "cats" / "path_run.fits")

        np.testing.assert_allclose(
            cat_default["log_evidence"][0], cat_paths["log_evidence"][0], rtol=1e-12
        )
        np.testing.assert_allclose(
            cat_default["exponential:age_50"][0],
            cat_paths["exponential:age_50"][0],
            rtol=1e-12,
        )

    def test_fit_catalogue_subset_and_reordered_cat_filt_list(
        self, tmp_path: Path
    ) -> None:
        """
        Verify reordered and subset ``cat_filt_list`` match canonical fits.

        Confirms that reordering ``[f3, f1, f2]`` reproduces the canonical
        ``[f1, f2, f3]`` fit exactly, and that fitting a subset
        ``[f3, f1]`` against a 3-band atlas matches fitting directly
        against a 2-band atlas built in that order for both
        ``full_catalogue=False`` and ``full_catalogue=True``.

        Parameters
        ----------
        tmp_path : pathlib.Path
            The built-in pytest temporary directory fixture path.
        """
        import h5py
        from astropy.table import Table

        filt_list = self._write_three_tophat_filters(tmp_path)
        fi = self._default_fit_instructions()
        atlas_3b, params, derived = self._sample_atlas_arrays()
        atlas_3b_path = tmp_path / "atlas_3b_map.h5"
        TestAtlasFitterEdgeCases._write_atlas_with_derived(
            atlas_3b_path, fi, filt_list, atlas_3b, params, derived
        )

        subset_order = [2, 0]
        subset_filts = [filt_list[i] for i in subset_order]
        atlas_2b = np.ascontiguousarray(atlas_3b[:, subset_order])
        atlas_2b_path = tmp_path / "atlas_2b_ref.h5"
        TestAtlasFitterEdgeCases._write_atlas_with_derived(
            atlas_2b_path, fi, subset_filts, atlas_2b, params, derived
        )

        obs_3b = np.column_stack([atlas_3b[2] * 1.05, np.array([2e-19, 1e-19, 3e-19])])
        reorder_idx = [2, 0, 1]
        reorder_filts = [filt_list[i] for i in reorder_idx]
        obs_reorder = obs_3b[reorder_idx]
        obs_subset = obs_3b[subset_order]

        out_3b = tmp_path / "out_3b"
        out_2b = tmp_path / "out_2b"
        with (
            AtlasFitter(fi, atlas_3b_path, out_3b, seed=21, overwrite=True) as f3,
            AtlasFitter(fi, atlas_2b_path, out_2b, seed=21, overwrite=True) as f2,
        ):
            f3.fit_catalogue(
                IDs=["obj"],
                load_data=lambda _: obs_3b,
                cat_filt_list=filt_list,
                run="canon",
                n_posterior=30,
                phot_units="ergscma",
            )
            f3.fit_catalogue(
                IDs=["obj"],
                load_data=lambda _: obs_reorder,
                cat_filt_list=reorder_filts,
                run="reordered",
                n_posterior=30,
                phot_units="ergscma",
            )

            with (
                h5py.File(out_3b / "pipes/posterior/canon/obj.h5", "r") as hc,
                h5py.File(out_3b / "pipes/posterior/reordered/obj.h5", "r") as hr,
            ):
                np.testing.assert_allclose(hc["samples2d"][()], hr["samples2d"][()])
                np.testing.assert_allclose(hc["chisq_phot"][()], hr["chisq_phot"][()])
                np.testing.assert_allclose(hc["lnz"][()], hr["lnz"][()], rtol=1e-12)

            for full_cat in (False, True):
                run_name = f"sub_{'full' if full_cat else 'fast'}"
                f3.fit_catalogue(
                    IDs=["obj"],
                    load_data=lambda _: obs_subset,
                    cat_filt_list=subset_filts,
                    run=run_name,
                    n_posterior=30,
                    full_catalogue=full_cat,
                    phot_units="ergscma",
                )
                f2.fit_catalogue(
                    IDs=["obj"],
                    load_data=lambda _: obs_subset,
                    cat_filt_list=subset_filts,
                    run=run_name,
                    n_posterior=30,
                    full_catalogue=full_cat,
                    phot_units="ergscma",
                )
                cat_sub = Table.read(out_3b / "pipes" / "cats" / f"{run_name}.fits")
                cat_ref = Table.read(out_2b / "pipes" / "cats" / f"{run_name}.fits")
                np.testing.assert_allclose(
                    cat_sub["log_evidence"][0], cat_ref["log_evidence"][0], rtol=1e-12
                )
                np.testing.assert_allclose(
                    cat_sub["exponential:age_50"][0],
                    cat_ref["exponential:age_50"][0],
                    rtol=1e-12,
                )
                if full_cat:
                    assert int(cat_sub["n_bands"][0]) == 2
                    np.testing.assert_allclose(
                        cat_sub["chisq_phot"][0], cat_ref["chisq_phot"][0], rtol=1e-12
                    )

    def test_fit_catalogue_vary_filt_list_subsets_and_validation(
        self, tmp_path: Path
    ) -> None:
        """
        Verify ``vary_filt_list=True`` validation and per-object band mapping.

        Checks validation errors (missing list, wrong length, 1D list of
        strings, unknown filter without clobbering existing outputs, and
        atlases without recorded ``filt_list``), and confirms a 3-object
        catalogue with varying filter subsets matches direct `fit_single`
        evaluations on the sliced atlas columns.

        Parameters
        ----------
        tmp_path : pathlib.Path
            The built-in pytest temporary directory fixture path.
        """
        import h5py
        from astropy.table import Table

        from bagpipes_extended.atlas import fitter as af_mod
        from bagpipes_extended.atlas.fitter import (
            _derive_object_seed,
            _FastPhotGalaxy,
        )

        filt_list = self._write_three_tophat_filters(tmp_path)
        extra_filt = tmp_path / "unknown_band.txt"
        np.savetxt(
            extra_filt,
            np.column_stack(
                [[10000.0, 10010.0, 11000.0, 11010.0], [0.0, 1.0, 1.0, 0.0]]
            ),
        )
        fi = self._default_fit_instructions()
        atlas_3b, params, derived = self._sample_atlas_arrays()
        atlas_path = tmp_path / "atlas_vary.h5"
        TestAtlasFitterEdgeCases._write_atlas_with_derived(
            atlas_path, fi, filt_list, atlas_3b, params, derived
        )

        # Atlas without filt_list must reject vary_filt_list=True
        no_fl_path = tmp_path / "atlas_no_fl.h5"
        TestUnitsScalingAndDtypeFixes._write_test_atlas(
            no_fl_path, fi, atlas_3b, params, phot_units="ergscma"
        )
        with AtlasFitter(fi, no_fl_path, tmp_path / "out_no_fl") as f_no_fl:
            with pytest.raises(ValueError, match="requires an atlas with `filt_list`"):
                f_no_fl.fit_catalogue(
                    IDs=["a"],
                    load_data=lambda _: np.ones((3, 2)),
                    cat_filt_list=[filt_list],
                    vary_filt_list=True,
                    phot_units="ergscma",
                )

        obj_orders = {
            "a": [0, 1, 2],
            "b": [0, 2],
            "c": [2, 1],
        }
        per_obj_filts = [[filt_list[i] for i in obj_orders[k]] for k in ("a", "b", "c")]
        obs_base = np.column_stack(
            [atlas_3b[0] * 1.1, np.array([1.5e-19, 2e-19, 2.5e-19])]
        )
        obs_by_id = {oid: obs_base[idxs] for oid, idxs in obj_orders.items()}

        out_path = tmp_path / "out_vary"
        post_dir = out_path / "pipes" / "posterior" / "vary_err"
        post_dir.mkdir(parents=True)
        keep_h5 = post_dir / "keep.h5"
        keep_h5.write_bytes(b"keep")

        with AtlasFitter(fi, atlas_path, out_path, seed=31, overwrite=True) as fitter:
            with pytest.raises(ValueError, match="must be provided"):
                fitter.fit_catalogue(
                    IDs=["a", "b"],
                    load_data=lambda oid: obs_by_id[oid],
                    cat_filt_list=None,
                    vary_filt_list=True,
                    run="vary_err",
                    phot_units="ergscma",
                )
            with pytest.raises(ValueError, match="same number of elements"):
                fitter.fit_catalogue(
                    IDs=["a", "b"],
                    load_data=lambda oid: obs_by_id[oid],
                    cat_filt_list=[filt_list],
                    vary_filt_list=True,
                    run="vary_err",
                    phot_units="ergscma",
                )
            with pytest.raises(ValueError, match="must be a sequence of filter paths"):
                fitter.fit_catalogue(
                    IDs=["a", "b", "c"],
                    load_data=lambda oid: obs_by_id[oid],
                    cat_filt_list=filt_list,
                    vary_filt_list=True,
                    run="vary_err",
                    phot_units="ergscma",
                )
            with pytest.raises(ValueError, match="not present in the atlas"):
                fitter.fit_catalogue(
                    IDs=["a", "b"],
                    load_data=lambda oid: obs_by_id[oid],
                    cat_filt_list=[filt_list, [filt_list[0], str(extra_filt)]],
                    vary_filt_list=True,
                    run="vary_err",
                    phot_units="ergscma",
                )
            assert keep_h5.is_file()
            assert keep_h5.read_bytes() == b"keep"

            for full_cat in (False, True):
                run_name = f"vary_{'full' if full_cat else 'fast'}"
                with patch(
                    "bagpipes_extended.atlas.fitter._normalise_filt_path",
                    wraps=af_mod._normalise_filt_path,
                ) as mock_norm:
                    fitter.fit_catalogue(
                        IDs=["a", "b", "c"],
                        load_data=lambda oid: obs_by_id[oid],
                        cat_filt_list=per_obj_filts,
                        vary_filt_list=True,
                        run=run_name,
                        n_posterior=25,
                        full_catalogue=full_cat,
                        phot_units="ergscma",
                    )
                assert mock_norm.call_count == len(filt_list)
                cat = Table.read(out_path / "pipes" / "cats" / f"{run_name}.fits")
                rows = {str(r["#ID"]): r for r in cat}
                for oid, idxs in obj_orders.items():
                    wavs = np.arange(len(idxs), dtype=np.float64) * 1000.0 + 4500.0
                    gal = _FastPhotGalaxy(
                        oid,
                        np.column_stack([wavs, obs_by_id[oid]]),
                        out_units="ergscma",
                    )
                    ref = fit_single(
                        gal,
                        atlas_cfg=fitter._atlas_cfg,
                        n_posterior=25,
                        rng_seed=_derive_object_seed(31, oid),
                        model_atlas=np.ascontiguousarray(atlas_3b[:, idxs]),
                        param_samples=fitter.shared_param_samples,
                    )
                    np.testing.assert_allclose(
                        rows[oid]["log_evidence"], ref["lnz"], rtol=1e-12
                    )
                    with h5py.File(
                        out_path / f"pipes/posterior/{run_name}/{oid}.h5", "r"
                    ) as h5f:
                        np.testing.assert_allclose(
                            h5f["samples2d"][()], ref["samples2d"]
                        )
                    if full_cat:
                        assert int(rows[oid]["n_bands"]) == len(idxs)

    def test_fit_single_band_indices_validation_and_worker_task_forwarding(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """
        Verify ``band_indices`` validation and ``_fit_object_task`` forwarding.

        Parameters
        ----------
        monkeypatch : pytest.MonkeyPatch
            Pytest fixture used to isolate module-level worker globals.
        """
        from bagpipes_extended.atlas import fitter as af_mod
        from bagpipes_extended.atlas.fitter import _FastPhotGalaxy

        atlas = np.array([[1.0, 2.0, 3.0], [2.0, 1.0, 0.5]], dtype=np.float64)
        param_samples = np.array([[0.5, 1.5]], dtype=np.float64)
        cfg = _AtlasConfig(params=("dust:Av",), sampled_params=("dust:Av",))
        gal_2 = _FastPhotGalaxy(
            "g2", np.array([[4500.0, 1.0, 0.1], [6500.0, 2.0, 0.1]]), "ergscma"
        )

        # Mismatched band count with band_indices=None
        with pytest.raises(ValueError, match="band count mismatch"):
            fit_single(
                gal_2, atlas_cfg=cfg, model_atlas=atlas, param_samples=param_samples
            )

        for bad_idx, pattern in (
            ([], "non-empty 1D"),
            ([0, 3], "must lie in"),
            ([-1, 0], "must lie in"),
            ([1, 1], "duplicate"),
            ([0], "does not match galaxy photometry band count"),
        ):
            with pytest.raises(ValueError, match=pattern):
                fit_single(
                    gal_2,
                    atlas_cfg=cfg,
                    model_atlas=atlas,
                    param_samples=param_samples,
                    band_indices=bad_idx,
                )

        # Worker forwarding for 4-tuple tasks
        base_cfg = {
            "atlas_cfg": cfg,
            "load_data": MagicMock(),
            "posterior_parent_path": Path("."),
            "out_path": Path("."),
            "spectrum_exists": False,
            "photometry_exists": True,
            "load_indices": None,
            "index_list": None,
            "redshift_range": 0.01,
            "fit_instructions": {"dust": {"Av": (0.0, 2.0)}},
            "model_kwargs": {"filt_list": ["f1", "f3"], "phot_units": "ergscma"},
            "run": ".",
            "n_posterior": 10,
            "full_catalogue": False,
            "vars": ["dust:Av"],
            "rng_seed": 42,
            "vary_filt_list": False,
            "cat_filt_list": ["f1", "f3"],
            "fit_instructions_str": "{}",
            "eff_wavs": None,
            "phot_units": "ergscma",
        }
        monkeypatch.setattr(af_mod, "_worker_cfg", base_cfg)
        monkeypatch.setattr(af_mod, "worker_spec_gen", MagicMock())

        with patch("bagpipes_extended.atlas.fitter.fit_object") as mock_fit_obj:
            af_mod._fit_object_task(("id4", None, 1.0, (2, 0)))
            assert mock_fit_obj.call_args.kwargs["band_indices"] == (2, 0)

            af_mod._fit_object_task(("id_none", None, 1.0, None))
            assert mock_fit_obj.call_args.kwargs["band_indices"] is None


class TestParityAndInspection:
    """
    Tests for `bagpipes 1.5.0` output parity, ``n_eff``, and atlas inspection.

    Covers ``mass_weighted_zmet`` in ``_SFH_DERIVED_VARS`` (including
    scaling invariance and legacy-atlas fallback), the
    ``pipes/cats/<run>.fits`` output catalogue convention, ``n_eff``
    exposure/resumption and low-``n_eff`` summary warnings, and
    `inspect_atlas`.
    """

    def test_mass_weighted_zmet_derived_and_legacy_atlas_fallback(
        self, tmp_path: Path
    ) -> None:
        """
        Verify ``mass_weighted_zmet`` scaling invariance and legacy fallback.

        Confirms that ``mass_weighted_zmet`` is included in
        ``_SFH_DERIVED_VARS``, remains invariant under uniform SFH mass
        scaling in `fit_single`, and that atlases missing
        ``derived/mass_weighted_zmet`` cleanly fall back to SFH evaluation
        to populate finite ``mass_weighted_zmet_50`` values.

        Parameters
        ----------
        tmp_path : pathlib.Path
            The built-in pytest temporary directory fixture path.
        """
        from astropy.table import Table

        from bagpipes_extended._utils import _DERIVED_VAR_TO_IDX, _SFH_DERIVED_VARS
        from bagpipes_extended.atlas.fitter import _FastPhotGalaxy

        assert "mass_weighted_zmet" in _SFH_DERIVED_VARS
        assert len(_SFH_DERIVED_VARS) == 9

        # Verify scaling invariance in fit_single
        atlas = np.array([[1.0, 2.0]], dtype=np.float64)
        param_samples = np.empty((0, 1), dtype=np.float64)
        derived_atlas = np.full((1, len(_SFH_DERIVED_VARS)), 1.0, dtype=np.float64)
        zmet_idx = _DERIVED_VAR_TO_IDX["mass_weighted_zmet"]
        derived_atlas[0, zmet_idx] = 0.42
        derived_atlas[0, _DERIVED_VAR_TO_IDX["stellar_mass"]] = 9.0
        derived_atlas[0, _DERIVED_VAR_TO_IDX["formed_mass"]] = 9.1
        derived_atlas[0, _DERIVED_VAR_TO_IDX["sfr"]] = 2.0

        cfg = _AtlasConfig(
            params=("exponential:massformed",),
            sampled_params=(),
            massformed_idx=0,
            massformed_ref=9.0,
            massformed_limits=(7.0, 12.0),
            scale_models=True,
        )
        obs = np.array([[4500.0, 10.0, 0.1], [6500.0, 20.0, 0.1]], dtype=np.float64)
        gal = _FastPhotGalaxy("z", obs, out_units="ergscma")
        _, derived = fit_single(
            gal,
            atlas_cfg=cfg,
            n_posterior=20,
            rng_seed=5,
            model_atlas=atlas,
            param_samples=param_samples,
            derived_atlas=derived_atlas,
            return_derived=True,
        )
        assert derived is not None
        np.testing.assert_allclose(derived["mass_weighted_zmet"], 0.42)
        assert np.all(derived["stellar_mass"] > 9.5)

        # Legacy atlas missing derived/mass_weighted_zmet falls back cleanly
        filt_list = TestAtlasFitterEdgeCases._write_tophat_filters(tmp_path)
        fi = {
            "redshift": 0.5,
            "exponential": {
                "age": (0.2, 2.0),
                "tau": 0.5,
                "metallicity": 0.5,
                "massformed": 9.5,
            },
            "dust": {"type": "Calzetti", "Av": 0.2},
        }
        legacy_derived = {
            var: np.array([9.0, 9.2], dtype=np.float64)
            for var in _SFH_DERIVED_VARS
            if var != "mass_weighted_zmet"
        }
        legacy_atlas = np.array([[1e-18, 2e-18], [2e-18, 1e-18]], dtype=np.float64)
        legacy_params = {"exponential:age": np.array([0.5, 1.5], dtype=np.float64)}
        atlas_path = tmp_path / "atlas_legacy_derived.h5"
        TestAtlasFitterEdgeCases._write_atlas_with_derived(
            atlas_path, fi, filt_list, legacy_atlas, legacy_params, legacy_derived
        )

        out_path = tmp_path / "out_legacy_derived"
        with AtlasFitter(fi, atlas_path, out_path, seed=3, overwrite=True) as fitter:
            assert fitter.shared_derived_atlas is None
            fitter.fit_catalogue(
                IDs=["1"],
                load_data=lambda _: np.array([[1e-18, 1e-19], [2e-18, 1e-19]]),
                cat_filt_list=filt_list,
                run="legacy_run",
                n_posterior=10,
                phot_units="ergscma",
            )

        cat = Table.read(out_path / "pipes" / "cats" / "legacy_run.fits")
        assert np.isfinite(cat["mass_weighted_zmet_50"][0])
        np.testing.assert_allclose(cat["mass_weighted_zmet_50"][0], 0.5, atol=1e-2)

    def test_catalogue_path_pipes_cats_and_nested_run(self, tmp_path: Path) -> None:
        """
        Verify catalogue output is written under ``pipes/cats/<run>.fits``.

        Parameters
        ----------
        tmp_path : pathlib.Path
            The built-in pytest temporary directory fixture path.
        """
        from astropy.table import Table

        from bagpipes_extended._utils import _SFH_DERIVED_VARS

        filt_list = TestAtlasFitterEdgeCases._write_tophat_filters(tmp_path)
        fi = {
            "redshift": 0.5,
            "exponential": {"massformed": 9.5, "age": (0.1, 2.0)},
        }
        atlas = np.array([[1e-18, 2e-18], [2e-18, 1e-18]], dtype=np.float64)
        params = {"exponential:age": np.array([0.5, 1.5], dtype=np.float64)}
        derived = {
            var: np.array([1.0, 2.0], dtype=np.float64) for var in _SFH_DERIVED_VARS
        }
        atlas_path = tmp_path / "atlas_nested.h5"
        TestAtlasFitterEdgeCases._write_atlas_with_derived(
            atlas_path, fi, filt_list, atlas, params, derived
        )

        out_path = tmp_path / "out_nested"
        expected_cat = out_path / "pipes" / "cats" / "field_a" / "run1.fits"
        with AtlasFitter(fi, atlas_path, out_path, seed=9, overwrite=True) as fitter:
            fitter.fit_catalogue(
                IDs=["1"],
                load_data=lambda _: np.array([[1e-18, 1e-19], [2e-18, 1e-19]]),
                cat_filt_list=filt_list,
                run="field_a/run1",
                n_posterior=10,
                phot_units="ergscma",
            )
            assert fitter.cat_path == expected_cat

        assert expected_cat.is_file()
        assert list(Table.read(expected_cat)["#ID"]) == ["1"]

    def test_n_eff_column_resume_and_low_n_eff_warning(self, tmp_path: Path) -> None:
        """
        Verify ``n_eff`` persistence, legacy resume, and low-``n_eff`` warning.

        Parameters
        ----------
        tmp_path : pathlib.Path
            The built-in pytest temporary directory fixture path.
        """
        import warnings

        import h5py
        from astropy.table import Table

        from bagpipes_extended._utils import _SFH_DERIVED_VARS

        filt_list = TestAtlasFitterEdgeCases._write_tophat_filters(tmp_path)
        fi = {
            "redshift": 0.5,
            "exponential": {
                "age": (0.2, 2.0),
                "tau": 0.5,
                "metallicity": 0.5,
                "massformed": 9.5,
            },
            "dust": {"type": "Calzetti", "Av": 0.2},
        }
        atlas = np.array([[1e-18, 2e-18], [2e-18, 1e-18]], dtype=np.float64)
        params = {"exponential:age": np.array([0.5, 1.5], dtype=np.float64)}
        derived = {
            var: np.array([9.0, 9.2], dtype=np.float64) for var in _SFH_DERIVED_VARS
        }
        atlas_path = tmp_path / "atlas_neff.h5"
        TestAtlasFitterEdgeCases._write_atlas_with_derived(
            atlas_path, fi, filt_list, atlas, params, derived
        )
        out_path = tmp_path / "out_neff"
        obs = np.array([[1e-18, 1e-19], [2e-18, 1e-19]], dtype=np.float64)

        # Low n_eff (< 10) emits a single summary warning for the whole catalogue
        with AtlasFitter(fi, atlas_path, out_path, seed=11, overwrite=True) as fitter:
            with pytest.warns(UserWarning, match="2/2 object\\(s\\) have low"):
                fitter.fit_catalogue(
                    IDs=["1", "2"],
                    load_data=lambda _: obs,
                    cat_filt_list=filt_list,
                    run="neff_warn",
                    n_posterior=10,
                    phot_units="ergscma",
                    min_n_eff=10.0,
                )

        cat_path = out_path / "pipes" / "cats" / "neff_warn.fits"
        cat1 = Table.read(cat_path)
        n_eff_1 = float(cat1["n_eff"][0])
        assert np.isfinite(n_eff_1) and 0.0 < n_eff_1 <= 2.0

        # Suppressing warning with min_n_eff=None or threshold <= n_eff
        cat_path.unlink()
        with AtlasFitter(fi, atlas_path, out_path, seed=11, overwrite=False) as fitter:
            with warnings.catch_warnings(record=True) as caught_none:
                warnings.simplefilter("always")
                fitter.fit_catalogue(
                    IDs=["1", "2"],
                    load_data=lambda _: obs,
                    cat_filt_list=filt_list,
                    run="neff_warn",
                    n_posterior=10,
                    phot_units="ergscma",
                    min_n_eff=None,
                )
            assert not [
                w for w in caught_none if "low effective sample size" in str(w.message)
            ]

            # Resuming preserves n_eff from existing HDF5
            cat_resumed = Table.read(cat_path)
            np.testing.assert_allclose(cat_resumed["n_eff"][0], n_eff_1, rtol=1e-12)

            cat_path.unlink()
            with warnings.catch_warnings(record=True) as caught_low_thresh:
                warnings.simplefilter("always")
                fitter.fit_catalogue(
                    IDs=["1", "2"],
                    load_data=lambda _: obs,
                    cat_filt_list=filt_list,
                    run="neff_warn",
                    n_posterior=10,
                    phot_units="ergscma",
                    min_n_eff=0.5,
                )
            assert not [
                w
                for w in caught_low_thresh
                if "low effective sample size" in str(w.message)
            ]

        # Resuming a legacy HDF5 without n_eff yields NaN
        legacy_h5_dir = out_path / "pipes" / "posterior" / "neff_legacy"
        legacy_h5_dir.mkdir(parents=True)
        with h5py.File(legacy_h5_dir / "1.h5", "w") as h5f:
            h5f.create_dataset("samples2d", data=np.array([[0.5], [0.5], [1.5]]))
            h5f.create_dataset("lnz", data=10.0)
            h5f.create_dataset("lnz_err", data=0.2)

        with AtlasFitter(fi, atlas_path, out_path, seed=11, overwrite=False) as fitter:
            fitter.fit_catalogue(
                IDs=["1"],
                load_data=lambda _: obs,
                cat_filt_list=filt_list,
                run="neff_legacy",
                n_posterior=3,
                phot_units="ergscma",
            )
            assert np.isnan(fitter.cat["n_eff"][0])
        cat_legacy = Table.read(out_path / "pipes" / "cats" / "neff_legacy.fits")
        assert np.ma.is_masked(cat_legacy["n_eff"][0]) or np.isnan(
            cat_legacy["n_eff"][0]
        )

    def test_inspect_atlas_metadata_and_errors(self, tmp_path: Path) -> None:
        """
        Verify `inspect_atlas` metadata extraction and path error handling.

        Parameters
        ----------
        tmp_path : pathlib.Path
            The built-in pytest temporary directory fixture path.
        """
        import h5py

        from bagpipes_extended._utils import _SFH_DERIVED_VARS
        from bagpipes_extended.atlas.fitter import inspect_atlas

        filt_list = TestAtlasFitterEdgeCases._write_tophat_filters(tmp_path)
        fi_factored = {
            "redshift": (0.2, 1.5),
            "exponential": {"massformed": (8.0, 12.0), "age": (0.1, 2.0)},
        }
        atlas_f32 = np.array([[1e-18, 2e-18], [2e-18, 1e-18]], dtype=np.float32)
        params_factored = {
            "redshift": np.array([0.4, 1.2], dtype=np.float64),
            "exponential:age": np.array([0.5, 1.5], dtype=np.float64),
        }
        derived = {
            var: np.array([9.0, 9.5], dtype=np.float64) for var in _SFH_DERIVED_VARS
        }

        factored_path = tmp_path / "atlas_inspect_factored.h5"
        TestAtlasFitterEdgeCases._write_atlas_with_derived(
            factored_path,
            fi_factored,
            filt_list,
            atlas_f32,
            params_factored,
            derived,
            phot_units="mujy",
            massformed_factored=True,
            massformed_ref=10.0,
            massformed_param="exponential:massformed",
        )
        with h5py.File(factored_path, "a") as h5f:
            h5f.attrs["n_generated"] = 4
            h5f.attrs["n_physical"] = 2
            h5f.attrs["physical_fraction"] = 0.5

        info = inspect_atlas(factored_path)
        assert info["path"] == factored_path
        assert info["n_samples"] == 2
        assert info["n_bands"] == 2
        assert info["atlas_dtype"] == np.dtype(np.float32)
        assert info["atlas_nbytes"] == atlas_f32.nbytes
        assert info["phot_units"] == "mujy"
        assert info["filt_list"] == tuple(filt_list)
        assert info["massformed_factored"] is True
        assert info["massformed_ref"] == 10.0
        assert info["massformed_param"] == "exponential:massformed"
        assert info["n_generated"] == 4
        assert info["n_physical"] == 2
        assert info["physical_fraction"] == 0.5
        assert info["z_range"] == (0.4, 1.2)
        assert info["has_derived"] is True
        assert set(info["derived_vars"]) == set(_SFH_DERIVED_VARS)
        assert set(info["sampled_params"]) == {"redshift", "exponential:age"}

        # Minimal unfactored atlas missing optional attributes and derived group
        fi_fixed = {
            "redshift": 0.5,
            "exponential": {"massformed": 9.5, "age": (0.1, 2.0)},
        }
        minimal_path = tmp_path / "atlas_inspect_minimal.h5"
        with h5py.File(minimal_path, "w") as h5f:
            h5f.attrs["fit_instructions"] = str(fi_fixed)
            h5f.attrs["model_kwargs"] = str({"phot_units": "ergscma"})
            h5f.create_dataset("exponential:age", data=np.array([0.5, 1.5]))
            h5f.create_dataset("model_atlas", data=atlas_f32.astype(np.float64))

        min_info = inspect_atlas(minimal_path)
        assert min_info["massformed_factored"] is False
        assert min_info["massformed_ref"] is None
        assert min_info["massformed_param"] is None
        assert min_info["n_generated"] is None
        assert min_info["n_physical"] == 2
        assert min_info["physical_fraction"] is None
        assert min_info["filt_list"] is None
        assert min_info["z_range"] is None
        assert min_info["has_derived"] is False
        assert min_info["derived_vars"] == ()

        with pytest.raises(FileNotFoundError, match="Atlas file not found"):
            inspect_atlas(tmp_path / "missing_atlas.h5")
        with pytest.raises(IsADirectoryError, match="got directory"):
            inspect_atlas(tmp_path)


class TestMakePlotsAndAnalysisHooks:
    """
    Tests for upstream-compatible ``make_plots`` and ``analysis_function`` hooks.

    Verifies upfront callable validation, execution ordering and cwd
    restoration (including ``"mujy"`` atlases and raised exceptions),
    PDF output generation for nested ``run`` paths, the conditional
    ``calib`` plotting branch, and worker-task forwarding.
    """

    @staticmethod
    def _build_two_param_atlas(
        tmp_path: Path,
        phot_units: str = "ergscma",
        name: str = "atlas_hooks.h5",
    ) -> tuple[Path, dict[str, Any], list[str], NDArray[np.float64]]:
        """
        Write a small 2-parameter HDF5 atlas suitable for upstream plotting.

        Parameters
        ----------
        tmp_path : pathlib.Path
            Temporary directory in which filter and atlas files are written.
        phot_units : str, optional
            Photometry units stored in the atlas (``"ergscma"`` or
            ``"mujy"``). By default ``"ergscma"``.
        name : str, optional
            Filename for the HDF5 atlas. By default ``"atlas_hooks.h5"``.

        Returns
        -------
        atlas_path : pathlib.Path
            Path to the generated HDF5 atlas.
        fit_instructions : dict
            Model specification dictionary with two free parameters.
        filt_list : list of str
            Paths to the three top-hat filter curves.
        obs : ndarray of float64, shape (3, 2)
            Observed fluxes and generous errors yielding a non-degenerate
            posterior across the atlas samples.
        """
        from bagpipes import filters

        from bagpipes_extended._utils import _SFH_DERIVED_VARS

        filt_list = TestFilterListValidation._write_three_tophat_filters(tmp_path)
        fi = {
            "redshift": 0.5,
            "exponential": {
                "age": (0.2, 2.0),
                "tau": 0.5,
                "metallicity": 0.5,
                "massformed": 9.5,
            },
            "dust": {"type": "Calzetti", "Av": (0.0, 1.0)},
        }
        base_erg = np.array(
            [
                [1.0e-18, 1.2e-18, 1.4e-18],
                [1.1e-18, 1.25e-18, 1.35e-18],
                [1.05e-18, 1.15e-18, 1.45e-18],
                [1.15e-18, 1.22e-18, 1.38e-18],
                [0.98e-18, 1.18e-18, 1.42e-18],
                [1.12e-18, 1.28e-18, 1.32e-18],
            ],
            dtype=np.float64,
        )
        eff_wavs = np.asarray(filters.filter_set(filt_list).eff_wavs, dtype=float)
        conv = (1e-29 * 2.9979e18) / (eff_wavs**2)
        if phot_units == "mujy":
            model_atlas = base_erg / conv[np.newaxis, :]
            obs_flux = model_atlas[0] * 1.02
            obs_err = model_atlas[0] * 0.5
        else:
            model_atlas = base_erg
            obs_flux = base_erg[0] * 1.02
            obs_err = base_erg[0] * 0.5

        param_dict = {
            "dust:Av": np.array([0.1, 0.25, 0.4, 0.55, 0.7, 0.85], dtype=np.float64),
            "exponential:age": np.array(
                [0.4, 0.7, 1.0, 1.3, 1.6, 1.9], dtype=np.float64
            ),
        }
        derived_dict = {
            var: np.linspace(9.0, 9.5, 6, dtype=np.float64) for var in _SFH_DERIVED_VARS
        }
        atlas_path = tmp_path / name
        TestAtlasFitterEdgeCases._write_atlas_with_derived(
            atlas_path,
            fi,
            filt_list,
            model_atlas,
            param_dict,
            derived_dict,
            phot_units=phot_units,
        )
        return atlas_path, fi, filt_list, np.column_stack([obs_flux, obs_err])

    def test_analysis_function_validation_and_execution_order(
        self, tmp_path: Path
    ) -> None:
        """
        Verify ``analysis_function`` validation, order, units, and cwd safety.

        Parameters
        ----------
        tmp_path : pathlib.Path
            The built-in pytest temporary directory fixture path.
        """
        import os

        import bagpipes

        atlas_erg, fi, filt_list, obs_erg = self._build_two_param_atlas(
            tmp_path, phot_units="ergscma", name="atlas_erg_hook.h5"
        )
        atlas_mujy, _, _, obs_mujy = self._build_two_param_atlas(
            tmp_path, phot_units="mujy", name="atlas_mujy_hook.h5"
        )

        out_dir = tmp_path / "out_hooks"
        post_dir = out_dir / "pipes" / "posterior" / "val_run"
        post_dir.mkdir(parents=True)
        keep_h5 = post_dir / "keep.h5"
        keep_h5.write_bytes(b"keep")

        orig_cwd = os.getcwd()
        orig_bp_dir = bagpipes.utils.working_dir

        with AtlasFitter(fi, atlas_erg, out_dir, seed=7, overwrite=True) as fitter:
            with pytest.raises(TypeError, match="must be callable or None"):
                fitter.fit_catalogue(
                    IDs=["1"],
                    load_data=lambda _: obs_erg,
                    cat_filt_list=filt_list,
                    run="val_run",
                    analysis_function="not_callable",
                    phot_units="ergscma",
                )
            assert keep_h5.is_file()
            assert keep_h5.read_bytes() == b"keep"

            # Verify analysis_function receives bagpipes.fit and runs before plots
            events: list[str] = []
            seen_units: list[str] = []

            def _analysis(obj_fit: bagpipes.fit) -> None:
                assert isinstance(obj_fit, bagpipes.fit)
                assert hasattr(obj_fit, "galaxy")
                assert hasattr(obj_fit, "posterior")
                assert hasattr(obj_fit, "fitted_model")
                assert hasattr(obj_fit, "results")
                seen_units.append(obj_fit.galaxy.out_units)
                events.append("analysis")

            def _record_plot(*args: Any, **kwargs: Any) -> None:
                events.append("plot")

            with (
                patch.object(
                    bagpipes.fit, "plot_spectrum_posterior", side_effect=_record_plot
                ),
                patch.object(bagpipes.fit, "plot_corner"),
                patch.object(bagpipes.fit, "plot_1d_posterior"),
                patch.object(bagpipes.fit, "plot_sfh_posterior"),
            ):
                fitter.fit_catalogue(
                    IDs=["1"],
                    load_data=lambda _: obs_erg,
                    cat_filt_list=filt_list,
                    run="order_run",
                    n_posterior=20,
                    make_plots=True,
                    analysis_function=_analysis,
                    phot_units="ergscma",
                )
            assert events == ["analysis", "plot"]
            assert seen_units == ["ergscma"]
            assert os.getcwd() == orig_cwd
            assert bagpipes.utils.working_dir == orig_bp_dir

            # Exception inside analysis_function still restores cwd & working_dir
            def _boom(obj_fit: bagpipes.fit) -> None:
                raise RuntimeError("hook failure")

            with pytest.raises(RuntimeError, match="hook failure"):
                fitter.fit_catalogue(
                    IDs=["1"],
                    load_data=lambda _: obs_erg,
                    cat_filt_list=filt_list,
                    run="boom_run",
                    n_posterior=10,
                    analysis_function=_boom,
                    phot_units="ergscma",
                )
            assert os.getcwd() == orig_cwd
            assert bagpipes.utils.working_dir == orig_bp_dir

        # mujy atlas passes an ergscma bagpipes.galaxy into analysis_function
        mujy_units: list[str] = []
        with AtlasFitter(
            fi, atlas_mujy, tmp_path / "out_mujy_hook", seed=7, overwrite=True
        ) as fitter_m:
            fitter_m.fit_catalogue(
                IDs=["m1"],
                load_data=lambda _: obs_mujy,
                cat_filt_list=filt_list,
                run="mujy_run",
                n_posterior=15,
                analysis_function=lambda f: mujy_units.append(f.galaxy.out_units),
                phot_units="mujy",
            )
        assert mujy_units == ["ergscma"]
        assert os.getcwd() == orig_cwd
        assert bagpipes.utils.working_dir == orig_bp_dir

    def test_make_plots_saves_upstream_pdf_files_and_supports_nested_run(
        self, tmp_path: Path
    ) -> None:
        """
        Verify ``make_plots=True`` writes all four upstream PDF plots.

        Parameters
        ----------
        tmp_path : pathlib.Path
            The built-in pytest temporary directory fixture path.
        """
        import os

        import bagpipes

        atlas_path, fi, filt_list, obs = self._build_two_param_atlas(
            tmp_path, phot_units="ergscma", name="atlas_pdf.h5"
        )
        out_path = tmp_path / "out_pdf"
        orig_cwd = os.getcwd()
        orig_bp_dir = bagpipes.utils.working_dir

        with AtlasFitter(
            atlas_path=atlas_path,
            fit_instructions=fi,
            out_path=out_path,
            seed=17,
            overwrite=True,
        ) as fitter:
            fitter.fit_catalogue(
                IDs=["g1"],
                load_data=lambda _: obs,
                cat_filt_list=filt_list,
                run="field_a/plot_run",
                n_posterior=30,
                make_plots=True,
                phot_units="ergscma",
            )

        plot_dir = out_path / "pipes" / "plots" / "field_a" / "plot_run"
        for suffix in ("_fit.pdf", "_corner.pdf", "_1d_post.pdf", "_sfh.pdf"):
            pdf_file = plot_dir / f"g1{suffix}"
            assert pdf_file.is_file()
            assert pdf_file.stat().st_size > 0

        assert os.getcwd() == orig_cwd
        assert bagpipes.utils.working_dir == orig_bp_dir

    def test_make_plots_calib_branch_and_worker_task_forwarding(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """
        Verify conditional ``plot_calibration`` and worker-task forwarding.

        Parameters
        ----------
        tmp_path : pathlib.Path
            The built-in pytest temporary directory fixture path.
        monkeypatch : pytest.MonkeyPatch
            Pytest fixture used to isolate module-level worker globals.
        """
        from bagpipes_extended.atlas import fitter as af_mod

        for has_calib in (False, True):
            mock_fit = MagicMock()
            mock_fit.fitted_model.fit_instructions = (
                {"calib": {"type": "polynomial_bayesian"}} if has_calib else {}
            )
            with patch(
                "bagpipes_extended.atlas.fitter.bagpipes.fit",
                return_value=mock_fit,
            ):
                af_mod._run_post_fit_hooks(
                    ID="1",
                    galaxy=MagicMock(),
                    load_data=MagicMock(),
                    filt_list=None,
                    fit_instructions={},
                    out_path=tmp_path,
                    run="calib_test",
                    n_posterior=10,
                    spectrum_exists=False,
                    photometry_exists=True,
                    load_indices=None,
                    index_list=None,
                    phot_units="ergscma",
                    atlas_phot_units="ergscma",
                    make_plots=True,
                    analysis_function=None,
                )
            mock_fit.plot_spectrum_posterior.assert_called_once()
            mock_fit.plot_corner.assert_called_once()
            mock_fit.plot_1d_posterior.assert_called_once()
            mock_fit.plot_sfh_posterior.assert_called_once()
            if has_calib:
                mock_fit.plot_calibration.assert_called_once()
            else:
                mock_fit.plot_calibration.assert_not_called()

        # Worker forwarding for make_plots and analysis_function
        sentinel_cb = MagicMock()
        cfg = _AtlasConfig(params=("dust:Av",), sampled_params=("dust:Av",))
        worker_cfg = {
            "atlas_cfg": cfg,
            "load_data": MagicMock(),
            "posterior_parent_path": tmp_path,
            "out_path": tmp_path,
            "spectrum_exists": False,
            "photometry_exists": True,
            "load_indices": None,
            "index_list": None,
            "redshift_range": 0.01,
            "fit_instructions": {"dust": {"Av": (0.0, 2.0)}},
            "model_kwargs": {"filt_list": ["f1"], "phot_units": "ergscma"},
            "run": ".",
            "n_posterior": 10,
            "full_catalogue": False,
            "vars": ["dust:Av"],
            "rng_seed": 42,
            "vary_filt_list": False,
            "cat_filt_list": ["f1"],
            "fit_instructions_str": "{}",
            "eff_wavs": None,
            "phot_units": "ergscma",
            "make_plots": True,
            "analysis_function": sentinel_cb,
        }
        monkeypatch.setattr(af_mod, "_worker_cfg", worker_cfg)
        monkeypatch.setattr(af_mod, "worker_spec_gen", MagicMock())

        with patch("bagpipes_extended.atlas.fitter.fit_object") as mock_fit_obj:
            af_mod._fit_object_task(("w1", None, 1.0, None))
            assert mock_fit_obj.call_args.kwargs["make_plots"] is True
            assert mock_fit_obj.call_args.kwargs["analysis_function"] is sentinel_cb


class TestEmissionLineFitting:
    """
    Tests for joint photometry and emission-line fitting in `AtlasFitter`.

    Covers HDF5 line-atlas validation, `inspect_atlas` metadata, exact
    unblended and blended joint likelihoods (scaled and unscaled,
    ``float32`` and ``float64``), catalogue integration with
    ``full_catalogue=True``, ``.h5`` resume, and empty per-object line
    lists.
    """

    _HA = "H  1  6562.80A"
    _OIII = "O  3  5006.84A"
    _HB = "H  1  4861.32A"

    @staticmethod
    def _write_line_atlas(
        path: Path,
        fi: dict[str, Any],
        filt_list: list[str],
        model_atlas: NDArray[np.floating],
        line_atlas: NDArray[np.floating],
        line_list: list[str],
        param_dict: dict[str, NDArray[np.floating]],
        derived_dict: dict[str, NDArray[np.floating]],
        massformed_factored: bool = False,
        massformed_ref: float | None = None,
        massformed_param: str | None = None,
    ) -> None:
        """
        Write a minimal HDF5 atlas containing ``line_atlas`` and ``line_list``.

        Parameters
        ----------
        path : pathlib.Path
            Destination path for the HDF5 atlas file.
        fi : dict
            Model fit instructions dictionary.
        filt_list : list of str
            Filter curve paths stored in ``model_kwargs``.
        model_atlas : ndarray of float, shape (n_samples, n_bands)
            Model photometry array.
        line_atlas : ndarray of float, shape (n_samples, n_lines)
            Model emission-line flux array in erg/s/cm^2.
        line_list : list of str
            Ordered Cloudy emission-line names matching ``line_atlas``.
        param_dict : dict of {str: ndarray of float}
            Sampled parameter datasets.
        derived_dict : dict of {str: ndarray of float}
            Derived SFH datasets.
        massformed_factored : bool, optional
            Whether ``massformed`` was factored out. By default ``False``.
        massformed_ref : float, optional
            Reference ``log10`` mass when factored. By default ``None``.
        massformed_param : str, optional
            Factored ``massformed`` parameter name. By default ``None``.
        """
        import h5py

        TestAtlasFitterEdgeCases._write_atlas_with_derived(
            path,
            fi,
            filt_list,
            model_atlas,
            param_dict,
            derived_dict,
            phot_units="ergscma",
            massformed_factored=massformed_factored,
            massformed_ref=massformed_ref,
            massformed_param=massformed_param,
        )
        with h5py.File(path, "a") as h5f:
            h5f.attrs["line_list"] = str(line_list)
            h5f.create_dataset("line_atlas", data=line_atlas)

    def test_load_and_inspect_line_atlas_metadata_and_validation(
        self, tmp_path: Path
    ) -> None:
        """
        Verify ``_load_atlas`` validation and `inspect_atlas` line metadata.

        Parameters
        ----------
        tmp_path : pathlib.Path
            The built-in pytest temporary directory fixture path.
        """
        import h5py

        from bagpipes_extended._utils import _SFH_DERIVED_VARS
        from bagpipes_extended.atlas.fitter import inspect_atlas

        filt_list = TestAtlasFitterEdgeCases._write_tophat_filters(tmp_path)
        fi = {
            "redshift": 0.5,
            "exponential": {"massformed": 9.5, "age": (0.1, 2.0)},
            "nebular": {"logU": -2.5},
        }
        model_atlas = np.array([[1e-18, 2e-18], [2e-18, 1e-18]], dtype=np.float64)
        line_atlas = np.array(
            [[1e-16, 2e-16, 0.5e-16], [2e-16, 1e-16, 1.0e-16]], dtype=np.float32
        )
        line_list = [self._HA, self._OIII, self._HB]
        params = {"exponential:age": np.array([0.5, 1.5], dtype=np.float64)}
        derived = {
            var: np.array([9.0, 9.2], dtype=np.float64) for var in _SFH_DERIVED_VARS
        }

        valid_path = tmp_path / "atlas_lines_ok.h5"
        self._write_line_atlas(
            valid_path,
            fi,
            filt_list,
            model_atlas,
            line_atlas,
            line_list,
            params,
            derived,
        )
        info = inspect_atlas(valid_path)
        assert info["has_lines"] is True
        assert info["line_list"] == tuple(line_list)
        assert info["n_lines"] == 3

        with AtlasFitter(
            fi, valid_path, tmp_path / "out_ok_f32", atlas_dtype=None
        ) as f_nat:
            assert f_nat.atlas_line_list == tuple(line_list)
            assert f_nat.shared_line_atlas.dtype == np.float32

        # Missing line_list attribute
        bad_missing_attr = tmp_path / "atlas_lines_missing_attr.h5"
        TestAtlasFitterEdgeCases._write_atlas_with_derived(
            bad_missing_attr, fi, filt_list, model_atlas, params, derived
        )
        with h5py.File(bad_missing_attr, "a") as h5f:
            h5f.create_dataset("line_atlas", data=line_atlas)
        with pytest.raises(ValueError, match="both `line_atlas` dataset"):
            AtlasFitter(fi, bad_missing_attr, tmp_path / "out_b1")

        # Duplicate entries in line_list
        bad_dup = tmp_path / "atlas_lines_dup.h5"
        self._write_line_atlas(
            bad_dup,
            fi,
            filt_list,
            model_atlas,
            line_atlas,
            [self._HA, self._HA, self._HB],
            params,
            derived,
        )
        with pytest.raises(ValueError, match="duplicate"):
            AtlasFitter(fi, bad_dup, tmp_path / "out_b2")

        # Row-count mismatch
        bad_rows = tmp_path / "atlas_lines_rows.h5"
        self._write_line_atlas(
            bad_rows,
            fi,
            filt_list,
            model_atlas,
            line_atlas[:1],
            line_list,
            params,
            derived,
        )
        with pytest.raises(ValueError, match="row count"):
            AtlasFitter(fi, bad_rows, tmp_path / "out_b3")

        # Column-count mismatch
        bad_cols = tmp_path / "atlas_lines_cols.h5"
        self._write_line_atlas(
            bad_cols,
            fi,
            filt_list,
            model_atlas,
            line_atlas[:, :2],
            line_list,
            params,
            derived,
        )
        with pytest.raises(ValueError, match="column count"):
            AtlasFitter(fi, bad_cols, tmp_path / "out_b4")

    def test_fit_single_joint_unblended_and_blended_scaled_and_unscaled(self) -> None:
        """
        Verify exact joint photometry + line-flux likelihoods and scaling.

        Compares `fit_single` against direct NumPy calculations for both
        ``scale_models=False`` and ``scale_models=True`` (including
        ``float32`` atlases and blended line doublets).
        """
        from bagpipes_extended.atlas.fitter import _FastPhotGalaxy

        phot_atlas = np.array(
            [[1.0e-18, 2.0e-18], [1.5e-18, 1.0e-18], [0.8e-18, 1.8e-18]],
            dtype=np.float64,
        )
        line_atlas = np.array(
            [
                [1.0e-16, 2.0e-16, 0.5e-16],
                [3.0e-16, 0.2e-16, 0.1e-16],
                [0.5e-16, 1.0e-16, 1.5e-16],
            ],
            dtype=np.float64,
        )
        param_samples = np.array([[0.3, 0.9, 1.5]], dtype=np.float64)
        line_list = (self._HA, self._OIII, self._HB)

        # Blend [OIII] + Hbeta as second observed line
        line_labels = [self._HA, [self._OIII, self._HB]]
        true_scale = 2.5
        obs_phot = np.array(
            [
                [4500.0, phot_atlas[1, 0] * true_scale, 2.0e-19],
                [6500.0, phot_atlas[1, 1] * true_scale, 2.0e-19],
            ]
        )
        obs_lines = np.array(
            [
                [line_atlas[1, 0] * true_scale, 1.0e-17],
                [(line_atlas[1, 1] + line_atlas[1, 2]) * true_scale, 1.0e-17],
            ]
        )
        gal = _FastPhotGalaxy("j", obs_phot, out_units="ergscma")

        # Unscaled exact evidence and chi-squared check
        cfg_unscaled = _AtlasConfig(
            params=("exponential:age",),
            sampled_params=("exponential:age",),
            scale_models=False,
            atlas_line_list=line_list,
        )
        res_u = fit_single(
            gal,
            atlas_cfg=cfg_unscaled,
            n_posterior=30,
            rng_seed=7,
            model_atlas=phot_atlas,
            param_samples=param_samples,
            line_atlas=line_atlas,
            line_labels=line_labels,
            line_fluxes=obs_lines,
        )
        blended_models = np.column_stack(
            [line_atlas[:, 0], line_atlas[:, 1] + line_atlas[:, 2]]
        )
        c_phot = np.sum(((phot_atlas - obs_phot[:, 1]) / obs_phot[:, 2]) ** 2, axis=1)
        c_line = np.sum(
            ((blended_models - obs_lines[:, 0]) / obs_lines[:, 1]) ** 2, axis=1
        )
        c_tot = c_phot + c_line
        k_tot = -0.5 * (
            np.sum(np.log(2.0 * np.pi * obs_phot[:, 2] ** 2))
            + np.sum(np.log(2.0 * np.pi * obs_lines[:, 1] ** 2))
        )
        c_min = float(np.min(c_tot))
        w = np.exp(-0.5 * (c_tot - c_min))
        expected_lnz = k_tot - 0.5 * c_min + np.log(np.sum(w) / 3.0)
        np.testing.assert_allclose(res_u["lnz"], expected_lnz, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(
            res_u["chisq_tot"], res_u["chisq_phot"] + res_u["chisq_lines"], rtol=1e-12
        )
        np.testing.assert_allclose(
            res_u["lnlike"], k_tot - 0.5 * res_u["chisq_tot"], rtol=1e-12
        )

        # Scaled mode: float32 matches float64 and selects true model + scaling
        cfg_scaled = _AtlasConfig(
            params=("exponential:massformed", "exponential:age"),
            sampled_params=("exponential:age",),
            massformed_idx=0,
            massformed_ref=9.0,
            massformed_limits=(7.0, 12.0),
            scale_models=True,
            atlas_line_list=line_list,
        )
        res_s64 = fit_single(
            gal,
            atlas_cfg=cfg_scaled,
            n_posterior=40,
            rng_seed=19,
            model_atlas=phot_atlas,
            param_samples=param_samples,
            line_atlas=line_atlas,
            line_labels=line_labels,
            line_fluxes=obs_lines,
        )
        res_s32 = fit_single(
            gal,
            atlas_cfg=cfg_scaled,
            n_posterior=40,
            rng_seed=19,
            model_atlas=phot_atlas.astype(np.float32),
            param_samples=param_samples,
            line_atlas=line_atlas.astype(np.float32),
            line_labels=line_labels,
            line_fluxes=obs_lines,
        )
        np.testing.assert_allclose(
            res_s32["samples2d"], res_s64["samples2d"], rtol=1e-5
        )
        np.testing.assert_allclose(
            res_s32["chisq_tot"], res_s64["chisq_tot"], rtol=1e-4, atol=1e-4
        )
        assert np.all(res_s64["samples2d"][:, 1] == 0.9)
        np.testing.assert_allclose(
            np.median(res_s64["samples2d"][:, 0]),
            9.0 + np.log10(true_scale),
            atol=0.05,
        )
        assert np.all(res_s64["chisq_tot"] < 15.0)

        # Validation errors on mismatched line labels/fluxes
        with pytest.raises(ValueError, match="not present in the atlas"):
            fit_single(
                gal,
                atlas_cfg=cfg_unscaled,
                model_atlas=phot_atlas,
                param_samples=param_samples,
                line_atlas=line_atlas,
                line_labels=["UNKNOWN_LINE"],
                line_fluxes=np.array([[1e-16, 1e-17]]),
            )
        with pytest.raises(ValueError, match="Both `line_labels` and `line_fluxes`"):
            fit_single(
                gal,
                atlas_cfg=cfg_unscaled,
                model_atlas=phot_atlas,
                param_samples=param_samples,
                line_atlas=line_atlas,
                line_labels=[self._HA],
            )
        with pytest.raises(ValueError, match="shape"):
            fit_single(
                gal,
                atlas_cfg=cfg_unscaled,
                model_atlas=phot_atlas,
                param_samples=param_samples,
                line_atlas=line_atlas,
                line_labels=[self._HA],
                line_fluxes=np.array([[1e-16, 1e-17], [2e-16, 1e-17]]),
            )

    def test_fit_catalogue_load_line_fluxes_full_cat_resume_and_empty(
        self, tmp_path: Path
    ) -> None:
        """
        Verify ``fit_catalogue(load_line_fluxes=...)`` end-to-end behaviour.

        Checks validation errors, ``full_catalogue=True`` columns
        (``chisq_tot``, ``chisq_lines``, ``n_lines``, ``chisq_phot``),
        ``.h5`` resume consistency, and empty per-object line lists.

        Parameters
        ----------
        tmp_path : pathlib.Path
            The built-in pytest temporary directory fixture path.
        """
        import h5py
        from astropy.table import Table

        from bagpipes_extended._utils import _SFH_DERIVED_VARS

        filt_list = TestAtlasFitterEdgeCases._write_tophat_filters(tmp_path)
        fi = {
            "redshift": 0.5,
            "exponential": {
                "age": (0.2, 2.0),
                "tau": 0.5,
                "metallicity": 0.5,
                "massformed": 9.5,
            },
            "nebular": {"logU": -2.5},
            "dust": {"type": "Calzetti", "Av": 0.2},
        }
        phot_atlas = np.array([[1e-18, 2e-18], [2e-18, 1e-18]], dtype=np.float64)
        line_atlas = np.array([[1e-16, 2e-16], [5e-16, 0.5e-16]], dtype=np.float64)
        line_list = [self._HA, self._OIII]
        params = {"exponential:age": np.array([0.5, 1.5], dtype=np.float64)}
        derived = {
            var: np.array([9.0, 9.2], dtype=np.float64) for var in _SFH_DERIVED_VARS
        }

        atlas_path = tmp_path / "atlas_cat_lines.h5"
        self._write_line_atlas(
            atlas_path,
            fi,
            filt_list,
            phot_atlas,
            line_atlas,
            line_list,
            params,
            derived,
        )
        no_lines_path = tmp_path / "atlas_cat_nolines.h5"
        TestAtlasFitterEdgeCases._write_atlas_with_derived(
            no_lines_path, fi, filt_list, phot_atlas, params, derived
        )

        obs_phot = np.array([[1e-18, 1e-19], [2e-18, 1e-19]], dtype=np.float64)

        def _load_lines(obj_id: str) -> tuple[list, NDArray[np.float64]]:
            if obj_id == "empty":
                return [], np.empty((0, 2), dtype=np.float64)
            return [self._HA, self._OIII], np.array(
                [[1e-16, 1e-17], [2e-16, 1e-17]], dtype=np.float64
            )

        out_path = tmp_path / "out_cat_lines"
        with AtlasFitter(
            fi, no_lines_path, tmp_path / "out_nolines", seed=5, overwrite=True
        ) as f_nl:
            with pytest.raises(ValueError, match="requires an atlas with `line_atlas`"):
                f_nl.fit_catalogue(
                    IDs=["g1"],
                    load_data=lambda _: obs_phot,
                    cat_filt_list=filt_list,
                    load_line_fluxes=_load_lines,
                    phot_units="ergscma",
                )

        with AtlasFitter(fi, atlas_path, out_path, seed=5, overwrite=True) as fitter:
            with pytest.raises(TypeError, match="must be callable or None"):
                fitter.fit_catalogue(
                    IDs=["g1"],
                    load_data=lambda _: obs_phot,
                    cat_filt_list=filt_list,
                    load_line_fluxes="bad",
                    phot_units="ergscma",
                )

            fitter.fit_catalogue(
                IDs=["g1", "empty"],
                load_data=lambda _: obs_phot,
                cat_filt_list=filt_list,
                run="lines_full",
                n_posterior=15,
                full_catalogue=True,
                load_line_fluxes=_load_lines,
                phot_units="ergscma",
            )

        cat_path = out_path / "pipes" / "cats" / "lines_full.fits"
        cat = Table.read(cat_path)
        for col in ("chisq_tot", "chisq_lines", "n_lines", "chisq_phot", "n_bands"):
            assert col in cat.colnames
        rows = {str(r["#ID"]): r for r in cat}
        assert int(rows["g1"]["n_lines"]) == 2
        assert int(rows["empty"]["n_lines"]) == 0
        np.testing.assert_allclose(rows["empty"]["chisq_lines"], 0.0, atol=1e-12)
        np.testing.assert_allclose(
            rows["g1"]["chisq_tot"],
            rows["g1"]["chisq_phot"] + rows["g1"]["chisq_lines"],
            rtol=1e-12,
        )

        with h5py.File(
            out_path / "pipes" / "posterior" / "lines_full" / "g1.h5", "r"
        ) as h5f:
            assert "chisq_lines" in h5f
            assert "chisq_tot" in h5f

        # Resume from existing .h5 without overwriting posteriors
        cat_path.unlink()
        with AtlasFitter(fi, atlas_path, out_path, seed=5, overwrite=False) as fitter2:
            fitter2.fit_catalogue(
                IDs=["g1", "empty"],
                load_data=lambda _: obs_phot,
                cat_filt_list=filt_list,
                run="lines_full",
                n_posterior=15,
                full_catalogue=True,
                load_line_fluxes=_load_lines,
                phot_units="ergscma",
            )
        cat_resumed = Table.read(cat_path)
        rows_r = {str(r["#ID"]): r for r in cat_resumed}
        np.testing.assert_allclose(
            rows_r["g1"]["chisq_tot"], rows["g1"]["chisq_tot"], rtol=1e-12
        )
        np.testing.assert_allclose(
            rows_r["g1"]["chisq_lines"], rows["g1"]["chisq_lines"], rtol=1e-12
        )

    def test_resume_without_chisq_lines_raises(self, tmp_path: Path) -> None:
        """
        Test resuming a fit without chisq_lines.

        Resuming a photometry-only ``.h5`` posterior with
        ``load_line_fluxes`` and ``full_catalogue=True`` raises
        ``ValueError`` advising ``overwrite=True``.

        Parameters
        ----------
        tmp_path : pathlib.Path
            The built-in pytest temporary directory fixture path.
        """
        from bagpipes_extended._utils import _SFH_DERIVED_VARS

        filt_list = TestAtlasFitterEdgeCases._write_tophat_filters(tmp_path)
        fi = {
            "redshift": 0.5,
            "exponential": {
                "age": (0.2, 2.0),
                "tau": 0.5,
                "metallicity": 0.5,
                "massformed": 9.5,
            },
            "nebular": {"logU": -2.5},
            "dust": {"type": "Calzetti", "Av": 0.2},
        }
        phot_atlas = np.array([[1e-18, 2e-18], [2e-18, 1e-18]], dtype=np.float64)
        line_atlas = np.array([[1e-16, 2e-16], [5e-16, 0.5e-16]], dtype=np.float64)
        line_list = [self._HA, self._OIII]
        params = {"exponential:age": np.array([0.5, 1.5], dtype=np.float64)}
        derived = {
            var: np.array([9.0, 9.2], dtype=np.float64) for var in _SFH_DERIVED_VARS
        }

        atlas_path = tmp_path / "atlas_resume_check.h5"
        out_path = tmp_path / "out_resume_check"
        self._write_line_atlas(
            atlas_path,
            fi,
            filt_list,
            phot_atlas,
            line_atlas,
            line_list,
            params,
            derived,
        )
        obs_phot = np.array([[1e-18, 1e-19], [2e-18, 1e-19]], dtype=np.float64)

        # Create a photometry-only posterior without chisq_lines
        with AtlasFitter(fi, atlas_path, out_path, seed=3, overwrite=True) as fitter:
            fitter.fit_catalogue(
                IDs=["g1"],
                load_data=lambda _: obs_phot,
                cat_filt_list=filt_list,
                run="phot_only",
                n_posterior=10,
                full_catalogue=True,
                phot_units="ergscma",
            )

        with AtlasFitter(fi, atlas_path, out_path, seed=3, overwrite=False) as fitter2:
            with pytest.raises(ValueError, match="overwrite=True"):
                fitter2.fit_catalogue(
                    IDs=["g1"],
                    load_data=lambda _: obs_phot,
                    cat_filt_list=filt_list,
                    run="phot_only",
                    n_posterior=10,
                    full_catalogue=True,
                    load_line_fluxes=lambda _: (
                        line_list,
                        np.array([[1e-16, 1e-17], [2e-16, 1e-17]], dtype=np.float64),
                    ),
                    phot_units="ergscma",
                )


class TestAtlasFitterExtraDerived:
    """
    Verify opt-in ``extra_derived`` auto-detection, scaling, and fallback.
    """

    @staticmethod
    def _write_derived_atlas(
        path: Path,
        fi: dict,
        filt_list: list[str],
        derived_vars: tuple[str, ...],
        massformed_ref: float = 9.0,
    ) -> None:
        import h5py

        for fl_path, wav_lo, wav_hi in zip(
            filt_list, (4000.0, 6000.0), (5000.0, 7000.0)
        ):
            p = Path(fl_path)
            if not p.exists():
                np.savetxt(
                    p,
                    np.column_stack(
                        [
                            [wav_lo - 10.0, wav_lo, wav_hi, wav_hi + 10.0],
                            [0.0, 1.0, 1.0, 0.0],
                        ]
                    ),
                )

        n = 4
        phot = np.column_stack(
            [np.linspace(1e-18, 4e-18, n), np.linspace(2e-18, 8e-18, n)]
        )
        ages = np.linspace(0.2, 0.8, n)
        with h5py.File(path, "w") as h5f:
            h5f.attrs["fit_instructions"] = str(fi)
            h5f.attrs["model_kwargs"] = str(
                {"filt_list": filt_list, "phot_units": "ergscma"}
            )
            h5f.attrs["n_generated"] = n
            h5f.attrs["n_physical"] = n
            h5f.attrs["physical_fraction"] = 1.0
            h5f.attrs["massformed_factored"] = True
            h5f.attrs["massformed_ref"] = massformed_ref
            h5f.attrs["massformed_param"] = "exponential:massformed"
            h5f.create_dataset("exponential:age", data=ages)
            h5f.create_dataset("model_atlas", data=phot)
            dgrp = h5f.create_group("derived")
            for idx, var in enumerate(derived_vars):
                dgrp.create_dataset(var, data=np.full(n, float(idx + 1)))

    def test_extra_derived_auto_detect_scaling_and_disable(
        self, tmp_path: Path
    ) -> None:
        """
        Verify linear scaling of ``sfr10``/``sfr100`` and invariance of ``tform*``.

        Parameters
        ----------
        tmp_path : pathlib.Path
            Built-in pytest temporary directory fixture.
        """
        from bagpipes_extended._utils import (
            _ALL_SFH_DERIVED_VARS,
            _EXTRA_SFH_DERIVED_VARS,
            _SFH_DERIVED_VARS,
        )
        from bagpipes_extended.atlas.fitter import _FastPhotGalaxy, inspect_atlas

        fi = {
            "redshift": 0.5,
            "exponential": {
                "massformed": (8.0, 11.0),
                "age": (0.1, 1.0),
                "tau": 0.4,
                "metallicity": 0.5,
            },
        }
        filt_list = [str(tmp_path / "f1.txt"), str(tmp_path / "f2.txt")]
        atlas_path = tmp_path / "atlas_14.h5"
        self._write_derived_atlas(atlas_path, fi, filt_list, _ALL_SFH_DERIVED_VARS)

        info = inspect_atlas(atlas_path)
        assert info["has_derived"] is True
        assert info["has_extra_derived"] is True

        # Observed fluxes are 10x model fluxes -> linear scale factor ~10
        obs_phot = np.array([[1e-17, 1e-19], [2e-17, 2e-19]], dtype=np.float64)
        with AtlasFitter(
            fi, atlas_path, tmp_path / "out_auto", seed=5, overwrite=True
        ) as fitter:
            assert fitter.derived_vars == _ALL_SFH_DERIVED_VARS
            gal = _FastPhotGalaxy(
                "g1",
                np.column_stack([np.array([5000.0, 7000.0]), obs_phot]),
                "ergscma",
            )
            res, d_samp = fit_single(
                gal,
                atlas_cfg=fitter._atlas_cfg,
                n_posterior=10,
                rng_seed=5,
                model_atlas=fitter.shared_model_atlas,
                param_samples=fitter.shared_param_samples,
                derived_atlas=fitter.shared_derived_atlas,
                return_derived=True,
            )
            assert set(_ALL_SFH_DERIVED_VARS).issubset(d_samp.keys())
            s_factor = 10.0 ** (res["samples2d"][:, 1] - 9.0)
            for name in ("sfr", "sfr10", "sfr100"):
                base_val = float(_ALL_SFH_DERIVED_VARS.index(name) + 1)
                np.testing.assert_allclose(d_samp[name], base_val * s_factor, rtol=1e-6)
            for name in ("tform10", "tform50", "tform90"):
                base_val = float(_ALL_SFH_DERIVED_VARS.index(name) + 1)
                np.testing.assert_allclose(d_samp[name], base_val, rtol=1e-12)

            fitter.fit_catalogue(
                IDs=["g1"],
                load_data=lambda _: obs_phot,
                cat_filt_list=filt_list,
                run="auto14",
                n_posterior=10,
                phot_units="ergscma",
            )
            for v in _EXTRA_SFH_DERIVED_VARS:
                assert f"{v}_50" in fitter.cat.columns

        # extra_derived=False keeps only the 9 standard vars
        with AtlasFitter(
            fi,
            atlas_path,
            tmp_path / "out_std",
            seed=5,
            overwrite=True,
            extra_derived=False,
        ) as fitter_std:
            assert fitter_std.derived_vars == _SFH_DERIVED_VARS
            fitter_std.fit_catalogue(
                IDs=["g1"],
                load_data=lambda _: obs_phot,
                cat_filt_list=filt_list,
                run="std9",
                n_posterior=10,
                phot_units="ergscma",
            )
            for v in _EXTRA_SFH_DERIVED_VARS:
                assert f"{v}_50" not in fitter_std.cat.columns

    def test_extra_derived_true_fallback_on_9_var_atlas(self, tmp_path: Path) -> None:
        """
        Verify ``extra_derived=True`` falls back cleanly on a 9-var atlas.

        Parameters
        ----------
        tmp_path : pathlib.Path
            Built-in pytest temporary directory fixture.
        """
        from bagpipes_extended._utils import _EXTRA_SFH_DERIVED_VARS, _SFH_DERIVED_VARS
        from bagpipes_extended.atlas.fitter import inspect_atlas

        fi = {
            "redshift": 0.5,
            "exponential": {
                "massformed": (8.0, 11.0),
                "age": (0.1, 1.0),
                "tau": 0.4,
                "metallicity": 0.5,
            },
        }
        filt_list = [str(tmp_path / "f1.txt"), str(tmp_path / "f2.txt")]
        atlas_path = tmp_path / "atlas_9.h5"
        self._write_derived_atlas(atlas_path, fi, filt_list, _SFH_DERIVED_VARS)

        info = inspect_atlas(atlas_path)
        assert info["has_derived"] is True
        assert info["has_extra_derived"] is False

        obs_phot = np.array([[1e-18, 1e-19], [2e-18, 2e-19]], dtype=np.float64)
        with AtlasFitter(
            fi,
            atlas_path,
            tmp_path / "out_fallback",
            seed=9,
            overwrite=True,
            extra_derived=True,
        ) as fitter:
            fitter.fit_catalogue(
                IDs=["g1"],
                load_data=lambda _: obs_phot,
                cat_filt_list=filt_list,
                run="fb14",
                n_posterior=8,
                phot_units="ergscma",
            )
            for v in _EXTRA_SFH_DERIVED_VARS:
                assert f"{v}_50" in fitter.cat.columns
                assert np.isfinite(fitter.cat[f"{v}_50"][0])
