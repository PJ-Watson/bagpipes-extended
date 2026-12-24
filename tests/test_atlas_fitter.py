"""
Unit tests for the AtlasFitter module using pytest.
"""

import os
from pathlib import Path
from typing import Any, Generator
from unittest.mock import MagicMock, mock_open, patch

import numpy as np
import pytest
from astropy.table import Table
from numpy.typing import NDArray

# Assuming the module is named atlas_fitter_module.py
from bagpipes_extended.sed.atlas_fitter import (
    AtlasFitter,
    fit_object,
    fit_single,
    init_worker,
    temp_chdir,
)


class TestAtlasFitterSuite:
    """
    Tests for `bagpipes_extended.sed.atlas_fitter.AtlasFitter`.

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
        with patch.object(AtlasFitter, "_load_atlas") as mock_load:
            fitter = AtlasFitter(
                fit_instructions=sample_fit_instructions,
                atlas_path=tmp_path / "dummy_atlas.h5",
                out_path=tmp_path / "output",
                seed=42,
                overwrite=True,
            )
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
        assert "redshift" in base_fitter.vars
        assert "UV_colour" not in base_fitter.vars  # Requires full_catalogue flag

        colnames = base_fitter._setup_colnames()
        assert "#ID" in colnames
        assert "redshift_16" in colnames
        assert "redshift_50" in colnames
        assert "redshift_84" in colnames
        assert "log_evidence" in colnames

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

    def test_check_errs_dict(self, base_fitter: AtlasFitter) -> None:
        """
        Validate the additional uncertainties.

        Check that the uncertainties match dimensions and inject random
        distributions properly.

        Parameters
        ----------
        base_fitter : AtlasFitter
            The base initialized AtlasFitter fixture under test.
        """
        # When uncertainties dict is None
        base_fitter.check_errs_dict(min_uncertainties=None)
        assert base_fitter.add_errs is None

        # When standard errors are explicitly specified
        min_uncertainties = {"redshift": 0.05, "massformed": 0.01}
        base_fitter.check_errs_dict(min_uncertainties=min_uncertainties)

        assert base_fitter.add_errs.shape == (base_fitter.n_posterior, base_fitter.ndim)
        # Check that error mapping targets the matching index locations
        redshift_idx = base_fitter.params.index("redshift")
        assert not np.all(base_fitter.add_errs[:, redshift_idx] == 0)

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
        with patch.object(AtlasFitter, "_load_atlas"):
            with AtlasFitter(
                sample_fit_instructions, tmp_path / "a.h5", tmp_path / "out"
            ) as fitter:
                fitter._process_pool = MagicMock()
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
    @patch("bagpipes_extended.sed.atlas_fitter.fit_single")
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
        # Setup mock behavior outputs
        mock_fit_single.return_value = {
            "samples2d": np.ones((5, 2)),
            "lnlike": np.zeros(5),
            "lnz": 12.5,
            "lnz_err": 0.2,
            "median": [1.0, 2.0],
            "conf_int": [[0.8, 1.8], [1.2, 2.2]],
        }
        # Mock structural components needed by posterior_obj.samples
        mock_post_instance = MagicMock()
        mock_post_instance.samples = {"redshift": np.array([1.1, 1.2, 1.3])}
        mock_post.return_value = mock_post_instance

        parent_path = tmp_path / "posterior"
        parent_path.mkdir()
        out_path = tmp_path / "out"
        out_path.mkdir()

        row = fit_object(
            ID="1234",
            load_data=MagicMock(),
            posterior_parent_path=parent_path,
            out_path=out_path,
            vars=["redshift"],
            z=1.0,
            params=["redshift"],
            rng_seed=42,
        )

        # Confirm the data structures map perfectly into row catalogues
        assert row["#ID"] == "1234"
        assert row["log_evidence"] == 12.5
        assert row["redshift_50"] == 1.2  # Median calculation check

    def test_temp_chdir(self, tmp_path: Path) -> None:
        """
        Ensure temp_chdir successfully updates and restores CWD.

        This test verifies that entering the context manager changes the
        current working directory to the target path, and exiting the context
        correctly restores the original working directory.

        Parameters
        ----------
        tmp_path : pathlib.Path
            The built-in Pytest temporary directory fixture path used to
            create the target destination.
        """
        original_cwd = os.getcwd()
        target_dir = tmp_path / "nested_dir"
        target_dir.mkdir()

        with temp_chdir(target_dir):
            assert os.getcwd() == os.path.abspath(target_dir)

        assert os.getcwd() == original_cwd

    @patch("bagpipes_extended.sed.atlas_fitter.shared_memory.SharedMemory")
    @patch("bagpipes_extended.sed.atlas_fitter.np.ndarray")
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
    ) -> None:
        """
        Write a minimal prefiltered HDF5 atlas for unit tests.

        Parameters
        ----------
        path : pathlib.Path
            Destination path for the HDF5 atlas file.
        fit_instructions : dict
            Model fit instructions dictionary stored as an HDF5 attribute.
        model_atlas : ndarray of float, shape (n_samples, n_bands)
            Simulated model photometry grid to store in the atlas.
        param_dict : dict of {str: ndarray of float}
            Mapping from parameter names to 1D arrays of shape
            ``(n_samples,)`` containing the corresponding parameter values.
        phot_units : str, optional
            Photometry units recorded in ``model_kwargs`` (``"ergscma"``
            or ``"mujy"``). By default ``"ergscma"``.
        """
        import h5py

        with h5py.File(path, "w") as h5f:
            h5f.attrs["fit_instructions"] = str(fit_instructions)
            h5f.attrs["model_kwargs"] = str({"phot_units": phot_units})
            h5f.attrs["prefiltered"] = True
            h5f.attrs["presorted_redshift"] = True
            h5f.attrs["has_unphysical_flag"] = False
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
        from bagpipes_extended.sed.atlas_generator import AtlasGenerator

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
        from bagpipes_extended.sed.atlas_fitter import _load_fast_phot_galaxy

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
        from bagpipes_extended.sed.atlas_fitter import _load_fast_phot_galaxy

        fit_instructions = {"redshift": 0.5, "continuity": {"massformed": (8.0, 12.0)}}
        eff_wavs = np.array([10000.0, 20000.0, 30000.0], dtype=float)
        conv = (1e-29 * 2.9979e18) / (eff_wavs**2)

        atlas_mujy = np.array([[1.0, 2.0, 3.0], [2.0, 1.0, 0.5]], dtype=np.float64)
        atlas_erg = atlas_mujy * conv[np.newaxis, :]
        params_arr = np.array([9.0, 10.0], dtype=np.float64)

        path_erg = tmp_path / "atlas_erg.h5"
        path_mujy = tmp_path / "atlas_mujy.h5"
        self._write_test_atlas(
            path_erg,
            fit_instructions,
            atlas_erg,
            {"continuity:massformed": params_arr},
            phot_units="ergscma",
        )
        self._write_test_atlas(
            path_mujy,
            fit_instructions,
            atlas_mujy,
            {"continuity:massformed": params_arr},
            phot_units="mujy",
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
                    params=fitter_erg.params,
                    model_atlas=fitter_erg.shared_model_atlas,
                    param_samples=fitter_erg.shared_param_samples,
                    atlas_phot_units=fitter_erg.atlas_phot_units,
                )

            res_erg = fit_single(
                gal_erg,
                n_posterior=20,
                rng_seed=123,
                params=fitter_erg.params,
                model_atlas=fitter_erg.shared_model_atlas,
                param_samples=fitter_erg.shared_param_samples,
                atlas_phot_units=fitter_erg.atlas_phot_units,
            )
            res_mujy = fit_single(
                gal_mujy,
                n_posterior=20,
                rng_seed=123,
                params=fitter_mujy.params,
                model_atlas=fitter_mujy.shared_model_atlas,
                param_samples=fitter_mujy.shared_param_samples,
                atlas_phot_units=fitter_mujy.atlas_phot_units,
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
            {"continuity:massformed": params_arr},
            phot_units="jy",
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

        from bagpipes_extended.sed.atlas_fitter import _FastPhotGalaxy

        # Model 0 yields negative numerator (scaling=0), model 1 yields positive scaling
        atlas = np.array([[0.0, 10.0], [10.0, 0.0]], dtype=np.float64)
        param_samples = np.array([[8.0, 9.0]], dtype=np.float64)
        phot_partial = np.array([[5000.0, 2.0, 0.5], [8000.0, -5.0, 0.5]])
        gal_partial = _FastPhotGalaxy("p", phot_partial, out_units="ergscma")

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = fit_single(
                gal_partial,
                n_posterior=30,
                rng_seed=1,
                params=["continuity:massformed"],
                model_atlas=atlas,
                param_samples=param_samples,
            )
        assert not caught
        assert np.all(np.isfinite(res["samples2d"]))
        # Only model 1 (massformed=9.0, scaling=0.2) should be selected
        expected_mass = 9.0 + np.log10(0.2)
        np.testing.assert_allclose(res["samples2d"][:, 0], expected_mass)

        # All-negative observations -> no positive-scaling model exists
        phot_neg = np.array([[5000.0, -2.0, 0.5], [8000.0, -3.0, 0.5]])
        gal_neg = _FastPhotGalaxy("n", phot_neg, out_units="ergscma")
        with warnings.catch_warnings(record=True) as caught_neg:
            warnings.simplefilter("always")
            res_neg = fit_single(
                gal_neg,
                n_posterior=10,
                rng_seed=1,
                params=["continuity:massformed"],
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
        from bagpipes_extended.sed.atlas_fitter import _FastPhotGalaxy

        fit_instructions = {"redshift": 0.5, "continuity": {"massformed": (8.0, 12.0)}}
        rng = np.random.default_rng(seed=99)
        atlas_f32 = rng.uniform(1e-21, 5e-20, size=(20, 5)).astype(np.float32)
        params_arr = np.linspace(8.5, 10.5, 20, dtype=np.float64)
        atlas_path = tmp_path / "atlas_f32.h5"
        self._write_test_atlas(
            atlas_path,
            fit_instructions,
            atlas_f32,
            {"continuity:massformed": params_arr},
            phot_units="ergscma",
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
                n_posterior=25,
                rng_seed=42,
                params=f32.params,
                model_atlas=f32.shared_model_atlas,
                param_samples=f32.shared_param_samples,
            )
            r64 = fit_single(
                gal,
                n_posterior=25,
                rng_seed=42,
                params=f64.params,
                model_atlas=f64.shared_model_atlas,
                param_samples=f64.shared_param_samples,
            )
            np.testing.assert_allclose(r32["samples2d"], r64["samples2d"])
            np.testing.assert_allclose(r32["chisq_phot"], r64["chisq_phot"])

        with pytest.raises(ValueError, match="Unsupported atlas_dtype"):
            AtlasFitter(
                fit_instructions, atlas_path, tmp_path / "out16", atlas_dtype=np.float16
            )
