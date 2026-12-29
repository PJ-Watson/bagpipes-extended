"""
Unit tests for `bagpipes_extended.sfh` and `bagpipes_extended.catalogue`.
"""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import bagpipes
import numpy as np
import pytest
from bagpipes import utils

from bagpipes_extended.catalogue import ExtendedFitCatalogue
from bagpipes_extended.sfh import (
    compute_contvz_bin_edges,
    contvz,
    register_contvz,
)


class TestContvzAndBinEdges:
    """
    Verify redshift-varying continuity SFH bin construction and validation.
    """

    def test_default_bin_edges_low_does_not_crash(self) -> None:
        """
        Verify omitting ``bin_edges_low`` defaults to ``[0, 30]`` safely.
        """
        age_univ = 5.0e9
        edges = compute_contvz_bin_edges(age_univ, {"n_bins": 7})
        assert edges.shape == (8,)
        assert edges[0] == 0
        assert edges[1] == 30
        assert edges[-1] == int(np.floor(age_univ) * 1e-6)
        assert np.all(np.diff(edges) > 0)

        ages = np.linspace(1.0e5, 5.5e9, 10000)
        sfh_obj = SimpleNamespace(age_of_universe=age_univ, ages=ages)
        param = {f"dsfr{i}": 0.0 for i in range(1, 7)}
        sfr = np.zeros_like(ages)
        contvz(sfh_obj, sfr, param)
        assert np.any(sfr > 0.0)

    def test_default_bin_edges_high_and_dsfr_steps(self) -> None:
        """
        Verify default ``bin_edges_high`` produces exact cumulative SFR steps.
        """
        age_univ = 5.0e9
        ages = np.linspace(1.0e5, 6.0e9, 20000)
        sfh_obj = SimpleNamespace(age_of_universe=age_univ, ages=ages)
        param = {
            "bin_edges_low": [0, 30],
            "n_bins": 5,
            "dsfr1": 0.3,
            "dsfr2": -0.5,
            "dsfr3": 0.2,
            "dsfr4": 0.4,
        }
        sfr = np.zeros_like(ages)
        contvz(sfh_obj, sfr, param)

        expected_edges = compute_contvz_bin_edges(age_univ, param)[::-1] * 10**6
        assert np.all(np.diff(expected_edges) < 0)

        dsfrs = [0.3, -0.5, 0.2, 0.4]
        for i in range(1, 6):
            mask = (ages < expected_edges[i - 1]) & (ages > expected_edges[i])
            assert np.any(mask)
            expected_val = 10.0 ** np.sum(dsfrs[: i - 1])
            np.testing.assert_allclose(sfr[mask], expected_val, rtol=1e-12)

        assert np.all(sfr[ages > expected_edges[0]] == 0.0)

    def test_bin_frac_high_branch(self) -> None:
        """
        Verify ``bin_frac_high`` places the oldest bin edge at the requested fraction.
        """
        age_univ = 6.0e9
        ages = np.linspace(1.0e5, 6.0e9, 12000)
        sfh_obj = SimpleNamespace(age_of_universe=age_univ, ages=ages)
        param = {
            "bin_edges_low": [0, 30],
            "bin_frac_high": 0.8,
            "n_bins": 5,
            "dsfr1": 0.1,
            "dsfr2": 0.2,
            "dsfr3": 0.3,
            "dsfr4": 0.4,
        }
        sfr = np.zeros_like(ages)
        contvz(sfh_obj, sfr, param)

        oldest_mask = (ages > 0.8 * age_univ) & (ages < age_univ)
        assert np.any(oldest_mask)
        np.testing.assert_allclose(sfr[oldest_mask], 1.0)
        youngest_mask = (ages > 0.0) & (ages < 30.0e6)
        assert np.any(youngest_mask)
        np.testing.assert_allclose(sfr[youngest_mask], 10.0 ** (0.1 + 0.2 + 0.3 + 0.4))

    def test_explicit_negative_bin_edges_high_and_validation(self) -> None:
        """
        Verify negative ``bin_edges_high`` offsets and input validation errors.
        """
        age_univ = 5.0e9
        edges = compute_contvz_bin_edges(
            age_univ,
            {"bin_edges_low": [0, 30], "bin_edges_high": [-500, 0], "n_bins": 5},
        )
        assert edges[0] == 0
        assert edges[1] == 30
        assert edges[-2] == 4500
        assert edges[-1] == 5000

        # geomspace starting at 0 is rejected cleanly
        with pytest.raises(ValueError, match="<= 0"):
            compute_contvz_bin_edges(age_univ, {"bin_edges_low": [0], "n_bins": 5})

        # Empty edge lists
        with pytest.raises(ValueError, match="non-empty"):
            compute_contvz_bin_edges(age_univ, {"bin_edges_low": [], "n_bins": 5})

        # Too few bins for fixed edges
        with pytest.raises(ValueError, match="too small"):
            compute_contvz_bin_edges(
                age_univ,
                {
                    "bin_edges_low": [0, 10, 30],
                    "bin_edges_high": [-500, 0],
                    "n_bins": 3,
                },
            )

        # Inverted low/high edge order
        with pytest.raises(ValueError, match="strictly less"):
            compute_contvz_bin_edges(
                age_univ,
                {"bin_edges_low": [0, 6000], "n_bins": 5},
            )

    def test_register_contvz_works_with_bagpipes_sfh(self) -> None:
        """
        Verify `register_contvz` attaches ``contvz`` on upstream `bagpipes`.
        """
        register_contvz()
        assert bagpipes.models.star_formation_history.contvz is contvz
        sfh = bagpipes.models.star_formation_history(
            {
                "redshift": 1.0,
                "contvz": {
                    "massformed": 9.5,
                    "metallicity": 0.5,
                    "n_bins": 5,
                    "dsfr1": 0.0,
                    "dsfr2": 0.0,
                    "dsfr3": 0.0,
                    "dsfr4": 0.0,
                },
            }
        )
        assert not sfh.unphysical
        assert np.any(sfh.sfh > 0.0)


def _make_mock_obj_fit(
    params: list[str],
    samples: dict[str, np.ndarray],
    fit_instructions: dict,
    lnz: float = -5.0,
    lnz_err: float = 0.2,
) -> MagicMock:
    """
    Create a lightweight mock matching the ``obj_fit`` interface.
    """
    mock_fit = MagicMock()
    mock_fit.fitted_model.params = params
    mock_fit.fitted_model.fit_instructions = fit_instructions
    mock_fit.posterior.samples = samples
    mock_fit.results = {"lnz": lnz, "lnz_err": lnz_err}
    return mock_fit


def _base_samples(n: int = 4) -> dict[str, np.ndarray]:
    """
    Build a minimal dictionary of posterior sample arrays for unit tests.
    """
    return {
        "exponential:age": np.linspace(0.2, 0.8, n),
        "stellar_mass": np.linspace(9.0, 9.6, n),
        "formed_mass": np.linspace(9.2, 9.8, n),
        "sfr": np.linspace(1.0, 4.0, n),
        "ssfr": np.linspace(-9.0, -8.4, n),
        "nsfr": np.linspace(-0.5, 0.5, n),
        "mass_weighted_age": np.linspace(0.3, 0.6, n),
        "mass_weighted_zmet": np.linspace(0.4, 0.8, n),
        "tform": np.linspace(4.0, 4.6, n),
        "tquench": np.full(n, 99.0),
        "uvj": np.tile(np.array([-20.0, -21.0, -21.5]), (n, 1)),
        "tform10": np.linspace(4.5, 4.8, n),
        "tform50": np.linspace(4.1, 4.5, n),
        "tform90": np.linspace(3.5, 4.0, n),
        "sfr10": np.linspace(1.5, 4.5, n),
        "sfr100": np.linspace(1.2, 3.8, n),
        "chisq_phot": np.array([4.0, 2.5, 3.0, 5.0]),
        "chisq_lines": np.array([1.0, 0.5, 2.0, 1.5]),
        "spectrum_full": np.ones((n, 10)),
    }


class TestExtendedFitCatalogue:
    """
    Verify `ExtendedFitCatalogue` setup, forwarding, and ``contvz`` rows.
    """

    def test_track_backlog_and_run_fit_forwarding(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """
        Verify ``track_backlog`` assignment and ``pocomc`` / line forwarding.

        Parameters
        ----------
        tmp_path : pathlib.Path
            Built-in pytest temporary directory fixture.
        monkeypatch : pytest.MonkeyPatch
            Pytest fixture used to switch working directory.
        """
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(bagpipes.utils, "working_dir", str(tmp_path))

        line_loader = lambda _id: (["H  1  6562.80A"], np.array([[1e-16, 1e-17]]))
        fc = ExtendedFitCatalogue(
            IDs=["1", "2"],
            fit_instructions={"redshift": 0.5},
            load_data=lambda _id: np.ones((3, 2)),
            spectrum_exists=False,
            photometry_exists=True,
            cat_filt_list=["f1.txt", "f2.txt"],
            vary_filt_list=True,
            redshifts=[0.5, 1.0],
            track_backlog=True,
            load_line_fluxes=line_loader,
            run="r1",
        )
        assert fc.track_backlog is True

        with (
            patch("bagpipes_extended.catalogue.bagpipes_galaxy") as mock_gal_cls,
            patch("bagpipes_extended.catalogue.bagpipes_fit") as mock_fit_cls,
        ):
            mock_gal_cls.return_value = MagicMock()
            mock_fit_cls.return_value = MagicMock()
            fc._run_fit(
                "2",
                verbose=True,
                n_live=100,
                use_MPI=False,
                sampler="pocomc",
                pool=2,
                n_particles=512,
                device="cpu",
                dtype="float32",
            )

        assert mock_gal_cls.call_args.kwargs["filt_list"] == "f2.txt"
        assert mock_gal_cls.call_args.kwargs["load_line_fluxes"] is line_loader
        mock_fit_cls.return_value.fit.assert_called_once_with(
            verbose=True,
            n_live=100,
            use_MPI=False,
            sampler="pocomc",
            pool=2,
            n_particles=512,
            device="cpu",
            dtype="float32",
        )

    def test_contvz_fixed_redshift_from_redshifts_array(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """
        Verify fixed-redshift ``contvz`` uses ``self.redshifts`` without ``KeyError``.

        Parameters
        ----------
        tmp_path : pathlib.Path
            Built-in pytest temporary directory fixture.
        monkeypatch : pytest.MonkeyPatch
            Pytest fixture used to switch working directory.
        """
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(bagpipes.utils, "working_dir", str(tmp_path))

        fi_contvz = {
            "redshift": 0.5,
            "contvz": {
                "bin_edges_low": [0, 30],
                "n_bins": 5,
            },
        }
        fc = ExtendedFitCatalogue(
            IDs=["1"],
            fit_instructions=fi_contvz,
            load_data=lambda _id: np.ones((2, 2)),
            spectrum_exists=False,
            photometry_exists=True,
            redshifts=[1.2],
            full_catalogue=True,
            run="cvz_arr",
        )
        fc.galaxy = SimpleNamespace(photometry=np.array([[5000.0, 1.0, 0.1]]))
        fc.obj_fit = _make_mock_obj_fit(
            params=["exponential:age"],
            samples=_base_samples(),
            fit_instructions=fi_contvz,
        )
        row = fc._get_catalogue_row("1")
        age_univ = 10**9 * np.interp(1.2, utils.z_array, utils.age_at_z)
        expected_edges = compute_contvz_bin_edges(age_univ, fi_contvz["contvz"])
        for i, edge in enumerate(expected_edges):
            assert row[f"bin_edge_{i}"] == edge

    def test_contvz_fixed_redshift_from_fit_instructions_and_default_nbins(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """
        Verify default ``n_bins=7`` consistency and scalar ``fit_instructions['redshift']``.

        Parameters
        ----------
        tmp_path : pathlib.Path
            Built-in pytest temporary directory fixture.
        monkeypatch : pytest.MonkeyPatch
            Pytest fixture used to switch working directory.
        """
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(bagpipes.utils, "working_dir", str(tmp_path))

        fi_default = {"redshift": 0.8, "contvz": {}}
        fc = ExtendedFitCatalogue(
            IDs=["1"],
            fit_instructions=fi_default,
            load_data=lambda _id: np.ones((2, 2)),
            spectrum_exists=False,
            photometry_exists=True,
            full_catalogue=True,
            run="cvz_default",
        )
        fc.galaxy = SimpleNamespace(photometry=np.array([[5000.0, 1.0, 0.1]]))
        fc.obj_fit = _make_mock_obj_fit(
            params=["exponential:age"],
            samples=_base_samples(),
            fit_instructions=fi_default,
        )
        fc._setup_vars()
        fc._setup_catalogue()
        # Default n_bins=7 -> 8 bin_edge_* columns (0..7)
        for i in range(8):
            assert f"bin_edge_{i}" in fc.cat.columns

        row = fc._get_catalogue_row("1")
        age_univ = 10**9 * np.interp(0.8, utils.z_array, utils.age_at_z)
        expected_edges = compute_contvz_bin_edges(age_univ, fi_default["contvz"])
        for i, edge in enumerate(expected_edges):
            assert row[f"bin_edge_{i}"] == edge

    def test_mujy_plot_and_line_chisq_columns(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """
        Verify ``mujy_plot``, ``analysis_function``, and emission-line chi-squared rows.

        Parameters
        ----------
        tmp_path : pathlib.Path
            Built-in pytest temporary directory fixture.
        monkeypatch : pytest.MonkeyPatch
            Pytest fixture used to switch working directory.
        """
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(bagpipes.utils, "working_dir", str(tmp_path))

        analysis_cb = MagicMock()
        fi_cont = {
            "redshift": 0.5,
            "continuity": {"bin_edges": [0, 30, 100, 500]},
            "calib": {"type": "polynomial_bayesian"},
        }
        fc = ExtendedFitCatalogue(
            IDs=["1"],
            fit_instructions=fi_cont,
            load_data=lambda _id: np.ones((2, 2)),
            spectrum_exists=False,
            photometry_exists=True,
            make_plots=True,
            mujy_plot=True,
            full_catalogue=True,
            analysis_function=analysis_cb,
            load_line_fluxes=lambda _id: (["H  1  6562.80A"], np.ones((1, 2))),
            run="plot_run",
        )
        fc.galaxy = SimpleNamespace(
            photometry=np.array([[5000.0, 1.0, 0.1], [6000.0, 0.0, 1e30]]),
            line_fluxes=np.array([[1e-16, 1e-17], [0.0, 1e30]]),
        )
        fc.obj_fit = _make_mock_obj_fit(
            params=["exponential:age"],
            samples=_base_samples(),
            fit_instructions=fi_cont,
        )

        with patch("bagpipes_extended.catalogue.mujy_summary_plot") as mock_mujy:
            row = fc._get_catalogue_row("1")

        analysis_cb.assert_called_once_with(fc.obj_fit)
        mock_mujy.assert_called_once_with(fc.obj_fit)
        assert row["n_bands"] == 1
        assert row["n_lines"] == 1
        # Min of chisq_phot + chisq_lines occurs at index 1 (2.5 + 0.5 = 3.0)
        np.testing.assert_allclose(row["chisq_tot"], 3.0)
        np.testing.assert_allclose(row["chisq_phot"], 2.5)
        np.testing.assert_allclose(row["chisq_lines"], 0.5)
        assert row["bin_edge_0"] == 0 and row["bin_edge_3"] == 500
