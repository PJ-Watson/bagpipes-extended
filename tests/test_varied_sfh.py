"""
Unit tests for `continuity_varied_z` and `fit_catalogue_varied_sfh`.
"""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import bagpipes
import numpy as np
import pytest
from bagpipes import utils

from bagpipes_extended.sed.continuity_varied_z import contvz
from bagpipes_extended.sed.fit_catalogue_varied_sfh import fit_catalogue


class TestContvz:
    """
    Verify redshift-varying continuity SFH bin construction and values.
    """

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

        expected_edges = (
            np.concatenate(
                [
                    np.array([0, 30]),
                    np.geomspace(30, age_univ * 1e-6, num=5 - 2 - 1 + 3)[1:-1],
                    np.array([age_univ * 1e-6]),
                ]
            )[::-1].astype(int)
            * 10**6
        )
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

        # Oldest bin is i=1 after reversal, so cumulative sum of dsfrs[:0] is 0 -> 1.0
        oldest_mask = (ages > 0.8 * age_univ) & (ages < age_univ)
        assert np.any(oldest_mask)
        np.testing.assert_allclose(sfr[oldest_mask], 1.0)
        youngest_mask = (ages > 0.0) & (ages < 30.0e6)
        assert np.any(youngest_mask)
        np.testing.assert_allclose(sfr[youngest_mask], 10.0 ** (0.1 + 0.2 + 0.3 + 0.4))

    def test_explicit_negative_bin_edges_high_branch(self) -> None:
        """
        Verify negative ``bin_edges_high`` offsets relative to ``age_of_universe``.
        """
        age_univ = 5.0e9
        ages = np.linspace(1.0e5, 5.0e9, 10000)
        sfh_obj = SimpleNamespace(age_of_universe=age_univ, ages=ages)
        param = {
            "bin_edges_low": [0, 30],
            "bin_edges_high": [-500, 0],
            "n_bins": 5,
            "dsfr1": 0.2,
            "dsfr2": 0.3,
            "dsfr3": -0.1,
            "dsfr4": 0.5,
        }
        sfr = np.zeros_like(ages)
        contvz(sfh_obj, sfr, param)

        # Oldest bin is i=1 after reversal (sfr=1.0); youngest bin carries full sum
        oldest_mask = (ages > 4.5e9) & (ages < 5.0e9)
        assert np.any(oldest_mask)
        np.testing.assert_allclose(sfr[oldest_mask], 1.0)
        youngest_mask = (ages > 0.0) & (ages < 30.0e6)
        assert np.any(youngest_mask)
        np.testing.assert_allclose(sfr[youngest_mask], 10.0 ** (0.2 + 0.3 - 0.1 + 0.5))

    def test_integration_with_bagpipes_sfh(self) -> None:
        """
        Verify ``contvz`` registered on `bagpipes` yields a physical SFH and mass.
        """
        assert bagpipes.models.star_formation_history.contvz is contvz
        comps = {
            "redshift": 1.0,
            "contvz": {
                "massformed": 9.5,
                "metallicity": 0.5,
                "bin_edges_low": [0, 30],
                "n_bins": 5,
                "dsfr1": 0.0,
                "dsfr2": 0.0,
                "dsfr3": 0.0,
                "dsfr4": 0.0,
            },
        }
        sfh = bagpipes.models.star_formation_history(comps)
        assert not sfh.unphysical
        np.testing.assert_allclose(sfh.formed_mass, 9.5, atol=1e-3)


class TestFitCatalogueVariedSFH:
    """
    Verify initialisation, catalogue layout, fitting dispatch, and row assembly.
    """

    def test_init_creates_dirs_and_stores_options(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """
        Verify ``__init__`` creates output directories and stores attributes.

        Parameters
        ----------
        tmp_path : pathlib.Path
            Built-in pytest temporary directory fixture.
        monkeypatch : pytest.MonkeyPatch
            Pytest fixture used to switch working directory.
        """
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(utils, "working_dir", str(tmp_path))
        loader = MagicMock()
        line_loader = MagicMock()
        fc = fit_catalogue(
            IDs=[1, 2],
            fit_instructions={"redshift": 1.0},
            load_data=loader,
            run="test_run",
            spec_units="mujy",
            phot_units="ergscma",
            load_line_fluxes=line_loader,
            mujy_plot=True,
        )
        assert (tmp_path / "pipes" / "posterior" / "test_run").is_dir()
        np.testing.assert_array_equal(fc.IDs, np.array(["1", "2"]))
        assert fc.spec_units == "mujy"
        assert fc.phot_units == "ergscma"
        assert fc.load_line_fluxes is line_loader
        assert fc.mujy_plot is True
        assert fc.done.shape == (2,)
        assert not np.any(fc.done)
        assert fc.failed == []

    def test_setup_vars_and_catalogue_layouts(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """
        Verify ``_setup_vars`` and ``_setup_catalogue`` for continuity and contvz.

        Parameters
        ----------
        tmp_path : pathlib.Path
            Built-in pytest temporary directory fixture.
        monkeypatch : pytest.MonkeyPatch
            Pytest fixture used to switch working directory.
        """
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(utils, "working_dir", str(tmp_path))
        fi_cont = {
            "redshift": 1.0,
            "continuity": {"bin_edges": [0, 30, 100, 500]},
        }
        fc = fit_catalogue(
            IDs=["g1", "g2"],
            fit_instructions=fi_cont,
            load_data=MagicMock(),
            redshifts=[0.8, 1.2],
            full_catalogue=False,
            run="r_basic",
        )
        fc.obj_fit = SimpleNamespace(
            fitted_model=SimpleNamespace(params=["continuity:massformed"])
        )
        fc._setup_vars()
        assert fc.vars == [
            "continuity:massformed",
            "stellar_mass",
            "formed_mass",
            "sfr",
            "ssfr",
            "nsfr",
            "mass_weighted_age",
            "mass_weighted_zmet",
            "tform",
            "tquench",
        ]
        fc._setup_catalogue()
        assert "input_redshift" in fc.cat.columns
        np.testing.assert_allclose(fc.cat["input_redshift"].to_numpy(), [0.8, 1.2])
        assert "UV_colour_50" not in fc.cat.columns

        # Full catalogue with line fluxes and continuity bin edges
        fc.full_catalogue = True
        fc.load_line_fluxes = MagicMock()
        fc._setup_vars()
        for extra in (
            "UV_colour",
            "VJ_colour",
            "tform10",
            "tform50",
            "tform90",
            "sfr10",
            "sfr100",
        ):
            assert extra in fc.vars
        fc._setup_catalogue()
        for col in (
            "chisq_tot",
            "chisq_lines",
            "n_lines",
            "chisq_phot",
            "n_bands",
            "bin_edge_0",
            "bin_edge_3",
        ):
            assert col in fc.cat.columns

        # contvz with n_bins=5 produces bin_edge_0..5
        fc_vz = fit_catalogue(
            IDs=["g1"],
            fit_instructions={
                "redshift": (0.5, 1.5),
                "contvz": {"bin_edges_low": [0, 30], "n_bins": 5},
            },
            load_data=MagicMock(),
            full_catalogue=True,
            run="r_vz",
        )
        fc_vz.obj_fit = SimpleNamespace(
            fitted_model=SimpleNamespace(params=["redshift"])
        )
        fc_vz._setup_vars()
        fc_vz._setup_catalogue()
        for i in range(6):
            assert f"bin_edge_{i}" in fc_vz.cat.columns
        assert "bin_edge_6" not in fc_vz.cat.columns

    def test_run_fit_dispatches_obs_galaxy_and_fit_obj(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """
        Verify ``_run_fit`` selects per-object filters and forwards unit options.

        Parameters
        ----------
        tmp_path : pathlib.Path
            Built-in pytest temporary directory fixture.
        monkeypatch : pytest.MonkeyPatch
            Pytest fixture used to switch working directory.
        """
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(utils, "working_dir", str(tmp_path))
        line_loader = MagicMock()
        fc = fit_catalogue(
            IDs=["a", "b"],
            fit_instructions={"redshift": 1.0},
            load_data=MagicMock(),
            cat_filt_list=[["f1"], ["f2"]],
            vary_filt_list=True,
            redshifts=[0.7, 1.4],
            spec_units="mujy",
            phot_units="ergscma",
            load_line_fluxes=line_loader,
            run="r_dispatch",
        )

        with (
            patch(
                "bagpipes_extended.sed.fit_catalogue_varied_sfh.ObsGalaxy"
            ) as mock_obs,
            patch(
                "bagpipes_extended.sed.fit_catalogue_varied_sfh.FitObj"
            ) as mock_fit_obj,
        ):
            fc._run_fit(
                "b",
                verbose=False,
                n_live=100,
                use_MPI=False,
                sampler="nautilus",
                pool=2,
            )

        assert fc.fit_instructions["redshift"] == 1.4
        mock_obs.assert_called_once_with(
            "b",
            fc.load_data,
            filt_list=["f2"],
            spectrum_exists=True,
            photometry_exists=True,
            load_indices=None,
            index_list=None,
            spec_units="mujy",
            phot_units="ergscma",
            load_line_fluxes=line_loader,
        )
        mock_fit_obj.assert_called_once_with(
            mock_obs.return_value,
            fc.fit_instructions,
            run="r_dispatch",
            time_calls=False,
            n_posterior=500,
        )
        mock_fit_obj.return_value.fit.assert_called_once_with(
            verbose=False,
            n_live=100,
            use_MPI=False,
            sampler="nautilus",
            pool=2,
        )

    @pytest.mark.parametrize("use_frac_high", [False, True])
    def test_get_catalogue_row_full_options_and_contvz(
        self,
        use_frac_high: bool,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """
        Verify ``_get_catalogue_row`` aggregates percentiles, plots, lines, and bins.

        Parameters
        ----------
        use_frac_high : bool
            Whether to configure ``contvz`` with ``bin_frac_high``.
        tmp_path : pathlib.Path
            Built-in pytest temporary directory fixture.
        monkeypatch : pytest.MonkeyPatch
            Pytest fixture used to switch working directory.
        """
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(utils, "working_dir", str(tmp_path))
        contvz_cfg: dict = {"bin_edges_low": [0, 30], "n_bins": 5}
        if use_frac_high:
            contvz_cfg["bin_frac_high"] = 0.8

        analysis_cb = MagicMock()
        fc = fit_catalogue(
            IDs=["g1"],
            fit_instructions={"redshift": (0.8, 1.2), "contvz": contvz_cfg},
            load_data=MagicMock(),
            make_plots=True,
            mujy_plot=True,
            analysis_function=analysis_cb,
            full_catalogue=True,
            load_line_fluxes=MagicMock(),
            run="r_row",
        )

        n = 5
        samples = {
            "redshift": np.full(n, 1.0),
            "stellar_mass": np.linspace(9.0, 9.4, n),
            "formed_mass": np.linspace(9.2, 9.6, n),
            "sfr": np.linspace(1.0, 5.0, n),
            "ssfr": np.full(n, -9.0),
            "nsfr": np.full(n, -0.2),
            "mass_weighted_age": np.linspace(1.0, 2.0, n),
            "mass_weighted_zmet": np.full(n, 0.5),
            "tform": np.full(n, 3.0),
            "tquench": np.full(n, 99.0),
            "tform10": np.full(n, 2.0),
            "tform50": np.full(n, 3.0),
            "tform90": np.full(n, 4.0),
            "sfr10": np.full(n, 2.0),
            "sfr100": np.full(n, 1.5),
            "uvj": np.tile(np.array([1.2, 0.5, 0.1]), (n, 1)),
            "chisq_phot": np.array([10.0, 4.0, 8.0, 6.0, 12.0]),
            "chisq_lines": np.array([2.0, 1.0, 5.0, 3.0, 4.0]),
            "spectrum_full": np.ones((n, 3)),
        }
        mock_fit = MagicMock()
        mock_fit.fitted_model.params = ["redshift"]
        mock_fit.fitted_model.fit_instructions = fc.fit_instructions
        mock_fit.posterior.samples = samples
        mock_fit.results = {"lnz": -12.3, "lnz_err": 0.4}

        fc.obj_fit = mock_fit
        fc.galaxy = SimpleNamespace(
            photometry=np.array([[1e4, 1.0, 0.1], [2e4, 0.0, 1e30], [3e4, 2.0, 0.2]]),
            line_fluxes=np.array([[1e-16, 1e-17], [0.0, 1e30]]),
        )

        with patch(
            "bagpipes_extended.sed.fit_catalogue_varied_sfh.mujy_summary_plot"
        ) as mock_mujy:
            row = fc._get_catalogue_row("g1")

        analysis_cb.assert_called_once_with(mock_fit)
        mock_fit.plot_spectrum_posterior.assert_called_once()
        mock_fit.plot_corner.assert_called_once()
        mock_fit.plot_1d_posterior.assert_called_once()
        mock_fit.plot_sfh_posterior.assert_called_once()
        mock_mujy.assert_called_once_with(mock_fit)

        np.testing.assert_allclose(row["UV_colour_50"], 0.7)
        np.testing.assert_allclose(row["VJ_colour_50"], 0.4)
        np.testing.assert_allclose(row["log_evidence"], -12.3)
        np.testing.assert_allclose(row["log_evidence_err"], 0.4)
        # Index 1 has minimum chisq_tot = 4.0 + 1.0 = 5.0
        np.testing.assert_allclose(row["chisq_tot"], 5.0)
        np.testing.assert_allclose(row["chisq_phot"], 4.0)
        np.testing.assert_allclose(row["chisq_lines"], 1.0)
        assert row["n_lines"] == 1
        assert row["n_bands"] == 2

        age_univ = np.floor(10**9 * np.interp(1.0, utils.z_array, utils.age_at_z))
        assert row["bin_edge_0"] == 0
        assert row["bin_edge_1"] == 30
        if use_frac_high:
            assert row["bin_edge_4"] == int(0.8 * age_univ * 1e-6)
            assert row["bin_edge_5"] == int(age_univ * 1e-6)
        else:
            assert row["bin_edge_5"] == int(age_univ * 1e-6)

    def test_get_catalogue_row_continuity_bin_edges(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """
        Verify ``_get_catalogue_row`` copies continuity ``bin_edge_*`` columns.

        Parameters
        ----------
        tmp_path : pathlib.Path
            Built-in pytest temporary directory fixture.
        monkeypatch : pytest.MonkeyPatch
            Pytest fixture used to switch working directory.
        """
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(utils, "working_dir", str(tmp_path))
        edges = [0, 30, 200, 1000]
        fc = fit_catalogue(
            IDs=["g1"],
            fit_instructions={"redshift": 1.0, "continuity": {"bin_edges": edges}},
            load_data=MagicMock(),
            full_catalogue=True,
            run="r_cont",
        )
        samples = {
            name: np.array([1.0, 2.0, 3.0])
            for name in (
                "continuity:massformed",
                "stellar_mass",
                "formed_mass",
                "sfr",
                "ssfr",
                "nsfr",
                "mass_weighted_age",
                "mass_weighted_zmet",
                "tform",
                "tquench",
                "tform10",
                "tform50",
                "tform90",
                "sfr10",
                "sfr100",
                "chisq_phot",
            )
        }
        samples["uvj"] = np.tile(np.array([1.0, 0.4, 0.2]), (3, 1))
        samples["spectrum_full"] = np.ones((3, 2))
        mock_fit = MagicMock()
        mock_fit.fitted_model.params = ["continuity:massformed"]
        mock_fit.posterior.samples = samples
        mock_fit.results = {"lnz": -5.0, "lnz_err": 0.1}
        fc.obj_fit = mock_fit
        fc.galaxy = SimpleNamespace(
            photometry=np.array([[1e4, 1.0, 0.1], [2e4, 2.0, 0.2]])
        )

        row = fc._get_catalogue_row("g1")
        for i, edge in enumerate(edges):
            assert row[f"bin_edge_{i}"] == edge
        np.testing.assert_allclose(row["chisq_phot"], 1.0)
        assert row["n_bands"] == 2
