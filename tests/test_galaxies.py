"""
Unit tests for `bagpipes_extended.sed.galaxies`.
"""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import bagpipes
import h5py
import numpy as np
import pytest
from bagpipes.models import star_formation_history

from bagpipes_extended.sed.galaxies import (
    FitObj,
    FittedGalaxy,
    ObsGalaxy,
    _lnlike_line_fluxes,
    mod_calculate_derived_quantities,
    mod_get_advanced_quantities,
    mod_get_basic_quantities,
)

_HA_LINE = "H  1  6562.80A"
_OIII_LINE = "O  3  5006.84A"
_HB_LINE = "H  1  4861.32A"


def _write_tophat(path: Path, wav_lo: float, wav_hi: float) -> str:
    """
    Write a simple top-hat filter transmission curve to disk.
    """
    wavs = np.array([wav_lo - 10.0, wav_lo, wav_hi, wav_hi + 10.0], dtype=float)
    trans = np.array([0.0, 1.0, 1.0, 0.0], dtype=float)
    np.savetxt(path, np.column_stack([wavs, trans]))
    return str(path)


@pytest.fixture
def optical_filters(tmp_path: Path) -> list[str]:
    """
    Create three temporary top-hat optical filter transmission files.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Built-in pytest temporary directory fixture.

    Returns
    -------
    list of str
        Paths to the generated filter files.
    """
    return [
        _write_tophat(tmp_path / "f1.txt", 4000.0, 5000.0),
        _write_tophat(tmp_path / "f2.txt", 6000.0, 7000.0),
        _write_tophat(tmp_path / "f3.txt", 8500.0, 10500.0),
    ]


class TestDerivedQuantitiesAndPosteriorPatches:
    """
    Verify SFH derived quantities and monkey-patched posterior methods.
    """

    def test_derived_quantities_star_forming_and_quenched(self) -> None:
        """
        Verify derived quantities for active star-forming and quenched SFHs.
        """
        assert star_formation_history._calculate_derived_quantities is (
            mod_calculate_derived_quantities
        )
        for q in ("sfr10", "sfr100", "tform10", "tform50", "tform90"):
            assert q in star_formation_history.derived_quantities

        sf_comps = {
            "redshift": 0.5,
            "exponential": {
                "massformed": 10.0,
                "age": 0.5,
                "tau": 0.5,
                "metallicity": 0.5,
            },
        }
        sfh_sf = star_formation_history(sf_comps)
        assert not sfh_sf.unphysical
        assert sfh_sf.sfr > 0.0
        assert sfh_sf.sfr10 > 0.0
        assert sfh_sf.sfr100 > 0.0
        assert np.isfinite(sfh_sf.mass_weighted_zmet)
        np.testing.assert_allclose(
            sfh_sf.ssfr, np.log10(sfh_sf.sfr) - sfh_sf.stellar_mass
        )
        np.testing.assert_allclose(
            sfh_sf.nsfr,
            np.log10(sfh_sf.sfr)
            + np.log10(sfh_sf.age_of_universe)
            - sfh_sf.stellar_mass,
        )
        assert (
            0.0
            <= sfh_sf.tform10
            <= sfh_sf.tform50
            <= sfh_sf.tform90
            <= sfh_sf.age_of_universe * 1e-9
        )
        assert sfh_sf.tquench == 99.0

        quenched_comps = {
            "redshift": 0.5,
            "burst": {"massformed": 10.0, "age": 3.0, "metallicity": 0.5},
        }
        sfh_q = star_formation_history(quenched_comps)
        assert sfh_q.sfr == 0.0
        assert sfh_q.sfr10 == 0.0
        assert np.isnan(sfh_q.ssfr)
        assert np.isnan(sfh_q.nsfr)
        assert np.isfinite(sfh_q.tquench)
        assert sfh_q.tquench < 99.0

    def test_posterior_basic_and_advanced_quantities(
        self,
        optical_filters: list[str],
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """
        Verify patched ``get_basic_quantities`` and ``get_advanced_quantities``.

        Parameters
        ----------
        optical_filters : list of str
            Temporary optical top-hat filter paths.
        tmp_path : pathlib.Path
            Built-in pytest temporary directory fixture.
        monkeypatch : pytest.MonkeyPatch
            Pytest fixture used to switch working directory.
        """
        assert (
            bagpipes.fitting.posterior.get_basic_quantities is mod_get_basic_quantities
        )
        assert (
            bagpipes.fitting.posterior.get_advanced_quantities
            is mod_get_advanced_quantities
        )

        fit_instructions = {
            "redshift": 0.5,
            "exponential": {
                "massformed": 9.5,
                "age": (0.1, 1.0),
                "tau": 0.5,
                "metallicity": 0.4,
            },
            "nebular": {"logU": -2.5},
            "dust": {"type": "Calzetti", "Av": 0.2},
        }
        synth = bagpipes.model_galaxy(
            {
                "redshift": 0.5,
                "exponential": {
                    "massformed": 9.5,
                    "age": 0.3,
                    "tau": 0.5,
                    "metallicity": 0.4,
                },
                "nebular": {"logU": -2.5},
                "dust": {"type": "Calzetti", "Av": 0.2},
            },
            filt_list=optical_filters,
            phot_units="mujy",
        )
        phot_data = np.column_stack([synth.photometry, 0.1 * synth.photometry])
        line_data = (
            [[_HA_LINE], [_OIII_LINE]],
            np.array(
                [
                    [synth.line_fluxes[_HA_LINE], 1e-17],
                    [synth.line_fluxes[_OIII_LINE], 1e-17],
                ]
            ),
        )

        post_dir = tmp_path / "pipes" / "posterior" / "gal_run"
        post_dir.mkdir(parents=True)
        with h5py.File(post_dir / "g1.h5", "w") as h5f:
            h5f.attrs["fit_instructions"] = str(fit_instructions)
            h5f.create_dataset("samples2d", data=np.array([[0.2], [0.3], [0.5]]))

        monkeypatch.chdir(tmp_path)
        gal = ObsGalaxy(
            "g1",
            load_data=lambda _id: phot_data,
            filt_list=optical_filters,
            spectrum_exists=False,
            photometry_exists=True,
            phot_units="mujy",
            load_line_fluxes=lambda _id: line_data,
        )
        post = bagpipes.fitting.posterior(gal, run="gal_run", n_samples=3)

        basic_keys = (
            "stellar_mass",
            "formed_mass",
            "sfr",
            "sfr10",
            "sfr100",
            "ssfr",
            "nsfr",
            "mass_weighted_age",
            "tform",
            "tquench",
            "tform10",
            "tform50",
            "tform90",
            "mass_weighted_zmet",
        )
        for key in basic_keys:
            assert key in post.samples
            assert post.samples[key].shape == (3,)
            assert np.all(np.isfinite(post.samples[key]))
        assert post.samples["sfh"].shape[0] == 3

        # Second call returns early without regenerating samples
        first_mass = post.samples["stellar_mass"]
        post.get_basic_quantities()
        assert post.samples["stellar_mass"] is first_mass

        post.get_advanced_quantities()
        for key in (
            "photometry",
            "spectrum_full",
            "uvj",
            "dust_curve",
            "chisq_phot",
            "chisq_lines",
        ):
            assert key in post.samples
            assert post.samples[key].shape[0] == 3
            assert np.all(np.isfinite(post.samples[key]))
        assert "line_fluxes" in post.samples
        assert _HA_LINE in post.samples["line_fluxes"]

        first_spec = post.samples["spectrum_full"]
        post.get_advanced_quantities()
        assert post.samples["spectrum_full"] is first_spec


class TestObsGalaxyFittedGalaxyAndFitObj:
    """
    Verify `ObsGalaxy`, `_lnlike_line_fluxes`, `FittedGalaxy`, and `FitObj`.
    """

    def test_obs_galaxy_loading_modes(self, optical_filters: list[str]) -> None:
        """
        Verify photometry conversion, edge trimming, covariance, lines, and errors.

        Parameters
        ----------
        optical_filters : list of str
            Temporary optical top-hat filter paths.
        """
        # Photometry-only mujy -> ergscma conversion
        phot_mujy = np.array([[10.0, 1.0], [20.0, 2.0], [30.0, 3.0]])
        gal_phot = ObsGalaxy(
            "p1",
            load_data=lambda _id: phot_mujy,
            filt_list=optical_filters,
            spectrum_exists=False,
            photometry_exists=True,
            phot_units="mujy",
            out_units="ergscma",
        )
        assert gal_phot.photometry.shape == (3, 3)
        eff_wavs = gal_phot.filter_set.eff_wavs
        conv = (1e-29 * 2.9979e18) / (eff_wavs**2)
        np.testing.assert_allclose(gal_phot.photometry[:, 1], phot_mujy[:, 0] * conv)

        # Spectrum-only with leading and trailing zeros trimmed
        spec = np.array(
            [
                [5000.0, 0.0, 1.0],
                [5010.0, 1.0, 0.1],
                [5020.0, 2.0, 0.2],
                [5030.0, 0.0, 1.0],
            ]
        )
        gal_spec = ObsGalaxy(
            "s1",
            load_data=lambda _id: spec,
            spectrum_exists=True,
            photometry_exists=False,
            spec_units="ergscma",
            out_units="ergscma",
        )
        assert gal_spec.spectrum.shape == (2, 3)
        np.testing.assert_allclose(gal_spec.spec_wavs, [5010.0, 5020.0])

        # Covariance matrix mode + line fluxes
        cov = np.array([[0.04, 0.01], [0.01, 0.09]])
        wav_flux = np.array([[5010.0, 1.0], [5020.0, 2.0]])
        lines_payload = ([_HA_LINE], np.array([[1e-16, 1e-17]]))
        gal_cov = ObsGalaxy(
            "c1",
            load_data=lambda _id: (wav_flux, cov),
            spectrum_exists=True,
            photometry_exists=False,
            input_spec_cov_matrix=True,
            load_line_fluxes=lambda _id: lines_payload,
        )
        np.testing.assert_allclose(gal_cov.spec_cov, cov)
        np.testing.assert_allclose(gal_cov.spec_cov_inv, np.linalg.inv(cov))
        np.testing.assert_allclose(gal_cov.spectrum[:, 2], np.sqrt(np.diag(cov)))
        assert gal_cov.line_labels == [_HA_LINE]

        # Unexpected load_data return triggers TypeError
        with pytest.raises(TypeError):
            ObsGalaxy(
                "bad",
                load_data=lambda _id: 123,
                spectrum_exists=True,
                photometry_exists=True,
            )

    def test_lnlike_line_fluxes_single_and_blended(self) -> None:
        """
        Verify ``_lnlike_line_fluxes`` sums blended lines and computes chi-squared.
        """
        dummy_self = SimpleNamespace(
            galaxy=SimpleNamespace(
                line_labels=[_HA_LINE, [_OIII_LINE, _HB_LINE]],
                line_fluxes=np.array([[10.0, 2.0], [7.0, 1.0]]),
            ),
            model_galaxy=SimpleNamespace(
                line_fluxes={_HA_LINE: 8.0, _OIII_LINE: 3.0, _HB_LINE: 2.0}
            ),
            inv_sigma_sq_lines=np.array([0.25, 1.0]),
            K_lines=-1.5,
        )
        lnl = _lnlike_line_fluxes(dummy_self)
        # Residuals: (10-8)^2 * 0.25 + (7-5)^2 * 1.0 = 1.0 + 4.0 = 5.0
        np.testing.assert_allclose(dummy_self.chisq_lines, 5.0)
        np.testing.assert_allclose(lnl, -1.5 - 2.5)

    def test_fitted_galaxy_lnlike_physical_unphysical_and_nonfinite(
        self, optical_filters: list[str]
    ) -> None:
        """
        Verify `FittedGalaxy.lnlike` for physical, unphysical, and non-finite cases.

        Parameters
        ----------
        optical_filters : list of str
            Temporary optical top-hat filter paths.
        """
        comps = {
            "redshift": 0.5,
            "exponential": {
                "massformed": 9.5,
                "age": 0.3,
                "tau": 0.5,
                "metallicity": 0.4,
            },
            "nebular": {"logU": -2.5},
        }
        synth = bagpipes.model_galaxy(
            comps, filt_list=optical_filters, phot_units="ergscma"
        )
        phot_data = np.column_stack([synth.photometry, 0.1 * synth.photometry])
        line_data = (
            [[_HA_LINE]],
            np.array([[synth.line_fluxes[_HA_LINE], 1e-17]]),
        )
        gal = ObsGalaxy(
            "fg1",
            load_data=lambda _id: phot_data,
            filt_list=optical_filters,
            spectrum_exists=False,
            photometry_exists=True,
            phot_units="ergscma",
            out_units="ergscma",
            load_line_fluxes=lambda _id: line_data,
        )
        fit_instructions = {
            "redshift": 0.5,
            "exponential": {
                "massformed": 9.5,
                "age": (0.1, 20.0),
                "tau": 0.5,
                "metallicity": 0.4,
            },
            "nebular": {"logU": -2.5},
        }
        fg = FittedGalaxy(gal, fit_instructions)

        lnl_phys = fg.lnlike(np.array([0.3]))
        expected_lnl = fg._lnlike_phot() + fg._lnlike_line_fluxes()
        assert np.isfinite(lnl_phys)
        np.testing.assert_allclose(lnl_phys, expected_lnl, rtol=1e-10)

        # Unphysical age (> age of universe at z=0.5)
        with pytest.warns(RuntimeWarning, match="before the Big Bang"):
            lnl_unphys = fg.lnlike(np.array([15.0]))
        assert np.isnan(fg.chisq_phot)
        assert lnl_unphys == -9.99 * 10**99

        # Non-finite lnlike guards (NaN and Inf)
        with patch.object(fg, "_lnlike_phot", return_value=np.nan):
            assert fg.lnlike(np.array([0.3])) == -9.99 * 10**99
        with patch.object(fg, "_lnlike_phot", return_value=np.inf):
            assert fg.lnlike(np.array([0.3])) == -9.99 * 10**99

    def test_fit_obj_fresh_and_reload_existing_posterior(
        self,
        optical_filters: list[str],
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """
        Verify `FitObj` creates output directories and reloads saved posteriors.

        Parameters
        ----------
        optical_filters : list of str
            Temporary optical top-hat filter paths.
        tmp_path : pathlib.Path
            Built-in pytest temporary directory fixture.
        monkeypatch : pytest.MonkeyPatch
            Pytest fixture used to switch working directory.
        """
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(bagpipes.utils, "working_dir", str(tmp_path))
        fit_instructions = {
            "redshift": 0.5,
            "exponential": {
                "massformed": 9.5,
                "age": (0.1, 1.0),
                "tau": 0.5,
                "metallicity": 0.4,
            },
        }
        phot_data = np.array([[1e-18, 1e-19], [2e-18, 2e-19], [3e-18, 3e-19]])
        gal = ObsGalaxy(
            "fo1",
            load_data=lambda _id: phot_data,
            filt_list=optical_filters,
            spectrum_exists=False,
            photometry_exists=True,
            phot_units="ergscma",
            out_units="ergscma",
        )

        # Fresh FitObj
        obj_new = FitObj(gal, fit_instructions, run="fo_run", n_posterior=2)
        assert (tmp_path / "pipes" / "posterior" / "fo_run").is_dir()
        assert isinstance(obj_new.fitted_model, FittedGalaxy)
        assert obj_new.results == {}

        # Reload existing posterior file including scalar unwrapping
        h5_path = tmp_path / "pipes" / "posterior" / "fo_run" / "fo1.h5"
        with h5py.File(h5_path, "w") as h5f:
            h5f.attrs["fit_instructions"] = str(fit_instructions)
            h5f.create_dataset("samples2d", data=np.array([[0.2], [0.4]]))
            h5f.create_dataset("lnz", data=np.array([-10.5]))

        obj_loaded = FitObj(gal, fit_instructions, run="fo_run", n_posterior=2)
        assert hasattr(obj_loaded, "posterior")
        assert obj_loaded.results["lnz"] == pytest.approx(-10.5)
        assert np.ndim(obj_loaded.results["lnz"]) == 0
        assert obj_loaded.fit_instructions == fit_instructions
