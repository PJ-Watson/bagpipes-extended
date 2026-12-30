"""
Unit tests for `bagpipes_extended.io` and `bagpipes_extended.presets`.
"""

from pathlib import Path

import bagpipes
import numpy as np
import pytest
from astropy.cosmology import FlatLambdaCDM
from astropy.io import fits
from astropy.table import Table

from bagpipes_extended.io import load_lines_bagpipes, load_photom_bagpipes
from bagpipes_extended.presets import generate_fit_params


class TestLoadPhotomBagpipes:
    """
    Verify photometry loading, case-insensitive suffixes, and ``min_flux``.
    """

    def test_case_insensitive_suffixes_and_min_flux(self) -> None:
        """
        Verify case-insensitive suffix matching and configurable ``min_flux``.
        """
        cat = Table(
            {
                "bin_id": [1, 2],
                "F150W_SCI": [10.0, -5.0],
                "F150W_VAR": [4.0, 1.0],
                "F150W_ERR": [99.0, 1.0],
                "f200w_sci": [20.0, np.nan],
                "f200w_ERR": [3.0, 1.0],
                "f356w_Sci": [30.0, 10.0],
                "f356w_err": [0.0, 2.0],
            }
        )

        phot = load_photom_bagpipes("1", cat, zeropoint=28.9, extra_frac_err=0.1)
        assert phot.shape == (3, 2)
        np.testing.assert_allclose(phot[0, 0], 0.10)
        np.testing.assert_allclose(phot[0, 1], np.hypot(0.02, 0.01))
        np.testing.assert_allclose(phot[1, 0], 0.20)
        np.testing.assert_allclose(phot[1, 1], np.hypot(0.03, 0.02))
        np.testing.assert_allclose(phot[2, 0], 0.30)
        np.testing.assert_allclose(phot[2, 1], 0.03)

        # Default min_flux=0.0 masks negative flux in row 2
        phot_masked = load_photom_bagpipes("2", cat, zeropoint=23.9, extra_frac_err=0.0)
        assert phot_masked[0, 0] == 0.0 and phot_masked[0, 1] == 1e30
        assert phot_masked[1, 0] == 0.0 and phot_masked[1, 1] == 1e30
        np.testing.assert_allclose(phot_masked[2, 0], 10.0)
        np.testing.assert_allclose(phot_masked[2, 1], 2.0)

        # min_flux=None retains finite negative flux with positive uncertainty
        phot_keep_neg = load_photom_bagpipes(
            "2", cat, zeropoint=23.9, extra_frac_err=0.0, min_flux=None
        )
        np.testing.assert_allclose(phot_keep_neg[0, 0], -5.0)
        np.testing.assert_allclose(phot_keep_neg[0, 1], 1.0)
        assert phot_keep_neg[1, 0] == 0.0 and phot_keep_neg[1, 1] == 1e30

    def test_missing_id_and_missing_err_columns_raise(self, tmp_path: Path) -> None:
        """
        Verify missing object IDs and missing variance/error columns fail loudly.

        Parameters
        ----------
        tmp_path : pathlib.Path
            Built-in pytest temporary directory fixture.
        """
        bad_cat = Table({"bin_id": [1], "f1_sci": [10.0]})
        with pytest.raises(KeyError, match="No matching variance"):
            load_photom_bagpipes("1", bad_cat)

        good_cat = Table({"bin_id": [1], "f1_sci": [10.0], "f1_err": [1.0]})
        cat_path = tmp_path / "phot.fits"
        fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU(good_cat)]).writeto(cat_path)
        with pytest.raises(IndexError, match="not found"):
            load_photom_bagpipes("999", cat_path, cat_hdu_index=1)


class TestLoadLinesBagpipes:
    """
    Verify emission-line loading, narrowed exception handling, and ``min_flux``.
    """

    def test_valid_loading_min_flux_and_missing_id_fallback(
        self, tmp_path: Path
    ) -> None:
        """
        Verify line extraction, ``min_flux``, and masked fallback for missing IDs.

        Parameters
        ----------
        tmp_path : pathlib.Path
            Built-in pytest temporary directory fixture.
        """
        line_tab = Table(
            {
                "bin_id": [10],
                "flux_ha_tot": [3.0e-16],
                "err_ha_tot": [0.3e-16],
                "flux_o3_tot": [-1.0e-17],
                "err_o3_tot": [0.2e-16],
            }
        )
        line_path = tmp_path / "lines.fits"
        line_tab.write(line_path)
        line_map = {
            "ha": ["H  1  6562.80A"],
            "o3": ["O  3  5006.84A"],
        }

        names, data = load_lines_bagpipes(
            "10",
            line_map,
            line_cat=line_path,
            cat_hdu_index=1,
            flux_suffix="_tot",
            err_suffix="_tot",
        )
        assert names == [["H  1  6562.80A"], ["O  3  5006.84A"]]
        np.testing.assert_allclose(data[0], [3.0e-16, 0.3e-16])
        np.testing.assert_allclose(data[1], [0.0, 1e30])

        _, data_neg = load_lines_bagpipes(
            "10",
            line_map,
            line_cat=line_path,
            cat_hdu_index=1,
            flux_suffix="_tot",
            err_suffix="_tot",
            min_flux=None,
        )
        np.testing.assert_allclose(data_neg[1], [-1.0e-17, 0.2e-16])

        # Missing object ID returns masked fallback
        fb_names, fb_data = load_lines_bagpipes(
            "999",
            line_map,
            line_cat=line_path,
            cat_hdu_index=1,
            flux_suffix="_tot",
            err_suffix="_tot",
        )
        assert fb_names == names
        np.testing.assert_allclose(fb_data[:, 0], [0.0, 0.0])
        np.testing.assert_allclose(fb_data[:, 1], [1e30, 1e30])

    def test_missing_column_and_missing_file_raise(self, tmp_path: Path) -> None:
        """
        Verify bad column names and missing files are not silently swallowed.

        Parameters
        ----------
        tmp_path : pathlib.Path
            Built-in pytest temporary directory fixture.
        """
        line_tab = Table({"bin_id": [1], "flux_ha": [1.0e-16], "err_ha": [1.0e-17]})
        with pytest.raises(KeyError):
            load_lines_bagpipes(
                "1", {"missing_line": ["H  1  6562.80A"]}, line_cat=line_tab
            )

        with pytest.raises(FileNotFoundError):
            load_lines_bagpipes(
                "1",
                {"ha": ["H  1  6562.80A"]},
                line_cat=tmp_path / "does_not_exist.fits",
            )


class TestGenerateFitParams:
    """
    Verify ``generate_fit_params`` redshift handling and all SFH presets.
    """

    def test_redshift_precedence_and_unknown_sfh_rejected(self) -> None:
        """
        Verify array-like ``obj_z`` overrides ``z_range=0.0`` and unknown SFH raises.
        """
        p_arr = generate_fit_params([0.8, 1.2, 1.5], z_range=0.0, sfh_type="continuity")
        assert p_arr["redshift"] == (0.8, 1.2)

        p_fixed = generate_fit_params(1.0, z_range=0.0, sfh_type="delayed")
        assert p_fixed["redshift"] == 1.0

        p_win = generate_fit_params(1.0, z_range=0.02, sfh_type="dblplaw")
        assert p_win["redshift"] == (0.99, 1.01)

        with pytest.raises(ValueError, match="Unknown sfh_type"):
            generate_fit_params(1.0, sfh_type="nonexistent")

    def test_all_supported_sfh_presets(self) -> None:
        """
        Verify structure and bounds for all four supported SFH presets.
        """
        cosmo = FlatLambdaCDM(H0=70.0, Om0=0.3)
        age_gyr = cosmo.age(1.0).value
        max_tau = np.floor(age_gyr * 1e3) / 1e3

        p_cont = generate_fit_params(
            1.0, z_range=0.0, num_age_bins=5, min_age_bin=25, sfh_type="continuity"
        )
        assert len(p_cont["continuity"]["bin_edges"]) == 6
        assert p_cont["continuity"]["bin_edges"][0] == 0.0
        for i in range(1, 5):
            assert p_cont["continuity"][f"dsfr{i}_prior"] == "student_t"

        p_cvz = generate_fit_params(
            1.0, z_range=0.0, num_age_bins=4, min_age_bin=20, sfh_type="contvz"
        )
        assert p_cvz["contvz"]["bin_edges_low"] == [0, 20]
        assert p_cvz["contvz"]["n_bins"] == 4
        assert hasattr(bagpipes.models.star_formation_history, "contvz")
        for i in range(1, 4):
            assert f"dsfr{i}" in p_cvz["contvz"]

        p_dbl = generate_fit_params(1.0, z_range=0.0, sfh_type="dblplaw")
        assert p_dbl["dblplaw"]["tau"] == (0.1, max_tau)
        assert p_dbl["dblplaw"]["alpha_prior"] == "log_10"

        p_del = generate_fit_params(1.0, z_range=0.0, sfh_type="delayed")
        assert p_del["delayed"]["age"] == (0.1, max_tau)
        assert p_del["delayed"]["tau"] == (0.1, max_tau)
