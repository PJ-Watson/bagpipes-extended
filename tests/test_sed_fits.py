"""
Unit tests for `bagpipes_extended.pipeline.sed_fits`.
"""

from pathlib import Path

import numpy as np
import pytest
from astropy.cosmology import FlatLambdaCDM
from astropy.io import fits
from astropy.table import Table

from bagpipes_extended.pipeline.sed_fits import (
    generate_fit_params,
    load_lines_bagpipes,
    load_photom_bagpipes,
)


class TestLoadPhotomBagpipes:
    """
    Verify photometry and optional emission-line loading from catalogues.
    """

    def test_table_zeropoint_var_preference_and_masking(self) -> None:
        """
        Verify ``_var`` preference, ``_err`` fallback, zeropoint scaling, and masking.
        """
        cat = Table(
            {
                "bin_id": [1, 2],
                "f1_sci": [10.0, -5.0],
                "f1_var": [4.0, 1.0],
                "f1_err": [99.0, 1.0],
                "f2_sci": [20.0, np.nan],
                "f2_err": [3.0, 1.0],
                "f3_sci": [30.0, 10.0],
                "f3_err": [0.0, 2.0],
            }
        )

        phot = load_photom_bagpipes("1", cat, zeropoint=28.9, extra_frac_err=0.1)
        assert phot.shape == (3, 2)
        # f1 uses sqrt(var)=2.0 scaled by 1e-2, plus 10% extra_frac_err in quadrature
        np.testing.assert_allclose(phot[0, 0], 0.10)
        np.testing.assert_allclose(phot[0, 1], np.hypot(0.02, 0.01))
        # f2 falls back to err=3.0 scaled by 1e-2
        np.testing.assert_allclose(phot[1, 0], 0.20)
        np.testing.assert_allclose(phot[1, 1], np.hypot(0.03, 0.02))
        # f3 has err=0.0; with extra_frac_err=0.1 quadrature gives 0.03 > 0 (not masked)
        np.testing.assert_allclose(phot[2, 0], 0.30)
        np.testing.assert_allclose(phot[2, 1], 0.03)

        # With extra_frac_err=0.0, f3's err <= 0 is masked to (0.0, 1e30)
        phot_no_extra = load_photom_bagpipes(
            "1", cat, zeropoint=28.9, extra_frac_err=0.0
        )
        assert phot_no_extra[2, 0] == 0.0
        assert phot_no_extra[2, 1] == 1e30

        # Custom zeropoint 23.9 -> flux_scale = 10**((8.9 - 23.9)/2.5 + 6) = 1.0
        phot_zp = load_photom_bagpipes("2", cat, zeropoint=23.9, extra_frac_err=0.0)
        # f1 <= 0, f2 is NaN, f3 is valid
        assert phot_zp[0, 0] == 0.0 and phot_zp[0, 1] == 1e30
        assert phot_zp[1, 0] == 0.0 and phot_zp[1, 1] == 1e30
        np.testing.assert_allclose(phot_zp[2, 0], 10.0)
        np.testing.assert_allclose(phot_zp[2, 1], 2.0)

    def test_fits_file_hdu_and_separate_line_catalogue(self, tmp_path: Path) -> None:
        """
        Verify loading photometry and emission lines from separate FITS files.

        Parameters
        ----------
        tmp_path : pathlib.Path
            Built-in pytest temporary directory fixture.
        """
        phot_tab = Table(
            {
                "obj_id": [7],
                "f1_sci": [100.0],
                "f1_err": [10.0],
            }
        )
        line_tab = Table(
            {
                "obj_id": [7],
                "ha_flux": [2.0e-16],
                "ha_error": [0.2e-16],
                "hb_flux": [np.inf],
                "hb_error": [0.1e-16],
            }
        )
        phot_path = tmp_path / "phot.fits"
        line_path = tmp_path / "lines.fits"
        fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU(phot_tab)]).writeto(phot_path)
        fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU(line_tab)]).writeto(line_path)

        line_map = {"ha": ["H  1  6562.80A"], "hb": ["H  1  4861.32A"]}
        phot, lines = load_photom_bagpipes(
            "7",
            phot_path,
            id_colname="obj_id",
            cat_hdu_index=1,
            extra_frac_err=0.1,
            line_mapping=line_map,
            line_cat=line_path,
        )
        np.testing.assert_allclose(phot[0, 0], 1.0)
        np.testing.assert_allclose(phot[0, 1], np.hypot(0.1, 0.1))
        np.testing.assert_allclose(lines[0, 0], 2.0e-16)
        np.testing.assert_allclose(lines[0, 1], np.hypot(0.2e-16, 0.2e-16))
        assert lines[1, 0] == 0.0
        assert lines[1, 1] == 1e30

    def test_line_mapping_same_table(self) -> None:
        """
        Verify ``line_mapping`` defaults to reading lines from ``phot_cat``.
        """
        cat = Table(
            {
                "bin_id": [3],
                "f1_sci": [50.0],
                "f1_err": [5.0],
                "o3_flux": [1.0e-16],
                "o3_error": [0.1e-16],
            }
        )
        phot, lines = load_photom_bagpipes(
            "3",
            cat,
            extra_frac_err=0.0,
            line_mapping={"o3": ["O  3  5006.84A"]},
        )
        np.testing.assert_allclose(phot[0], [0.5, 0.05])
        np.testing.assert_allclose(lines[0], [1.0e-16, 0.1e-16])


class TestLoadLinesBagpipes:
    """
    Verify emission-line loading, masking, and missing-entry fallback.
    """

    def test_custom_prefixes_suffixes_and_min_flux(self, tmp_path: Path) -> None:
        """
        Verify custom column affixes, ``min_flux`` filtering, and FITS loading.

        Parameters
        ----------
        tmp_path : pathlib.Path
            Built-in pytest temporary directory fixture.
        """
        line_tab = Table(
            {
                "gid": [10],
                "f_ha_raw": [5.0e-16],
                "e_ha_raw": [0.5e-16],
                "f_hb_raw": [0.5e-16],
                "e_hb_raw": [0.1e-16],
                "f_o3_raw": [3.0e-16],
                "e_o3_raw": [-1.0e-17],
            }
        )
        line_path = tmp_path / "emlines.fits"
        fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU(line_tab)]).writeto(line_path)

        mapping = {
            "ha": ["H  1  6562.80A"],
            "hb": ["H  1  4861.32A"],
            "o3": ["O  3  5006.84A"],
        }
        names, data = load_lines_bagpipes(
            "10",
            mapping,
            line_cat=line_path,
            id_colname="gid",
            cat_hdu_index=1,
            flux_prefix="f_",
            err_prefix="e_",
            flux_suffix="_raw",
            err_suffix="_raw",
            min_flux=1.0e-16,
        )
        assert names == list(mapping.values())
        np.testing.assert_allclose(data[0], [5.0e-16, 0.5e-16])
        # hb below min_flux; o3 has negative error
        assert data[1, 0] == 0.0 and data[1, 1] == 1e30
        assert data[2, 0] == 0.0 and data[2, 1] == 1e30

    def test_missing_id_and_missing_column_fallback(self) -> None:
        """
        Verify missing IDs or columns return zero fluxes with ``1e30`` errors.
        """
        cat = Table(
            {
                "bin_id": [1],
                "flux_ha": [1.0e-16],
                "err_ha": [0.1e-16],
            }
        )
        mapping = {"ha": ["H  1  6562.80A"], "hb": ["H  1  4861.32A"]}

        names_id, data_id = load_lines_bagpipes("999", mapping, line_cat=cat)
        assert names_id == list(mapping.values())
        np.testing.assert_allclose(data_id[:, 0], 0.0)
        np.testing.assert_allclose(data_id[:, 1], 1e30)

        names_col, data_col = load_lines_bagpipes("1", mapping, line_cat=cat)
        assert names_col == list(mapping.values())
        np.testing.assert_allclose(data_col[:, 0], 0.0)
        np.testing.assert_allclose(data_col[:, 1], 1e30)


class TestGenerateFitParams:
    """
    Verify fit-instruction generation across redshift modes and SFH types.
    """

    def test_redshift_modes(self) -> None:
        """
        Verify scalar fixed, scalar windowed, and array-like redshift modes.
        """
        fixed = generate_fit_params(1.25, z_range=0.0, sfh_type="continuity")
        assert fixed["redshift"] == 1.25

        windowed = generate_fit_params(1.25, z_range=0.02, sfh_type="continuity")
        assert windowed["redshift"] == (1.24, 1.26)

        array_z = generate_fit_params([1.0, 2.0], z_range=0.02, sfh_type="continuity")
        assert array_z["redshift"] == (1.0, 2.0)

    def test_all_sfh_types_and_common_components(self) -> None:
        """
        Verify ``continuity``, ``contvz``, ``dblplaw``, and ``delayed`` outputs.
        """
        z_ref = 1.5
        age_at_z = FlatLambdaCDM(H0=70.0, Om0=0.3).age(z_ref).value
        max_tau = np.floor(age_at_z * 1e3) / 1e3

        cont = generate_fit_params(
            z_ref, z_range=0.0, num_age_bins=5, min_age_bin=25, sfh_type="continuity"
        )
        assert len(cont["continuity"]["bin_edges"]) == 6
        assert cont["continuity"]["bin_edges"][0] == 0.0
        for i in range(1, 5):
            assert cont["continuity"][f"dsfr{i}_prior"] == "student_t"
            assert cont["continuity"][f"dsfr{i}_prior_scale"] == 0.5
            assert cont["continuity"][f"dsfr{i}_prior_df"] == 2

        vz = generate_fit_params(
            z_ref, z_range=0.0, num_age_bins=6, min_age_bin=20, sfh_type="contvz"
        )
        assert vz["contvz"]["bin_edges_low"] == [0, 20]
        assert vz["contvz"]["n_bins"] == 6
        assert "dsfr5" in vz["contvz"]
        assert "dsfr6" not in vz["contvz"]

        dbl = generate_fit_params(z_ref, z_range=0.0, sfh_type="dblplaw")
        assert dbl["dblplaw"]["alpha_prior"] == "log_10"
        assert dbl["dblplaw"]["beta_prior"] == "log_10"
        assert dbl["dblplaw"]["tau"] == (0.1, max_tau)

        delayed = generate_fit_params(z_ref, z_range=0.0, sfh_type="delayed")
        assert delayed["delayed"]["age"] == (0.1, max_tau)
        assert delayed["delayed"]["tau"] == (0.1, max_tau)

        for cfg in (cont, vz, dbl, delayed):
            assert cfg["dust"] == {"type": "Calzetti", "Av": (0.0, 2.0), "eta": 2.0}
            assert cfg["nebular"] == {"logU": (-3.5, -1.0)}
            assert cfg["t_bc"] == 0.02
