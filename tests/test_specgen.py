"""
Unit tests for `bagpipes_extended.specgen`.
"""

import warnings
from copy import deepcopy
from pathlib import Path
from typing import Any

import bagpipes
import numpy as np
import pytest
from bagpipes import config

from bagpipes_extended.specgen import (
    BagpipesSpecGenerator,
    ExtendedModelGalaxy,
    _get_veldisp_kernel,
)

_HA_LINE = "H  1  6562.80A"
_OIII_LINE = "O  3  5006.84A"
_HB_LINE = "H  1  4861.32A"


def _write_tophat(path: Path, wav_lo: float, wav_hi: float) -> str:
    """
    Write a simple top-hat filter transmission curve to disk.

    Parameters
    ----------
    path : pathlib.Path
        Destination path for the two-column filter transmission file.
    wav_lo : float
        Lower wavelength edge of the passband in Angstroms.
    wav_hi : float
        Upper wavelength edge of the passband in Angstroms.

    Returns
    -------
    str
        String path to the written filter file.
    """
    wavs = np.array([wav_lo - 10.0, wav_lo, wav_hi, wav_hi + 10.0], dtype=float)
    trans = np.array([0.0, 1.0, 1.0, 0.0], dtype=float)
    np.savetxt(path, np.column_stack([wavs, trans]))
    return str(path)


@pytest.fixture
def top_hat_filters(tmp_path: Path) -> list[str]:
    """
    Create temporary top-hat filters covering UV, optical, and near-IR bands.

    At ``z = 0.5``, Ly-alpha (~1823 A), [O III] (~7510 A), and
    H-alpha (~9844 A) each fall squarely inside one of these passbands.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Built-in pytest temporary directory fixture.

    Returns
    -------
    list of str
        File paths to the generated filter curves.
    """
    return [
        _write_tophat(tmp_path / "f_lya.txt", 1600.0, 2100.0),
        _write_tophat(tmp_path / "f_opt.txt", 7000.0, 8000.0),
        _write_tophat(tmp_path / "f_ha.txt", 9500.0, 10200.0),
    ]


@pytest.fixture
def base_nebular_model() -> dict[str, Any]:
    """
    Provide a young star-forming model configuration with strong nebular lines.

    Returns
    -------
    dict
        A ``model_components`` dictionary with exponential SFH, nebular
        emission, and Calzetti dust attenuation at ``z = 0.5``.
    """
    return {
        "redshift": 0.5,
        "exponential": {
            "massformed": 9.0,
            "age": 0.1,
            "tau": 0.5,
            "metallicity": 0.4,
        },
        "nebular": {"logU": -2.5},
        "dust": {"type": "Calzetti", "Av": 0.2},
    }


def _line_pixel_index(
    wavelengths: np.ndarray, line_name: str, velshift: float = 0.0
) -> int:
    """
    Locate the nearest wavelength-grid pixel for a named emission line.

    Parameters
    ----------
    wavelengths : ndarray of float, shape (n_wavs,)
        Rest-frame model wavelength grid in Angstroms.
    line_name : str
        Emission line name present in `bagpipes.config.line_names`.
    velshift : float, optional
        Velocity shift in km/s applied to the line wavelength. By default
        ``0.0``.

    Returns
    -------
    int
        Index of the nearest grid pixel in ``wavelengths``.
    """
    line_idx = list(config.line_names).index(line_name)
    wav_shifted = config.line_wavs[line_idx] * (1.0 + velshift / (3 * 10**5))
    return int(np.abs(wavelengths - wav_shifted).argmin())


class TestSpecgenRmLine:
    """
    Tests for excluding nebular emission lines with ``rm_line``.
    """

    @pytest.mark.parametrize("exact_line_phot", [True, False])
    def test_rm_line_single_list_and_duplicates(
        self,
        top_hat_filters: list[str],
        base_nebular_model: dict[str, Any],
        exact_line_phot: bool,
    ) -> None:
        """
        Verify ``rm_line`` handles single names, lists, and duplicate entries.

        Parameters
        ----------
        top_hat_filters : list of str
            Temporary top-hat filter paths fixture.
        base_nebular_model : dict
            Star-forming nebular model fixture.
        exact_line_phot : bool
            Whether exact line photometry is enabled on `ExtendedModelGalaxy`.
        """
        gal = ExtendedModelGalaxy(
            deepcopy(base_nebular_model),
            filt_list=top_hat_filters,
            exact_line_phot=exact_line_phot,
        )

        # Full nebular baseline
        gal.update(deepcopy(base_nebular_model), fast_spec_only=False)
        full_spec = gal.spectrum_full.copy()
        full_phot = gal.photometry.copy()
        full_lines = dict(gal.line_fluxes)
        assert full_lines[_HA_LINE] > 0.0
        assert full_lines[_OIII_LINE] > 0.0
        assert full_lines[_HB_LINE] > 0.0

        ha_pix = _line_pixel_index(gal.wavelengths, _HA_LINE)
        oiii_pix = _line_pixel_index(gal.wavelengths, _OIII_LINE)

        # Single line as string
        gal.update(deepcopy(base_nebular_model), rm_line=_HA_LINE, fast_spec_only=False)
        single_spec = gal.spectrum_full.copy()
        single_phot = gal.photometry.copy()
        assert single_spec[ha_pix] < full_spec[ha_pix]
        assert single_phot[2] < full_phot[2]
        assert gal.line_fluxes[_HA_LINE] == 0.0
        np.testing.assert_allclose(gal.line_fluxes[_OIII_LINE], full_lines[_OIII_LINE])
        np.testing.assert_allclose(gal.line_fluxes[_HB_LINE], full_lines[_HB_LINE])

        # Duplicate line names must not double-subtract
        gal.update(
            deepcopy(base_nebular_model),
            rm_line=[_HA_LINE, _HA_LINE],
            fast_spec_only=False,
        )
        np.testing.assert_allclose(gal.spectrum_full, single_spec, rtol=1e-12)
        np.testing.assert_allclose(gal.photometry, single_phot, rtol=1e-12)

        # List of multiple lines
        gal.update(
            deepcopy(base_nebular_model),
            rm_line=[_OIII_LINE, _HA_LINE],
            fast_spec_only=False,
        )
        assert gal.spectrum_full[ha_pix] < full_spec[ha_pix]
        assert gal.spectrum_full[oiii_pix] < full_spec[oiii_pix]
        assert gal.photometry[1] < full_phot[1]
        assert gal.photometry[2] < full_phot[2]
        assert gal.line_fluxes[_HA_LINE] == 0.0
        assert gal.line_fluxes[_OIII_LINE] == 0.0
        np.testing.assert_allclose(gal.line_fluxes[_HB_LINE], full_lines[_HB_LINE])

    def test_rm_line_unknown_name_raises(
        self, top_hat_filters: list[str], base_nebular_model: dict[str, Any]
    ) -> None:
        """
        Verify unknown emission line names raise ``ValueError``.

        Parameters
        ----------
        top_hat_filters : list of str
            Temporary top-hat filter paths fixture.
        base_nebular_model : dict
            Star-forming nebular model fixture.
        """
        gal = ExtendedModelGalaxy(
            deepcopy(base_nebular_model), filt_list=top_hat_filters
        )
        with pytest.raises(ValueError, match="Unknown emission line name"):
            gal.update(
                deepcopy(base_nebular_model),
                rm_line="NOT_A_LINE",
                fast_spec_only=False,
            )

        with pytest.raises(ValueError, match="Unknown emission line name"):
            gal.update(
                deepcopy(base_nebular_model),
                rm_line=[_HA_LINE, "BAD_LINE"],
                fast_spec_only=True,
            )

    def test_rm_line_with_velshift_and_fast_spec_only(
        self, base_nebular_model: dict[str, Any]
    ) -> None:
        """
        Verify ``rm_line`` respects ``velshift`` with ``fast_spec_only=True``.

        Parameters
        ----------
        base_nebular_model : dict
            Star-forming nebular model fixture.
        """
        model = deepcopy(base_nebular_model)
        velshift = 300.0
        model["nebular"]["velshift"] = velshift
        gal = ExtendedModelGalaxy(deepcopy(model), filt_list=None, spec_wavs=None)

        gal.update(deepcopy(model), fast_spec_only=True)
        full_spec = gal.spectrum_full.copy()
        ha_pix = _line_pixel_index(gal.wavelengths, _HA_LINE, velshift=velshift)

        gal.update(deepcopy(model), rm_line=_HA_LINE, fast_spec_only=True)
        assert gal.spectrum_full[ha_pix] < full_spec[ha_pix]

    def test_rm_line_all_lines_matches_exact_and_direct_phot(
        self, top_hat_filters: list[str], base_nebular_model: dict[str, Any]
    ) -> None:
        """
        Verify removing every line zeros all fluxes and matches photometry modes.

        Parameters
        ----------
        top_hat_filters : list of str
            Temporary top-hat filter paths fixture.
        base_nebular_model : dict
            Star-forming nebular model fixture.
        """
        all_lines = [str(name) for name in config.line_names]
        gal_exact = ExtendedModelGalaxy(
            deepcopy(base_nebular_model),
            filt_list=top_hat_filters,
            exact_line_phot=True,
        )
        gal_direct = ExtendedModelGalaxy(
            deepcopy(base_nebular_model),
            filt_list=top_hat_filters,
            exact_line_phot=False,
        )

        gal_exact.update(
            deepcopy(base_nebular_model), rm_line=all_lines, fast_spec_only=False
        )
        gal_direct.update(
            deepcopy(base_nebular_model), rm_line=all_lines, fast_spec_only=False
        )

        assert all(val == 0.0 for val in gal_exact.line_fluxes.values())
        assert all(val == 0.0 for val in gal_direct.line_fluxes.values())
        np.testing.assert_allclose(
            gal_exact.spectrum_full, gal_direct.spectrum_full, rtol=1e-12
        )
        np.testing.assert_allclose(
            gal_exact.photometry, gal_direct.photometry, rtol=1e-12, atol=0.0
        )

    def test_sample_spec_rm_line(self, base_nebular_model: dict[str, Any]) -> None:
        """
        Verify `BagpipesSpecGenerator.sample_spec` excludes requested lines.

        Parameters
        ----------
        base_nebular_model : dict
            Star-forming nebular model fixture.
        """
        spec_wavs = np.arange(9500.0, 10200.0, 5.0)
        gen = BagpipesSpecGenerator(
            fit_instructions=deepcopy(base_nebular_model), spec_wavs=spec_wavs
        )
        full_flux, full_lines = gen.sample_spec(
            [], rm_line=None, return_line_fluxes=True
        )
        rm_flux, rm_lines = gen.sample_spec(
            [], rm_line=_HA_LINE, return_line_fluxes=True
        )

        assert rm_lines[_HA_LINE] == 0.0
        assert full_lines[_HA_LINE] > 0.0
        assert np.max(rm_flux) < np.max(full_flux)
        np.testing.assert_allclose(rm_lines[_OIII_LINE], full_lines[_OIII_LINE])


class TestSpecgenDlaAndPhotometryModes:
    """
    Tests for DLA absorption, ``exact_line_phot=False``, and ``cont_only=True``.
    """

    @pytest.mark.parametrize(
        "dla_cfg",
        [
            {"logN_HI": 21.5, "T": 1e4},
            {"logN_HI": 21.5, "T": 1e4, "redshift": 0.45, "b_turb": 20.0},
        ],
    )
    def test_dla_matches_upstream_bagpipes(
        self,
        top_hat_filters: list[str],
        base_nebular_model: dict[str, Any],
        dla_cfg: dict[str, float],
    ) -> None:
        """
        Verify DLA transmission runs without ``NameError`` and matches bagpipes.

        Parameters
        ----------
        top_hat_filters : list of str
            Temporary top-hat filter paths fixture.
        base_nebular_model : dict
            Star-forming nebular model fixture.
        dla_cfg : dict
            DLA model component dictionary to test.
        """
        model_no_dla = deepcopy(base_nebular_model)
        model_dla = deepcopy(base_nebular_model)
        model_dla["dla"] = dict(dla_cfg)

        gal_no_dla = ExtendedModelGalaxy(
            deepcopy(model_no_dla), filt_list=top_hat_filters
        )
        gal_no_dla.update(deepcopy(model_no_dla), fast_spec_only=False)

        gal_ext = ExtendedModelGalaxy(deepcopy(model_dla), filt_list=top_hat_filters)
        gal_ext.update(deepcopy(model_dla), fast_spec_only=False)

        gal_bp = bagpipes.model_galaxy(deepcopy(model_dla), filt_list=top_hat_filters)

        assert gal_ext.photometry[0] < gal_no_dla.photometry[0]
        np.testing.assert_allclose(
            gal_ext.spectrum_full, gal_bp.spectrum_full, rtol=1e-10, atol=0.0
        )
        np.testing.assert_allclose(
            gal_ext.photometry, gal_bp.photometry, rtol=1e-10, atol=0.0
        )

    @pytest.mark.parametrize("phot_units", ["ergscma", "mujy"])
    def test_exact_line_phot_false_works(
        self,
        top_hat_filters: list[str],
        base_nebular_model: dict[str, Any],
        phot_units: str,
    ) -> None:
        """
        Verify ``exact_line_phot=False`` works for photometry, UVJ, and sample_phot.

        Parameters
        ----------
        top_hat_filters : list of str
            Temporary top-hat filter paths fixture.
        base_nebular_model : dict
            Star-forming nebular model fixture.
        phot_units : str
            Output photometry units (``"ergscma"`` or ``"mujy"``).
        """
        gal = ExtendedModelGalaxy(
            deepcopy(base_nebular_model),
            filt_list=top_hat_filters,
            phot_units=phot_units,
            exact_line_phot=False,
        )
        gal.update(deepcopy(base_nebular_model), fast_spec_only=False)
        assert gal.photometry.shape == (len(top_hat_filters),)
        assert np.all(np.isfinite(gal.photometry))
        assert np.all(gal.photometry > 0.0)
        assert gal.uvj.shape == (3,)
        assert np.all(np.isfinite(gal.uvj))

        gen = BagpipesSpecGenerator(
            fit_instructions=deepcopy(base_nebular_model),
            filt_list=top_hat_filters,
            phot_units=phot_units,
            exact_line_phot=False,
        )
        phot = gen.sample_phot([], return_sfh_unphysical=False, fast_spec_only=True)
        np.testing.assert_allclose(phot, gal.photometry, rtol=1e-12, atol=0.0)

    def test_cont_only_matches_no_nebular_and_toggles_cleanly(
        self, top_hat_filters: list[str], base_nebular_model: dict[str, Any]
    ) -> None:
        """
        Verify ``cont_only=True`` matches non-nebular models and leaves no stale state.

        Parameters
        ----------
        top_hat_filters : list of str
            Temporary top-hat filter paths fixture.
        base_nebular_model : dict
            Star-forming nebular model fixture.
        """
        model_no_neb = deepcopy(base_nebular_model)
        del model_no_neb["nebular"]

        gal_no_neb = ExtendedModelGalaxy(
            deepcopy(model_no_neb), filt_list=top_hat_filters
        )
        gal_no_neb.update(deepcopy(model_no_neb), fast_spec_only=False)

        # Fresh nebular galaxy called directly with cont_only=True first
        gal_ext = ExtendedModelGalaxy(
            deepcopy(base_nebular_model),
            filt_list=top_hat_filters,
            exact_line_phot=True,
        )
        gal_ext.update(
            deepcopy(base_nebular_model), cont_only=True, fast_spec_only=False
        )
        for lp in (gal_ext._line_phot, gal_ext._line_phot_uvj):
            assert lp is not None
            assert np.all(lp["pix_lum"] == 0.0)
            assert np.all(lp["exact_lum"] == 0.0)
        np.testing.assert_allclose(
            gal_ext.spectrum_full, gal_no_neb.spectrum_full, rtol=1e-12, atol=0.0
        )
        np.testing.assert_allclose(
            gal_ext.photometry, gal_no_neb.photometry, rtol=1e-12, atol=0.0
        )
        np.testing.assert_allclose(gal_ext.uvj, gal_no_neb.uvj, rtol=1e-12, atol=0.0)

        # Toggle cont_only=False -> cont_only=True -> cont_only=False
        gal_bp = bagpipes.model_galaxy(
            deepcopy(base_nebular_model), filt_list=top_hat_filters
        )

        gal_ext.update(
            deepcopy(base_nebular_model), cont_only=False, fast_spec_only=False
        )
        np.testing.assert_allclose(
            gal_ext.photometry, gal_bp.photometry, rtol=1e-10, atol=0.0
        )

        gal_ext.update(
            deepcopy(base_nebular_model), cont_only=True, fast_spec_only=False
        )
        for lp in (gal_ext._line_phot, gal_ext._line_phot_uvj):
            assert lp is not None
            assert np.all(lp["pix_lum"] == 0.0)
            assert np.all(lp["exact_lum"] == 0.0)
        np.testing.assert_allclose(
            gal_ext.photometry, gal_no_neb.photometry, rtol=1e-12, atol=0.0
        )
        np.testing.assert_allclose(gal_ext.uvj, gal_no_neb.uvj, rtol=1e-12, atol=0.0)

        gal_ext.update(
            deepcopy(base_nebular_model), cont_only=False, fast_spec_only=False
        )
        np.testing.assert_allclose(
            gal_ext.photometry, gal_bp.photometry, rtol=1e-10, atol=0.0
        )
        np.testing.assert_allclose(gal_ext.uvj, gal_bp.uvj, rtol=1e-10, atol=0.0)


class TestGenEmlineSpectra:
    """
    Tests for `BagpipesSpecGenerator.gen_emline_spectra`.
    """

    @pytest.mark.parametrize("spec_units", ["ergscma", "mujy"])
    @pytest.mark.parametrize("use_r_curve", [False, True])
    def test_parity_with_sample_spec_difference(
        self,
        base_nebular_model: dict[str, Any],
        spec_units: str,
        use_r_curve: bool,
    ) -> None:
        """
        Verify ``gen_emline_spectra`` matches ``sample_spec`` minus ``rm_line``.

        For a dust-free model, removing a line before dust attenuation is
        strictly linear, so the synthesised line spectrum must match the
        difference between the full and line-excluded spectra.

        Parameters
        ----------
        base_nebular_model : dict
            Star-forming nebular model fixture.
        spec_units : str
            Output flux units (``"ergscma"`` or ``"mujy"``).
        use_r_curve : bool
            Whether to include a variable ``R_curve`` resolution table.
        """
        model = deepcopy(base_nebular_model)
        del model["dust"]
        model["nebular"]["velshift"] = 150.0
        spec_wavs = np.arange(9500.0, 10200.0, 5.0)
        if use_r_curve:
            model["R_curve"] = np.array([[9000.0, 300.0], [11000.0, 500.0]])

        gen = BagpipesSpecGenerator(
            fit_instructions=deepcopy(model),
            veldisp=120.0,
            spec_wavs=spec_wavs,
            spec_units=spec_units,
        )
        full_flux, line_fluxes = gen.sample_spec([], return_line_fluxes=True)
        no_ha_flux, _ = gen.sample_spec([], rm_line=_HA_LINE, return_line_fluxes=True)
        expected = full_flux - no_ha_flux

        em_flux = gen.gen_emline_spectra(
            line_fluxes=line_fluxes,
            redshifts=model["redshift"],
            lines=_HA_LINE,
        )
        # Allow for floating-point cancellation when subtracting full_flux - no_ha_flux
        # in the faint wings of the Gaussian profile.
        atol = 1e-12 * max(float(np.max(np.abs(full_flux))), 1e-30)
        np.testing.assert_allclose(em_flux, expected, rtol=1e-10, atol=atol)

        if spec_units == "ergscma":
            np.testing.assert_allclose(
                np.trapezoid(em_flux, spec_wavs),
                line_fluxes[_HA_LINE],
                rtol=2e-2,
            )

    def test_input_forms_and_validation(
        self, base_nebular_model: dict[str, Any]
    ) -> None:
        """
        Verify array/mapping inputs, broadcasting, empty lines, and errors.

        Parameters
        ----------
        base_nebular_model : dict
            Star-forming nebular model fixture.
        """
        spec_wavs = np.arange(7000.0, 10200.0, 10.0)
        gen = BagpipesSpecGenerator(
            fit_instructions=deepcopy(base_nebular_model),
            veldisp=100.0,
            spec_wavs=spec_wavs,
        )
        _, line_dict = gen.sample_spec([], return_line_fluxes=True)
        line_vec = np.array(
            [line_dict[str(name)] for name in config.line_names], dtype=np.float64
        )
        z = float(base_nebular_model["redshift"])

        spec_1d = gen.gen_emline_spectra(line_vec, z, lines=[_OIII_LINE, _HA_LINE])
        spec_dict = gen.gen_emline_spectra(line_dict, z, lines=[_OIII_LINE, _HA_LINE])
        assert spec_1d.shape == spec_wavs.shape
        np.testing.assert_allclose(spec_1d, spec_dict, rtol=1e-12, atol=0.0)

        # 2D batch array with scalar vs 1D redshifts and sequence of dicts
        batch_arr = np.vstack([line_vec, 2.0 * line_vec])
        spec_2d_scalar_z = gen.gen_emline_spectra(
            batch_arr, z, lines=[_OIII_LINE, _HA_LINE]
        )
        spec_2d_vec_z = gen.gen_emline_spectra(
            batch_arr, [z, z], lines=[_OIII_LINE, _HA_LINE]
        )
        spec_seq_dict = gen.gen_emline_spectra(
            [line_dict, {k: 2.0 * v for k, v in line_dict.items()}],
            [z, z],
            lines=[_OIII_LINE, _HA_LINE],
        )
        assert spec_2d_scalar_z.shape == (2, spec_wavs.size)
        np.testing.assert_allclose(spec_2d_scalar_z[0], spec_1d, rtol=1e-12)
        np.testing.assert_allclose(spec_2d_scalar_z[1], 2.0 * spec_1d, rtol=1e-12)
        np.testing.assert_allclose(spec_2d_vec_z, spec_2d_scalar_z, rtol=1e-12)
        np.testing.assert_allclose(spec_seq_dict, spec_2d_scalar_z, rtol=1e-12)

        # lines=None includes all lines; lines=[] returns zeros
        spec_all = gen.gen_emline_spectra(line_vec, z, lines=None)
        assert np.any(spec_all > 0.0)
        spec_empty = gen.gen_emline_spectra(batch_arr, z, lines=[])
        assert spec_empty.shape == (2, spec_wavs.size)
        assert np.all(spec_empty == 0.0)

        # dtype preservation and validation errors
        spec_f32 = gen.gen_emline_spectra(line_vec, z, lines=_HA_LINE, dtype=np.float32)
        assert spec_f32.dtype == np.float32

        with pytest.raises(ValueError, match="Unknown emission line name"):
            gen.gen_emline_spectra(line_vec, z, lines="NO_SUCH_LINE")
        with pytest.raises(ValueError, match="incompatible"):
            gen.gen_emline_spectra(batch_arr, [z, z, z], lines=_HA_LINE)
        with pytest.raises(ValueError, match="Expected 1D"):
            gen.gen_emline_spectra(np.zeros(3), z, lines=_HA_LINE)

        gen_no_wavs = BagpipesSpecGenerator(
            fit_instructions=deepcopy(base_nebular_model), spec_wavs=None
        )
        with pytest.raises(ValueError, match="spec_wavs"):
            gen_no_wavs.gen_emline_spectra(line_vec, z, lines=_HA_LINE)

    def test_lazy_path_without_model_gal_matches_eager(
        self, base_nebular_model: dict[str, Any]
    ) -> None:
        """
        Verify ``gen_emline_spectra`` works without initialising ``model_gal``.

        Parameters
        ----------
        base_nebular_model : dict
            Star-forming nebular model fixture.
        """
        spec_wavs = np.arange(9500.0, 10200.0, 5.0)
        gen_eager = BagpipesSpecGenerator(
            fit_instructions=deepcopy(base_nebular_model),
            veldisp=150.0,
            spec_wavs=spec_wavs,
        )
        _, line_dict = gen_eager.sample_spec([], return_line_fluxes=True)
        z = float(base_nebular_model["redshift"])
        eager_spec = gen_eager.gen_emline_spectra(line_dict, z, lines=_HA_LINE)

        gen_lazy = BagpipesSpecGenerator(
            fit_instructions=deepcopy(base_nebular_model),
            veldisp=150.0,
            spec_wavs=spec_wavs,
        )
        assert gen_lazy.model_gal is None
        lazy_spec = gen_lazy.gen_emline_spectra(line_dict, z, lines=_HA_LINE)
        assert gen_lazy.model_gal is None
        np.testing.assert_allclose(lazy_spec, eager_spec, rtol=1e-12, atol=0.0)

    def test_apply_igm_and_out_of_band_short_circuit(
        self, base_nebular_model: dict[str, Any]
    ) -> None:
        """
        Verify ``apply_igm`` attenuates Ly-alpha and out-of-band lines return zeros.

        Parameters
        ----------
        base_nebular_model : dict
            Star-forming nebular model fixture.
        """
        lya_name = "H  1  1215.67A"
        model = deepcopy(base_nebular_model)
        del model["dust"]
        model["redshift"] = 4.0
        # At z=4.0, Ly-alpha falls at ~6078 A
        spec_wavs = np.arange(5800.0, 6400.0, 5.0)

        gen = BagpipesSpecGenerator(
            fit_instructions=deepcopy(model), veldisp=100.0, spec_wavs=spec_wavs
        )
        full_flux, line_dict = gen.sample_spec([], return_line_fluxes=True)
        no_lya_flux, _ = gen.sample_spec([], rm_line=lya_name, return_line_fluxes=True)
        expected_igm = full_flux - no_lya_flux

        em_no_igm = gen.gen_emline_spectra(
            line_dict, 4.0, lines=lya_name, apply_igm=False
        )
        em_igm = gen.gen_emline_spectra(line_dict, 4.0, lines=lya_name, apply_igm=True)

        assert np.max(em_igm) < np.max(em_no_igm)
        np.testing.assert_allclose(em_igm, expected_igm, rtol=1e-10, atol=1e-30)

        # H-alpha at z=4.0 (~32814 A) is completely outside [5800, 6400] A
        em_oob = gen.gen_emline_spectra(line_dict, 4.0, lines=_HA_LINE)
        assert np.all(em_oob == 0.0)


def test_galaxies_lazy_derived_quantities_and_invalidation() -> None:
    """
    Verify extra SFH derived quantities work lazily and clear on update.

    Confirms that calling `bagpipes_extended.sfh.register_derived_quantities`
    registers ``sfr10``, ``sfr100``, ``tform10``, ``tform50``, and ``tform90`` in
    `bagpipes.models.star_formation_history.derived_quantities`, that
    they can be accessed before any original attribute, and that
    `ExtendedSFH.update` clears cached values so subsequent accesses
    return updated results.
    """
    from bagpipes.models import star_formation_history as BagpipesSFH

    from bagpipes_extended.sfh import register_derived_quantities
    from bagpipes_extended.specgen import ExtendedSFH

    register_derived_quantities()

    extra_vars = ("sfr10", "sfr100", "tform10", "tform50", "tform90")
    for var in extra_vars:
        assert var in BagpipesSFH.derived_quantities

    model_a = {
        "redshift": 0.5,
        "exponential": {
            "massformed": 9.0,
            "age": 0.5,
            "tau": 0.3,
            "metallicity": 0.4,
        },
    }
    sfh = ExtendedSFH(deepcopy(model_a))

    # Access an extra attribute first before any original derived quantity
    t50_a = sfh.tform50
    assert np.isfinite(t50_a)
    sfr10_a = sfh.sfr10
    sfr100_a = sfh.sfr100
    t10_a = sfh.tform10
    t90_a = sfh.tform90

    model_b = {
        "redshift": 0.5,
        "exponential": {
            "massformed": 10.0,
            "age": 2.0,
            "tau": 0.3,
            "metallicity": 0.4,
        },
    }
    sfh.update(deepcopy(model_b))

    for var in extra_vars:
        assert var not in sfh.__dict__

    assert np.isfinite(sfh.tform50)
    assert sfh.tform50 != t50_a
    assert sfh.tform10 != t10_a
    assert sfh.tform90 != t90_a
    assert sfh.sfr10 != sfr10_a
    assert sfh.sfr100 != sfr100_a


class TestVeldispGuard:
    """
    Tests for guarding zero and negative ``veldisp`` values.
    """

    @pytest.mark.parametrize("veldisp", [0.0, 0, 1e-200])
    def test_get_veldisp_kernel_zero_and_underflow(self, veldisp: float) -> None:
        """
        Verify zero and underflowing ``veldisp`` return an identity kernel.

        Parameters
        ----------
        veldisp : float
            Velocity dispersion in km/s to pass to `_get_veldisp_kernel`.
        """
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            k_size, kernel = _get_veldisp_kernel(veldisp)

        assert k_size == 0
        assert kernel.dtype == np.float64
        np.testing.assert_array_equal(kernel, np.array([1.0], dtype=np.float64))

    def test_get_veldisp_kernel_negative_raises(self) -> None:
        """
        Verify negative ``veldisp`` raises ``ValueError``.
        """
        with pytest.raises(ValueError, match="non-negative"):
            _get_veldisp_kernel(-10.0)

    @pytest.mark.parametrize("veldisp", [0.0, 0])
    def test_model_galaxy_veldisp_zero_matches_omitted(
        self, base_nebular_model: dict[str, Any], veldisp: float
    ) -> None:
        """
        Verify ``ExtendedModelGalaxy`` handles ``veldisp=0`` without warnings.

        Parameters
        ----------
        base_nebular_model : dict
            Star-forming nebular model fixture.
        veldisp : float
            Zero velocity dispersion value to test (float or int).
        """
        spec_wavs = np.arange(9500.0, 10200.0, 5.0)
        model_omitted = deepcopy(base_nebular_model)
        model_zero = deepcopy(base_nebular_model)
        model_zero["veldisp"] = veldisp

        gal_omitted = ExtendedModelGalaxy(deepcopy(model_omitted), spec_wavs=spec_wavs)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            gal_zero = ExtendedModelGalaxy(deepcopy(model_zero), spec_wavs=spec_wavs)

        assert np.all(np.isfinite(gal_zero.spectrum[:, 1]))
        np.testing.assert_allclose(
            gal_zero.spectrum[:, 1],
            gal_omitted.spectrum[:, 1],
            rtol=1e-12,
            atol=0.0,
        )

    def test_model_galaxy_veldisp_toggle_and_negative(
        self, base_nebular_model: dict[str, Any]
    ) -> None:
        """
        Verify toggling ``veldisp`` avoids stale cached kernels and rejects negatives.

        Parameters
        ----------
        base_nebular_model : dict
            Star-forming nebular model fixture.
        """
        spec_wavs = np.arange(9500.0, 10200.0, 5.0)
        model_base = deepcopy(base_nebular_model)
        model_broad = deepcopy(base_nebular_model)
        model_broad["veldisp"] = 150.0
        model_zero = deepcopy(base_nebular_model)
        model_zero["veldisp"] = 0.0
        model_neg = deepcopy(base_nebular_model)
        model_neg["veldisp"] = -25.0

        gal_ref = ExtendedModelGalaxy(deepcopy(model_base), spec_wavs=spec_wavs)
        unbroadened = gal_ref.spectrum[:, 1].copy()

        gal = ExtendedModelGalaxy(deepcopy(model_broad), spec_wavs=spec_wavs)
        broadened = gal.spectrum[:, 1].copy()
        assert not np.allclose(broadened, unbroadened, rtol=1e-6, atol=0.0)

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            gal.update(deepcopy(model_zero))
        np.testing.assert_allclose(
            gal.spectrum[:, 1], unbroadened, rtol=1e-12, atol=0.0
        )

        gal.update(deepcopy(model_broad))
        np.testing.assert_allclose(gal.spectrum[:, 1], broadened, rtol=1e-12, atol=0.0)

        with pytest.raises(ValueError, match="non-negative"):
            gal.update(deepcopy(model_neg))

    def test_specgen_veldisp_zero_and_negative(
        self, base_nebular_model: dict[str, Any]
    ) -> None:
        """
        Verify ``BagpipesSpecGenerator`` handles zero and negative ``veldisp``.

        Parameters
        ----------
        base_nebular_model : dict
            Star-forming nebular model fixture.
        """
        spec_wavs = np.arange(9500.0, 10200.0, 5.0)
        gen_none = BagpipesSpecGenerator(
            fit_instructions=deepcopy(base_nebular_model),
            veldisp=None,
            spec_wavs=spec_wavs,
        )
        gen_zero = BagpipesSpecGenerator(
            fit_instructions=deepcopy(base_nebular_model),
            veldisp=0.0,
            spec_wavs=spec_wavs,
        )

        spec_none = gen_none.sample_spec([])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            spec_zero = gen_zero.sample_spec([])
        np.testing.assert_allclose(spec_zero, spec_none, rtol=1e-12, atol=0.0)

        _, line_dict = gen_none.sample_spec([], return_line_fluxes=True)
        z = float(base_nebular_model["redshift"])
        em_none = gen_none.gen_emline_spectra(
            line_dict, z, lines=_HA_LINE, veldisp=None
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            em_zero = gen_zero.gen_emline_spectra(
                line_dict, z, lines=_HA_LINE, veldisp=0.0
            )
        np.testing.assert_allclose(em_zero, em_none, rtol=1e-12, atol=0.0)

        with pytest.raises(ValueError, match="non-negative"):
            gen_zero.gen_emline_spectra(line_dict, z, lines=_HA_LINE, veldisp=-5.0)
