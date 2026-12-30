"""
Unit tests for `bagpipes_extended` lazy exports and `extensions`.
"""

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import bagpipes
import h5py
import numpy as np
import pytest
from bagpipes.fitting import fitted_model as bagpipes_fitted_model
from bagpipes.fitting.posterior import posterior as bagpipes_posterior
from bagpipes.models import star_formation_history

import bagpipes_extended
from bagpipes_extended.extensions import (
    mod_get_advanced_quantities,
    mod_get_basic_quantities,
    mod_lnlike_line_fluxes,
    register_extensions,
)
from bagpipes_extended.sfh import mod_calculate_derived_quantities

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


class TestLazyExportsAndNoSideEffects:
    """
    Verify PEP 562 lazy top-level exports and absence of import-time patches.
    """

    def test_import_package_does_not_import_or_patch_bagpipes(self) -> None:
        """
        Confirm `import bagpipes_extended` leaves `bagpipes` unimported and unpatched.
        """
        code = (
            "import sys\n"
            "import bagpipes_extended\n"
            "assert 'bagpipes' not in sys.modules, 'bagpipes imported eagerly'\n"
            "import bagpipes_extended.sfh\n"
            "import bagpipes_extended.extensions\n"
            "from bagpipes.models import star_formation_history as sfh\n"
            "from bagpipes.fitting import posterior as post_cls\n"
            "from bagpipes.fitting import fitted_model as fm_cls\n"
            "assert not hasattr(sfh, 'contvz')\n"
            "assert 'sfr10' not in sfh.derived_quantities\n"
            "from bagpipes_extended.extensions import (\n"
            "    mod_get_basic_quantities, mod_get_advanced_quantities, mod_lnlike_line_fluxes\n"
            ")\n"
            "assert post_cls.get_basic_quantities is not mod_get_basic_quantities\n"
            "assert post_cls.get_advanced_quantities is not mod_get_advanced_quantities\n"
            "assert fm_cls._lnlike_line_fluxes is not mod_lnlike_line_fluxes\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"

    def test_lazy_attribute_resolution_and_dir(self) -> None:
        """
        Verify lazy attribute access, caching, ``dir()``, and unknown names.
        """
        expected = [
            "AtlasFitter",
            "AtlasGenerator",
            "inspect_atlas",
            "BagpipesSpecGenerator",
            "ExtendedModelGalaxy",
            "ExtendedSFH",
            "air_to_vac",
            "ExtendedFitCatalogue",
            "compute_contvz_bin_edges",
            "contvz",
            "register_contvz",
            "register_derived_quantities",
            "register_extensions",
            "mujy_summary_plot",
            "setup_aanda_style",
            "load_photom_bagpipes",
            "load_lines_bagpipes",
            "generate_fit_params",
        ]
        listed = dir(bagpipes_extended)
        for name in expected:
            assert name in listed
            obj = getattr(bagpipes_extended, name)
            assert obj is not None
            # Second access hits cached module global
            assert getattr(bagpipes_extended, name) is obj

        with pytest.raises(AttributeError, match="no attribute"):
            getattr(bagpipes_extended, "nonexistent_public_symbol")


class TestRegisterExtensionsAndPatches:
    """
    Verify explicit extension registration, SFH quantities, and line likelihoods.
    """

    def test_selective_and_idempotent_registration(self) -> None:
        """
        Verify selective flags and idempotency in `register_extensions`.
        """
        code = (
            "from bagpipes.models import star_formation_history as sfh\n"
            "from bagpipes.fitting.posterior import posterior as post\n"
            "from bagpipes.fitting.fitted_model import fitted_model as fm\n"
            "from bagpipes_extended.extensions import register_extensions, mod_lnlike_line_fluxes\n"
            "register_extensions(contvz=True, derived_quantities=False, posterior=False, line_fluxes=False)\n"
            "assert hasattr(sfh, 'contvz')\n"
            "assert 'sfr10' not in sfh.derived_quantities\n"
            "assert fm._lnlike_line_fluxes is not mod_lnlike_line_fluxes\n"
            "register_extensions(contvz=False, derived_quantities=False, posterior=True, line_fluxes=True)\n"
            "assert 'sfr10' in sfh.derived_quantities\n"
            "assert fm._lnlike_line_fluxes is mod_lnlike_line_fluxes\n"
            "dq_before = sfh.derived_quantities\n"
            "register_extensions()\n"
            "assert sfh.derived_quantities == dq_before\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"

    def test_derived_quantities_star_forming_and_quenched(self) -> None:
        """
        Verify extended SFH derived quantities for star-forming and quenched SFHs.
        """
        register_extensions()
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
        register_extensions()
        assert bagpipes_posterior.get_basic_quantities is mod_get_basic_quantities
        assert bagpipes_posterior.get_advanced_quantities is mod_get_advanced_quantities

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
        gal = bagpipes.galaxy(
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

    def test_lnlike_line_fluxes_single_and_blended(self) -> None:
        """
        Verify ``mod_lnlike_line_fluxes`` sums blended lines and computes chi-squared.
        """
        register_extensions()
        assert bagpipes_fitted_model._lnlike_line_fluxes is mod_lnlike_line_fluxes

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
        lnl = mod_lnlike_line_fluxes(dummy_self)
        # Residuals: (10-8)^2 * 0.25 + (7-5)^2 * 1.0 = 1.0 + 4.0 = 5.0
        np.testing.assert_allclose(dummy_self.chisq_lines, 5.0)
        np.testing.assert_allclose(lnl, -1.5 - 2.5)
