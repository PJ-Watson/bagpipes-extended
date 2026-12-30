"""
Unmocked end-to-end integration tests for the atlas fitting pipeline.
"""

from pathlib import Path
from typing import Any

import bagpipes
import h5py
import numpy as np
import pytest
from astropy.table import Table

from bagpipes_extended._utils import _SFH_DERIVED_VARS
from bagpipes_extended.atlas.fitter import AtlasFitter
from bagpipes_extended.atlas.generator import AtlasGenerator

# Upstream bagpipes FITS catalogues use '#ID' as the object identifier column.
pytestmark = pytest.mark.filterwarnings(
    "ignore:It is strongly recommended that column names"
    ":astropy.io.fits.verify.VerifyWarning"
)


def _write_tophat(path: Path, wav_lo: float, wav_hi: float) -> str:
    """
    Write a simple top-hat filter transmission curve to disk.
    """
    wavs = np.array([wav_lo - 10.0, wav_lo, wav_hi, wav_hi + 10.0], dtype=float)
    trans = np.array([0.0, 1.0, 1.0, 0.0], dtype=float)
    np.savetxt(path, np.column_stack([wavs, trans]))
    return str(path)


@pytest.fixture
def broadband_filters(tmp_path: Path) -> list[str]:
    """
    Create five temporary broadband top-hat filters spanning UV to near-IR.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Built-in pytest temporary directory fixture.

    Returns
    -------
    list of str
        File paths to the generated two-column filter transmission curves.
    """
    bands = [
        ("f_u.txt", 3500.0, 4500.0),
        ("f_g.txt", 4800.0, 5800.0),
        ("f_r.txt", 6500.0, 7800.0),
        ("f_z.txt", 9500.0, 11500.0),
        ("f_h.txt", 14000.0, 17000.0),
    ]
    return [_write_tophat(tmp_path / name, lo, hi) for name, lo, hi in bands]


def _build_synthetic_photometry(
    model_components: dict[str, Any],
    filt_list: list[str],
    phot_units: str,
    rel_err: float = 0.05,
) -> np.ndarray:
    """
    Synthesise noiseless broadband photometry with fractional uncertainties.
    """
    gal_model = bagpipes.model_galaxy(
        model_components, filt_list=filt_list, phot_units=phot_units
    )
    flux = np.asarray(gal_model.photometry, dtype=float)
    err = rel_err * np.abs(flux)
    return np.column_stack([flux, err])


def test_end_to_end_factored_atlas_to_bagpipes_posterior(
    broadband_filters: list[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Verify factored-mass atlas generation, fitting, and `bagpipes` posterior loading.

    Exercises unmocked `AtlasGenerator` (with Sobol sampling, real unphysical
    SFH filtering, automatic ``massformed`` factoring, and ``float32`` on-disk
    storage), `AtlasFitter` (both the fast precomputed-derived path and
    ``full_catalogue=True``), and upstream `bagpipes.fitting.posterior`
    including ``get_advanced_quantities()``.

    Parameters
    ----------
    broadband_filters : list of str
        Temporary broadband top-hat filter paths.
    tmp_path : pathlib.Path
        Built-in pytest temporary directory fixture.
    monkeypatch : pytest.MonkeyPatch
        Pytest fixture used to switch working directory for `bagpipes`.
    """
    fit_instructions: dict[str, Any] = {
        "redshift": (0.6, 1.4),
        "exponential": {
            "age": (0.2, 6.0),
            "tau": 0.8,
            "metallicity": 0.5,
            "massformed": (8.0, 12.0),
        },
        "dust": {"type": "Calzetti", "Av": 0.3},
    }

    truths = {
        "gal_a": {"redshift": 0.85, "age": 0.6, "massformed": 9.3},
        "gal_b": {"redshift": 1.20, "age": 2.0, "massformed": 10.7},
    }
    mock_phot: dict[str, np.ndarray] = {}
    for obj_id, params in truths.items():
        comps = {
            "redshift": params["redshift"],
            "exponential": {
                "age": params["age"],
                "tau": 0.8,
                "metallicity": 0.5,
                "massformed": params["massformed"],
            },
            "dust": {"type": "Calzetti", "Av": 0.3},
        }
        mock_phot[obj_id] = _build_synthetic_photometry(
            comps, broadband_filters, phot_units="mujy", rel_err=0.05
        )

    def _load_data(obj_id: str) -> np.ndarray:
        return mock_phot[str(obj_id)]

    atlas_path = tmp_path / "atlas_factored.h5"
    out_path = tmp_path / "out"

    with AtlasGenerator(fit_instructions, filt_list=broadband_filters) as gen:
        gen.gen_samples(
            n_samples=256,
            seed=42,
            parallel=0,
            sampling="sobol",
            store_derived=True,
        )
        gen.write_samples(atlas_path, atlas_dtype=np.float32)

    with h5py.File(atlas_path, "r") as h5f:
        assert bool(h5f.attrs["massformed_factored"]) is True
        assert float(h5f.attrs["massformed_ref"]) == pytest.approx(10.0)
        assert str(h5f.attrs["massformed_param"]) == "exponential:massformed"
        phys_frac = float(h5f.attrs["physical_fraction"])
        assert 0.0 < phys_frac < 1.0
        assert h5f["model_atlas"].dtype == np.float32
        assert h5f["model_atlas"].shape[1] == len(broadband_filters)
        assert "exponential:massformed" not in h5f
        assert np.all(np.diff(h5f["redshift"][:]) >= 0.0)
        assert "derived" in h5f
        for var in _SFH_DERIVED_VARS:
            assert var in h5f["derived"]

    ids = list(truths.keys())
    redshifts = [truths[i]["redshift"] for i in ids]
    n_post = 60

    with AtlasFitter(
        fit_instructions,
        atlas_path=atlas_path,
        out_path=out_path,
        seed=123,
        overwrite=True,
        atlas_dtype=None,
    ) as fitter:
        assert fitter._scale_models is True
        assert fitter.shared_model_atlas.dtype == np.float32
        expected_params = list(fitter.params)

        fitter.fit_catalogue(
            IDs=ids,
            load_data=_load_data,
            cat_filt_list=broadband_filters,
            redshifts=redshifts,
            redshift_range=0.16,
            run="e2e_fast",
            n_posterior=n_post,
            full_catalogue=False,
            parallel=0,
            phot_units="mujy",
        )
        fitter.fit_catalogue(
            IDs=ids,
            load_data=_load_data,
            cat_filt_list=broadband_filters,
            redshifts=redshifts,
            redshift_range=0.16,
            run="e2e_full",
            n_posterior=n_post,
            full_catalogue=True,
            parallel=0,
            phot_units="mujy",
        )

    cat_fast = Table.read(out_path / "pipes" / "cats" / "e2e_fast.fits")
    cat_full = Table.read(out_path / "pipes" / "cats" / "e2e_full.fits")
    assert len(cat_fast) == 2
    assert len(cat_full) == 2

    fast_rows = {str(r["#ID"]): r for r in cat_fast}
    full_rows = {str(r["#ID"]): r for r in cat_full}

    for obj_id, truth in truths.items():
        row_fast = fast_rows[obj_id]
        row_full = full_rows[obj_id]
        assert np.isfinite(row_fast["log_evidence"])
        assert np.isfinite(row_fast["log_evidence_err"])
        assert np.isfinite(row_fast["n_eff"]) and row_fast["n_eff"] > 0.0
        assert abs(row_fast["exponential:massformed_50"] - truth["massformed"]) < 0.15
        assert abs(row_fast["redshift_50"] - truth["redshift"]) < 0.08
        assert abs(row_fast["exponential:age_50"] - truth["age"]) < 0.6

        assert np.isfinite(row_full["UV_colour_50"])
        assert np.isfinite(row_full["VJ_colour_50"])
        assert np.isfinite(row_full["chisq_phot"])
        assert int(row_full["n_bands"]) == len(broadband_filters)

    assert (
        fast_rows["gal_a"]["exponential:age_50"]
        < fast_rows["gal_b"]["exponential:age_50"]
    )
    assert (
        fast_rows["gal_a"]["exponential:massformed_50"]
        < fast_rows["gal_b"]["exponential:massformed_50"]
    )

    monkeypatch.chdir(out_path)
    for obj_id in ids:
        gal = bagpipes.galaxy(
            obj_id,
            _load_data,
            filt_list=broadband_filters,
            spectrum_exists=False,
            photometry_exists=True,
            phot_units="mujy",
            out_units="ergscma",
        )

        post_fast = bagpipes.fitting.posterior(gal, run="e2e_fast", n_samples=n_post)
        assert post_fast.fitted_model.params == expected_params
        for name in expected_params + list(_SFH_DERIVED_VARS):
            assert name in post_fast.samples
            assert post_fast.samples[name].shape == (n_post,)
            assert np.all(np.isfinite(post_fast.samples[name]))

        row_fast = fast_rows[obj_id]
        for var in (
            "stellar_mass",
            "formed_mass",
            "sfr",
            "ssfr",
            "mass_weighted_age",
            "mass_weighted_zmet",
        ):
            np.testing.assert_allclose(
                row_fast[f"{var}_50"],
                np.median(post_fast.samples[var]),
                rtol=1e-2,
                atol=1e-2,
            )

        post_full = bagpipes.fitting.posterior(gal, run="e2e_full", n_samples=n_post)
        post_full.get_advanced_quantities()
        for key in ("photometry", "spectrum_full", "uvj", "chisq_phot"):
            assert key in post_full.samples
            assert post_full.samples[key].shape[0] == n_post
            assert np.all(np.isfinite(post_full.samples[key]))

        np.testing.assert_allclose(
            np.median(post_full.samples["photometry"], axis=0),
            gal.photometry[:, 1],
            rtol=0.10,
        )
        row_full = full_rows[obj_id]
        uvj = post_full.samples["uvj"]
        np.testing.assert_allclose(
            row_full["UV_colour_50"], np.median(uvj[:, 0] - uvj[:, 1]), atol=1e-2
        )
        np.testing.assert_allclose(
            row_full["VJ_colour_50"], np.median(uvj[:, 1] - uvj[:, 2]), atol=1e-2
        )


def test_end_to_end_unscaled_fixed_mass_to_bagpipes_posterior(
    broadband_filters: list[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Verify unscaled fixed-mass atlas generation, fitting, and `bagpipes` loading.

    Exercises end-to-end ``phot_units="ergscma"`` without mass factoring and
    checks parameter recovery, posterior photometry reproduction, and
    catalogue-to-posterior consistency.

    Parameters
    ----------
    broadband_filters : list of str
        Temporary broadband top-hat filter paths.
    tmp_path : pathlib.Path
        Built-in pytest temporary directory fixture.
    monkeypatch : pytest.MonkeyPatch
        Pytest fixture used to switch working directory for `bagpipes`.
    """
    fit_instructions: dict[str, Any] = {
        "redshift": 0.9,
        "exponential": {
            "age": (0.2, 4.0),
            "tau": 0.8,
            "metallicity": 0.5,
            "massformed": 10.0,
        },
        "dust": {"type": "Calzetti", "Av": 0.2},
    }
    true_age = 1.2
    true_comps = {
        "redshift": 0.9,
        "exponential": {
            "age": true_age,
            "tau": 0.8,
            "metallicity": 0.5,
            "massformed": 10.0,
        },
        "dust": {"type": "Calzetti", "Av": 0.2},
    }
    mock_data = {
        "gal_fixed": _build_synthetic_photometry(
            true_comps, broadband_filters, phot_units="ergscma", rel_err=0.05
        )
    }

    def _load_data(obj_id: str) -> np.ndarray:
        return mock_data[str(obj_id)]

    atlas_path = tmp_path / "atlas_fixed.h5"
    out_path = tmp_path / "out_fixed"
    n_post = 40

    with AtlasGenerator(
        fit_instructions, filt_list=broadband_filters, phot_units="ergscma"
    ) as gen:
        gen.gen_samples(
            n_samples=32,
            seed=7,
            parallel=0,
            sampling="sobol",
            store_derived=True,
        )
        gen.write_samples(atlas_path)

    with h5py.File(atlas_path, "r") as h5f:
        assert bool(h5f.attrs["massformed_factored"]) is False

    with AtlasFitter(
        fit_instructions,
        atlas_path=atlas_path,
        out_path=out_path,
        seed=19,
        overwrite=True,
    ) as fitter:
        assert fitter._scale_models is False
        fitter.fit_catalogue(
            IDs=["gal_fixed"],
            load_data=_load_data,
            cat_filt_list=broadband_filters,
            run="e2e_fixed",
            n_posterior=n_post,
            full_catalogue=False,
            parallel=0,
            phot_units="ergscma",
        )

    cat = Table.read(out_path / "pipes" / "cats" / "e2e_fixed.fits")
    assert len(cat) == 1
    row = cat[0]
    assert np.isfinite(row["log_evidence"])
    assert np.isfinite(row["n_eff"]) and row["n_eff"] > 0.0
    assert abs(row["exponential:age_50"] - true_age) < 0.3

    monkeypatch.chdir(out_path)
    gal = bagpipes.galaxy(
        "gal_fixed",
        _load_data,
        filt_list=broadband_filters,
        spectrum_exists=False,
        photometry_exists=True,
        phot_units="ergscma",
        out_units="ergscma",
    )
    post = bagpipes.fitting.posterior(gal, run="e2e_fixed", n_samples=n_post)
    post.get_advanced_quantities()

    np.testing.assert_allclose(
        row["exponential:age_50"],
        np.median(post.samples["exponential:age"]),
        rtol=1e-6,
    )
    for var in (
        "stellar_mass",
        "formed_mass",
        "sfr",
        "ssfr",
        "mass_weighted_age",
        "mass_weighted_zmet",
    ):
        np.testing.assert_allclose(
            row[f"{var}_50"],
            np.median(post.samples[var]),
            rtol=1e-2,
            atol=1e-2,
        )
    np.testing.assert_allclose(
        np.median(post.samples["photometry"], axis=0),
        gal.photometry[:, 1],
        rtol=0.10,
    )


def test_end_to_end_joint_photometry_and_emission_lines(
    broadband_filters: list[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Verify end-to-end factored atlas fitting with blended emission lines.

    Generates a nebular atlas with ``line_list`` using `AtlasGenerator`,
    fits synthetic photometry plus an unblended H-alpha line and a blended
    ``([O III], H-beta)`` entry with `AtlasFitter`, and confirms
    posterior compatibility with `bagpipes.fitting.posterior`.

    Parameters
    ----------
    broadband_filters : list of str
        Temporary broadband top-hat filter paths.
    tmp_path : pathlib.Path
        Built-in pytest temporary directory fixture.
    monkeypatch : pytest.MonkeyPatch
        Pytest fixture used to switch working directory for `bagpipes`.
    """
    ha = "H  1  6562.80A"
    oiii = "O  3  5006.84A"
    hb = "H  1  4861.32A"
    line_list = [ha, oiii, hb]

    fit_instructions: dict[str, Any] = {
        "redshift": 1.2,
        "exponential": {
            "age": (0.1, 2.0),
            "tau": 0.5,
            "metallicity": 0.5,
            "massformed": (8.0, 11.5),
        },
        "nebular": {"logU": -2.5},
        "dust": {"type": "Calzetti", "Av": 0.2},
    }
    true_mass = 9.8
    true_age = 0.6
    true_comps = {
        "redshift": 1.2,
        "exponential": {
            "age": true_age,
            "tau": 0.5,
            "metallicity": 0.5,
            "massformed": true_mass,
        },
        "nebular": {"logU": -2.5},
        "dust": {"type": "Calzetti", "Av": 0.2},
    }
    synth = bagpipes.model_galaxy(
        true_comps, filt_list=broadband_filters, phot_units="ergscma"
    )
    obs_phot = np.column_stack(
        [synth.photometry, np.maximum(synth.photometry * 0.05, 1e-22)]
    )
    ha_flux = float(synth.line_fluxes[ha])
    blend_flux = float(synth.line_fluxes[oiii] + synth.line_fluxes[hb])
    obs_lines = np.array(
        [
            [ha_flux, max(ha_flux * 0.05, 1e-20)],
            [blend_flux, max(blend_flux * 0.05, 1e-20)],
        ],
        dtype=np.float64,
    )
    line_labels = [ha, [oiii, hb]]

    atlas_path = tmp_path / "atlas_emlines.h5"
    out_path = tmp_path / "out_emlines"
    n_post = 40

    with AtlasGenerator(
        fit_instructions,
        filt_list=broadband_filters,
        phot_units="ergscma",
        line_list=line_list,
    ) as gen:
        gen.gen_samples(
            n_samples=32,
            seed=13,
            parallel=0,
            sampling="sobol",
            store_derived=True,
        )
        gen.write_samples(atlas_path, atlas_dtype=np.float32)

    with AtlasFitter(
        fit_instructions,
        atlas_path=atlas_path,
        out_path=out_path,
        seed=23,
        overwrite=True,
        atlas_dtype=None,
    ) as fitter:
        assert fitter.shared_line_atlas is not None
        assert fitter.shared_line_atlas.dtype == np.float32
        fitter.fit_catalogue(
            IDs=["el_gal"],
            load_data=lambda _: obs_phot,
            cat_filt_list=broadband_filters,
            run="e2e_lines",
            n_posterior=n_post,
            full_catalogue=True,
            parallel=0,
            phot_units="ergscma",
            load_line_fluxes=lambda _: (line_labels, obs_lines),
        )

    cat = Table.read(out_path / "pipes" / "cats" / "e2e_lines.fits")
    row = cat[0]
    assert int(row["n_lines"]) == 2
    assert np.isfinite(row["chisq_lines"])
    assert np.isfinite(row["chisq_tot"])
    assert abs(row["exponential:massformed_50"] - true_mass) < 0.2
    assert abs(row["exponential:age_50"] - true_age) < 0.35

    monkeypatch.chdir(out_path)
    gal = bagpipes.galaxy(
        "el_gal",
        lambda _: obs_phot,
        filt_list=broadband_filters,
        spectrum_exists=False,
        photometry_exists=True,
        phot_units="ergscma",
        out_units="ergscma",
    )
    post = bagpipes.fitting.posterior(gal, run="e2e_lines", n_samples=n_post)
    assert "exponential:massformed" in post.samples
    assert np.all(np.isfinite(post.samples["exponential:massformed"]))


def test_end_to_end_extra_derived_atlas(
    broadband_filters: list[str], tmp_path: Path
) -> None:
    """
    Verify unmocked ``extra_derived=True`` end-to-end atlas generation and fitting.

    Parameters
    ----------
    broadband_filters : list of str
        Temporary broadband top-hat filter paths.
    tmp_path : pathlib.Path
        Built-in pytest temporary directory fixture.
    """
    from bagpipes_extended._utils import _ALL_SFH_DERIVED_VARS, _EXTRA_SFH_DERIVED_VARS
    from bagpipes_extended.atlas import inspect_atlas

    fit_instructions = {
        "redshift": 0.5,
        "exponential": {
            "massformed": (8.5, 10.5),
            "age": (0.2, 1.5),
            "tau": 0.4,
            "metallicity": 0.5,
        },
    }
    synth = bagpipes.model_galaxy(
        {
            "redshift": 0.5,
            "exponential": {
                "massformed": 9.8,
                "age": 0.6,
                "tau": 0.4,
                "metallicity": 0.5,
            },
        },
        filt_list=broadband_filters,
        phot_units="ergscma",
    )
    obs_phot = np.column_stack([synth.photometry, 0.05 * synth.photometry])
    atlas_path = tmp_path / "e2e_extra_derived.h5"
    out_path = tmp_path / "out_extra_derived"

    with AtlasGenerator(
        fit_instructions,
        filt_list=broadband_filters,
        phot_units="ergscma",
        extra_derived=True,
    ) as gen:
        gen.gen_samples(n_samples=60, seed=31, parallel=0, store_derived=True)
        gen.write_samples(atlas_path)

    info = inspect_atlas(atlas_path)
    assert info["has_extra_derived"] is True
    assert set(_ALL_SFH_DERIVED_VARS) == set(info["derived_vars"])

    with AtlasFitter(
        fit_instructions,
        atlas_path=atlas_path,
        out_path=out_path,
        seed=31,
        overwrite=True,
    ) as fitter:
        fitter.fit_catalogue(
            IDs=["g1"],
            load_data=lambda _: obs_phot,
            cat_filt_list=broadband_filters,
            run="e2e_extra",
            n_posterior=40,
            parallel=0,
            phot_units="ergscma",
        )

    cat = Table.read(out_path / "pipes" / "cats" / "e2e_extra.fits")
    for var in _EXTRA_SFH_DERIVED_VARS:
        assert f"{var}_50" in cat.colnames
        assert np.isfinite(cat[f"{var}_50"][0])
