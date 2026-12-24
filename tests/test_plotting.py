"""
Unit tests for `bagpipes_extended.sed.plotting`.
"""

import ast
from pathlib import Path
from types import SimpleNamespace

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from bagpipes_extended.sed.plotting import (
    _hist1d,
    mujy_summary_plot,
    setup_aanda_style,
)


def _make_mock_fit(z_ref: float = 1.5, run: str = "test_run", obj_id: str = "gal_1"):
    """
    Construct a lightweight mock object mimicking `bagpipes.fitting.fit`.

    Parameters
    ----------
    z_ref : float, optional
        Reference redshift for the mock galaxy and posterior. By default
        ``1.5``.
    run : str, optional
        Run name (intentionally containing an underscore). By default
        ``"test_run"``.
    obj_id : str, optional
        Object identifier (intentionally containing an underscore). By
        default ``"gal_1"``.

    Returns
    -------
    types.SimpleNamespace
        Mock fit object exposing the attributes read by
        `mujy_summary_plot`.
    """
    rng = np.random.default_rng(seed=42)
    eff_wavs = np.array([4500.0, 7000.0, 11500.0, 15000.0, 20000.0, 35600.0])
    filt_list = [
        "hst_f435w.dat",
        "jwst_f070w.dat",
        "niriss_f115w.dat",
        "niriss_f150w.dat",
        "niriss_f200w.dat",
        "other_f356w.dat",
    ]
    conv = 10**-29 * 2.9979 * 10**18 / (eff_wavs**2)
    flux_erg = np.array([0.3, 0.8, 1.5, 2.0, 2.5, 3.0]) * conv
    err_erg = 0.1 * flux_erg
    photometry = np.column_stack([eff_wavs, flux_erg, err_erg])

    rest_wavs = np.geomspace(1000.0, 50000.0, 120)
    spec_conv = 10**-29 * 2.9979 * 10**18 / ((rest_wavs * (1.0 + z_ref)) ** 2)
    spec_base = (1.5 + 0.5 * np.sin(np.linspace(0.0, 6.0, rest_wavs.size))) * spec_conv

    n_post = 40
    spec_samples = spec_base[np.newaxis, :] * rng.uniform(0.9, 1.1, size=(n_post, 1))
    phot_samples = flux_erg[np.newaxis, :] * rng.uniform(
        0.9, 1.1, size=(n_post, eff_wavs.size)
    )
    ages = np.geomspace(1e6, 1.3e10, 60)
    sfh_samples = rng.uniform(1.0, 10.0, size=(n_post, ages.size))

    galaxy = SimpleNamespace(
        ID=obj_id,
        photometry=photometry,
        filter_set=SimpleNamespace(eff_wavs=eff_wavs, filt_list=filt_list),
    )
    fitted_model = SimpleNamespace(
        params=["redshift"],
        model_components={"redshift": z_ref},
    )
    posterior = SimpleNamespace(
        model_galaxy=SimpleNamespace(wavelengths=rest_wavs),
        sfh=SimpleNamespace(ages=ages),
        samples={
            "redshift": np.full(n_post, z_ref),
            "spectrum_full": spec_samples,
            "photometry": phot_samples,
            "sfh": sfh_samples,
            "stellar_mass": rng.normal(9.5, 0.2, size=n_post),
            "sfr": rng.uniform(2.0, 8.0, size=n_post),
            "chisq_phot": rng.uniform(3.0, 8.0, size=n_post),
        },
    )
    return SimpleNamespace(
        run=run,
        galaxy=galaxy,
        fitted_model=fitted_model,
        posterior=posterior,
    )


class TestPlottingFixes:
    """
    Tests for bug fixes and Python 3.10+ compatibility in `plotting`.
    """

    def test_hist1d_label_and_unsmoothed(self) -> None:
        """
        Verify `_hist1d` works with ``label`` and ``smooth=False``.
        """
        rng = np.random.default_rng(seed=7)
        samples = rng.normal(9.8, 0.25, size=200)

        fig, (ax_smooth, ax_step) = plt.subplots(1, 2)
        try:
            _hist1d(samples, ax_smooth, smooth=True, label="stellar_mass")
            _hist1d(samples, ax_step, smooth=False, label="redshift")
            assert ax_smooth.get_xlabel() != ""
            assert ax_step.get_xlabel() != ""
            assert len(ax_step.lines) >= 1
        finally:
            plt.close(fig)

    def test_setup_aanda_style_context_and_dark_hex(self) -> None:
        """
        Verify `setup_aanda_style` returns a context manager and valid hex.
        """
        orig_facecolor = mpl.rcParams["axes.facecolor"]
        orig_font_size = mpl.rcParams["font.size"]
        orig_usetex = mpl.rcParams["text.usetex"]

        with mpl.rc_context({"font.size": 12.5, "text.usetex": False}):
            with setup_aanda_style(dark=True, usetex=False):
                assert mpl.rcParams["axes.facecolor"] == "#0C1C23"
                assert mpl.rcParams["text.usetex"] is False
                # Verify matplotlib accepts the hex colour on an actual axes
                fig, ax = plt.subplots()
                plt.close(fig)
                assert ax.get_facecolor() != (1.0, 1.0, 1.0, 1.0)

            assert mpl.rcParams["font.size"] == 12.5
            assert mpl.rcParams["text.usetex"] is False

        with mpl.rc_context({"text.usetex": False}):
            with setup_aanda_style(usetex=None):
                assert mpl.rcParams["text.usetex"] is False

        assert mpl.rcParams["axes.facecolor"] == orig_facecolor
        assert mpl.rcParams["font.size"] == orig_font_size
        assert mpl.rcParams["text.usetex"] == orig_usetex

    @pytest.mark.parametrize("log_lam", [False, True])
    def test_mujy_summary_plot_renders_and_preserves_rcparams(
        self, log_lam: bool
    ) -> None:
        """
        Verify `mujy_summary_plot` renders with ``usetex=False`` and correct axes.

        Parameters
        ----------
        log_lam : bool
            Whether to plot wavelengths in ``log10(Angstrom)``.
        """
        fit = _make_mock_fit(z_ref=1.5)
        with mpl.rc_context({"font.size": 11.0, "text.usetex": False}):
            fig = mujy_summary_plot(
                fit, log_lam=log_lam, save=False, show=False, usetex=False
            )
            try:
                assert mpl.rcParams["font.size"] == 11.0
                assert mpl.rcParams["text.usetex"] is False

                fig.canvas.draw()

                ax_spec, ax_sfh = fig.axes[0], fig.axes[1]
                ax_z = next(
                    ax
                    for ax in fig.axes
                    if ax is not ax_sfh and ax.get_xlabel() == "Redshift"
                )
                if log_lam:
                    assert ax_spec.get_xscale() == "linear"
                    xlim = ax_spec.get_xlim()
                    assert 3.0 < xlim[0] < xlim[1] < 5.0
                else:
                    assert ax_spec.get_xscale() == "log"

                assert ax_z.get_xscale() == "log"
                assert ax_z.get_xlim() == pytest.approx(ax_sfh.get_xlim())
                z_ticks = ax_z.get_xticks()
                assert z_ticks.size > 0
                assert np.all(z_ticks > 0.0)
                assert np.all(z_ticks >= ax_sfh.get_xlim()[0])
                assert np.all(z_ticks <= ax_sfh.get_xlim()[1])

                # Ensure no raw LaTeX-only macros leak into non-TeX text
                all_texts = [fig._suptitle.get_text()]
                for ax in fig.axes:
                    all_texts.extend([ax.get_xlabel(), ax.get_ylabel(), ax.get_title()])
                combined = "\n".join(all_texts)
                for bad_macro in (r"\textmu", r"\texttt", r"\quad"):
                    assert bad_macro not in combined
            finally:
                plt.close(fig)

    def test_mujy_summary_plot_saves_pdf(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """
        Verify ``save=True`` creates output directories and writes a PDF.

        Parameters
        ----------
        tmp_path : pathlib.Path
            Built-in pytest temporary directory fixture.
        monkeypatch : pytest.MonkeyPatch
            Built-in pytest monkeypatch fixture.
        """
        monkeypatch.chdir(tmp_path)
        fit = _make_mock_fit(z_ref=1.2, run="my_run", obj_id="obj_42")
        mujy_summary_plot(fit, save=True, show=False, usetex=False)

        out_pdf = tmp_path / "pipes" / "plots" / "my_run" / "obj_42_mujy_summary.pdf"
        assert out_pdf.is_file()
        assert out_pdf.stat().st_size > 0

    def test_plotting_python310_syntax_compatible(self) -> None:
        """
        Verify `plotting.py` parses cleanly under Python 3.10 grammar rules.
        """
        plotting_path = (
            Path(__file__).resolve().parents[1]
            / "src"
            / "bagpipes_extended"
            / "sed"
            / "plotting.py"
        )
        source = plotting_path.read_text(encoding="utf-8")
        ast.parse(source, filename=str(plotting_path), feature_version=(3, 10))
