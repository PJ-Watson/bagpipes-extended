"""
Explicit, idempotent extensions to upstream `bagpipes` classes.
"""

import numpy as np
from bagpipes import config
from bagpipes.fitting import fitted_model as bagpipes_fitted_model
from bagpipes.fitting.posterior import posterior as bagpipes_posterior
from bagpipes.models import model_galaxy as bagpipes_model_galaxy
from bagpipes.models import star_formation_history as bagpipes_star_formation_history

from bagpipes_extended._utils import _ALL_SFH_DERIVED_VARS
from bagpipes_extended.sfh import register_contvz, register_derived_quantities

__all__ = [
    "mod_get_basic_quantities",
    "mod_get_advanced_quantities",
    "mod_lnlike_line_fluxes",
    "register_extensions",
]


def mod_get_basic_quantities(self) -> None:
    """
    Calculate basic posterior quantities.

    These are fast because they are derived only from the SFH model, not
    the full spectral model. Includes ``sfr10``, ``sfr100``, ``tform10``,
    ``tform50``, and ``tform90``.

    Parameters
    ----------
    self : bagpipes.fitting.posterior.posterior
        The posterior instance whose ``samples`` dictionary is populated.
    """
    if "stellar_mass" in self.samples:
        return

    self.fitted_model._update_model_components(self.samples2d[0, :])
    self.sfh = bagpipes_star_formation_history(self.fitted_model.model_components)

    quantity_names = list(_ALL_SFH_DERIVED_VARS)

    for q in quantity_names:
        self.samples[q] = np.zeros(self.n_samples)

    self.samples["sfh"] = np.zeros((self.n_samples, self.sfh.ages.shape[0]))
    quantity_names += ["sfh"]

    for i in range(self.n_samples):
        param = self.samples2d[self.indices[i], :]
        self.fitted_model._update_model_components(param)
        self.sfh.update(self.fitted_model.model_components)

        for q in quantity_names:
            self.samples[q][i] = getattr(self.sfh, q)


def mod_get_advanced_quantities(self) -> None:
    """
    Calculate advanced derived posterior quantities.

    These are slower because they require the full model spectra. Also
    records ``chisq_lines`` when observed emission-line fluxes are present
    and avoids redundant model component updates.

    Parameters
    ----------
    self : bagpipes.fitting.posterior.posterior
        The posterior instance whose ``samples`` dictionary is populated.
    """
    if "spectrum_full" in list(self.samples):
        return

    self.fitted_model._update_model_components(self.samples2d[0, :])
    self.model_galaxy = bagpipes_model_galaxy(
        self.fitted_model.model_components,
        filt_list=self.galaxy.filt_list,
        spec_wavs=self.galaxy.spec_wavs,
        index_list=self.galaxy.index_list,
        spec_units=self.galaxy.out_units,
        phot_units=self.galaxy.out_units,
    )

    self.fitted_model.model_galaxy = self.model_galaxy

    all_names = ["photometry", "spectrum", "spectrum_full", "uvj", "indices"]

    all_model_keys = dir(self.model_galaxy)
    quantity_names = [q for q in all_names if q in all_model_keys]

    comps = self.fitted_model.model_components
    has_phot = bool(self.galaxy.photometry_exists)
    has_lines = self.galaxy.line_labels is not None
    has_dla = "dla" in comps
    has_dust = "dust" in comps
    has_nebular = "nebular" in comps
    has_calib = "calib" in comps
    has_gp_noise = "noise" in comps and comps["noise"]["type"].startswith("GP")

    for q in quantity_names:
        size = getattr(self.model_galaxy, q).shape[0]
        self.samples[q] = np.zeros((self.n_samples, size))

    if has_phot:
        self.samples["chisq_phot"] = np.zeros(self.n_samples)

    if has_lines:
        self.samples["chisq_lines"] = np.zeros(self.n_samples)

    if has_dla:
        size = self.model_galaxy.spectrum_full.shape[0]
        self.samples["dla_transmission"] = np.zeros((self.n_samples, size))

    if has_dust:
        size = self.model_galaxy.spectrum_full.shape[0]
        self.samples["dust_curve"] = np.zeros((self.n_samples, size))

    if has_nebular:
        self.samples["line_fluxes"] = {
            name: np.zeros(self.n_samples) for name in config.line_names
        }

    if has_calib:
        size = self.model_galaxy.spectrum.shape[0]
        self.samples["calib"] = np.zeros((self.n_samples, size))

    if has_gp_noise:
        size = self.model_galaxy.spectrum.shape[0]
        self.samples["noise"] = np.zeros((self.n_samples, size))

    model_gal = self.fitted_model.model_galaxy
    for i in range(self.n_samples):
        param = self.samples2d[self.indices[i], :]
        # lnlike internally calls self._update_model_components(param)
        self.fitted_model.lnlike(param)

        if has_phot:
            self.samples["chisq_phot"][i] = self.fitted_model.chisq_phot

        if has_lines:
            self.samples["chisq_lines"][i] = self.fitted_model.chisq_lines

        if has_dla:
            self.samples["dla_transmission"][i] = model_gal.dla_trans

        if has_dust:
            self.samples["dust_curve"][i] = model_gal.dust_atten.A_cont

        if has_nebular:
            line_fluxes = model_gal.line_fluxes
            line_samples = self.samples["line_fluxes"]
            for key in config.line_names:
                line_samples[key][i] = line_fluxes[key]

        if has_calib:
            self.samples["calib"][i] = self.fitted_model.calib.model

        if has_gp_noise:
            self.samples["noise"][i] = self.fitted_model.noise.mean()

        for q in quantity_names:
            if q == "spectrum":
                self.samples[q][i] = model_gal.spectrum[:, 1]
            else:
                self.samples[q][i] = getattr(model_gal, q)


def mod_lnlike_line_fluxes(self) -> float:
    """
    Calculate the log-likelihood for observed emission-line fluxes.

    Each entry in ``self.galaxy.line_labels`` may be either a single Cloudy
    line name or a sequence of line names whose model fluxes are summed to
    support blended doublets/multiplets.

    Parameters
    ----------
    self : bagpipes.fitting.fitted_model.fitted_model
        The fitted model instance holding ``galaxy``, ``model_galaxy``,
        ``inv_sigma_sq_lines``, and ``K_lines``.

    Returns
    -------
    float
        Log-likelihood contribution from the emission-line fluxes.
    """
    labels = self.galaxy.line_labels
    model_line_fluxes = np.zeros_like(self.inv_sigma_sq_lines)
    for i, line_set in enumerate(labels):
        for line_name in np.atleast_1d(line_set):
            model_line_fluxes[i] += self.model_galaxy.line_fluxes[line_name]

    diff = (self.galaxy.line_fluxes[:, 0] - model_line_fluxes) ** 2
    self.chisq_lines = np.sum(diff * self.inv_sigma_sq_lines)

    return self.K_lines - 0.5 * self.chisq_lines


def register_extensions(
    *,
    contvz: bool = True,
    derived_quantities: bool = True,
    posterior: bool = True,
    line_fluxes: bool = True,
) -> None:
    """
    Register ``bagpipes_extended`` patches on upstream `bagpipes`.

    This function is idempotent and must be called explicitly when using
    extended SFH models, derived quantities, posterior helpers, or blended
    emission-line likelihoods with upstream `bagpipes`.

    Parameters
    ----------
    contvz : bool, optional
        Register the redshift-varying continuity SFH ``contvz`` on
        `bagpipes.models.star_formation_history`. By default ``True``.
    derived_quantities : bool, optional
        Register the extended SFH derived quantities (``sfr10``,
        ``sfr100``, ``tform10``, ``tform50``, ``tform90``). Automatically
        enabled when ``posterior=True``. By default ``True``.
    posterior : bool, optional
        Patch `bagpipes.fitting.posterior.get_basic_quantities` and
        `bagpipes.fitting.posterior.get_advanced_quantities`. By default
        ``True``.
    line_fluxes : bool, optional
        Patch `bagpipes.fitting.fitted_model._lnlike_line_fluxes` to
        support blended emission-line lists. By default ``True``.
    """
    if contvz:
        register_contvz()

    if derived_quantities or posterior:
        register_derived_quantities()

    if posterior:
        bagpipes_posterior.get_basic_quantities = mod_get_basic_quantities
        bagpipes_posterior.get_advanced_quantities = mod_get_advanced_quantities

    if line_fluxes:
        bagpipes_fitted_model._lnlike_line_fluxes = mod_lnlike_line_fluxes
