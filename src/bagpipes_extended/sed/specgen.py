"""
Functions and classes for fast generation of bagpipes model spectra.
"""

import warnings
from copy import deepcopy
from functools import partial

import bagpipes
import numpy as np
from bagpipes import config, filters, utils
from bagpipes.fitting.prior import dirichlet
from bagpipes.input.spectral_indices import measure_index
from bagpipes.models import chemical_enrichment_history
from bagpipes.models import model_galaxy as BagpipesModelGalaxy
from bagpipes.models import star_formation_history as BagpipesSFH
from bagpipes.models.agn_model import agn
from bagpipes.models.dust_attenuation_model import dust_attenuation
from bagpipes.models.dust_emission_model import dust_emission
from bagpipes.models.igm_model import igm
from bagpipes.models.nebular_model import nebular
from bagpipes.models.stellar_model import stellar

# Grizli is much faster, but shouldn't be a required dependency
try:
    from grizli.utils_numba.interp import interp_conserve_c as interp_conserve_flux
except Exception:
    from spectres import spectres

    interp_conserve_flux = partial(spectres, fill=0.0)

from numpy.typing import ArrayLike

__all__ = ["ExtendedSFH", "ExtendedModelGalaxy", "air_to_vac", "BagpipesSpecGenerator"]

_LOG10_OVER_25 = np.log(10.0) / 2.5


class ExtendedSFH(BagpipesSFH):
    """
    An extended version of `bagpipes.star_formation_history`.
    """

    def update(self, model_components: dict, fast_spec_only: bool = False):
        """
        Update the SFH.

        Parameters
        ----------
        model_components : dict
            The new components of the model galaxy.
        fast_spec_only : bool, optional
            Only perform the operations necessary to generate a model
            spectrum (i.e. do not calculate derived quantities). By
            default False.
        """

        self.model_components = model_components
        self.redshift = self.model_components["redshift"]

        if hasattr(self, "sfh") and self.sfh is not None:
            self.sfh.fill(0.0)
        else:
            self.sfh = np.zeros_like(self.ages)

        self.unphysical = False
        self.age_of_universe = 10**9 * np.interp(
            self.redshift, utils.z_array, utils.age_at_z
        )

        n_age_bins = config.age_bins.shape[0] - 1

        # Calculate the star-formation history for each of the components.
        for i in range(len(self.components)):

            name = self.components[i]
            func = self.component_funcs[i]

            sfr_arr = self.component_sfrs.get(name)
            if sfr_arr is None:
                sfr_arr = np.zeros_like(self.ages)
                self.component_sfrs[name] = sfr_arr
            else:
                sfr_arr.fill(0.0)

            getattr(self, func)(sfr_arr, self.model_components[name])

            # Normalise to the correct mass.
            weights = sfr_arr * self.age_widths
            mass_norm = np.sum(weights)
            scale = (10.0 ** self.model_components[name]["massformed"]) / mass_norm

            sfr_arr *= scale
            weights *= scale
            self.sfh += sfr_arr

            # Sum up contributions to each age bin to create SSP weights
            self.component_weights[name] = np.bincount(
                self.age_bin_inds,
                weights=weights[self.age_bin_mask],
                minlength=n_age_bins,
            )

        # Check no stars formed before the Big Bang.
        u_idx = int(np.searchsorted(self.ages, self.age_of_universe, side="right"))
        if u_idx < self.ages.size and np.any(self.sfh[u_idx:] > 0.0):
            self.unphysical = True
            return

        # ceh: Chemical enrichment history object
        if hasattr(self, "ceh") and hasattr(self.ceh, "update"):
            self.ceh.update(self.model_components, self.component_weights)
        else:
            self.ceh = chemical_enrichment_history(
                self.model_components, self.component_weights
            )

        # Clear derived quantities so they are recalculated when accessed
        for name in BagpipesSFH.derived_quantities:
            self.__dict__.pop(name, None)


class ExtendedModelGalaxy(BagpipesModelGalaxy):
    """
    An extension of `bagpipes.models.model_galaxy`.

    This class allows a model spectrum to be generated, with one or more
    nebular emission lines excluded.

    Parameters
    ----------
    model_components : dict
        A dictionary containing information about the model you wish to
        generate.
    filt_list : list, optional
        A list of paths to filter curve files, which should contain a
        column of wavelengths in angstroms followed by a column of
        transmitted fraction values. Only required if photometric output
        is desired.
    spec_wavs : array, optional
        An array of wavelengths at which spectral fluxes should be
        returned. Only required if spectroscopic output is desired.
    spec_units : str, optional
        The units the output spectrum will be returned in. Default is
        "ergscma" for ergs per second per centimetre squared per
        angstrom, can also be set to "mujy" for microjanskys.
    phot_units : str, optional
        The units the output photometry will be returned in. Default is
        "ergscma" for ergs per second per centimetre squared per
        angstrom, can also be set to "mujy" for microjanskys.
    index_list : list, optional
        A list of dicts containing definitions for spectral indices.
    exact_line_phot : bool, optional
        Whether to compute exact emission-line placement corrections during
        photometric integration (added in Bagpipes 1.5.0), by default
        ``True``.
    """

    def __init__(
        self,
        model_components,
        filt_list=None,
        spec_wavs=None,
        spec_units="ergscma",
        phot_units="ergscma",
        index_list=None,
        exact_line_phot: bool = True,
    ):

        if (spec_wavs is not None) and (index_list is not None):
            raise ValueError("Cannot specify both spec_wavs and index_list.")

        if model_components["redshift"] > config.max_redshift:
            raise ValueError(
                "Bagpipes attempted to create a model with too "
                "high redshift. Please increase max_redshift in "
                "bagpipes/config.py before making this model."
            )

        self.spec_wavs = spec_wavs
        self.filt_list = filt_list
        self.spec_units = spec_units
        self.phot_units = phot_units
        self.index_list = index_list

        if self.index_list is not None:
            self.spec_wavs = self._get_index_spec_wavs(model_components)

        # Create a filter_set object to manage the filter curves.
        if filt_list is not None:
            self.filter_set = filters.filter_set(filt_list)

        # Calculate the optimal wavelength sampling for the model.
        self.wavelengths = self._get_wavelength_sampling()
        self._lyc_idx = int(np.searchsorted(self.wavelengths, 912.0))

        # Weights for trapezium-rule integrals over wavelength, so that
        # np.trapezoid(y, x=self.wavelengths) = self._trap_weights @ y
        dwavs = np.diff(self.wavelengths)
        self._trap_weights = np.zeros_like(self.wavelengths)
        self._trap_weights[:-1] += dwavs / 2.0
        self._trap_weights[1:] += dwavs / 2.0

        # Resample the filter curves onto wavelengths.
        if filt_list is not None:
            self.filter_set.resample_filter_curves(self.wavelengths)

        # Lazy-loaded filter_set for calculating rest-frame UVJ magnitudes.
        self._uvj_filter_set = None

        # Create relevant physical models.
        self.sfh = ExtendedSFH(model_components)
        self.stellar = stellar(self.wavelengths)
        self.igm = igm(self.wavelengths)
        self.nebular = False
        self.dust_atten = False
        self.agn_dust_atten = False
        self.dust_emission = False
        self.agn = False
        self._line_phot = None
        self._line_phot_uvj = None

        if "nebular" in model_components:
            if "velshift" not in model_components["nebular"]:
                model_components["nebular"]["velshift"] = 0.0

            self.nebular = nebular(
                self.wavelengths, model_components["nebular"]["velshift"]
            )

            if exact_line_phot and hasattr(self, "_setup_line_photometry"):
                self._setup_line_photometry(model_components["nebular"]["velshift"])

            if "metallicity" in model_components["nebular"]:
                self.neb_sfh = ExtendedSFH(model_components)

        if "dust" in model_components:
            self.dust_emission = dust_emission(self.wavelengths)
            self.dust_atten = dust_attenuation(
                self.wavelengths, model_components["dust"]
            )

        if "agn_dust" in model_components:
            self.agn_dust_atten = dust_attenuation(
                self.wavelengths, model_components["agn_dust"]
            )

        if "agn" in model_components:
            self.agn = agn(self.wavelengths)

        self.update(model_components)

    @property
    def uvj_filter_set(self) -> filters.filter_set:
        """
        The loaded and resampled UVJ filter curves.

        Returns
        -------
        filters.filter_set
            The bagpipes `filter_set` instance containing the UVJ curves.
        """
        if self._uvj_filter_set is None:
            uvj_filt_list = np.loadtxt(
                utils.install_dir + "/filters/UVJ.filt_list", dtype="str"
            )
            self._uvj_filter_set = filters.filter_set(uvj_filt_list)
            self._uvj_filter_set.resample_filter_curves(self.wavelengths)
        return self._uvj_filter_set

    @uvj_filter_set.setter
    def uvj_filter_set(self, value):  # numpydoc ignore=GL08
        self._uvj_filter_set = value

    def update(
        self,
        model_components: dict,
        cont_only: bool = False,
        rm_line: list[str] | None = None,
        fast_spec_only: bool = True,
    ):
        """
        Update the model outputs based on ``model_components``.

        Update the model outputs to reflect new parameter values in
        the model_components dictionary. Note that only the changing of
        numerical values is supported.

        Parameters
        ----------
        model_components : dict
            A dictionary containing information about the model to be
            generated.
        cont_only : bool, optional
            Generate only the continuum spectra, with no nebular emission
            at all. By default ``False``.
        rm_line : list[str] | None, optional
            The names of one or more lines to exclude from the model
            spectrum, based on the `Cloudy <https://www.nublado.org/>`__
            naming convention (see `here
            <https://bagpipes.readthedocs.io/en/latest/model_galaxies.html#getting-observables-line-fluxes>`__
            for more details). By default ``None``.
        fast_spec_only : bool, optional
            Only perform the operations necessary to generate a model
            spectrum (i.e. do not calculate derived quantities). By
            default ``True``.
        """

        self.model_comp = model_components
        self.sfh.update(model_components, fast_spec_only)
        if self.agn_dust_atten:
            self.agn_dust_atten.update(model_components["agn_dust"])

        # If the SFH is unphysical do not calculate the full spectrum
        if self.sfh.unphysical:
            if not fast_spec_only:
                warnings.warn(
                    "The requested model includes stars which formed "
                    "before the Big Bang, no spectrum generated.",
                    RuntimeWarning,
                )

            self.spectrum_full = np.zeros_like(self.wavelengths)

        else:
            if self.dust_atten:
                self.dust_atten.update(model_components["dust"])

            self._calculate_full_spectrum(
                model_components,
                cont_only=cont_only,
                rm_line=rm_line,
                fast_spec_only=fast_spec_only,
            )

        if self.spec_wavs is not None:
            self._calculate_spectrum(model_components)

        # Add any AGN component:
        if self.agn:
            self.agn.update(self.model_comp["agn"])
            agn_spec = self.agn.spectrum
            agn_spec *= self.igm.trans(self.model_comp["redshift"])

            if self.agn_dust_atten:
                agn_trans = np.exp(
                    (-_LOG10_OVER_25 * self.model_comp["agn_dust"]["Av"])
                    * self.agn_dust_atten.A_cont
                )
                agn_spec *= agn_trans

            self.spectrum_full += agn_spec / (1.0 + self.model_comp["redshift"])

            if self.spec_wavs is not None:
                zplus1 = self.model_comp["redshift"] + 1.0
                agn_interp = np.interp(
                    self.spec_wavs,
                    self.wavelengths * zplus1,
                    agn_spec / zplus1,
                    left=0,
                    right=0,
                )

                self.spectrum[:, 1] += agn_interp

        if not fast_spec_only:

            if self.filt_list is not None:
                # The photometry of an unphysical model without an AGN is
                # zero, so skip integrating over the filter curves.
                if self.sfh.unphysical and not self.agn:
                    self.photometry = np.squeeze(np.zeros(len(self.filt_list)))

                else:
                    self._calculate_photometry(model_components["redshift"])

            # UVJ magnitudes are calculated when first accessed.
            self._uvj = None

            # Deal with any spectral index calculations.
            if self.index_list is not None:
                self.index_names = [ind["name"] for ind in self.index_list]

                self.indices = np.zeros(len(self.index_list))
                for i in range(self.indices.shape[0]):
                    self.indices[i] = measure_index(
                        self.index_list[i], self.spectrum, model_components["redshift"]
                    )

    def _calculate_full_spectrum(
        self,
        model_comp: dict,
        cont_only: bool = False,
        rm_line: list[str] | str | None = None,
        fast_spec_only: bool = True,
    ):
        """
        Calculate a full model spectrum given a set of model components.

        This method combines the models for the various emission
        and absorption processes to generate the internal full galaxy
        spectrum held within the class. The `_calculate_photometry` and
        `_calculate_spectrum` methods generate observables using this
        internal full spectrum.

        Parameters
        ----------
        model_comp : dict
            A dictionary containing information about the model to be
            generated.
        cont_only : bool, optional
            Generate only the continuum spectra, with no nebular emission
            at all. By default ``False``.
        rm_line : list[str] | None, optional
            The names of one or more lines to exclude from the model
            spectrum, based on the `Cloudy <https://www.nublado.org/>`__
            naming convention (see `here
            <https://bagpipes.readthedocs.io/en/latest/model_galaxies.html#getting-observables-line-fluxes>`__
            for more details). By default ``None``.
        fast_spec_only : bool, optional
            Only perform the operations necessary to generate a model
            spectrum (i.e. do not calculate derived quantities). By
            default ``True``.
        """

        t_bc = model_comp.get("t_bc", 0.01)
        fesc = 0.0

        spectrum_bc, spectrum = self.stellar.spectrum(self.sfh.ceh.grid, t_bc)

        has_neb = bool(self.nebular) and not cont_only
        if has_neb:
            neb_comp_in = model_comp["nebular"]
            if "fesc" in neb_comp_in:
                fesc = neb_comp_in["fesc"]
                if not (0.0 <= fesc <= 1.0):
                    raise ValueError("fesc must be between 0 and 1.")

        # Only copy the unattenuated BC spectrum when fesc > 0
        spectrum_bc_f100 = np.copy(spectrum_bc) if fesc > 0.0 else None

        need_lines = (
            (not fast_spec_only)
            or (self.spec_wavs is not None)
            or (
                has_neb
                and (self._line_phot is not None or self._line_phot_uvj is not None)
            )
        )
        em_lines = np.zeros(config.line_wavs.shape) if need_lines else None

        if has_neb:
            grid = self.sfh.ceh.grid

            if "metallicity" in neb_comp_in:
                nebular_metallicity = neb_comp_in["metallicity"]
                neb_comp = {
                    k: v.copy() if isinstance(v, dict) else v
                    for k, v in model_comp.items()
                }
                for val in neb_comp.values():
                    if isinstance(val, dict):
                        val["metallicity"] = nebular_metallicity

                self.neb_sfh.update(neb_comp, fast_spec_only)
                grid = self.neb_sfh.ceh.grid

            logU = neb_comp_in["logU"]
            if need_lines:
                em_lines += self.nebular.line_fluxes(grid, t_bc, logU)
                # Line luminosities before attenuation (for exact line photometry)
                line_lum = np.copy(em_lines)

            if fesc < 1.0:
                spectrum_bc[: self._lyc_idx] *= fesc
            spectrum_bc += self.nebular.spectrum(grid, t_bc, logU)

        # Add attenuation due to stellar birth clouds and diffuse ISM.
        if self.dust_atten:
            dust_comp = model_comp["dust"]
            Av = dust_comp["Av"]
            Av_fact = -_LOG10_OVER_25 * Av
            trans = np.exp(Av_fact * self.dust_atten.A_cont)

            eta = 1.0
            bc_trans = trans
            if "eta" in dust_comp:
                eta = dust_comp["eta"]
                bc_Av_reduced = (eta - 1.0) * Av
                if self.dust_atten.type == "VW07":
                    bc_trans = trans * np.exp(
                        (eta - 1.0) * Av_fact * self.dust_atten.A_cont_bc
                    )
                else:
                    bc_trans = np.exp(eta * Av_fact * self.dust_atten.A_cont)

            # Attenuate emission line fluxes.
            if need_lines:
                if self.dust_atten.type == "VW07":
                    em_lines *= np.exp(
                        (-_LOG10_OVER_25 * bc_Av_reduced) * self.dust_atten.A_line_bc
                    )
                    em_lines *= np.exp(Av_fact * self.dust_atten.A_line_ism)
                else:
                    bc_Av = eta * Av
                    em_lines *= np.exp(
                        (-_LOG10_OVER_25 * bc_Av) * self.dust_atten.A_line
                    )

        if need_lines and fesc > 0.0:
            em_lines *= 1.0 - fesc

        # Add attenuation due to the diffuse ISM and dust emission.
        if self.dust_atten:
            dust_spectrum = spectrum * trans
            dust_spectrum_bc = spectrum_bc * bc_trans

            if fesc == 0.0:
                dust_flux = self._trap_weights @ (
                    (spectrum - dust_spectrum) + (spectrum_bc - dust_spectrum_bc)
                )
                spec_bc_atten = dust_spectrum_bc
            else:
                one_minus_fesc = 1.0 - fesc
                dust_flux = self._trap_weights @ (
                    (spectrum - dust_spectrum)
                    + (spectrum_bc - dust_spectrum_bc) * one_minus_fesc
                )
                spec_bc_atten = (
                    dust_spectrum_bc * one_minus_fesc + spectrum_bc_f100 * fesc
                )

            spectrum = dust_spectrum + spec_bc_atten
            if not fast_spec_only:
                self.spectrum_bc = spec_bc_atten

            qpah = dust_comp.get("qpah", 2.0)
            umin = dust_comp.get("umin", 1.0)
            gamma = dust_comp.get("gamma", 0.01)

            spectrum += dust_flux * self.dust_emission.spectrum(qpah, umin, gamma)

        else:
            if fesc == 0.0:
                spectrum += spectrum_bc
            else:
                spectrum += spectrum_bc * (1.0 - fesc) + spectrum_bc_f100 * fesc

        z = model_comp["redshift"]
        igm_trans = self.igm.trans(z)
        spectrum *= igm_trans

        if self.dust_atten and not fast_spec_only:
            self.spectrum_bc *= igm_trans

        # Attenuation of the emission lines as placed on the wavelength
        # grid (at their pixels) and at their exact wavelengths, for the
        # exact emission line photometry (see _setup_line_photometry).
        lps = ()
        if has_neb:
            lps = (
                (self._line_phot,)
                if fast_spec_only
                else (self._line_phot, self._line_phot_uvj)
            )
            for lp in lps:
                if lp is None:
                    continue

                pix_trans = igm_trans[lp["ind"]]
                if self.dust_atten:
                    pix_trans = pix_trans * bc_trans[lp["ind"]]

                lp["pix_lum"] = line_lum[lp["sel"]] * (1.0 - fesc) * pix_trans
                lp["exact_lum"] = em_lines[lp["sel"]] * lp["igm"].trans(z)

        if "dla" in model_comp:
            dla_comp = model_comp["dla"]
            if "redshift" in dla_comp:
                wavelengths_DLA_rest = (
                    self.wavelengths * (1.0 + z) / (1.0 + dla_comp["redshift"])
                )
            else:
                wavelengths_DLA_rest = self.wavelengths

            self.dla_trans = dla_trans(
                wavelengths_DLA_rest,
                N_HI=10 ** dla_comp["logN_HI"],
                T=dla_comp["T"],
                b_turb=dla_comp.get("b_turb", 0.0),
            )
            spectrum *= self.dla_trans
            if self.dust_atten and not fast_spec_only:
                self.spectrum_bc *= self.dla_trans

            if has_neb:
                for lp in lps:
                    if lp is None:
                        continue

                    lp["pix_lum"] = lp["pix_lum"] * self.dla_trans[lp["ind"]]
                    z_dla = dla_comp.get("redshift", z)
                    lines_DLA_rest = lp["wavs"] * (1.0 + z) / (1.0 + z_dla)
                    lp["exact_lum"] = lp["exact_lum"] * dla_trans(
                        lines_DLA_rest,
                        N_HI=10 ** dla_comp["logN_HI"],
                        T=dla_comp["T"],
                        b_turb=dla_comp.get("b_turb", 0.0),
                    )

        # Convert from luminosity to observed flux at redshift z.
        self.lum_flux = 1.0
        if z > 0.0:
            ldist_cm = (
                3.086
                * 10**24
                * np.interp(
                    z,
                    utils.z_array,
                    utils.ldist_at_z,
                    left=0,
                    right=0,
                )
            )
            self.lum_flux = 4 * np.pi * ldist_cm**2

        self._spec_conv = 3.826 * 10**33 / (self.lum_flux * (1.0 + z))
        spectrum *= self._spec_conv

        if self.dust_atten and not fast_spec_only:
            self.spectrum_bc *= self._spec_conv

        if need_lines:
            em_lines *= (3.826 * 10**33) / self.lum_flux
            if (not fast_spec_only) or (self.spec_wavs is not None):
                self.line_fluxes = dict(zip(config.line_names, em_lines))

        self.spectrum_full = spectrum

    def _calculate_spectrum(self, model_comp):
        """
        This method generates predictions for observed spectroscopy.

        It optionally applies a Gaussian velocity dispersion then
        resamples onto the specified set of observed wavelengths.
        It has been modified to use vacuum wavelengths before the final
        resampling stage.
        """

        # zplusone = model_comp["redshift"] + 1.0

        # if "veldisp" in model_comp:
        #     vres = 3 * 10**5 / config.R_spec / 2.0
        #     sigma_pix = model_comp["veldisp"] / vres
        #     k_size = 4 * int(sigma_pix + 1)
        #     x_kernel_pix = np.arange(-k_size, k_size + 1)

        #     kernel = np.exp(-(x_kernel_pix**2) / (2 * sigma_pix**2))
        #     kernel /= np.trapezoid(kernel)  # Explicitly normalise kernel

        #     spectrum = np.convolve(self.spectrum_full, kernel, mode="valid")
        #     redshifted_wavs = zplusone * self.wavelengths[k_size:-k_size]

        # else:
        #     spectrum = self.spectrum_full
        #     redshifted_wavs = zplusone * self.wavelengths

        # In ExtendedModelGalaxy._calculate_spectrum:
        zplusone = model_comp["redshift"] + 1.0

        # Determine kernel padding first (cache kernel keyed by veldisp)
        k_size = 0
        if "veldisp" in model_comp:
            veldisp = model_comp["veldisp"]
            if getattr(self, "_cached_veldisp", None) != veldisp:
                vres = 3e5 / config.R_spec / 2.0
                sigma_pix = veldisp / vres
                k_size = 4 * int(sigma_pix + 1)
                x_k = np.arange(-k_size, k_size + 1)
                kernel = np.exp(-(x_k**2) / (2.0 * sigma_pix**2))
                kernel /= np.trapezoid(kernel)
                self._cached_veldisp = veldisp
                self._cached_veldisp_kernel = (k_size, kernel)
            k_size, kernel = self._cached_veldisp_kernel

        # Slice to only the rest-frame region needed for self.spec_wavs (+ margin)
        rest_lo = self.spec_wavs[0] / zplusone
        rest_hi = self.spec_wavs[-1] / zplusone
        i0 = max(0, int(np.searchsorted(self.wavelengths, rest_lo)) - k_size - 4)
        i1 = min(
            self.wavelengths.size,
            int(np.searchsorted(self.wavelengths, rest_hi)) + k_size + 5,
        )

        wav_sub = self.wavelengths[i0:i1]
        spec_sub = self.spectrum_full[i0:i1]

        if k_size > 0:
            spectrum = np.convolve(spec_sub, kernel, mode="valid")
            redshifted_wavs = zplusone * wav_sub[k_size:-k_size]
        else:
            spectrum = spec_sub
            redshifted_wavs = zplusone * wav_sub

        if "R_curve" in model_comp:
            oversample = 4  # Number of samples per FWHM at resolution R
            new_wavs = self._get_R_curve_wav_sampling(oversample=oversample)

            spectrum = interp_conserve_flux(new_wavs, redshifted_wavs, spectrum)
            redshifted_wavs = new_wavs

            sigma_pix = oversample / 2.35  # sigma width of kernel in pixels
            k_size = 4 * int(sigma_pix + 1)
            x_kernel_pix = np.arange(-k_size, k_size + 1)

            kernel = np.exp(-(x_kernel_pix**2) / (2 * sigma_pix**2))
            kernel /= np.trapezoid(kernel)  # Explicitly normalise kernel

            # Disperse non-uniformly sampled spectrum
            spectrum = np.convolve(spectrum, kernel, mode="valid")
            redshifted_wavs = redshifted_wavs[k_size:-k_size]

        # Added by PJW
        vac_redshifted_wavs = air_to_vac(redshifted_wavs)

        fluxes = interp_conserve_flux(self.spec_wavs, vac_redshifted_wavs, spectrum)

        if self.spec_units == "mujy":
            fluxes /= 10**-29 * 2.9979 * 10**18 / self.spec_wavs**2

        self.spectrum = np.c_[self.spec_wavs, fluxes]


def air_to_vac(wavelength: ArrayLike) -> ArrayLike:
    """
    Convert air to vacuum wavelengths.

    Implements the air to vacuum wavelength conversion described in eqn 65 of
    Griesen 2006.

    TODO: check against most recent specutils conversions.

    Parameters
    ----------
    wavelength : ArrayLike
        The wavelengths in Angstroms.
    """

    wav = np.array(wavelength, copy=True)

    # Only convert above 2000A
    mask = wav > 2e3
    wav_opt = wav[mask]
    sigma2 = (1e4 / wav_opt) ** 2
    refr = 1.0 + 1e-6 * (287.6155 + 1.62887 * sigma2 + 0.01360 * sigma2**2)
    wav[mask] = wav_opt * refr

    return wav


class BagpipesSpecGenerator(object):
    """
    Class for generating spectra using bagpipes model galaxies.

    Parameters
    ----------
    fit_instructions : dict
        A dictionary containing information about the model to be
        generated.
    veldisp : float, optional
        The velocity dispersion of the model galaxy in km/s. By default
        ``veldisp=500``.
    spec_wavs : np.ndarray[float] | None, optional
        The wavelengths onto which the spectrum will be resampled (in
        Angstroms), by default ``np.arange(1e4, 2.3e4, 22.5)``.
    **model_kwargs : dict, optional
        Any additional keyword arguments to pass to
        `~bagpipes_extended.sed.specgen.ExtendedModelGalaxy`.
    """

    def __init__(
        self,
        fit_instructions: dict,
        veldisp: float | None = None,
        spec_wavs: np.ndarray[float] | None = None,
        **model_kwargs,
    ):

        self.fit_instructions = deepcopy(fit_instructions)
        self.model_components = deepcopy(fit_instructions)
        if veldisp is not None:
            self.model_components["veldisp"] = veldisp

        self._process_fit_instructions()

        self._top_level_params: list[tuple[int, str]] = []
        self._sub_params: list[tuple[int, str, str]] = []
        self._dirichlet_comp: str | None = None
        self._dirichlet_indices: list[int] = []

        for i, p in enumerate(self.params):
            if ":" not in p:
                self._top_level_params.append((i, p))
            else:
                comp, key = p.split(":", 1)
                if "dirichlet" in key:
                    self._dirichlet_comp = comp
                    self._dirichlet_indices.append(i)
                else:
                    self._sub_params.append((i, comp, key))

        self._mirror_pairs = [
            (k.split(":", 1), v.split(":", 1)) for k, v in self.mirror_pars.items()
        ]
        if self._dirichlet_comp is not None:
            self._dirichlet_r = np.empty(len(self._dirichlet_indices), dtype=float)

        self.spec_wavs = spec_wavs
        self.model_kwargs = model_kwargs

        self.model_gal = None
        self._phot_out: np.ndarray | None = None

    def _process_fit_instructions(self) -> None:
        """
        Load the fit instructions and populate the class attributes.

        Originally from `bagpipes.fitting.fitted_model`.
        """
        all_keys = []  # All keys in fit_instructions and subs
        all_vals = []  # All vals in fit_instructions and subs

        self.params = []  # Parameters to be fitted
        self.limits = []  # Limits for fitted parameter values
        self.pdfs = []  # Probability densities within lims
        self.hyper_params = []  # Hyperparameters of prior distributions
        self.mirror_pars = {}  # Params which mirror a fitted param

        # Flatten the input fit_instructions dictionary.
        for key, val in self.fit_instructions.items():
            if not isinstance(val, dict):
                all_keys.append(key)
                all_vals.append(val)
            else:
                for sub_key, sub_val in val.items():
                    all_keys.append(f"{key}:{sub_key}")
                    all_vals.append(sub_val)

        # Sort the resulting lists alphabetically by parameter name.
        indices = np.argsort(all_keys)
        all_vals = [all_vals[i] for i in indices]
        all_keys.sort()

        # Find parameters to be fitted and extract their priors.
        for i in range(len(all_vals)):
            # R_curve cannot be fitted and is either unset or must be a 2D numpy array
            if all_keys[i] != "R_curve":
                if isinstance(all_vals[i], tuple):
                    self.params.append(all_keys[i])
                    self.limits.append(all_vals[i])  # Limits on prior.

                    # Prior probability densities between these limits.
                    prior_key = all_keys[i] + "_prior"
                    if prior_key in all_keys:
                        self.pdfs.append(all_vals[all_keys.index(prior_key)])
                    else:
                        self.pdfs.append("uniform")

                    # Any hyper-parameters of these prior distributions.
                    self.hyper_params.append({})
                    prefix = prior_key + "_"
                    for j in range(len(all_keys)):
                        if all_keys[j].startswith(prefix):
                            hyp_key = all_keys[j][len(prefix) :]
                            self.hyper_params[-1][hyp_key] = all_vals[j]

                # Find any parameters which mirror the value of a fit param.
                if all_vals[i] in all_keys:
                    self.mirror_pars[all_keys[i]] = all_vals[i]

                if all_vals[i] == "dirichlet":
                    n = all_vals[all_keys.index(all_keys[i][:-6])]
                    comp = all_keys[i].split(":")[0]
                    for k in range(1, n):
                        self.params.append(f"{comp}:dirichletr{k}")
                        self.pdfs.append("uniform")
                        self.limits.append((0.0, 1.0))
                        self.hyper_params.append({})

        # Find the dimensionality of the fit
        self.ndim = len(self.params)

    def update_model_components(self, param: ArrayLike, in_place: bool = False) -> dict:
        """
        Update a model object with the current parameters.

        Parameters
        ----------
        param : array_like
            The array of parameters to be updated.
        in_place : bool
            Whether the components should be updated in place or if a new
            object should be created. If ``True`` ``self.model_components``
            will be modified, else a new dict will be returned (the default
            behaviour).

        Returns
        -------
        dict
            The updated components for a model galaxy.
        """
        comps = (
            self.model_components
            if in_place
            else {
                k: v.copy() if isinstance(v, dict) else v
                for k, v in self.model_components.items()
            }
        )

        for i, key in self._top_level_params:
            comps[key] = param[i]

        for i, comp, key in self._sub_params:
            comps[comp][key] = param[i]

        for (dst_c, dst_k), (src_c, src_k) in self._mirror_pairs:
            comps[dst_c][dst_k] = comps[src_c][src_k]

        if self._dirichlet_comp is not None:
            comp_dict = comps[self._dirichlet_comp]
            for j, idx in enumerate(self._dirichlet_indices):
                self._dirichlet_r[j] = param[idx]
            comp_dict["r"] = self._dirichlet_r
            comp_dict["tx"] = dirichlet(self._dirichlet_r, comp_dict["alpha"])

        return comps

    def sample_spec(
        self,
        param_vector: ArrayLike,
        cont_only: bool = False,
        rm_line: list[str] | str | None = None,
        return_line_fluxes: bool = False,
        fast_spec_only: bool = True,
    ) -> ArrayLike:
        """
        Regenerate a model spectrum from a sampled parameter vector.

        Parameters
        ----------
        param_vector : ArrayLike
            The array of parameters to be updated.
        cont_only : bool, optional
            If ``True``, the model spectrum will be generated without any
            nebular emission. By default ``False``.
        rm_line : list[str] | None, optional
            The names of one or more lines to exclude from the model
            spectrum, based on the `Cloudy <https://www.nublado.org/>`__
            naming convention (see `here
            <https://bagpipes.readthedocs.io/en/latest/model_galaxies.html\
#getting-observables-line-fluxes>`__
            for more details). By default ``None``.
        return_line_fluxes : bool, optional
            If ``True``, return the total line flux for all lines named in
            `~bagpipes.config.line_names`. By default ``False``.
        fast_spec_only : bool, optional
            Only perform the operations necessary to generate a model
            spectrum (i.e. do not calculate derived quantities). By
            default ``True``.

        Returns
        -------
        ArrayLike
            A 2D array, containing the wavelengths and corresponding
            fluxes of the modelled galaxy spectrum.
        """

        new_comps = self.update_model_components(param_vector)

        if self.model_gal is None:
            self.model_gal = ExtendedModelGalaxy(
                new_comps, spec_wavs=self.spec_wavs, **self.model_kwargs
            )

        self.model_gal.update(
            new_comps,
            cont_only=cont_only,
            rm_line=rm_line,
            fast_spec_only=fast_spec_only,
        )

        if return_line_fluxes:
            return self.model_gal.spectrum[:, 1], self.model_gal.line_fluxes
        else:
            return self.model_gal.spectrum.T

    def sample_phot(
        self,
        param_vector: ArrayLike,
        return_sfh_unphysical: bool = True,
        fast_spec_only: bool = True,
        out: np.ndarray | None = None,
    ) -> np.ndarray:
        """
        Regenerate a model spectrum from a sampled parameter vector.

        Parameters
        ----------
        param_vector : ArrayLike
            The array of parameters to be updated.
        return_sfh_unphysical : bool, optional
            Return whether the model SFH is unphysical, by default
            ``True``.
        fast_spec_only : bool, optional
            Only perform the operations necessary to generate a model
            spectrum (i.e. do not calculate derived quantities). By
            default ``True``.
        out : ndarray of float, optional
            If not ``None``, the output spectrum will be placed in this
            array.

        Returns
        -------
        ArrayLike
            A 1D array, containing the photometric fluxes of the modelled
            galaxy spectrum, and (optionally) a flag for whether the SFH
            is unphysical.
        """

        new_comps = self.update_model_components(param_vector, in_place=True)

        if self.model_gal is None:
            self.model_gal = ExtendedModelGalaxy(
                new_comps, spec_wavs=self.spec_wavs, **self.model_kwargs
            )
        else:
            self.model_gal.update(new_comps, fast_spec_only=fast_spec_only)

        if fast_spec_only:
            if self.model_gal.sfh.unphysical and not self.model_gal.agn:
                self.model_gal.photometry = np.zeros(len(self.model_gal.filt_list))
            else:
                self.model_gal._calculate_photometry(new_comps["redshift"])

        phot = self.model_gal.photometry
        if return_sfh_unphysical:
            target = out if out is not None else np.empty(phot.size + 1, dtype=float)
            target[:-1] = phot
            target[-1] = float(self.model_gal.sfh.unphysical)
            return target

        if out is not None:
            out[:] = phot
            return out
        return np.array(phot, copy=True)
