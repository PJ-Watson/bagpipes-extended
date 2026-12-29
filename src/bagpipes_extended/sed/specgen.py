"""
Functions and classes for fast generation of bagpipes model spectra.
"""

import warnings
from collections.abc import Mapping, Sequence
from copy import deepcopy
from functools import partial
from types import SimpleNamespace

import bagpipes
import numpy as np
from bagpipes import config, filters, utils
from bagpipes.fitting.prior import dirichlet
from bagpipes.input.spectral_indices import measure_index
from bagpipes.models import chemical_enrichment_history
from bagpipes.models import model_galaxy as BagpipesModelGalaxy
from bagpipes.models import star_formation_history as BagpipesSFH
from bagpipes.models.agn_model import agn
from bagpipes.models.dla_model import dla_trans
from bagpipes.models.dust_attenuation_model import dust_attenuation
from bagpipes.models.dust_emission_model import dust_emission
from bagpipes.models.igm_model import igm
from bagpipes.models.nebular_model import nebular
from bagpipes.models.stellar_model import stellar
from numpy.polynomial.chebyshev import chebval

# Grizli is much faster, but shouldn't be a required dependency
try:
    from grizli.utils_numba.interp import interp_conserve_c as interp_conserve_flux
except Exception:
    from spectres import spectres

    interp_conserve_flux = partial(spectres, fill=0.0)

from numpy.typing import ArrayLike, DTypeLike, NDArray

from bagpipes_extended.sed import _process_fit_instructions

__all__ = ["ExtendedSFH", "ExtendedModelGalaxy", "air_to_vac", "BagpipesSpecGenerator"]

_LOG10_OVER_25 = np.log(10.0) / 2.5


def _resolve_line_indices(lines: list[str] | str | None) -> list[int]:
    """
    Validate and convert line names to indices in `config.line_names`.

    Parameters
    ----------
    lines : list of str, str, or None
        One or more emission line names following the Cloudy naming
        convention used in `bagpipes.config.line_names`.

    Returns
    -------
    list of int
        Deduplicated indices into `bagpipes.config.line_names` and
        `bagpipes.config.line_wavs`, preserving input order.

    Raises
    ------
    ValueError
        If any requested line name is not present in
        `bagpipes.config.line_names`.
    """
    if lines is None:
        return []

    names = [lines] if isinstance(lines, str) else [str(name) for name in lines]
    if not names:
        return []

    line_to_idx = {str(name): i for i, name in enumerate(config.line_names)}
    unknown = [name for name in names if name not in line_to_idx]
    if unknown:
        raise ValueError(
            f"Unknown emission line name(s): {unknown}. "
            "See bagpipes.config.line_names for valid names."
        )

    return list(dict.fromkeys(line_to_idx[name] for name in names))


def _get_veldisp_kernel(veldisp: float) -> tuple[int, NDArray[np.float64]]:
    """
    Build the normalised Gaussian velocity-dispersion convolution kernel.

    Parameters
    ----------
    veldisp : float
        Velocity dispersion in km/s. When ``veldisp == 0``, an identity
        delta kernel ``(0, np.array([1.0]))`` is returned (no broadening).

    Returns
    -------
    k_size : int
        Half-width of the convolution kernel in pixels.
    kernel : ndarray of float64, shape (2 * k_size + 1,)
        Trapezoid-normalised Gaussian kernel (or ``[1.0]`` when
        ``veldisp == 0`` or underflows).

    Raises
    ------
    ValueError
        If ``veldisp`` is negative.
    """
    if veldisp < 0.0:
        raise ValueError(f"`veldisp` must be non-negative, got {veldisp}.")
    if veldisp == 0.0:
        return 0, np.array([1.0], dtype=np.float64)

    vres = 3e5 / config.R_spec / 2.0
    sigma_pix = veldisp / vres
    if sigma_pix**2 == 0.0:
        return 0, np.array([1.0], dtype=np.float64)
    k_size = 4 * int(sigma_pix + 1)
    x_k = np.arange(-k_size, k_size + 1)
    kernel = np.exp(-(x_k**2) / (2.0 * sigma_pix**2))
    kernel /= np.trapezoid(kernel)
    return k_size, kernel


def _get_r_curve_kernel(oversample: int = 4) -> tuple[int, NDArray[np.float64]]:
    """
    Build the normalised Gaussian kernel for variable ``R_curve``.

    Parameters
    ----------
    oversample : int, optional
        Number of spectral samples per FWHM at resolution ``R``. By
        default ``4``.

    Returns
    -------
    k_size : int
        Half-width of the convolution kernel in pixels.
    kernel : ndarray of float64, shape (2 * k_size + 1,)
        Trapezoid-normalised Gaussian kernel.
    """
    sigma_pix = oversample / 2.35
    k_size = 4 * int(sigma_pix + 1)
    x_k = np.arange(-k_size, k_size + 1)
    kernel = np.exp(-(x_k**2) / (2.0 * sigma_pix**2))
    kernel /= np.trapezoid(kernel)
    return k_size, kernel


def _get_r_curve_wav_sampling(
    spec_wavs: NDArray[np.floating],
    model_comp: Mapping,
    oversample: int = 4,
) -> NDArray[np.float64]:
    """
    Compute the oversampled wavelength grid for variable ``R_curve``.

    Matches `bagpipes.models.model_galaxy._get_R_curve_wav_sampling`.

    Parameters
    ----------
    spec_wavs : ndarray of float, shape (n_wavs,)
        Target observed-frame wavelength grid in Angstroms.
    model_comp : Mapping
        Model components dictionary containing ``"R_curve"`` and optional
        scalar Chebyshev perturbation terms ``"resolution_p0"``, etc.
    oversample : int, optional
        Number of spectral samples per FWHM at resolution ``R``. By
        default ``4``.

    Returns
    -------
    ndarray of float64
        Non-uniform observed-frame wavelength grid spanning
        ``[0.95 * spec_wavs[0], 1.05 * spec_wavs[-1]]``.
    """
    r_curve = np.copy(model_comp["R_curve"])
    if "resolution_p0" in model_comp and not isinstance(
        model_comp["resolution_p0"], tuple
    ):
        x = r_curve[:, 0]
        x = 2.0 * (x - (x[0] + (x[-1] - x[0]) / 2.0)) / (x[-1] - x[0])
        coefs = []
        while f"resolution_p{len(coefs)}" in model_comp:
            val = model_comp[f"resolution_p{len(coefs)}"]
            if isinstance(val, tuple):
                break
            coefs.append(val)
        if coefs:
            r_curve[:, 1] *= chebval(x, coefs)

    wavs = [0.95 * float(spec_wavs[0])]
    hi = 1.05 * float(spec_wavs[-1])
    while wavs[-1] < hi:
        r_val = np.interp(wavs[-1], r_curve[:, 0], r_curve[:, 1])
        wavs.append(wavs[-1] + wavs[-1] / r_val / oversample)

    return np.array(wavs, dtype=np.float64)


def _compute_wavelength_sampling(
    spec_wavs: NDArray[np.floating] | None,
    filt_list: ArrayLike | None = None,
) -> NDArray[np.float64]:
    """
    Compute the internal rest-frame wavelength grid matching `bagpipes`.

    Delegates directly to
    `bagpipes.models.model_galaxy._get_wavelength_sampling` without
    instantiating stellar or nebular grids.

    Parameters
    ----------
    spec_wavs : ndarray of float or None
        Target observed-frame wavelength grid in Angstroms.
    filt_list : array_like of str or None, optional
        Optional filter curve paths if photometry is also configured. By
        default ``None``.

    Returns
    -------
    ndarray of float64
        Rest-frame model wavelength grid in Angstroms.
    """
    proxy = SimpleNamespace(spec_wavs=spec_wavs, filt_list=filt_list)
    if filt_list is not None:
        proxy.filter_set = filters.filter_set(filt_list)
    return BagpipesModelGalaxy._get_wavelength_sampling(proxy)


def _disperse_rest_spectrum(
    wavelengths: NDArray[np.floating],
    spectrum_full: NDArray[np.floating],
    spec_wavs: NDArray[np.floating],
    redshift: float,
    spec_units: str = "ergscma",
    veldisp_kernel: tuple[int, NDArray[np.float64]] | None = None,
    r_curve_wavs: NDArray[np.float64] | None = None,
    r_curve_kernel: tuple[int, NDArray[np.float64]] | None = None,
    vac_r_curve_wavs: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """
    Disperse a rest-frame spectrum.

    Also redshifts, converts to vacuum wavelengths, and resamples the
    spectrum.

    Parameters
    ----------
    wavelengths : ndarray of float, shape (n_rest,)
        Internal rest-frame wavelength grid in Angstroms.
    spectrum_full : ndarray of float, shape (n_rest,)
        Observed-frame flux density sampled on ``(1 + z) * wavelengths``.
    spec_wavs : ndarray of float, shape (n_obs,)
        Target observed-frame vacuum wavelength grid in Angstroms.
    redshift : float
        Model redshift.
    spec_units : str, optional
        Output flux units (``"ergscma"`` or ``"mujy"``). By default
        ``"ergscma"``.
    veldisp_kernel : tuple of (int, ndarray), optional
        Precomputed ``(k_size, kernel)`` from `_get_veldisp_kernel`. By
        default ``None``.
    r_curve_wavs : ndarray of float, optional
        Precomputed oversampled wavelength grid from
        `_get_r_curve_wav_sampling`. By default ``None``.
    r_curve_kernel : tuple of (int, ndarray), optional
        Precomputed ``(k_size, kernel)`` from `_get_r_curve_kernel`.
        Required when ``r_curve_wavs`` is provided. By default ``None``.
    vac_r_curve_wavs : ndarray of float, optional
        Precomputed vacuum wavelengths corresponding to the trimmed
        ``r_curve_wavs[rc_k:-rc_k]`` grid. By default ``None``.

    Returns
    -------
    ndarray of float64, shape (n_obs,)
        Resampled observed-frame flux density in ``spec_units``.
    """
    zplusone = redshift + 1.0
    k_size = veldisp_kernel[0] if veldisp_kernel is not None else 0

    obs_lo = r_curve_wavs[0] if r_curve_wavs is not None else spec_wavs[0]
    obs_hi = r_curve_wavs[-1] if r_curve_wavs is not None else spec_wavs[-1]
    rest_lo = obs_lo / zplusone
    rest_hi = obs_hi / zplusone
    i0 = max(0, int(np.searchsorted(wavelengths, rest_lo)) - k_size - 4)
    i1 = min(
        wavelengths.size,
        int(np.searchsorted(wavelengths, rest_hi)) + k_size + 5,
    )

    if i1 - i0 <= 2 * k_size:
        return np.zeros(spec_wavs.shape, dtype=np.float64)

    wav_sub = wavelengths[i0:i1]
    spec_sub = spectrum_full[i0:i1]

    if k_size > 0:
        spectrum = np.convolve(spec_sub, veldisp_kernel[1], mode="valid")
        redshifted_wavs = zplusone * wav_sub[k_size:-k_size]
    else:
        spectrum = spec_sub
        redshifted_wavs = zplusone * wav_sub

    if r_curve_wavs is not None:
        if r_curve_kernel is None:
            r_curve_kernel = _get_r_curve_kernel(4)
        rc_k, rc_kernel = r_curve_kernel
        spectrum = interp_conserve_flux(r_curve_wavs, redshifted_wavs, spectrum)
        spectrum = np.convolve(spectrum, rc_kernel, mode="valid")
        if vac_r_curve_wavs is not None:
            vac_redshifted_wavs = vac_r_curve_wavs
        else:
            vac_redshifted_wavs = air_to_vac(r_curve_wavs[rc_k:-rc_k])
    else:
        vac_redshifted_wavs = air_to_vac(redshifted_wavs)

    fluxes = np.asarray(
        interp_conserve_flux(spec_wavs, vac_redshifted_wavs, spectrum),
        dtype=np.float64,
    )

    if spec_units == "mujy":
        fluxes /= 10**-29 * 2.9979 * 10**18 / spec_wavs**2

    return fluxes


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
        self.exact_line_phot: bool = bool(exact_line_phot)
        self._uvj = None
        self._line_phot = None
        self._line_phot_uvj = None
        self._use_exact_line_phot: bool = False
        self._use_exact_line_phot_uvj: bool = False

        if "nebular" in model_components:
            if "velshift" not in model_components["nebular"]:
                model_components["nebular"]["velshift"] = 0.0

            self.nebular = nebular(
                self.wavelengths, model_components["nebular"]["velshift"]
            )

            if exact_line_phot:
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
        rm_line: list[str] | str | None = None,
        fast_spec_only: bool = True,
        compute_lines: bool = False,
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
        rm_line : list of str, str, or None, optional
            The names of one or more lines to exclude from the model
            spectrum, based on the `Cloudy <https://www.nublado.org/>`__
            naming convention (see `here
            <https://bagpipes.readthedocs.io/en/latest/model_galaxies.html\
            #getting-observables-line-fluxes>`__
            for more details). By default ``None``.
        fast_spec_only : bool, optional
            Only perform the operations necessary to generate a model
            spectrum (i.e. do not calculate derived quantities). By
            default ``True``.
        compute_lines : bool, optional
            If ``True``, always evaluate integrated emission-line fluxes
            and store them on ``self._em_lines``. By default ``False``.
        """

        self._uvj = None
        self._use_exact_line_phot = False
        self._use_exact_line_phot_uvj = False
        self._em_lines: NDArray[np.float64] | None = None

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
                compute_lines=compute_lines,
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
        compute_lines: bool = False,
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
            <https://bagpipes.readthedocs.io/en/latest/model_galaxies.html\
            #getting-observables-line-fluxes>`__
            for more details). By default ``None``.
        fast_spec_only : bool, optional
            Only perform the operations necessary to generate a model
            spectrum (i.e. do not calculate derived quantities). By
            default ``True``.
        compute_lines : bool, optional
            If ``True``, always evaluate integrated emission-line fluxes
            and store them on ``self._em_lines``. By default ``False``.
        """

        rm_line_idxs = _resolve_line_indices(rm_line)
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
            or compute_lines
            or (self.spec_wavs is not None)
            or (has_neb and bool(rm_line_idxs))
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

            if rm_line_idxs:
                velshift_fac = 1.0 + (self.nebular.velshift / (3 * 10**5))
                n_wavs = self.wavelengths.shape[0]
                for rm_idx in rm_line_idxs:
                    line_wav_shift = config.line_wavs[rm_idx] * velshift_fac
                    ind = int(np.abs(self.wavelengths - line_wav_shift).argmin())
                    if 0 < ind < n_wavs - 1:
                        width = (
                            self.wavelengths[ind + 1] - self.wavelengths[ind - 1]
                        ) / 2.0
                        spectrum_bc[ind] -= line_lum[rm_idx] / width
                    line_lum[rm_idx] = 0.0
                    em_lines[rm_idx] = 0.0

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
        if has_neb and self.exact_line_phot:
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

            self._use_exact_line_phot = self._line_phot is not None
            self._use_exact_line_phot_uvj = (not fast_spec_only) and (
                self._line_phot_uvj is not None
            )
        else:
            for lp in (self._line_phot, self._line_phot_uvj):
                if lp is None:
                    continue
                lp["pix_lum"] = np.zeros(lp["wavs"].shape, dtype=float)
                lp["exact_lum"] = np.zeros(lp["wavs"].shape, dtype=float)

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

            if has_neb and self.exact_line_phot:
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
            self._em_lines = em_lines
            if (not fast_spec_only) or (self.spec_wavs is not None):
                self.line_fluxes = dict(zip(config.line_names, em_lines))

        self.spectrum_full = spectrum

    def _calculate_photometry(self, redshift: float, uvj: bool = False):
        """
        Calculate predicted observed photometry or rest-frame UVJ fluxes.

        Applies exact emission-line placement corrections only when they
        were populated for the current model state (i.e. nebular emission
        is enabled, ``cont_only=False``, and ``exact_line_phot=True``).
        Otherwise falls back to direct filter integration on
        ``self.spectrum_full``.

        Parameters
        ----------
        redshift : float
            Redshift at which to integrate the filter curves.
        uvj : bool, optional
            If ``True``, return rest-frame UVJ fluxes instead of updating
            ``self.photometry``. By default ``False``.

        Returns
        -------
        ndarray of float or None
            Rest-frame UVJ fluxes when ``uvj=True``, otherwise ``None``
            (stores the result in ``self.photometry``).
        """
        unit_conv = "cgs_to_mujy" if (self.phot_units == "mujy" or uvj) else None

        if uvj:
            if self._use_exact_line_phot_uvj and self._line_phot_uvj is not None:
                phot = self._line_photometry(self._line_phot_uvj, redshift)
                phot /= 10**-29 * 2.9979 * 10**18 / self.uvj_filter_set.eff_wavs**2
            else:
                phot = self.uvj_filter_set.get_photometry(
                    self.spectrum_full, redshift, unit_conv=unit_conv
                )
            return phot

        if self._use_exact_line_phot and self._line_phot is not None:
            phot = self._line_photometry(self._line_phot, redshift)
            if unit_conv == "cgs_to_mujy":
                phot /= 10**-29 * 2.9979 * 10**18 / self.filter_set.eff_wavs**2
        else:
            phot = self.filter_set.get_photometry(
                self.spectrum_full, redshift, unit_conv=unit_conv
            )

        self.photometry = phot

    def _calculate_spectrum(self, model_comp):
        """
        This method generates predictions for observed spectroscopy.

        It optionally applies a Gaussian velocity dispersion then
        resamples onto the specified set of observed wavelengths.
        It has been modified to use vacuum wavelengths before the final
        resampling stage.
        """
        veldisp_kernel = None
        veldisp = model_comp.get("veldisp")
        if veldisp is not None:
            if veldisp < 0.0:
                raise ValueError(f"`veldisp` must be non-negative, got {veldisp}.")
            if veldisp > 0.0:
                if getattr(self, "_cached_veldisp", None) != veldisp:
                    self._cached_veldisp = veldisp
                    self._cached_veldisp_kernel = _get_veldisp_kernel(veldisp)
                veldisp_kernel = self._cached_veldisp_kernel

        r_curve_wavs = None
        r_curve_kernel = None
        if "R_curve" in model_comp:
            oversample = 4
            r_curve_wavs = self._get_R_curve_wav_sampling(oversample=oversample)
            r_curve_kernel = _get_r_curve_kernel(oversample=oversample)

        fluxes = _disperse_rest_spectrum(
            wavelengths=self.wavelengths,
            spectrum_full=self.spectrum_full,
            spec_wavs=self.spec_wavs,
            redshift=model_comp["redshift"],
            spec_units=self.spec_units,
            veldisp_kernel=veldisp_kernel,
            r_curve_wavs=r_curve_wavs,
            r_curve_kernel=r_curve_kernel,
        )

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
        self._wavelengths: NDArray[np.float64] | None = None
        self._igm: igm | None = None

    def _process_fit_instructions(self) -> None:
        """
        Load the fit instructions and populate the class attributes.

        Delegates parsing to
        `bagpipes_extended.sed._process_fit_instructions`.
        """
        (
            self.params,
            self.limits,
            self.pdfs,
            self.hyper_params,
            self.mirror_pars,
        ) = _process_fit_instructions(self.fit_instructions)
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

    def gen_emline_spectra(
        self,
        line_fluxes: (
            NDArray[np.floating] | Mapping[str, float] | Sequence[Mapping[str, float]]
        ),
        redshifts: float | ArrayLike,
        lines: list[str] | str | None = None,
        veldisp: float | None = None,
        velshift: float | None = None,
        apply_igm: bool = False,
        dtype: DTypeLike = np.float64,
    ) -> NDArray[np.floating]:
        """
        Synthesise emission-line-only spectra on ``self.spec_wavs``.

        Reuses the same line placement, velocity dispersion, ``R_curve``
        broadening, air-to-vacuum conversion, flux-conserving resampling,
        and unit conversion as `ExtendedModelGalaxy._calculate_spectrum`,
        without instantiating stellar or Cloudy nebular grids.

        Parameters
        ----------
        line_fluxes : ndarray or Mapping or Sequence of Mapping
            Integrated emission-line fluxes in erg/s/cm^2. Accepts a 1D
            array of shape ``(n_lines,)`` or a single mapping keyed by
            `bagpipes.config.line_names` for one model, or a 2D array of
            shape ``(n_models, n_lines)`` or sequence of mappings for
            multiple models.
        redshifts : float or array_like of float, shape (n_models,)
            Model redshift(s). A scalar redshift is broadcast across all
            models.
        lines : list of str, str, or None, optional
            Emission line name(s) from `bagpipes.config.line_names` to
            include. If ``None`` (default), all lines are included. An
            empty list returns zero-filled spectra.
        veldisp : float or None, optional
            Velocity dispersion in km/s. If ``None`` (default), uses any
            scalar ``"veldisp"`` configured in ``self.model_components``.
        velshift : float or None, optional
            Nebular velocity shift in km/s. If ``None`` (default), uses
            any scalar ``"velshift"`` configured in
            ``self.model_components["nebular"]``, falling back to ``0.0``.
        apply_igm : bool, optional
            If ``True``, apply IGM transmission at each line's rest-frame
            wavelength grid pixel (matching `sample_spec`). By default
            ``False``.
        dtype : dtype_like, optional
            Output NumPy floating dtype. By default ``np.float64``.

        Returns
        -------
        ndarray of float
            Synthesised emission-line-only spectra with shape
            ``(n_wavs,)`` for a single-model input or
            ``(n_models, n_wavs)`` for a batch input.

        Raises
        ------
        ValueError
            If ``self.spec_wavs`` is ``None``, if any line name is
            unknown, or if ``line_fluxes`` or ``redshifts`` has an
            incompatible shape.
        """
        if self.spec_wavs is None:
            raise ValueError(
                "`spec_wavs` must be set on `BagpipesSpecGenerator` to "
                "generate emission-line spectra."
            )

        spec_wavs = np.asarray(self.spec_wavs, dtype=np.float64)
        n_all_lines = len(config.line_names)

        if lines is None:
            emline_idxs = list(range(n_all_lines))
        else:
            emline_idxs = _resolve_line_indices(lines)

        selected_names = [str(config.line_names[idx]) for idx in emline_idxs]

        # Normalise line_fluxes to 2D (n_models, n_selected)
        if isinstance(line_fluxes, Mapping):
            is_single = True
            selected_fluxes = np.array(
                [[float(line_fluxes.get(name, 0.0)) for name in selected_names]],
                dtype=np.float64,
            )
        elif (
            isinstance(line_fluxes, Sequence)
            and not isinstance(line_fluxes, (str, bytes))
            and len(line_fluxes) > 0
            and isinstance(line_fluxes[0], Mapping)
        ):
            is_single = False
            selected_fluxes = np.array(
                [
                    [float(d.get(name, 0.0)) for name in selected_names]
                    for d in line_fluxes
                ],
                dtype=np.float64,
            )
        else:
            flux_arr = np.asarray(line_fluxes, dtype=np.float64)
            if flux_arr.ndim == 1:
                if flux_arr.shape[0] != n_all_lines:
                    raise ValueError(
                        f"Expected 1D `line_fluxes` of length {n_all_lines}, "
                        f"got {flux_arr.shape[0]}."
                    )
                is_single = True
                selected_fluxes = flux_arr[np.newaxis, emline_idxs]
            elif flux_arr.ndim == 2:
                if flux_arr.shape[1] != n_all_lines:
                    raise ValueError(
                        f"Expected 2D `line_fluxes` with {n_all_lines} columns, "
                        f"got {flux_arr.shape[1]}."
                    )
                is_single = False
                selected_fluxes = flux_arr[:, emline_idxs]
            else:
                raise ValueError(
                    "`line_fluxes` must be a 1D/2D array, mapping, or sequence "
                    f"of mappings; got {flux_arr.ndim}D array."
                )

        n_models = selected_fluxes.shape[0]
        n_wavs = spec_wavs.shape[0]

        z_arr = np.asarray(redshifts, dtype=np.float64)
        if z_arr.ndim == 0:
            model_redshifts = np.full(n_models, float(z_arr), dtype=np.float64)
        elif z_arr.ndim == 1 and z_arr.shape[0] == n_models:
            model_redshifts = z_arr
        else:
            raise ValueError(
                f"`redshifts` shape {z_arr.shape} is incompatible with "
                f"{n_models} model(s)."
            )

        out = np.zeros((n_models, n_wavs), dtype=dtype)
        if n_models == 0 or not emline_idxs:
            return out[0] if is_single else out

        if self.model_gal is not None:
            wavelengths = self.model_gal.wavelengths
            spec_units = self.model_gal.spec_units
        else:
            if self._wavelengths is None:
                self._wavelengths = _compute_wavelength_sampling(
                    spec_wavs, self.model_kwargs.get("filt_list")
                )
            wavelengths = self._wavelengths
            spec_units = self.model_kwargs.get("spec_units", "ergscma")

        if veldisp is None:
            comp_vd = self.model_components.get("veldisp")
            if comp_vd is not None and not isinstance(comp_vd, tuple):
                veldisp = float(comp_vd)
        if veldisp is not None and veldisp < 0.0:
            raise ValueError(f"`veldisp` must be non-negative, got {veldisp}.")
        veldisp_kernel = (
            _get_veldisp_kernel(veldisp)
            if (veldisp is not None and veldisp > 0.0)
            else None
        )
        k_size = veldisp_kernel[0] if veldisp_kernel is not None else 0

        if velshift is None:
            neb_comp = self.model_components.get("nebular")
            if isinstance(neb_comp, dict):
                comp_vs = neb_comp.get("velshift", 0.0)
                velshift = 0.0 if isinstance(comp_vs, tuple) else float(comp_vs)
            else:
                velshift = 0.0

        r_curve_wavs = None
        r_curve_kernel = None
        vac_r_curve_wavs = None
        if "R_curve" in self.model_components:
            oversample = 4
            r_curve_wavs = _get_r_curve_wav_sampling(
                spec_wavs, self.model_components, oversample=oversample
            )
            r_curve_kernel = _get_r_curve_kernel(oversample=oversample)
            rc_k = r_curve_kernel[0]
            vac_r_curve_wavs = air_to_vac(r_curve_wavs[rc_k:-rc_k])

        emline_wavs_rf = config.line_wavs[emline_idxs] * (
            1.0 + (velshift / (3 * 10**5))
        )
        wav_idxs = np.abs(wavelengths[:, np.newaxis] - emline_wavs_rf).argmin(axis=0)
        on_grid = (wav_idxs > 0) & (wav_idxs < wavelengths.size - 1)
        if not np.any(on_grid):
            return out[0] if is_single else out

        valid_pos = np.flatnonzero(on_grid)
        valid_wav_idxs = wav_idxs[on_grid]
        valid_widths = 0.5 * (
            wavelengths[valid_wav_idxs + 1] - wavelengths[valid_wav_idxs - 1]
        )

        igm_model = None
        if apply_igm:
            if self.model_gal is not None:
                igm_model = self.model_gal.igm
            else:
                if self._igm is None:
                    self._igm = igm(wavelengths)
                igm_model = self._igm

        obs_lo = r_curve_wavs[0] if r_curve_wavs is not None else spec_wavs[0]
        obs_hi = r_curve_wavs[-1] if r_curve_wavs is not None else spec_wavs[-1]

        line_spec_buf = np.zeros(wavelengths.size, dtype=np.float64)
        for i in range(n_models):
            z = float(model_redshifts[i])
            zplusone = z + 1.0
            i0 = max(
                0,
                int(np.searchsorted(wavelengths, obs_lo / zplusone)) - k_size - 4,
            )
            i1 = min(
                wavelengths.size,
                int(np.searchsorted(wavelengths, obs_hi / zplusone)) + k_size + 5,
            )

            in_win = (valid_wav_idxs >= i0) & (valid_wav_idxs < i1)
            if not np.any(in_win):
                continue

            win_idxs = valid_wav_idxs[in_win]
            flux_dens = selected_fluxes[i, valid_pos[in_win]] / (
                zplusone * valid_widths[in_win]
            )
            if igm_model is not None:
                flux_dens *= igm_model.trans(z)[win_idxs]

            np.add.at(line_spec_buf, win_idxs, flux_dens)
            out[i] = _disperse_rest_spectrum(
                wavelengths=wavelengths,
                spectrum_full=line_spec_buf,
                spec_wavs=spec_wavs,
                redshift=z,
                spec_units=spec_units,
                veldisp_kernel=veldisp_kernel,
                r_curve_wavs=r_curve_wavs,
                r_curve_kernel=r_curve_kernel,
                vac_r_curve_wavs=vac_r_curve_wavs,
            )
            line_spec_buf[win_idxs] = 0.0

        return out[0] if is_single else out

    def sample_phot(
        self,
        param_vector: ArrayLike,
        return_sfh_unphysical: bool = True,
        fast_spec_only: bool = True,
        out: np.ndarray | None = None,
        compute_lines: bool = False,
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
        compute_lines : bool, optional
            If ``True``, ensure integrated emission-line fluxes are
            evaluated and stored on ``self.model_gal._em_lines``. By
            default ``False``.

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
            if (
                compute_lines
                and self.model_gal._em_lines is None
                and not self.model_gal.sfh.unphysical
            ):
                self.model_gal.update(
                    new_comps,
                    fast_spec_only=fast_spec_only,
                    compute_lines=True,
                )
        else:
            self.model_gal.update(
                new_comps,
                fast_spec_only=fast_spec_only,
                compute_lines=compute_lines,
            )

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
