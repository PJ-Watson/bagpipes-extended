"""
An extended catalogue fitter building on `bagpipes.catalogue.fit_catalogue`.
"""

import copy
from collections.abc import Callable

import numpy as np
import pandas as pd
from bagpipes import utils
from bagpipes.catalogue import fit_catalogue as bagpipes_fit_catalogue
from bagpipes.fitting.fit import fit as bagpipes_fit
from bagpipes.input.galaxy import galaxy as bagpipes_galaxy
from numpy.typing import ArrayLike

from bagpipes_extended.extensions import register_extensions
from bagpipes_extended.plotting import mujy_summary_plot
from bagpipes_extended.sfh import compute_contvz_bin_edges

__all__ = ["ExtendedFitCatalogue"]


class ExtendedFitCatalogue(bagpipes_fit_catalogue):
    """
    Fit a model to a catalogue of galaxies using extended `bagpipes` hooks.

    Extends `bagpipes.catalogue.fit_catalogue` with support for the
    redshift-varying continuity SFH (``contvz``), additional derived SFH
    quantities (``sfr10``, ``sfr100``, ``tform10``, ``tform50``,
    ``tform90``), blended emission-line flux fitting, and optional
    microjansky summary plots.

    Parameters
    ----------
    IDs : list
        A list of ID numbers for galaxies in the catalogue.
    fit_instructions : dict
        A dictionary containing the details of the model to be fitted to
        the data.
    load_data : callable
        Function which takes ID as an argument and returns the observed
        spectrum and photometry. Spectrum should come first and be an
        array with a column of wavelengths in Angstroms, a column of
        fluxes in erg/s/cm^2/A and a column of flux errors in the same
        units. Photometry should come second and be an array with a
        column of fluxes in microjanskys and a column of flux errors
        in the same units.
    spectrum_exists : bool, optional
        If the objects do not have spectroscopic data set this to
        ``False``. In this case, ``load_data`` should only return
        photometry. By default ``True``.
    photometry_exists : bool, optional
        If the objects do not have photometric data set this to ``False``.
        In this case, ``load_data`` should only return a spectrum. By
        default ``True``.
    make_plots : bool, optional
        Whether to make output plots for each object. By default ``False``.
    cat_filt_list : array_like, optional
        The ``filt_list``, or list of ``filt_list`` for the catalogue.
    vary_filt_list : bool, optional
        If ``True``, changes the filter list for each object. When
        ``True``, each entry in ``cat_filt_list`` is expected to be a
        different filter list corresponding to each object in the
        catalogue. By default ``False``.
    redshifts : array_like, optional
        List of values for the redshift for each object to be fixed to.
    redshift_sigma : array_like or float, optional
        If this is set, the redshift for each object will be assigned a
        Gaussian prior centred on the value in ``redshifts`` with this
        standard deviation. Hard limits will be placed at 3 sigma.
    run : str, optional
        The subfolder into which outputs will be saved, useful e.g. for
        fitting more than one model configuration to the same data. By
        default ``"."``.
    analysis_function : callable, optional
        Specify some function to be run on each completed fit; must take
        the `bagpipes.fitting.fit.fit` object as its only argument.
    time_calls : bool, optional
        Whether to print information on the average time taken for
        likelihood calls. By default ``False``.
    n_posterior : int, optional
        How many equally weighted samples should be generated from the
        posterior once fitting is complete for each object. By default
        ``500``.
    full_catalogue : bool, optional
        Adds minimum chi-squared values, rest-frame UVJ colours, extra
        SFH derived quantities, and continuity bin edges to the output
        catalogue. By default ``False``.
    load_indices : callable or str, optional
        Load spectral index information for the galaxy. This can either
        be a function which takes the galaxy ID and returns index values
        in the same order as they are defined in ``index_list``, or the
        string ``"from_spectrum"``, in which case indices are measured from
        the observed spectrum.
    index_list : list, optional
        A list of dicts containing definitions for spectral indices.
    track_backlog : bool, optional
        When using ``mpi_serial``, report the number of objects waiting to
        be added to the catalogue by the zero rank core that compiles
        results from all the others. By default ``False``.
    spec_units : str, optional
        Units of the input spectrum, defaults to ``"ergscma"``
        (erg/s/cm^2/A). Other units (microjanskys; ``"mujy"``) are
        converted to ``"ergscma"`` internally.
    phot_units : str, optional
        Units of the input photometry, defaults to ``"mujy"``
        (microjanskys). Photometry is converted to ``"ergscma"``
        internally.
    load_line_fluxes : callable, optional
        Load observed line fluxes for a galaxy. The function should return
        a list of line labels in Cloudy format (or sequences of blended
        line labels), as well as an array with a column of flux values in
        erg/s/cm^2 and a column of corresponding uncertainties in the same
        units. It is not recommended to use this functionality at the same
        time as fitting observed spectroscopic data.
    mujy_plot : bool, optional
        Make an additional plot with the spectrum and photometry in
        ``"mujy"``, alongside the SFH and stellar mass histogram. By
        default ``False``.
    """

    def __init__(
        self,
        IDs: list,
        fit_instructions: dict,
        load_data: Callable[[str], ArrayLike],
        spectrum_exists: bool = True,
        photometry_exists: bool = True,
        make_plots: bool = False,
        cat_filt_list: ArrayLike | None = None,
        vary_filt_list: bool = False,
        redshifts: ArrayLike | None = None,
        redshift_sigma: ArrayLike | float | None = None,
        run: str = ".",
        analysis_function: Callable | None = None,
        time_calls: bool = False,
        n_posterior: int = 500,
        full_catalogue: bool = False,
        load_indices: Callable[[str], ArrayLike] | str | None = None,
        index_list: list | None = None,
        track_backlog: bool = False,
        spec_units: str = "ergscma",
        phot_units: str = "mujy",
        load_line_fluxes: Callable[[str], ArrayLike] | None = None,
        mujy_plot: bool = False,
    ):
        register_extensions()
        super().__init__(
            IDs=IDs,
            fit_instructions=fit_instructions,
            load_data=load_data,
            spectrum_exists=spectrum_exists,
            photometry_exists=photometry_exists,
            make_plots=make_plots,
            cat_filt_list=cat_filt_list,
            vary_filt_list=vary_filt_list,
            redshifts=redshifts,
            redshift_sigma=redshift_sigma,
            run=run,
            analysis_function=analysis_function,
            time_calls=time_calls,
            n_posterior=n_posterior,
            full_catalogue=full_catalogue,
            load_indices=load_indices,
            index_list=index_list,
            track_backlog=track_backlog,
            spec_units=spec_units,
            phot_units=phot_units,
        )
        # Upstream bagpipes 1.5.0 accepts track_backlog in __init__ without assigning it.
        self.track_backlog = track_backlog
        self.load_line_fluxes = load_line_fluxes
        self.mujy_plot = mujy_plot

    def _run_fit(
        self,
        ID,
        verbose=False,
        n_live=400,
        use_MPI=True,
        sampler="multinest",
        pool=1,
        n_particles=None,
        device=None,
        dtype=None,
    ):
        """
        Fit the specified object and update the catalogue.
        """
        self._set_redshift(ID)

        filt_list = self.cat_filt_list
        if self.vary_filt_list:
            filt_list = self.cat_filt_list[np.argmax(self.IDs == ID)]

        self.galaxy = bagpipes_galaxy(
            ID,
            self.load_data,
            filt_list=filt_list,
            spectrum_exists=self.spectrum_exists,
            photometry_exists=self.photometry_exists,
            load_indices=self.load_indices,
            index_list=self.index_list,
            spec_units=self.spec_units,
            phot_units=self.phot_units,
            load_line_fluxes=self.load_line_fluxes,
        )

        self.obj_fit = bagpipes_fit(
            self.galaxy,
            self.fit_instructions,
            run=self.run,
            time_calls=self.time_calls,
            n_posterior=self.n_posterior,
        )

        self.obj_fit.fit(
            verbose=verbose,
            n_live=n_live,
            use_MPI=use_MPI,
            sampler=sampler,
            pool=pool,
            n_particles=n_particles,
            device=device,
            dtype=dtype,
        )

    def _get_catalogue_row(self, ID):
        """
        Run post-fit hooks and return the catalogue row dictionary.
        """
        if self.vars is None:
            self._setup_vars()

        if self.analysis_function is not None:
            self.analysis_function(self.obj_fit)

        if self.make_plots:
            self.obj_fit.plot_spectrum_posterior()
            self.obj_fit.plot_corner()
            self.obj_fit.plot_1d_posterior()
            self.obj_fit.plot_sfh_posterior()

            if self.mujy_plot:
                mujy_summary_plot(self.obj_fit)

            if "calib" in list(self.obj_fit.fitted_model.fit_instructions):
                self.obj_fit.plot_calibration()

        # Avoid calculating advanced quantities if already done for plots
        if (
            self.full_catalogue
            and "spectrum_full" not in self.obj_fit.posterior.samples
        ):
            self.obj_fit.posterior.get_advanced_quantities()

        samples = self.obj_fit.posterior.samples

        row = {}

        for v in self.vars:
            if v == "UV_colour":
                values = samples["uvj"][:, 0] - samples["uvj"][:, 1]
            elif v == "VJ_colour":
                values = samples["uvj"][:, 1] - samples["uvj"][:, 2]
            else:
                values = samples[v]

            row[v + "_16"] = np.percentile(values, 16)
            row[v + "_50"] = np.percentile(values, 50)
            row[v + "_84"] = np.percentile(values, 84)

        results = self.obj_fit.results
        row["log_evidence"] = results["lnz"]
        row["log_evidence_err"] = results["lnz_err"]

        if self.full_catalogue and self.photometry_exists:
            if self.load_line_fluxes is not None:
                samples["chisq_tot"] = samples["chisq_phot"] + samples["chisq_lines"]

                min_idx = np.argmin(samples["chisq_tot"])
                row["chisq_tot"] = np.min(samples["chisq_tot"])
                row["chisq_lines"] = samples["chisq_lines"][min_idx]
                row["n_lines"] = np.sum(self.galaxy.line_fluxes[:, 0] != 0.0)
                row["chisq_phot"] = samples["chisq_phot"][min_idx]
            else:
                row["chisq_phot"] = np.min(samples["chisq_phot"])

            row["n_bands"] = np.sum(self.galaxy.photometry[:, 1] != 0.0)

            if "continuity" in self.fit_instructions:
                for i, bin_edge_i in enumerate(
                    self.fit_instructions["continuity"].get("bin_edges", [])
                ):
                    row[f"bin_edge_{i}"] = bin_edge_i
            elif "contvz" in self.fit_instructions:
                if "redshift" in samples:
                    med_z = float(np.percentile(samples["redshift"], 50))
                elif self.redshifts is not None:
                    med_z = float(self.redshifts[np.argmax(self.IDs == ID)])
                else:
                    med_z = float(self.fit_instructions["redshift"])

                age_univ = 10**9 * np.interp(med_z, utils.z_array, utils.age_at_z)
                bin_edges = compute_contvz_bin_edges(
                    age_univ, self.fit_instructions["contvz"]
                )
                for i, bin_edge_i in enumerate(bin_edges):
                    row[f"bin_edge_{i}"] = bin_edge_i

        return row

    def _setup_vars(self):
        """
        Set up the list of variables to include in the output catalogue.
        """
        self.vars = copy.copy(self.obj_fit.fitted_model.params)
        self.vars += [
            "stellar_mass",
            "formed_mass",
            "sfr",
            "ssfr",
            "nsfr",
            "mass_weighted_age",
            "mass_weighted_zmet",
            "tform",
            "tquench",
        ]

        if self.full_catalogue:
            self.vars += [
                "UV_colour",
                "VJ_colour",
                "tform10",
                "tform50",
                "tform90",
                "sfr10",
                "sfr100",
            ]

    def _setup_catalogue(self):
        """
        Set up the initial blank output catalogue.
        """
        cols = []
        for var in self.vars:
            cols += [var + "_16", var + "_50", var + "_84"]

        cols += ["input_redshift", "log_evidence", "log_evidence_err"]

        if self.full_catalogue and self.photometry_exists:
            if self.load_line_fluxes is not None:
                cols += ["chisq_tot", "chisq_lines", "n_lines"]

            cols += ["chisq_phot", "n_bands"]

            if "continuity" in self.fit_instructions:
                cols += [
                    f"bin_edge_{i}"
                    for i in np.arange(
                        len(self.fit_instructions["continuity"].get("bin_edges", []))
                    )
                ]
            elif "contvz" in self.fit_instructions:
                cols += [
                    f"bin_edge_{i}"
                    for i in np.arange(
                        self.fit_instructions["contvz"].get("n_bins", 7) + 1
                    )
                ]

        self.cat = pd.DataFrame(np.zeros((self.IDs.shape[0], len(cols))), columns=cols)

        self.cat.loc[:, "#ID"] = self.IDs
        self.cat = self.cat[["#ID"] + cols]
        self.cat.index = self.IDs

        if self.redshifts is not None:
            self.cat.loc[:, "input_redshift"] = self.redshifts
