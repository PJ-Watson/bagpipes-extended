"""
Preset ``fit_instructions`` builders for `bagpipes`.
"""

import numpy as np
from astropy.cosmology import FlatLambdaCDM
from numpy.typing import ArrayLike

from bagpipes_extended.sfh import register_contvz

__all__ = ["generate_fit_params"]

_SUPPORTED_SFH_TYPES = ("continuity", "contvz", "dblplaw", "delayed")


def generate_fit_params(
    obj_z: float | ArrayLike,
    z_range: float = 0.01,
    num_age_bins: int = 5,
    min_age_bin: float = 30,
    sfh_type: str = "continuity",
) -> dict:
    """
    Generate a dictionary of ``fit_instructions`` for `bagpipes`.

    Supports non-parametric continuity priors (Leja+19, with fixed or
    redshift-varying age bins) as well as parametric double power-law and
    delayed exponential star formation histories, paired with Calzetti dust
    attenuation and nebular emission.

    Parameters
    ----------
    obj_z : float or array_like
        The redshift of the object to fit. If an array-like sequence is
        passed, its first two entries explicitly set the redshift prior
        bounds and ``z_range`` is ignored. If a scalar is passed and
        ``z_range == 0.0``, redshift is fixed to ``obj_z``. Otherwise,
        ``obj_z`` sets the centre of a window of width ``z_range``.
    z_range : float, optional
        The full width of the redshift search window when ``obj_z`` is a
        scalar, by default ``0.01``. Pass ``0.0`` to fix redshift to
        ``obj_z``. Ignored when ``obj_z`` is array-like.
    num_age_bins : int, optional
        The number of age bins for continuity SFH models, by default ``5``.
    min_age_bin : float, optional
        The upper edge of the youngest continuity SFH bin in Myr (i.e. the
        first bin spans ``(0, min_age_bin)``), by default ``30``.
    sfh_type : {"continuity", "contvz", "dblplaw", "delayed"}, optional
        The SFH model to configure: ``"continuity"`` (Leja+19 with fixed
        age bins), ``"contvz"`` (Leja+19 with redshift-varying older age
        bins; registers `~bagpipes_extended.sfh.contvz`), ``"dblplaw"``
        (double power law), or ``"delayed"`` (delayed exponential). By
        default ``"continuity"``.

    Returns
    -------
    dict
        A ``fit_instructions`` dictionary suitable for `bagpipes`.

    Raises
    ------
    ValueError
        If ``sfh_type`` is not one of the supported SFH types.
    """
    if sfh_type not in _SUPPORTED_SFH_TYPES:
        raise ValueError(
            f"Unknown sfh_type {sfh_type!r}. "
            f"Expected one of {_SUPPORTED_SFH_TYPES}."
        )

    fit_params: dict = {}
    if hasattr(obj_z, "__len__") and not isinstance(obj_z, (str, bytes)):
        fit_params["redshift"] = tuple(obj_z[:2])
    elif z_range == 0.0:
        fit_params["redshift"] = obj_z
    else:
        fit_params["redshift"] = (
            round(obj_z - z_range / 2, 5),
            round(obj_z + z_range / 2, 5),
        )

    # Set up necessary variables for cosmological calculations.
    cosmo = FlatLambdaCDM(H0=70.0, Om0=0.3)
    age_at_z = cosmo.age(np.nanmax(fit_params["redshift"])).value

    match sfh_type:
        case "continuity":
            age_bins = np.geomspace(min_age_bin, age_at_z * 1e3, num=num_age_bins)
            age_bins = np.insert(age_bins, 0, 0.0)

            continuity = {
                "massformed": (5.0, 11.0),
                "metallicity": (0.0, 3.0),
                "metallicity_prior": "Gaussian",
                "metallicity_prior_mu": 1.0,
                "metallicity_prior_sigma": 0.5,
                "bin_edges": np.floor(age_bins).tolist(),
            }

            for i in range(1, len(continuity["bin_edges"]) - 1):
                continuity[f"dsfr{i}"] = (-10.0, 10.0)
                continuity[f"dsfr{i}_prior"] = "student_t"
                continuity[f"dsfr{i}_prior_scale"] = (
                    0.5  # Defaults to 0.3 (Leja19), we aim for a broader sample
                )
                continuity[f"dsfr{i}_prior_df"] = (
                    2  # Defaults to this value as in Leja19, but can be set
                )

            fit_params["continuity"] = continuity

        case "contvz":
            register_contvz()
            continuity = {
                "massformed": (5.0, 11.0),
                "metallicity": (0.0, 3.0),
                "metallicity_prior": "Gaussian",
                "metallicity_prior_mu": 1.0,
                "metallicity_prior_sigma": 0.5,
                "bin_edges_low": [0, min_age_bin],
                "n_bins": num_age_bins,
            }

            for i in range(1, num_age_bins):
                continuity[f"dsfr{i}"] = (-10.0, 10.0)
                continuity[f"dsfr{i}_prior"] = "student_t"
                continuity[f"dsfr{i}_prior_scale"] = (
                    0.5  # Defaults to 0.3 (Leja19), we aim for a broader sample
                )
                continuity[f"dsfr{i}_prior_df"] = (
                    2  # Defaults to this value as in Leja19, but can be set
                )

            fit_params["contvz"] = continuity

        case "dblplaw":
            fit_params["dblplaw"] = {
                "massformed": (5.0, 11.0),
                "metallicity": (0.0, 3.0),
                "metallicity_prior": "Gaussian",
                "metallicity_prior_mu": 1.0,
                "metallicity_prior_sigma": 0.5,
                "alpha": (0.1, 1000),
                "alpha_prior": "log_10",
                "beta": (0.1, 1000),
                "beta_prior": "log_10",
                "tau": (0.1, np.floor(age_at_z * 1e3) / 1e3),
            }

        case "delayed":
            fit_params["delayed"] = {
                "massformed": (5.0, 11.0),
                "metallicity": (0.0, 3.0),
                "metallicity_prior": "Gaussian",
                "metallicity_prior_mu": 1.0,
                "metallicity_prior_sigma": 0.5,
                "age": (0.1, np.floor(age_at_z * 1e3) / 1e3),
                "tau": (0.1, np.floor(age_at_z * 1e3) / 1e3),
            }

    fit_params["dust"] = {
        "type": "Calzetti",
        "Av": (0.0, 2.0),
        "eta": 2.0,
    }
    fit_params["nebular"] = {"logU": (-3.5, -1.0)}
    fit_params["t_bc"] = 0.02

    return fit_params
