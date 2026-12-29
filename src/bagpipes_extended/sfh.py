"""
Star formation history extensions and derived quantities for `bagpipes`.
"""

from collections.abc import Mapping
from typing import Any

import numpy as np
from bagpipes import config
from bagpipes.models import star_formation_history as bagpipes_star_formation_history
from numpy.typing import ArrayLike, NDArray

from bagpipes_extended._utils import _EXTRA_SFH_DERIVED_VARS

__all__ = [
    "compute_contvz_bin_edges",
    "contvz",
    "register_contvz",
    "mod_calculate_derived_quantities",
    "register_derived_quantities",
]


def compute_contvz_bin_edges(
    age_of_universe: float,
    param: Mapping[str, Any],
) -> NDArray[np.int64]:
    """
    Compute ascending integer age-bin edges in Myr for the ``contvz`` SFH.

    Parameters
    ----------
    age_of_universe : float
        Age of the Universe at the galaxy redshift in years.
    param : mapping of {str: Any}
        Parameter dictionary for the ``contvz`` SFH component. Recognised
        keys are ``"bin_edges_low"`` (default ``[0, 30]`` Myr),
        ``"bin_frac_high"`` (optional fraction of ``age_of_universe``),
        ``"bin_edges_high"`` (default ``[0]`` Myr offset from
        ``age_of_universe``), and ``"n_bins"`` (default ``7``).

    Returns
    -------
    ndarray of int64, shape (n_bins + 1,)
        Ascending integer lookback-age bin edges in Myr.

    Raises
    ------
    ValueError
        If ``bin_edges_low`` or ``bin_edges_high`` is empty, if ``n_bins``
        is too small for the supplied fixed edges, if
        ``bin_edges_low[-1] >= bin_edges_high[0]``, or if logarithmic
        spacing is requested with ``bin_edges_low[-1] <= 0``.
    """
    age_univ_myr = float(np.floor(age_of_universe) * 1e-6)
    bin_edges_low = np.atleast_1d(
        np.asarray(param.get("bin_edges_low", [0, 30]), dtype=float)
    )
    if param.get("bin_frac_high") is not None:
        bin_edges_high = (
            np.atleast_1d(np.asarray([param["bin_frac_high"], 1.0], dtype=float))
            * age_univ_myr
        )
    else:
        bin_edges_high = (
            np.atleast_1d(np.asarray(param.get("bin_edges_high", [0]), dtype=float))
            + age_univ_myr
        )

    if bin_edges_low.size == 0 or bin_edges_high.size == 0:
        raise ValueError("`bin_edges_low` and `bin_edges_high` must be non-empty.")

    n_bins = int(param.get("n_bins", 7))
    n_geom = n_bins - len(bin_edges_low) - len(bin_edges_high) + 3
    if n_geom < 2:
        raise ValueError(
            f"`n_bins` ({n_bins}) is too small for {len(bin_edges_low)} low "
            f"edge(s) and {len(bin_edges_high)} high edge(s)."
        )
    if bin_edges_low[-1] >= bin_edges_high[0]:
        raise ValueError(
            f"Last low edge ({bin_edges_low[-1]}) must be strictly less than "
            f"first high edge ({bin_edges_high[0]})."
        )

    if n_geom > 2:
        if bin_edges_low[-1] <= 0.0:
            raise ValueError(
                "Cannot construct logarithmically spaced bin edges starting at "
                f"bin_edges_low[-1]={bin_edges_low[-1]} <= 0."
            )
        mid_edges = np.geomspace(bin_edges_low[-1], bin_edges_high[0], num=n_geom)[1:-1]
    else:
        mid_edges = np.empty(0, dtype=float)

    return np.concatenate([bin_edges_low, mid_edges, bin_edges_high]).astype(np.int64)


def contvz(self, sfr: ArrayLike, param: dict) -> None:
    """
    Evaluate a redshift-varying continuity SFH.

    Parameters
    ----------
    self : bagpipes.models.star_formation_history
        The star formation history instance providing ``age_of_universe``
        and ``ages``.
    sfr : array_like
        The SFR array of the current model galaxy, updated in place.
    param : dict
        The parameter dictionary used to update the current SFH.
    """
    n_bins = int(param.get("n_bins", 7))
    bin_edges = compute_contvz_bin_edges(self.age_of_universe, param)[::-1] * 10**6
    dsfrs = [param[f"dsfr{i}"] for i in range(1, n_bins)]

    for i in range(1, n_bins + 1):
        mask = (self.ages < bin_edges[i - 1]) & (self.ages > bin_edges[i])
        sfr[mask] += 10 ** np.sum(dsfrs[: i - 1])


def register_contvz() -> None:
    """
    Register `contvz` on `bagpipes.models.star_formation_history`.

    This registration is idempotent and purely additive.
    """
    if getattr(bagpipes_star_formation_history, "contvz", None) is not contvz:
        bagpipes_star_formation_history.contvz = contvz


def mod_calculate_derived_quantities(self) -> None:
    """
    Calculate derived quantities from the star formation history.

    Extends the upstream `bagpipes` calculation to include ``sfr10``,
    ``sfr100``, and the 10th, 50th, and 90th percentile formation times
    (``tform10``, ``tform50``, ``tform90``).

    Parameters
    ----------
    self : bagpipes.models.star_formation_history
        The star formation history instance whose derived attributes are
        populated in place.
    """
    live_mass_by_z = np.sum(self.live_frac_grid * self.ceh.grid, axis=1)
    total_live_mass = np.sum(live_mass_by_z)
    self.stellar_mass = np.log10(total_live_mass)
    self.mass_weighted_zmet = (
        np.dot(live_mass_by_z, config.metallicities) / total_live_mass
    )

    self.formed_mass = np.log10(np.sum(self.ceh.grid))

    mass_bins = self.sfh * self.age_widths
    total_formed = np.sum(mass_bins)

    age_mask = self.ages < config.sfr_timescale
    self.sfr = np.sum(mass_bins[age_mask]) / self.age_widths[age_mask].sum()

    # ssfr and nsfr: if sfr=0, set as nan to avoid divide by 0 warning
    if self.sfr == 0:
        self.ssfr = np.nan
        self.nsfr = np.nan
    else:
        log_sfr = np.log10(self.sfr)
        self.ssfr = log_sfr - self.stellar_mass
        self.nsfr = log_sfr + np.log10(self.age_of_universe) - self.stellar_mass

    # Explicitly calculate SFR_10 and SFR_100 (in case the latter is changed in
    # config.py)
    age_mask_10 = self.ages < 10**7
    self.sfr10 = np.sum(mass_bins[age_mask_10]) / self.age_widths[age_mask_10].sum()

    age_mask_100 = self.ages < 10**8
    self.sfr100 = np.sum(mass_bins[age_mask_100]) / self.age_widths[age_mask_100].sum()

    # Calculate nth percentile formation time
    self.mass_weighted_age = np.dot(mass_bins, self.ages) / total_formed
    cum_sfh = np.cumsum(mass_bins) / total_formed
    idx10, idx50, idx90 = np.clip(
        np.searchsorted(cum_sfh, [0.9, 0.5, 0.1]), 0, self.ages.size - 1
    )
    self.tform10 = (self.age_of_universe - self.ages[idx10]) * 1e-9
    self.tform50 = (self.age_of_universe - self.ages[idx50]) * 1e-9
    self.tform90 = (self.age_of_universe - self.ages[idx90]) * 1e-9

    self.tform = (self.age_of_universe - self.mass_weighted_age) * 1e-9
    self.mass_weighted_age *= 1e-9

    mass_assembly = np.cumsum(mass_bins[::-1])[::-1]
    tunivs = self.age_of_universe - self.ages
    mean_sfrs = mass_assembly / tunivs
    normed_sfrs = np.zeros_like(self.sfh)
    sf_mask = self.sfh > 0.0
    normed_sfrs[sf_mask] = self.sfh[sf_mask] / mean_sfrs[sf_mask]

    if self.sfr > 0.1 * mean_sfrs[0]:
        self.tquench = 99.0
    else:
        quench_ind = np.argmax(normed_sfrs > 0.1)
        self.tquench = tunivs[quench_ind] * 10**-9


def register_derived_quantities() -> None:
    """
    Register extended SFH derived quantities on `bagpipes`.

    Idempotently installs `mod_calculate_derived_quantities` and appends
    ``sfr10``, ``sfr100``, ``tform10``, ``tform50``, and ``tform90`` to
    `bagpipes.models.star_formation_history.derived_quantities`.
    """
    if (
        bagpipes_star_formation_history._calculate_derived_quantities
        is not mod_calculate_derived_quantities
    ):
        bagpipes_star_formation_history._calculate_derived_quantities = (
            mod_calculate_derived_quantities
        )
    bagpipes_star_formation_history.derived_quantities = tuple(
        dict.fromkeys(
            (
                *bagpipes_star_formation_history.derived_quantities,
                *_EXTRA_SFH_DERIVED_VARS,
            )
        )
    )
