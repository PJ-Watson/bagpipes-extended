"""
Catalogue loading helpers converting photometry and lines for `bagpipes`.
"""

from os import PathLike

import numpy as np
from astropy.table import Table
from numpy.typing import NDArray

__all__ = ["load_photom_bagpipes", "load_lines_bagpipes"]


def _find_row_index(table: Table, id_colname: str, str_id: str) -> NDArray[np.intp]:
    """
    Return matching row indices for ``str_id`` in ``table[id_colname]``.
    """
    col = table[id_colname]
    try:
        target_int = int(str_id)
    except (TypeError, ValueError):
        return np.flatnonzero(col.astype(str) == str(str_id))
    return np.flatnonzero(col.astype(int) == target_int)


def _lookup_column_name(
    table: Table,
    col_lookup: dict[str, str],
    name: str,
) -> str | None:
    """
    Resolve a column name in ``table`` with case-insensitive fallback.
    """
    if name in table.colnames:
        return name
    return col_lookup.get(name.lower())


def load_photom_bagpipes(
    str_id: str,
    phot_cat: Table | PathLike,
    id_colname: str = "bin_id",
    zeropoint: float = 28.9,
    cat_hdu_index: int | str = 0,
    extra_frac_err: float = 0.1,
    sci_suffix: str = "_sci",
    var_suffix: str = "_var",
    err_suffix: str = "_err",
    min_flux: float | None = 0.0,
) -> NDArray[np.float64]:
    """
    Load photometry from a catalogue into `bagpipes`-formatted data.

    Output fluxes and uncertainties are scaled to microjanskys.

    Parameters
    ----------
    str_id : str
        The ID of the object in the photometric catalogue to fit.
    phot_cat : Table or os.PathLike
        The photometric catalogue table or path.
    id_colname : str, optional
        The name of the column containing ``str_id``, by default
        ``"bin_id"``.
    zeropoint : float, optional
        The AB magnitude zeropoint, by default ``28.9``.
    cat_hdu_index : int or str, optional
        The index or name of the HDU containing the photometric catalogue,
        by default ``0``.
    extra_frac_err : float, optional
        Additional fractional uncertainty added in quadrature to the
        photometric uncertainties, by default ``0.1`` (10%).
    sci_suffix : str, optional
        Case-insensitive suffix for flux columns, by default ``"_sci"``.
    var_suffix : str, optional
        Case-insensitive suffix for variance columns, by default
        ``"_var"``. Used in preference to ``err_suffix`` when present.
    err_suffix : str, optional
        Case-insensitive suffix for uncertainty columns, by default
        ``"_err"``.
    min_flux : float or None, optional
        Minimum flux threshold for valid measurements. Fluxes with
        ``flux <= min_flux`` are masked to ``(0.0, 1e30)``. Pass ``None``
        to disable the flux floor and retain finite negative fluxes. By
        default ``0.0``.

    Returns
    -------
    ndarray of float64, shape (n_bands, 2)
        Array containing photometric fluxes and uncertainties in
        microjanskys.

    Raises
    ------
    IndexError
        If ``str_id`` is not present in ``phot_cat[id_colname]``.
    KeyError
        If neither a matching variance nor uncertainty column exists for a
        detected flux column.
    """
    if not isinstance(phot_cat, Table):
        phot_cat = Table.read(phot_cat, hdu=cat_hdu_index)

    matches = _find_row_index(phot_cat, id_colname, str_id)
    if matches.size == 0:
        raise IndexError(f"Object ID {str_id!r} not found in column {id_colname!r}.")
    row_idx = int(matches[0])

    col_lookup = {c.lower(): c for c in phot_cat.colnames}
    sci_suffix_lower = sci_suffix.lower()

    fluxes = []
    errs = []
    for colname in phot_cat.colnames:
        if sci_suffix_lower and colname.lower().endswith(sci_suffix_lower):
            filt_name = colname[: -len(sci_suffix)]
            fluxes.append(phot_cat[colname][row_idx])
            var_col = _lookup_column_name(
                phot_cat, col_lookup, f"{filt_name}{var_suffix}"
            )
            if var_col is not None:
                errs.append(np.sqrt(phot_cat[var_col][row_idx]))
                continue
            err_col = _lookup_column_name(
                phot_cat, col_lookup, f"{filt_name}{err_suffix}"
            )
            if err_col is not None:
                errs.append(phot_cat[err_col][row_idx])
                continue
            raise KeyError(
                f"No matching variance ({filt_name}{var_suffix!r}) or error "
                f"({filt_name}{err_suffix!r}) column found for {colname!r}."
            )

    if zeropoint == 28.9:
        flux_scale = 1e-2
    else:
        flux_scale = 10 ** ((8.9 - zeropoint) / 2.5 + 6)

    flux = np.asarray(fluxes, dtype=float) * flux_scale
    flux_err = np.asarray(errs, dtype=float) * flux_scale
    flux_err = np.sqrt(flux_err**2 + (extra_frac_err * flux) ** 2)

    bad_values = ~np.isfinite(flux) | ~np.isfinite(flux_err) | (flux_err <= 0)
    if min_flux is not None:
        bad_values |= ~(flux > min_flux)
    flux[bad_values] = 0.0
    flux_err[bad_values] = 1e30

    return np.c_[flux, flux_err]


def load_lines_bagpipes(
    str_id: str,
    line_mapping: dict,
    line_cat: Table | PathLike = None,
    id_colname: str = "bin_id",
    cat_hdu_index: int | str = 0,
    flux_prefix: str = "flux_",
    err_prefix: str = "err_",
    flux_suffix: str = "",
    err_suffix: str = "",
    min_flux: float | None = 0.0,
) -> tuple[list, NDArray[np.float64]]:
    """
    Load emission lines from a catalogue into `bagpipes`-formatted data.

    The fluxes and uncertainties should be in erg/s/cm^2.

    Parameters
    ----------
    str_id : str
        The ID of the object in the emission-line catalogue to fit.
    line_mapping : dict
        Mapping from catalogue line column bases to one or more emission
        line names as used in CLOUDY, e.g.
        ``{"o2_3727_3730": ["Blnd  3726.00A", "Blnd  3729.00A"]}``.
    line_cat : Table or os.PathLike
        The emission-line catalogue table or path.
    id_colname : str, optional
        The name of the column containing ``str_id``, by default
        ``"bin_id"``.
    cat_hdu_index : int or str, optional
        The index or name of the HDU containing the emission-line
        catalogue, by default ``0``.
    flux_prefix : str, optional
        The prefix for column names containing the emission-line fluxes,
        by default ``"flux_"``.
    err_prefix : str, optional
        The prefix for column names containing the uncertainties on the
        emission-line fluxes, by default ``"err_"``.
    flux_suffix : str, optional
        The suffix for column names containing the emission-line fluxes,
        by default ``""``.
    err_suffix : str, optional
        The suffix for column names containing the uncertainties on the
        emission-line fluxes, by default ``""``.
    min_flux : float or None, optional
        Minimum flux for an emission line to be included in the fit. Lines
        with ``flux <= min_flux`` are masked to ``(0.0, 1e30)``. Pass
        ``None`` to disable the flux floor. By default ``0.0``.

    Returns
    -------
    cloudy_names : list
        A list of length N, where each entry holds one or more CLOUDY line
        names.
    emline_data : ndarray of float64, shape (N, 2)
        Array containing fluxes and uncertainties for all requested lines.
        If ``str_id`` is absent from ``line_cat``, all entries are masked
        to ``(0.0, 1e30)``.
    """
    if not isinstance(line_cat, Table):
        line_cat = Table.read(line_cat, hdu=cat_hdu_index)

    cloudy_names = list(line_mapping.values())
    matches = _find_row_index(line_cat, id_colname, str_id)
    if matches.size == 0:
        return (
            cloudy_names,
            np.c_[
                np.zeros(len(cloudy_names), dtype=float),
                np.full(len(cloudy_names), 1e30, dtype=float),
            ],
        )

    row_idx = int(matches[0])
    em_lines = []
    em_lines_errs = []
    for line_key in line_mapping:
        em_lines.append(line_cat[f"{flux_prefix}{line_key}{flux_suffix}"][row_idx])
        em_lines_errs.append(line_cat[f"{err_prefix}{line_key}{err_suffix}"][row_idx])

    em_lines_arr = np.asarray(em_lines, dtype=float)
    em_lines_errs_arr = np.asarray(em_lines_errs, dtype=float)
    bad_values = (
        ~np.isfinite(em_lines_arr)
        | ~np.isfinite(em_lines_errs_arr)
        | (em_lines_errs_arr <= 0)
    )
    if min_flux is not None:
        bad_values |= ~(em_lines_arr > min_flux)
    em_lines_arr[bad_values] = 0.0
    em_lines_errs_arr[bad_values] = 1e30

    return cloudy_names, np.c_[em_lines_arr, em_lines_errs_arr]
