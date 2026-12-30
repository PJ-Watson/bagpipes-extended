"""
Internal shared constants and helpers for ``bagpipes_extended``.
"""

import multiprocessing

_SFH_DERIVED_VARS = (
    "stellar_mass",
    "formed_mass",
    "sfr",
    "ssfr",
    "nsfr",
    "mass_weighted_age",
    "tform",
    "tquench",
    "mass_weighted_zmet",
)
_EXTRA_SFH_DERIVED_VARS = (
    "sfr10",
    "sfr100",
    "tform10",
    "tform50",
    "tform90",
)
_ALL_SFH_DERIVED_VARS = _SFH_DERIVED_VARS + _EXTRA_SFH_DERIVED_VARS
_SFH_DERIVED_SET = set(_SFH_DERIVED_VARS)
_ALL_SFH_DERIVED_SET = set(_ALL_SFH_DERIVED_VARS)
_DERIVED_VAR_TO_IDX = {name: i for i, name in enumerate(_SFH_DERIVED_VARS)}
_MASS_LOG_SCALED_VARS = frozenset({"stellar_mass", "formed_mass"})
_FLUX_LINEAR_SCALED_VARS = frozenset({"sfr", "sfr10", "sfr100"})

_VALID_PHOT_UNITS = ("ergscma", "mujy")


def _get_smm_context() -> multiprocessing.context.BaseContext:
    """
    Return a non-``fork`` multiprocessing context for `SharedMemoryManager`.

    Avoids Python 3.13 ``DeprecationWarning`` when starting a manager
    process after NumPy/BLAS or `bagpipes` have spawned worker threads.

    Returns
    -------
    multiprocessing.context.BaseContext
        A ``forkserver`` context when available, otherwise ``spawn``.
    """
    method = (
        "forkserver"
        if "forkserver" in multiprocessing.get_all_start_methods()
        else "spawn"
    )
    return multiprocessing.get_context(method)


def _process_fit_instructions(
    fit_instructions: dict,
) -> tuple[
    list[str],
    list[tuple[float, float]],
    list[str],
    list[dict],
    dict[str, str],
]:
    """
    Parse a `bagpipes` ``fit_instructions`` dict into parameter metadata.

    Originally adapted from `bagpipes.fitting.fitted_model`.

    Parameters
    ----------
    fit_instructions : dict
        Model specification dictionary containing fixed parameters, prior
        limits, prior PDFs, and hyperparameters.

    Returns
    -------
    params : list of str
        Sorted names of free parameters.
    limits : list of tuple of float
        Lower and upper bounds for each free parameter.
    pdfs : list of str
        Prior probability density names for each free parameter.
    hyper_params : list of dict
        Prior hyperparameters for each free parameter.
    mirror_pars : dict of {str: str}
        Mapping from mirrored parameter names to their source parameters.
    """
    all_keys: list[str] = []
    all_vals: list = []

    params: list[str] = []
    limits: list[tuple[float, float]] = []
    pdfs: list[str] = []
    hyper_params: list[dict] = []
    mirror_pars: dict[str, str] = {}

    for key, val in fit_instructions.items():
        if not isinstance(val, dict):
            all_keys.append(key)
            all_vals.append(val)
        else:
            for sub_key, sub_val in val.items():
                all_keys.append(f"{key}:{sub_key}")
                all_vals.append(sub_val)

    sorted_pairs = sorted(zip(all_keys, all_vals), key=lambda pair: pair[0])
    all_keys = [k for k, _ in sorted_pairs]
    all_vals = [v for _, v in sorted_pairs]

    for i, val in enumerate(all_vals):
        key = all_keys[i]
        # R_curve cannot be fitted and is either unset or must be a 2D numpy array
        if key == "R_curve":
            continue

        if isinstance(val, tuple):
            params.append(key)
            limits.append(val)

            prior_key = key + "_prior"
            if prior_key in all_keys:
                pdfs.append(all_vals[all_keys.index(prior_key)])
            else:
                pdfs.append("uniform")

            hp: dict = {}
            prefix = prior_key + "_"
            for k_other, v_other in zip(all_keys, all_vals):
                if k_other.startswith(prefix):
                    hp[k_other[len(prefix) :]] = v_other
            hyper_params.append(hp)

        if val in all_keys:
            mirror_pars[key] = val

        if val == "dirichlet":
            n = all_vals[all_keys.index(key[:-6])]
            comp = key.split(":")[0]
            for k in range(1, n):
                params.append(f"{comp}:dirichletr{k}")
                pdfs.append("uniform")
                limits.append((0.0, 1.0))
                hyper_params.append({})

    return params, limits, pdfs, hyper_params, mirror_pars
