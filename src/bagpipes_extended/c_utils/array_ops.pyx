"""
Array optimisations to reduce intermediate memory usage.
"""


import numpy as np

cimport cython
cimport numpy as np

np.import_array()

DTYPE = np.float64
ctypedef np.float64_t DTYPE_t

ctypedef fused MODEL_t:
    np.float32_t
    np.float64_t


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.cdivision(True)
@cython.nonecheck(False)
def calc_scaling_and_chisq(
    const MODEL_t[:, ::1] models,
    obs,
    inv_sig_sq,
):
    """
    Calculate the scaling factors and chi-squared values for an array of models.

    Computes optimal non-negative analytical scaling factors and minimum
    chi-squared values in a single pass over the model array. Analogous to
    the default scaling in CIGALE, as bagpipes has no concept of upper
    limits. Models may be ``float32`` or ``float64``; all accumulation,
    weights, and outputs use ``float64`` to avoid underflow/overflow at
    physical flux scales.

    Parameters
    ----------
    models : 2D `~np.ndarray`
        An array of shape (N, M), for N models and M observations, with
        dtype ``float32`` or ``float64`` (C-contiguous).
    obs : 1D array-like
        A 1D array containing M observations (converted to ``float64``).
    inv_sig_sq : 1D array-like
        A 1D array containing the inverse squared uncertainties for each
        of the M observations (converted to ``float64``).

    Returns
    -------
    scaling : 1D `~np.ndarray`
        The non-negative scaling factor (``>= 0.0``) to match each model
        to the observations, of shape (N,) and dtype ``float64``.
    chisq : 1D `~np.ndarray`
        The calculated chi-squared values, of shape (N,) and dtype
        ``float64``.
    """
    cdef size_t I = models.shape[0]
    cdef size_t J = models.shape[1]

    cdef np.ndarray[DTYPE_t, ndim=1] obs_arr = np.ascontiguousarray(obs, dtype=DTYPE)
    cdef np.ndarray[DTYPE_t, ndim=1] inv_sig_sq_arr = np.ascontiguousarray(
        inv_sig_sq, dtype=DTYPE
    )

    if obs_arr.ndim != 1 or inv_sig_sq_arr.ndim != 1:
        raise ValueError("`obs` and `inv_sig_sq` must be 1D arrays.")

    if obs_arr.shape[0] != J or inv_sig_sq_arr.shape[0] != J:
        raise ValueError(
            f"Dimension mismatch: `models` has {J} observations, "
            f"`obs` has {obs_arr.shape[0]}, `inv_sig_sq` has {inv_sig_sq_arr.shape[0]}."
        )

    cdef np.ndarray[DTYPE_t, ndim=1] scaling = np.empty(I, dtype=DTYPE)
    cdef np.ndarray[DTYPE_t, ndim=1] chisq = np.empty(I, dtype=DTYPE)

    if I == 0:
        return scaling, chisq

    if J == 0:
        scaling.fill(0.0)
        chisq.fill(0.0)
        return scaling, chisq

    cdef np.ndarray[DTYPE_t, ndim=1] obs_weighted = np.empty(J, dtype=DTYPE)

    cdef DTYPE_t[::1] obs_view = obs_arr
    cdef DTYPE_t[::1] inv_sig_sq_view = inv_sig_sq_arr
    cdef DTYPE_t[::1] scaling_view = scaling
    cdef DTYPE_t[::1] chisq_view = chisq
    cdef DTYPE_t[::1] obs_weighted_view = obs_weighted

    cdef const MODEL_t* models_ptr = &models[0, 0]
    cdef const DTYPE_t* obs_ptr = &obs_view[0]
    cdef const DTYPE_t* inv_sig_sq_ptr = &inv_sig_sq_view[0]
    cdef DTYPE_t* obs_weighted_ptr = &obs_weighted_view[0]
    cdef DTYPE_t* scaling_ptr = &scaling_view[0]
    cdef DTYPE_t* chisq_ptr = &chisq_view[0]

    cdef const MODEL_t* model_row
    cdef size_t i, j
    cdef DTYPE_t obs_norm_sq = 0.0
    cdef DTYPE_t w_obs, m_val, current_num, current_denom, a_val, chi2_val

    with nogil:
        for j in range(J):
            w_obs = obs_ptr[j] * inv_sig_sq_ptr[j]
            obs_weighted_ptr[j] = w_obs
            obs_norm_sq += obs_ptr[j] * w_obs

        for i in range(I):
            model_row = models_ptr + i * J
            current_num = 0.0
            current_denom = 0.0

            for j in range(J):
                m_val = <DTYPE_t>model_row[j]
                current_num += m_val * obs_weighted_ptr[j]
                current_denom += m_val * m_val * inv_sig_sq_ptr[j]

            if current_denom > 0.0 and current_num > 0.0:
                a_val = current_num / current_denom
                chi2_val = obs_norm_sq - a_val * current_num
                if chi2_val < 0.0:
                    chi2_val = 0.0
            else:
                a_val = 0.0
                chi2_val = obs_norm_sq

            scaling_ptr[i] = a_val
            chisq_ptr[i] = chi2_val

    return scaling, chisq
