"""
Array optimisations to reduce intermediate memory usage.
"""


import numpy as np

cimport cython
cimport numpy as np
from libc.math cimport INFINITY

np.import_array()

DTYPE = np.float64
ctypedef np.float64_t DTYPE_t

ctypedef fused MODEL_t:
    np.float32_t
    np.float64_t


cdef tuple _prepare_obs_arrays(size_t J, obs, inv_sig_sq):
    """
    Convert and validate 1D observation and inverse-variance arrays.
    """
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

    return obs_arr, inv_sig_sq_arr


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.cdivision(True)
@cython.nonecheck(False)
cdef DTYPE_t _prepare_obs_weights(
    size_t J,
    const DTYPE_t* obs_ptr,
    const DTYPE_t* inv_sig_sq_ptr,
    DTYPE_t* obs_weighted_ptr,
) noexcept nogil:
    """
    Populate weighted observations and return the weighted observation norm.
    """
    cdef size_t j
    cdef DTYPE_t w_obs
    cdef DTYPE_t obs_norm_sq = 0.0

    for j in range(J):
        w_obs = obs_ptr[j] * inv_sig_sq_ptr[j]
        obs_weighted_ptr[j] = w_obs
        obs_norm_sq += obs_ptr[j] * w_obs

    return obs_norm_sq


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.cdivision(True)
@cython.nonecheck(False)
cdef inline void _accum_row_linear_stats(
    const MODEL_t* model_row,
    size_t J,
    const DTYPE_t* obs_weighted_ptr,
    const DTYPE_t* inv_sig_sq_ptr,
    DTYPE_t* num_out,
    DTYPE_t* denom_out,
) noexcept nogil:
    """
    Accumulate weighted inner product and model norm for one model row.
    """
    cdef size_t j
    cdef DTYPE_t m_val
    cdef DTYPE_t current_num = 0.0
    cdef DTYPE_t current_denom = 0.0

    for j in range(J):
        m_val = <DTYPE_t>model_row[j]
        current_num += m_val * obs_weighted_ptr[j]
        current_denom += m_val * m_val * inv_sig_sq_ptr[j]

    num_out[0] = current_num
    denom_out[0] = current_denom


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.cdivision(True)
@cython.nonecheck(False)
def calc_scaling_and_chisq(
    const MODEL_t[:, ::1] models,
    obs,
    inv_sig_sq,
    bint scale_models=True,
    double a_lo=0.0,
    double a_hi=INFINITY,
):
    """
    Calculate optimal scaling factors, chi-squared values, and model norms.

    Computes optimal non-negative analytical scaling factors, bounded
    chi-squared values, and weighted model norms in a single pass over the
    model array. Models may be ``float32`` or ``float64``; all
    accumulation, weights, and outputs use ``float64`` to avoid
    underflow/overflow at physical flux scales.

    When ``scale_models=True`` and ``a_val > 0``, the chi-squared value is
    evaluated at the clamped scaling ``a_c = clip(a_val, a_lo, a_hi)`` via
    ``chisq(a_val) + denom * (a_c - a_val)**2``, while the returned
    ``a_star`` remains the unconstrained optimal scaling (or ``0.0`` for
    non-positive numerators / zero model norms).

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
    scale_models : bool, optional
        If ``True`` (default), compute the optimal non-negative scaling
        factor per model. If ``False``, evaluate unscaled chi-squared
        values with ``a_star = 1.0``.
    a_lo : float, optional
        Lower bound on the allowed scaling factor when
        ``scale_models=True``. By default ``0.0``.
    a_hi : float, optional
        Upper bound on the allowed scaling factor when
        ``scale_models=True``. By default ``inf``.

    Returns
    -------
    a_star : 1D `~np.ndarray`
        Unconstrained non-negative optimal scaling factor (or ``1.0`` when
        ``scale_models=False``), of shape (N,) and dtype ``float64``.
    chisq : 1D `~np.ndarray`
        Bounded (or unscaled) chi-squared values, of shape (N,) and dtype
        ``float64``.
    denom : 1D `~np.ndarray`
        Weighted model norms ``sum_j m_ij**2 / sigma_j**2``, of shape (N,)
        and dtype ``float64``.

    Raises
    ------
    ValueError
        If ``obs`` or ``inv_sig_sq`` is not 1D, if array dimensions do not
        match ``models``, or if ``scale_models=True`` and ``a_lo > a_hi``.
    """
    cdef size_t I = models.shape[0]
    cdef size_t J = models.shape[1]

    cdef np.ndarray[DTYPE_t, ndim=1] obs_arr
    cdef np.ndarray[DTYPE_t, ndim=1] inv_sig_sq_arr
    obs_arr, inv_sig_sq_arr = _prepare_obs_arrays(J, obs, inv_sig_sq)

    if scale_models and a_lo > a_hi:
        raise ValueError(f"Invalid scaling bounds: a_lo ({a_lo}) > a_hi ({a_hi}).")

    cdef np.ndarray[DTYPE_t, ndim=1] a_star = np.empty(I, dtype=DTYPE)
    cdef np.ndarray[DTYPE_t, ndim=1] chisq = np.empty(I, dtype=DTYPE)
    cdef np.ndarray[DTYPE_t, ndim=1] denom = np.empty(I, dtype=DTYPE)

    if I == 0:
        return a_star, chisq, denom

    if J == 0:
        a_star.fill(0.0 if scale_models else 1.0)
        chisq.fill(0.0)
        denom.fill(0.0)
        return a_star, chisq, denom

    cdef np.ndarray[DTYPE_t, ndim=1] obs_weighted = np.empty(J, dtype=DTYPE)

    cdef DTYPE_t[::1] obs_view = obs_arr
    cdef DTYPE_t[::1] inv_sig_sq_view = inv_sig_sq_arr
    cdef DTYPE_t[::1] a_star_view = a_star
    cdef DTYPE_t[::1] chisq_view = chisq
    cdef DTYPE_t[::1] denom_view = denom
    cdef DTYPE_t[::1] obs_weighted_view = obs_weighted

    cdef const MODEL_t* models_ptr = &models[0, 0]
    cdef const DTYPE_t* obs_ptr = &obs_view[0]
    cdef const DTYPE_t* inv_sig_sq_ptr = &inv_sig_sq_view[0]
    cdef DTYPE_t* obs_weighted_ptr = &obs_weighted_view[0]
    cdef DTYPE_t* a_star_ptr = &a_star_view[0]
    cdef DTYPE_t* chisq_ptr = &chisq_view[0]
    cdef DTYPE_t* denom_ptr = &denom_view[0]

    cdef const MODEL_t* model_row
    cdef size_t i, j
    cdef DTYPE_t obs_norm_sq = 0.0
    cdef DTYPE_t m_val, diff, current_num, current_denom, a_val, a_c, d_a, chi2_val

    if scale_models:
        with nogil:
            obs_norm_sq = _prepare_obs_weights(
                J, obs_ptr, inv_sig_sq_ptr, obs_weighted_ptr
            )

            for i in range(I):
                model_row = models_ptr + i * J
                _accum_row_linear_stats(
                    model_row,
                    J,
                    obs_weighted_ptr,
                    inv_sig_sq_ptr,
                    &current_num,
                    &current_denom,
                )

                if current_denom > 0.0 and current_num > 0.0:
                    a_val = current_num / current_denom
                    chi2_val = obs_norm_sq - a_val * current_num
                    if chi2_val < 0.0:
                        chi2_val = 0.0
                    a_c = a_val
                    if a_c < a_lo:
                        a_c = a_lo
                    elif a_c > a_hi:
                        a_c = a_hi
                    if a_c != a_val:
                        d_a = a_c - a_val
                        chi2_val += current_denom * d_a * d_a
                else:
                    a_val = 0.0
                    chi2_val = obs_norm_sq

                a_star_ptr[i] = a_val
                chisq_ptr[i] = chi2_val
                denom_ptr[i] = current_denom
    else:
        a_star.fill(1.0)
        with nogil:
            for i in range(I):
                model_row = models_ptr + i * J
                chi2_val = 0.0
                current_denom = 0.0

                for j in range(J):
                    m_val = <DTYPE_t>model_row[j]
                    diff = m_val - obs_ptr[j]
                    chi2_val += diff * diff * inv_sig_sq_ptr[j]
                    current_denom += m_val * m_val * inv_sig_sq_ptr[j]

                chisq_ptr[i] = chi2_val
                denom_ptr[i] = current_denom

    return a_star, chisq, denom


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.cdivision(True)
@cython.nonecheck(False)
def calc_linear_stats(
    const MODEL_t[:, ::1] models,
    obs,
    inv_sig_sq,
):
    """
    Calculate linear projection statistics for joint scaling likelihoods.

    Computes ``num[i] = sum_j m_ij * obs_j * inv_sig_sq_j``,
    ``denom[i] = sum_j m_ij**2 * inv_sig_sq_j``, and
    ``obs_norm_sq = sum_j obs_j**2 * inv_sig_sq_j`` in a single pass over
    ``models`` using ``float64`` accumulation. Models may be ``float32``
    or ``float64``.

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
    num : 1D `~np.ndarray`
        Weighted inner products ``sum_j m_ij * obs_j / sigma_j**2``, of
        shape (N,) and dtype ``float64``.
    denom : 1D `~np.ndarray`
        Weighted model norms ``sum_j m_ij**2 / sigma_j**2``, of shape (N,)
        and dtype ``float64``.
    obs_norm_sq : float
        Weighted observation norm ``sum_j obs_j**2 / sigma_j**2``.

    Raises
    ------
    ValueError
        If ``obs`` or ``inv_sig_sq`` is not 1D or if array dimensions do
        not match ``models``.
    """
    cdef size_t I = models.shape[0]
    cdef size_t J = models.shape[1]

    cdef np.ndarray[DTYPE_t, ndim=1] obs_arr
    cdef np.ndarray[DTYPE_t, ndim=1] inv_sig_sq_arr
    obs_arr, inv_sig_sq_arr = _prepare_obs_arrays(J, obs, inv_sig_sq)

    cdef np.ndarray[DTYPE_t, ndim=1] num = np.empty(I, dtype=DTYPE)
    cdef np.ndarray[DTYPE_t, ndim=1] denom = np.empty(I, dtype=DTYPE)
    cdef DTYPE_t obs_norm_sq = 0.0

    if J == 0:
        num.fill(0.0)
        denom.fill(0.0)
        return num, denom, 0.0

    cdef DTYPE_t[::1] obs_view = obs_arr
    cdef DTYPE_t[::1] inv_sig_sq_view = inv_sig_sq_arr
    cdef const DTYPE_t* obs_ptr = &obs_view[0]
    cdef const DTYPE_t* inv_sig_sq_ptr = &inv_sig_sq_view[0]

    cdef np.ndarray[DTYPE_t, ndim=1] obs_weighted = np.empty(J, dtype=DTYPE)
    cdef DTYPE_t[::1] obs_weighted_view = obs_weighted
    cdef DTYPE_t* obs_weighted_ptr = &obs_weighted_view[0]

    with nogil:
        obs_norm_sq = _prepare_obs_weights(
            J, obs_ptr, inv_sig_sq_ptr, obs_weighted_ptr
        )

    if I == 0:
        return num, denom, float(obs_norm_sq)

    cdef DTYPE_t[::1] num_view = num
    cdef DTYPE_t[::1] denom_view = denom
    cdef const MODEL_t* models_ptr = &models[0, 0]
    cdef DTYPE_t* num_ptr = &num_view[0]
    cdef DTYPE_t* denom_ptr = &denom_view[0]
    cdef const MODEL_t* model_row
    cdef size_t i

    with nogil:
        for i in range(I):
            model_row = models_ptr + i * J
            _accum_row_linear_stats(
                model_row,
                J,
                obs_weighted_ptr,
                inv_sig_sq_ptr,
                num_ptr + i,
                denom_ptr + i,
            )

    return num, denom, float(obs_norm_sq)
