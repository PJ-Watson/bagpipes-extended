"""
Tests and benchmarks for c_utils.
"""

import time

import numpy as np
import pytest

# Import the compiled Cython functions
from bagpipes_extended.c_utils import array_ops


def numpy_calc_chisq(
    models: np.ndarray, obs: np.ndarray, inv_sig_sq: np.ndarray, scaling: np.ndarray
) -> np.ndarray:
    """
    Pure-NumPy baseline implementation using broadcasting.

    Parameters
    ----------
    models : np.ndarray
        A 2D float64 array of shape (N, M) representing model predictions,
        where N is the number of models and M is the number of observations.
    obs : np.ndarray
        A 1D float64 array of shape (M,) containing the observed values.
    inv_sig_sq : np.ndarray
        A 1D float64 array of shape (M,) containing the inverse variance
        weights (1 / sigma^2) for the observations.
    scaling : np.ndarray
        A 1D float64 array of shape (N,) containing the specific scaling
        factors applied to each model.

    Returns
    -------
    np.ndarray
        A 1D float64 array of shape (N,) containing the calculated
        chi-squared values for each model row.
    """
    # models shape: (N, M), scaling shape: (N,) -> scaled shape: (N, M)
    # obs shape: (M,) -> broadcasting subtracts obs from every row
    scaled_diff = models * scaling[:, np.newaxis] - obs

    # Square the differences and weight by inverse uncertainties
    weighted_sq = (scaled_diff**2) * inv_sig_sq

    # Sum over observations (axis 1) to get shape (N,)
    return np.sum(weighted_sq, axis=1)


def numpy_calc_scaling(
    models: np.ndarray, obs: np.ndarray, inv_sig_sq: np.ndarray
) -> np.ndarray:
    """
    Pure-NumPy baseline implementation using broadcasting.

    Parameters
    ----------
    models : np.ndarray
        A 2D float64 array of shape (N, M) representing model predictions,
        where N is the number of models and M is the number of observations.
    obs : np.ndarray
        A 1D float64 array of shape (M,) containing the observed values.
    inv_sig_sq : np.ndarray
        A 1D float64 array of shape (M,) containing the inverse variance
        weights (1 / sigma^2) for the observations.

    Returns
    -------
    np.ndarray
        A 1D float64 array of shape (N,) containing the analytical
        optimal scaling factors for each model row.
    """
    # obs * inv_sig_sq shape: (M,)
    obs_weighted = obs * inv_sig_sq

    # Matrix-vector multiplication to compute numerator for all N models
    # (N, M) dot (M,) -> (N,)
    num = np.dot(models, obs_weighted)

    # Compute denominator: models^2 * inv_sig_sq summed over axis 1
    denom = np.sum((models**2) * inv_sig_sq, axis=1)

    return np.divide(
        num,
        denom,
        out=np.zeros_like(num, dtype=np.float64),
        where=denom > 0.0,
    )


def numpy_calc_scaling_and_chisq(
    models: np.ndarray, obs: np.ndarray, inv_sig_sq: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    Pure-NumPy baseline implementation for combined scaling and chi-squared.

    Parameters
    ----------
    models : np.ndarray
        A 2D float64 array of shape (N, M) representing model predictions,
        where N is the number of models and M is the number of observations.
    obs : np.ndarray
        A 1D float64 array of shape (M,) containing the observed values.
    inv_sig_sq : np.ndarray
        A 1D float64 array of shape (M,) containing the inverse variance
        weights (1 / sigma^2) for the observations.

    Returns
    -------
    scaling : np.ndarray
        A 1D float64 array of shape (N,) containing the analytical
        optimal scaling factors for each model row.
    chisq : np.ndarray
        A 1D float64 array of shape (N,) containing the minimum
        chi-squared values corresponding to the optimal scaling factors.
    """
    scaling = numpy_calc_scaling(models, obs, inv_sig_sq)
    chisq = numpy_calc_chisq(models, obs, inv_sig_sq, scaling)
    return scaling, chisq


# Helper to generate reproducible mock data
def make_mock_data(
    num_models: int, num_obs: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Helper to generate reproducible mock data.

    Parameters
    ----------
    num_models : int
        The number of discrete grid models (rows) to generate.
    num_obs : int
        The number of simulated observational data points (columns) to generate.

    Returns
    -------
    models : np.ndarray
        2D float64 array of shape (num_models, num_obs).
    obs : np.ndarray
        1D float64 array of shape (num_obs,).
    inv_sig_sq : np.ndarray
        1D float64 array of shape (num_obs,).
    scaling : np.ndarray
        1D float64 array of shape (num_models,).
    """
    rng = np.random.default_rng(seed=42)

    models = rng.uniform(0.1, 10.0, size=(num_models, num_obs)).astype(np.float64)
    obs = rng.uniform(0.1, 10.0, size=num_obs).astype(np.float64)
    inv_sig_sq = rng.uniform(0.5, 2.0, size=num_obs).astype(np.float64)
    scaling = rng.uniform(0.8, 1.2, size=num_models).astype(np.float64)

    return models, obs, inv_sig_sq, scaling


class TestEdgeCasesAndValidation:
    """
    Validation and robust boundary test suite for `c_utils`.

    This suite ensures analytical and floating-point parity between the
    memory-optimised Cython implementation
    (`bagpipes_extended.c_utils.array_ops`) and the vectorized pure-NumPy
    reference baselines.
    """

    @pytest.fixture
    def standard_data(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Provide a repeatable mock data array for standard test validation.

        Returns
        -------
        tuple of np.ndarray
            A 4-element tuple containing:
            - models (np.ndarray): 2D array of shape (100, 500)
            representing model data.
            - obs (np.ndarray): 1D array of shape (500,) representing
            observations.
            - inv_sig_sq (np.ndarray): 1D array of shape (500,)
            representing inverse variance weights.
            - scaling (np.ndarray): 1D array of shape (100,) representing
            model scale factors.
        """
        return make_mock_data(100, 500)

    def test_validation_calc_scaling_and_chisq(
        self, standard_data: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    ) -> None:
        """
        Verify fused Cython outputs match NumPy within floating-point tolerance.

        Parameters
        ----------
        standard_data : tuple of np.ndarray
            The injected fixture containing the evaluation matrices:
            `(models, obs, inv_sig_sq, scaling)`.

        Raises
        ------
        AssertionError
            If either the scaling or chi-squared arrays diverge from the
            baseline beyond the absolute or relative floor limit of 1e-12.
        """
        models, obs, inv_sig_sq, _ = standard_data
        expected_scaling, expected_chisq = numpy_calc_scaling_and_chisq(
            models, obs, inv_sig_sq
        )
        actual_scaling, actual_chisq, actual_denom = array_ops.calc_scaling_and_chisq(
            models, obs, inv_sig_sq
        )
        expected_denom = np.sum((models**2) * inv_sig_sq, axis=1)
        np.testing.assert_allclose(
            actual_scaling, expected_scaling, rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(actual_chisq, expected_chisq, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(actual_denom, expected_denom, rtol=1e-12, atol=1e-12)

    def test_negative_and_zero_observations_clamp_scaling(self) -> None:
        """Verify non-negative scaling clamping for negative and zero obs."""
        models = np.array(
            [
                [1.0, 2.0, 3.0],
                [0.0, 0.0, 0.0],
                [2.0, 1.0, 0.5],
            ],
            dtype=np.float64,
        )
        inv_sig_sq = np.array([1.0, 4.0, 2.0], dtype=np.float64)

        for obs in (
            np.array([-2.0, -1.0, -3.0], dtype=np.float64),
            np.zeros(3, dtype=np.float64),
            np.array([0.5, -2.0, -0.1], dtype=np.float64),
        ):
            obs_norm_sq = float(np.sum((obs**2) * inv_sig_sq))
            scaling, chisq, _ = array_ops.calc_scaling_and_chisq(
                models, obs, inv_sig_sq
            )
            expected_scaling = np.maximum(
                numpy_calc_scaling(models, obs, inv_sig_sq), 0.0
            )
            expected_scaling = np.where(
                np.isfinite(expected_scaling), expected_scaling, 0.0
            )
            expected_chisq = numpy_calc_chisq(models, obs, inv_sig_sq, expected_scaling)

            assert np.all(scaling >= 0.0)
            np.testing.assert_allclose(
                scaling, expected_scaling, rtol=1e-12, atol=1e-12
            )
            np.testing.assert_allclose(chisq, expected_chisq, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(chisq[scaling == 0.0], obs_norm_sq, rtol=1e-12)

    def test_zero_model_row(self) -> None:
        """Verify zero model rows produce zero scaling and obs_norm_sq chi-squared."""
        models = np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]], dtype=np.float64)
        obs = np.array([2.0, 4.0, 6.0], dtype=np.float64)
        inv_sig_sq = np.array([1.0, 1.0, 1.0], dtype=np.float64)

        scaling, chisq, denom = array_ops.calc_scaling_and_chisq(
            models, obs, inv_sig_sq
        )
        assert scaling[0] == 0.0
        assert denom[0] == 0.0
        np.testing.assert_allclose(chisq[0], np.sum((obs**2) * inv_sig_sq), rtol=1e-12)
        np.testing.assert_allclose(scaling[1], 2.0, rtol=1e-12)
        np.testing.assert_allclose(chisq[1], 0.0, atol=1e-12)

    def test_float32_models_ergscma_scale(self) -> None:
        """Verify float32 models accumulate in float64 without underflow/overflow."""
        rng = np.random.default_rng(seed=7)
        models_f64 = rng.uniform(1e-21, 5e-20, size=(50, 10)).astype(np.float64)
        models_f32 = models_f64.astype(np.float32)
        obs_f64 = (models_f64[5] * 2.5 + rng.normal(0.0, 1e-21, size=10)).astype(
            np.float64
        )
        inv_sig_sq_f64 = np.full(10, 1e42, dtype=np.float64)

        s_ref, c_ref, _ = array_ops.calc_scaling_and_chisq(
            models_f64, obs_f64, inv_sig_sq_f64
        )
        s_f32, c_f32, _ = array_ops.calc_scaling_and_chisq(
            models_f32, obs_f64, inv_sig_sq_f64
        )
        s_f32_obs32, c_f32_obs32, _ = array_ops.calc_scaling_and_chisq(
            models_f32, obs_f64.astype(np.float32), inv_sig_sq_f64
        )

        assert s_f32.dtype == np.float64
        assert c_f32.dtype == np.float64
        assert np.all(np.isfinite(s_f32))
        assert np.all(np.isfinite(c_f32))
        np.testing.assert_allclose(s_f32, s_ref, rtol=1e-5, atol=0.0)
        np.testing.assert_allclose(c_f32, c_ref, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(s_f32_obs32, s_ref, rtol=1e-5, atol=0.0)
        np.testing.assert_allclose(c_f32_obs32, c_ref, rtol=1e-4, atol=1e-4)

    def test_empty_and_dimension_mismatch(self) -> None:
        """Verify empty arrays and shape mismatches are handled safely."""
        empty_models = np.empty((0, 4), dtype=np.float64)
        zero_obs_models = np.empty((3, 0), dtype=np.float64)
        obs = np.ones(4, dtype=np.float64)
        inv = np.ones(4, dtype=np.float64)

        s, c, d = array_ops.calc_scaling_and_chisq(empty_models, obs, inv)
        assert s.shape == (0,) and c.shape == (0,) and d.shape == (0,)

        s, c, d = array_ops.calc_scaling_and_chisq(
            zero_obs_models, np.empty(0), np.empty(0)
        )
        assert np.all(s == 0.0) and np.all(c == 0.0) and np.all(d == 0.0)

        models = np.ones((3, 4), dtype=np.float64)
        with pytest.raises(ValueError, match="Dimension mismatch"):
            array_ops.calc_scaling_and_chisq(models, np.ones(3), inv)
        with pytest.raises(ValueError, match="Dimension mismatch"):
            array_ops.calc_scaling_and_chisq(models, obs, np.ones(5))

        with pytest.raises(ValueError, match="number of dimensions"):
            array_ops.calc_scaling_and_chisq(models, np.ones((2, 2)), inv)

    def test_unscaled_mode_and_scalar_bounds(self) -> None:
        """Verify scale_models=False and scalar (a_lo, a_hi) bound clamping."""
        rng = np.random.default_rng(seed=11)
        models_f64 = rng.uniform(0.5, 5.0, size=(20, 6)).astype(np.float64)
        models_f32 = models_f64.astype(np.float32)
        obs = rng.uniform(0.5, 5.0, size=6).astype(np.float64)
        inv = rng.uniform(0.5, 3.0, size=6).astype(np.float64)

        expected_denom = np.sum((models_f64**2) * inv, axis=1)
        expected_unscaled = np.sum(((models_f64 - obs) ** 2) * inv, axis=1)

        su, cu, du = array_ops.calc_scaling_and_chisq(
            models_f64, obs, inv, scale_models=False
        )
        np.testing.assert_allclose(su, np.ones(20), rtol=0.0, atol=0.0)
        np.testing.assert_allclose(cu, expected_unscaled, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(du, expected_denom, rtol=1e-12, atol=1e-12)

        su32, cu32, du32 = array_ops.calc_scaling_and_chisq(
            models_f32, obs, inv, scale_models=False
        )
        np.testing.assert_allclose(su32, np.ones(20), rtol=0.0, atol=0.0)
        np.testing.assert_allclose(cu32, expected_unscaled, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(du32, expected_denom, rtol=1e-5, atol=1e-5)

        empty = np.empty((0, 6), dtype=np.float64)
        se, ce, de = array_ops.calc_scaling_and_chisq(
            empty, obs, inv, scale_models=False
        )
        assert se.shape == (0,) and ce.shape == (0,) and de.shape == (0,)

        zero_obs = np.empty((3, 0), dtype=np.float64)
        sz, cz, dz = array_ops.calc_scaling_and_chisq(
            zero_obs, np.empty(0), np.empty(0), scale_models=False
        )
        assert np.all(sz == 1.0) and np.all(cz == 0.0) and np.all(dz == 0.0)

        # Scalar bounds clamping: model 0 below a_lo, model 1 interior,
        # model 2 above a_hi, model 3 negative numerator (stays a_star=0.0),
        # model 4 zero row (stays a_star=0.0).
        b_models = np.array(
            [
                [10.0, 10.0],
                [0.6, 0.6],
                [0.2, 0.2],
                [0.0, 5.0],
                [0.0, 0.0],
            ],
            dtype=np.float64,
        )
        b_obs = np.array([2.0, -0.5], dtype=np.float64)
        b_inv = np.array([1.0, 2.0], dtype=np.float64)
        a_lo, a_hi = 0.25, 0.75

        a_star, chisq_clamped, denom = array_ops.calc_scaling_and_chisq(
            b_models, b_obs, b_inv, scale_models=True, a_lo=a_lo, a_hi=a_hi
        )
        raw_num = b_models @ (b_obs * b_inv)
        raw_denom = np.sum((b_models**2) * b_inv, axis=1)
        expected_a_star = np.where(
            (raw_denom > 0.0) & (raw_num > 0.0),
            np.divide(
                raw_num, raw_denom, out=np.zeros_like(raw_num), where=raw_denom > 0.0
            ),
            0.0,
        )
        # Positive optimal scalings are clamped; non-positive/zero remain 0.0
        a_eff = np.where(
            expected_a_star > 0.0, np.clip(expected_a_star, a_lo, a_hi), 0.0
        )
        expected_chisq = numpy_calc_chisq(b_models, b_obs, b_inv, a_eff)

        assert expected_a_star[0] < a_lo
        assert a_lo < expected_a_star[1] < a_hi
        assert expected_a_star[2] > a_hi
        assert a_star[3] == 0.0
        assert a_star[4] == 0.0

        np.testing.assert_allclose(a_star, expected_a_star, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(denom, raw_denom, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(
            chisq_clamped, expected_chisq, rtol=1e-12, atol=1e-12
        )

        with pytest.raises(ValueError, match="a_lo"):
            array_ops.calc_scaling_and_chisq(
                b_models, b_obs, b_inv, scale_models=True, a_lo=1.5, a_hi=0.5
            )


class TestCalcLinearStats:
    """
    Tests for `bagpipes_extended.c_utils.calc_linear_stats`.

    Checks numerical accuracy for both ``float32`` and ``float64`` model
    arrays, negative observations, empty arrays, and input validation.
    """

    @pytest.mark.parametrize("model_dtype", [np.float64, np.float32])
    def test_matches_numpy_reference(self, model_dtype: type) -> None:
        """
        Verify ``calc_linear_stats`` matches a ``float64`` NumPy baseline.

        Parameters
        ----------
        model_dtype : type
            Floating-point dtype for the input model array.
        """
        rng = np.random.default_rng(seed=31)
        models = rng.uniform(1e-20, 5e-18, size=(40, 6)).astype(model_dtype)
        obs = rng.uniform(-2e-18, 4e-18, size=6).astype(np.float64)
        inv_sig_sq = rng.uniform(1e35, 1e37, size=6).astype(np.float64)

        num, denom, obs_norm_sq = array_ops.calc_linear_stats(models, obs, inv_sig_sq)

        m64 = models.astype(np.float64)
        expected_num = np.sum(m64 * obs[None, :] * inv_sig_sq[None, :], axis=1)
        expected_denom = np.sum(m64 * m64 * inv_sig_sq[None, :], axis=1)
        expected_obs_norm = float(np.sum(obs * obs * inv_sig_sq))

        assert num.dtype == np.float64
        assert denom.dtype == np.float64
        assert isinstance(obs_norm_sq, float)
        np.testing.assert_allclose(num, expected_num, rtol=1e-12, atol=0.0)
        np.testing.assert_allclose(denom, expected_denom, rtol=1e-12, atol=0.0)
        np.testing.assert_allclose(obs_norm_sq, expected_obs_norm, rtol=1e-12)

    def test_empty_and_validation_errors(self) -> None:
        """
        Verify empty-shape handling and input validation errors.
        """
        # Zero models, non-empty observations
        m_zero_rows = np.empty((0, 3), dtype=np.float64)
        obs = np.array([1.0, 2.0, 3.0], dtype=np.float64)
        inv_sig = np.array([1.0, 0.5, 2.0], dtype=np.float64)
        num, denom, obs_norm = array_ops.calc_linear_stats(m_zero_rows, obs, inv_sig)
        assert num.shape == (0,)
        assert denom.shape == (0,)
        np.testing.assert_allclose(obs_norm, 1.0 + 2.0 + 18.0)

        # Non-empty models, zero observations
        m_zero_cols = np.empty((4, 0), dtype=np.float64)
        empty = np.empty(0, dtype=np.float64)
        num0, denom0, obs_norm0 = array_ops.calc_linear_stats(m_zero_cols, empty, empty)
        np.testing.assert_array_equal(num0, np.zeros(4))
        np.testing.assert_array_equal(denom0, np.zeros(4))
        assert obs_norm0 == 0.0

        models = np.ones((2, 3), dtype=np.float64)
        with pytest.raises(ValueError, match="wrong number of dimensions|must be 1D"):
            array_ops.calc_linear_stats(models, np.ones((3, 1)), inv_sig)
        with pytest.raises(ValueError, match="Dimension mismatch"):
            array_ops.calc_linear_stats(models, np.ones(2), inv_sig)
        with pytest.raises(ValueError, match="Dimension mismatch"):
            array_ops.calc_linear_stats(models, obs, np.ones(4))
