import numpy as np
from scipy import sparse, stats

from polya_urn_filter import estimate_a_ml, polya_filter
from polya_urn_filter._core import (
    _PreparedGraph,
    _estimate_a,
    _likelihood_derivative,
    _negative_log_likelihood,
    _polya_cdf,
)


def test_directed_filter_returns_expected_edges():
    W = np.array(
        [
            [0, 2, 1],
            [0, 0, 3],
            [4, 0, 0],
        ]
    )

    result = polya_filter(W, a=1.0, approx_level=100.0)

    assert result.symmetric is False
    assert result.a == 1.0
    assert result.edges.tolist() == [[0, 1], [0, 2], [1, 2], [2, 0]]
    assert np.all(np.isfinite(result.p_values))
    assert np.all(result.p_values >= 0)


def test_symmetric_filter_uses_upper_triangle_only():
    W = np.array(
        [
            [0, 1, 2],
            [1, 0, 3],
            [2, 3, 0],
        ]
    )

    result = polya_filter(W, a=1.0, approx_level=100.0)

    assert result.symmetric is True
    assert result.edges.tolist() == [[0, 1], [0, 2], [1, 2]]


def test_sparse_input_matches_dense_input():
    W = np.array(
        [
            [0, 2, 1],
            [0, 0, 3],
            [4, 0, 0],
        ]
    )

    dense = polya_filter(W, a=1.0, approx_level=100.0)
    sparse_result = polya_filter(sparse.csr_matrix(W), a=1.0, approx_level=100.0)

    np.testing.assert_array_equal(sparse_result.edges, dense.edges)
    np.testing.assert_allclose(sparse_result.p_values, dense.p_values)


def test_degree_one_edges_follow_matlab_handling():
    W = np.array(
        [
            [0, 5],
            [0, 0],
        ]
    )

    result = polya_filter(W, a=1.0, approx_level=100.0)

    assert result.p_values.tolist() == [1.0]


def test_non_integer_weights_force_approximation():
    W = np.array(
        [
            [0, 1.5, 2.0],
            [0, 0, 3.25],
            [4, 0, 0],
        ]
    )

    result = polya_filter(W, a=1.0, approx_level=10.0)

    assert result.approx_level == 0.0
    assert np.all(np.isfinite(result.p_values))


def test_a_zero_preserves_original_binomial_cdf_branch():
    W = np.array(
        [
            [0, 2, 1],
            [3, 0, 1],
            [0, 4, 0],
        ]
    )

    result = polya_filter(W, a=0.0)
    k_in = np.count_nonzero(W, axis=0)
    k_out = np.count_nonzero(W, axis=1)
    s_in = W.sum(axis=0)
    s_out = W.sum(axis=1)
    expected = []
    for source, target, weight in zip(result.sources, result.targets, result.weights):
        p_in = stats.binom.cdf(weight, s_in[target], 1.0 / k_in[target])
        p_out = stats.binom.cdf(weight, s_out[source], 1.0 / k_out[source])
        p_value = min(p_in, p_out)
        if k_in[target] == 1:
            p_value = p_out
        if k_out[source] == 1:
            p_value = p_in
        if k_in[target] == 1 and k_out[source] == 1:
            p_value = 1.0
        expected.append(p_value)

    np.testing.assert_allclose(result.p_values, expected)


def test_ml_estimation_returns_bounded_positive_value():
    W = np.array(
        [
            [0, 2, 1, 4],
            [3, 0, 1, 2],
            [5, 4, 0, 1],
            [1, 3, 2, 0],
        ]
    )

    estimate = estimate_a_ml(W)
    result = polya_filter(W, a=-1.0)

    assert 0 < estimate <= 15
    np.testing.assert_allclose(result.a, estimate)
    assert np.all(np.isfinite(result.p_values))


def test_exact_p_values_match_beta_binomial_survival_function():
    w = np.array([1.0, 5.0, 25.0, 950.0, 4900.0])
    s = np.array([12.0, 40.0, 200.0, 1000.0, 5000.0])
    k = np.array([3.0, 5.0, 10.0, 10.0, 25.0])
    a = 1.3

    actual = _polya_cdf(
        w,
        s,
        k,
        a,
        approx_level=1e9,
        n_jobs=1,
        progress=False,
        desc="test",
    )
    expected = stats.betabinom.sf(w - 1, s, 1.0 / a, (k - 1.0) / a)

    np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-15)


def test_parallel_exact_p_values_match_sequential_values():
    w = np.array([2.0, 4.0, 7.0, 11.0, 19.0, 31.0])
    s = np.array([20.0, 25.0, 30.0, 50.0, 80.0, 120.0])
    k = np.array([3.0, 4.0, 5.0, 6.0, 8.0, 10.0])

    sequential = _polya_cdf(w, s, k, 0.8, 1e9, n_jobs=1, progress=False, desc="test")
    parallel = _polya_cdf(w, s, k, 0.8, 1e9, n_jobs=2, progress=False, desc="test")

    np.testing.assert_allclose(parallel, sequential)


def test_likelihood_derivative_matches_finite_difference():
    w = np.array([2.0, 5.0, 12.0, 7.0, 20.0])
    k = np.array([4.0, 4.0, 6.0, 6.0, 8.0])
    s = np.array([30.0, 30.0, 80.0, 80.0, 120.0])
    a = 0.8
    step = 1e-5

    finite_difference = (
        _negative_log_likelihood(w, k, s, a + step)
        - _negative_log_likelihood(w, k, s, a - step)
    ) / (2 * step)

    np.testing.assert_allclose(-_likelihood_derivative(w, k, s, a), finite_difference, rtol=1e-6)


def test_ml_estimator_recovers_known_polya_parameter_from_synthetic_quantiles():
    true_a = 0.8
    strength = 300.0
    degree = 12.0
    quantiles = (np.arange(1000) + 0.5) / 1000
    weights = stats.betabinom.ppf(
        quantiles,
        int(strength),
        1.0 / true_a,
        (degree - 1.0) / true_a,
    ).astype(float)

    graph = _PreparedGraph(
        sources=np.arange(weights.size),
        targets=np.arange(weights.size),
        weights=weights,
        k_in=np.full(weights.size, degree),
        k_out=np.full(weights.size, degree),
        s_in=np.full(weights.size, strength),
        s_out=np.full(weights.size, strength),
        symmetric=False,
    )

    np.testing.assert_allclose(_estimate_a(graph, progress=False), true_a, atol=0.01)
