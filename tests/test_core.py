import numpy as np
from scipy import sparse, stats

from polya_urn_filter import estimate_a_ml, polya_filter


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
