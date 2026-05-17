from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Iterable, Optional

import numpy as np
from scipy import optimize, sparse, stats
from scipy.special import betaln, digamma, gammaln, gamma
from tqdm.auto import tqdm


@dataclass(frozen=True)
class PolyaFilterResult:
    """P-values and edge metadata returned by :func:`polya_filter`."""

    sources: np.ndarray
    targets: np.ndarray
    weights: np.ndarray
    p_values: np.ndarray
    a: float
    symmetric: bool
    approx_level: float

    @property
    def edges(self) -> np.ndarray:
        return np.column_stack((self.sources, self.targets))

    def backbone_mask(self, alpha: float) -> np.ndarray:
        return self.p_values <= alpha

    def as_array(self, alpha: Optional[float] = None) -> np.ndarray:
        columns = [self.sources, self.targets, self.weights, self.p_values]
        if alpha is not None:
            columns.append(self.backbone_mask(alpha).astype(float))
        return np.column_stack(columns)


@dataclass(frozen=True)
class _PreparedGraph:
    sources: np.ndarray
    targets: np.ndarray
    weights: np.ndarray
    k_in: np.ndarray
    k_out: np.ndarray
    s_in: np.ndarray
    s_out: np.ndarray
    symmetric: bool

    def select(self, mask: np.ndarray) -> "_PreparedGraph":
        return _PreparedGraph(
            sources=self.sources[mask],
            targets=self.targets[mask],
            weights=self.weights[mask],
            k_in=self.k_in[mask],
            k_out=self.k_out[mask],
            s_in=self.s_in[mask],
            s_out=self.s_out[mask],
            symmetric=self.symmetric,
        )


def polya_filter(
    W,
    a: float = 1.0,
    approx_level: float = 10.0,
    n_jobs: int = 1,
    progress: bool = False,
) -> PolyaFilterResult:
    """Compute Polya-filter p-values for a dense or sparse adjacency matrix."""
    graph = _prepare_graph(W)
    effective_a = estimate_a_ml(W, progress=progress) if a < 0 else float(a)
    effective_approx = _approx_level(graph.weights, approx_level)
    return _filter_prepared_graph(graph, effective_a, effective_approx, n_jobs, progress)


def estimate_a_ml(W, progress: bool = False) -> float:
    """Estimate the Polya parameter ``a`` by maximum likelihood."""
    return _estimate_a(_prepare_graph(W), progress=progress)


def _filter_prepared_graph(
    graph: _PreparedGraph,
    a: float,
    approx_level: float,
    n_jobs: int,
    progress: bool,
) -> PolyaFilterResult:
    if a < 0:
        raise ValueError("a must be non-negative after ML estimation")

    n_jobs = max(1, int(n_jobs))
    p_in = _polya_cdf(
        graph.weights,
        graph.s_in,
        graph.k_in,
        a,
        approx_level,
        n_jobs=n_jobs,
        progress=progress,
        desc="incoming p-values",
    )
    p_out = _polya_cdf(
        graph.weights,
        graph.s_out,
        graph.k_out,
        a,
        approx_level,
        n_jobs=n_jobs,
        progress=progress,
        desc="outgoing p-values",
    )

    p_values = np.minimum(p_in, p_out)
    in_degree_one = graph.k_in == 1
    out_degree_one = graph.k_out == 1
    p_values[in_degree_one] = p_out[in_degree_one]
    p_values[out_degree_one] = p_in[out_degree_one]
    p_values[in_degree_one & out_degree_one] = 1.0

    return PolyaFilterResult(
        sources=graph.sources.copy(),
        targets=graph.targets.copy(),
        weights=graph.weights.copy(),
        p_values=p_values,
        a=float(a),
        symmetric=graph.symmetric,
        approx_level=float(approx_level),
    )


def _prepare_graph(W) -> _PreparedGraph:
    matrix = _as_square_matrix(W)
    symmetric = _is_symmetric(matrix)
    sources, targets, weights = _nonzero_edges(matrix, symmetric)
    k_in, k_out, s_in, s_out = _node_degrees_and_strengths(matrix)

    return _PreparedGraph(
        sources=sources,
        targets=targets,
        weights=weights,
        k_in=k_in[targets],
        k_out=k_out[sources],
        s_in=s_in[targets],
        s_out=s_out[sources],
        symmetric=symmetric,
    )


def _as_square_matrix(W):
    if sparse.issparse(W):
        matrix = W.astype(float, copy=True).tocsr()
        matrix.eliminate_zeros()
        data = matrix.data
    else:
        matrix = np.asarray(W, dtype=float)
        data = matrix

    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("W must be a square adjacency matrix")
    if not np.all(np.isfinite(data)):
        raise ValueError("W must contain only finite weights")
    if np.any(data < 0):
        raise ValueError("W must contain non-negative weights")
    return matrix


def _is_symmetric(matrix) -> bool:
    if sparse.issparse(matrix):
        diff = matrix - matrix.T
        diff.eliminate_zeros()
        return diff.nnz == 0
    return bool(np.array_equal(matrix, matrix.T))


def _nonzero_edges(matrix, symmetric: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if sparse.issparse(matrix):
        edge_matrix = sparse.triu(matrix, format="coo") if symmetric else matrix.tocoo()
        edge_matrix.eliminate_zeros()
        return edge_matrix.row.astype(int), edge_matrix.col.astype(int), edge_matrix.data.astype(float)

    edge_matrix = np.triu(matrix) if symmetric else matrix
    sources, targets = np.nonzero(edge_matrix)
    return sources.astype(int), targets.astype(int), edge_matrix[sources, targets].astype(float)


def _node_degrees_and_strengths(matrix) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if sparse.issparse(matrix):
        nonzero = matrix != 0
        k_in = np.asarray(nonzero.sum(axis=0)).ravel().astype(float)
        k_out = np.asarray(nonzero.sum(axis=1)).ravel().astype(float)
        s_in = np.asarray(matrix.sum(axis=0)).ravel().astype(float)
        s_out = np.asarray(matrix.sum(axis=1)).ravel().astype(float)
        return k_in, k_out, s_in, s_out

    return (
        np.count_nonzero(matrix, axis=0).astype(float),
        np.count_nonzero(matrix, axis=1).astype(float),
        np.sum(matrix, axis=0).astype(float),
        np.sum(matrix, axis=1).astype(float),
    )


def _approx_level(weights: np.ndarray, requested: float) -> float:
    if weights.size and np.any(np.mod(weights, 1) != 0):
        return 0.0
    return float(requested)


def _polya_cdf(
    w: np.ndarray,
    s: np.ndarray,
    k: np.ndarray,
    a: float,
    approx_level: float,
    n_jobs: int,
    progress: bool,
    desc: str,
) -> np.ndarray:
    if w.size == 0:
        return np.array([], dtype=float)
    if a < 0:
        raise ValueError("a must be non-negative")
    if a == 0:
        return stats.binom.cdf(w, s, 1.0 / k)

    p_values = np.full(w.shape, np.nan, dtype=float)
    approximate = _can_use_approximation(w, s, k, a, approx_level)
    p_values[approximate] = _approximate_p_value(w[approximate], s[approximate], k[approximate], a)

    for pos, value in _exact_tail_values(
        [(pos, w[pos], s[pos], k[pos], a) for pos in np.flatnonzero(~approximate)],
        n_jobs=n_jobs,
        progress=progress,
        desc=desc,
    ):
        p_values[pos] = value

    p_values[p_values < 0] = 0.0
    return p_values


def _can_use_approximation(
    w: np.ndarray,
    s: np.ndarray,
    k: np.ndarray,
    a: float,
    level: float,
) -> np.ndarray:
    return (
        (s - w >= level * (((k - 1.0) / a) + 1.0))
        & (w >= level * max(1.0 / a, 1.0))
        & (s >= level * np.maximum(k / a, 1.0))
        & (k >= level * (a - 1.0 + 1e-20))
    )


def _approximate_p_value(w: np.ndarray, s: np.ndarray, k: np.ndarray, a: float) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        return (
            (1.0 / gamma(1.0 / a))
            * (1.0 - w / s) ** ((k - 1.0) / a)
            * ((w * k) / (s * a)) ** ((1.0 / a) - 1.0)
        )


def _exact_tail_values(
    jobs: Iterable[tuple[int, float, float, float, float]],
    n_jobs: int,
    progress: bool,
    desc: str,
) -> Iterable[tuple[int, float]]:
    jobs = list(jobs)
    if not jobs:
        return []
    if n_jobs <= 1:
        return [
            _exact_tail(job)
            for job in tqdm(jobs, total=len(jobs), disable=not progress, desc=desc)
        ]

    with ThreadPoolExecutor(max_workers=n_jobs) as executor:
        return list(
            tqdm(
                executor.map(_exact_tail, jobs),
                total=len(jobs),
                disable=not progress,
                desc=desc,
            )
        )


def _exact_tail(job: tuple[int, float, float, float, float]) -> tuple[int, float]:
    pos, w, s, k, a = job
    x = np.arange(0, int(round(w)), dtype=float)
    A = 1.0 / a
    B = (k - 1.0) / a
    log_terms = (
        gammaln(s + 1.0)
        + betaln(x + A, s - x + B)
        - gammaln(x + 1.0)
        - gammaln(s - x + 1.0)
        - betaln(A, B)
    )
    return pos, float(1.0 - np.sum(np.exp(log_terms)))


def _estimate_a(graph: _PreparedGraph, progress: bool) -> float:
    w = np.concatenate((graph.weights, graph.weights))
    k = np.concatenate((graph.k_out, graph.k_in))
    s = np.concatenate((graph.s_out, graph.s_in))

    keep = k != 1
    w = w[keep]
    k = k[keep]
    s = s[keep]
    if w.size == 0:
        return 0.5

    steps = tqdm(total=2, disable=not progress, desc="ML estimation")
    try:
        first = optimize.least_squares(
            lambda x: np.array([_negative_log_likelihood(w, k, s, float(x[0]))]),
            x0=np.array([0.5]),
            bounds=(np.finfo(float).eps, 15.0),
            max_nfev=2000,
        )
        steps.update(1)

        second = optimize.least_squares(
            lambda x: np.array([_likelihood_derivative(w, k, s, float(x[0]))]),
            x0=first.x,
            bounds=(np.finfo(float).eps, 15.0),
            max_nfev=2000,
            ftol=1e-15,
            xtol=1e-15,
            gtol=1e-15,
        )
        steps.update(1)
    finally:
        steps.close()

    return float(second.x[0])


def _negative_log_likelihood(w: np.ndarray, k: np.ndarray, s: np.ndarray, a: float) -> float:
    p = _polya_pdf(w, s, k, a)
    p[p == 0] = 1e-20
    value = float(np.sum(-np.log(p)))
    return np.sign(value) * 1e100 if np.isinf(value) else value


def _likelihood_derivative(w: np.ndarray, k: np.ndarray, s: np.ndarray, a: float) -> float:
    if a <= 0:
        return 1e100

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        derivative = (a**-2.0) * (
            digamma(a**-1.0)
            + (k - 1.0) * digamma((k - 1.0) / a)
            - k * digamma(k / a)
            + k * digamma((k / a) + s)
            - digamma((a**-1.0) + w)
            - (k - 1.0) * digamma(((k - 1.0) / a) + s - w)
        )
    derivative[np.isnan(derivative)] = 0.0
    value = float(np.sum(derivative))
    return 1e100 if np.isinf(value) else value


def _polya_pdf(w: np.ndarray, s: np.ndarray, k: np.ndarray, a: float) -> np.ndarray:
    if a == 0:
        return stats.binom.cdf(w, s, 1.0 / k)

    A = 1.0 / a
    B = (k - 1.0) / a
    return np.exp(
        gammaln(s + 1.0)
        + betaln(w + A, s - w + B)
        - gammaln(w + 1.0)
        - gammaln(s - w + 1.0)
        - betaln(A, B)
    )
