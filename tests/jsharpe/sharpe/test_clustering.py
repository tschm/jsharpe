"""Tests for :mod:`jsharpe.sharpe.clustering` (effective rank, clustering).

Assertions target the documented behaviour and known limiting cases of the
effective rank and the optimal-cluster-count routine.
"""
# ruff: noqa: N806

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from jsharpe import effective_rank, get_random_correlation_matrix, number_of_clusters

# ---- effective_rank ---------------------------------------------------------


def test_effective_rank_limiting_cases():
    """Identity -> full rank, perfectly correlated -> rank 1, plus a pinned intermediate value."""
    assert abs(effective_rank(np.eye(3)) - 3) < 1e-12
    assert abs(effective_rank(np.ones((3, 3))) - 1.0) < 1e-10
    C = np.array([[10, 1, 7], [1, 10, 8], [7, 8, 10]]) / 10
    assert abs(effective_rank(C[:2, :2]) - 2) < 0.02
    assert abs(effective_rank(C) - 1.84) < 0.01


def test_effective_rank_within_bounds():
    """Effective rank of a correlation matrix lies between 1 and its dimension."""
    rng = np.random.default_rng(1)
    C, _, _ = get_random_correlation_matrix(
        number_of_trials=30, effective_number_of_trials=5, number_of_observations=200, noise=0.05, rng=rng
    )
    assert 1 <= effective_rank(C) <= 30


# ---- number_of_clusters -----------------------------------------------------


def test_number_of_clusters_basic():
    """Returns a valid cluster count, a per-k quality dict, and a labels array."""
    rng = np.random.default_rng(7)
    C, _, _ = get_random_correlation_matrix(
        number_of_trials=30, effective_number_of_trials=5, number_of_observations=200, noise=0.05, rng=rng
    )
    np.random.seed(7)  # number_of_clusters' k-means draws from numpy's global state
    n, qualities, labels = number_of_clusters(C, retries=3, max_clusters=10)
    assert 2 <= n <= 10
    assert set(qualities.keys()) == set(range(2, 11))
    assert all(isinstance(q, float) for q in qualities.values())
    assert n == max(qualities, key=lambda x: qualities[x])
    assert labels.shape == (30,)
    assert labels.min() >= 0
    assert labels.max() < n


def test_number_of_clusters_identity_matrix():
    """On an identity correlation matrix a valid k in [2, n-1] is still returned."""
    n = 5
    k, _qualities, labels = number_of_clusters(np.eye(n), retries=2, max_clusters=n - 1)
    assert 2 <= k <= n - 1
    assert labels.shape == (n,)


def test_number_of_clusters_block_structure():
    """A low-noise block-structured matrix recovers approximately the true cluster count."""
    rng = np.random.default_rng(0)
    C, _, true_clusters = get_random_correlation_matrix(
        number_of_trials=20, effective_number_of_trials=4, number_of_observations=500, noise=0.01, rng=rng
    )
    true_k = len(np.unique(true_clusters))
    np.random.seed(0)  # number_of_clusters' k-means draws from numpy's global state
    k, _qualities, _labels = number_of_clusters(C, retries=5, max_clusters=8)
    assert abs(k - true_k) <= 2


def test_number_of_clusters_skips_zero_std_quality(monkeypatch):
    """A k whose silhouette scores have zero spread (std == 0) is skipped, not selected."""

    def fake_kmeans2(data, k, **_kwargs):
        """Return a deterministic cluster assignment: symmetric for k=2, uneven otherwise."""
        labels = np.array([0, 0, 1, 1]) if k == 2 else np.array([0, 1, 2, 0])
        return np.zeros((k, data.shape[1])), labels

    monkeypatch.setattr("scipy.cluster.vq.kmeans2", fake_kmeans2)

    r = 0.2
    C = np.array([[1, 1, r, r], [1, 1, r, r], [r, r, 1, 1], [r, r, 1, 1]], dtype=float)
    n, qualities, labels = number_of_clusters(C, retries=2, max_clusters=3)

    assert qualities[2] == -np.inf  # zero-spread k=2 skipped
    assert n == 3
    assert labels.shape == (4,)


def test_number_of_clusters_raises_when_no_valid_solution():
    """A 2x2 matrix admits no k in [2, n-1], so no clustering is found and it raises."""
    with pytest.raises(RuntimeError, match="No valid clustering solution"):
        number_of_clusters(np.eye(2))


def test_number_of_clusters_rejects_non_correlation_matrix():
    """A matrix with out-of-range entries fails the correlation-matrix precondition."""
    with pytest.raises(ValueError, match="finite correlation matrix"):
        number_of_clusters(np.array([[1.0, 2.0], [2.0, 1.0]]))


@pytest.mark.property
@settings(deadline=None, max_examples=100)
@given(n=st.integers(min_value=2, max_value=8), data=st.data())
def test_effective_rank_within_dimension_bounds(n, data):
    """For any SPD correlation matrix of size n, the effective rank lies in [1, n]."""
    # Build a random SPD matrix and normalise it to a correlation matrix (unit
    # diagonal), which guarantees strictly positive eigenvalues.
    a = np.array(
        data.draw(
            st.lists(
                st.lists(st.floats(min_value=-3.0, max_value=3.0), min_size=n, max_size=n),
                min_size=n,
                max_size=n,
            )
        )
    )
    m = a @ a.T + n * np.eye(n)
    d = np.sqrt(np.diag(m))
    C = m / np.outer(d, d)

    er = effective_rank(C)
    assert np.isfinite(er)
    assert 1.0 - 1e-9 <= er <= n + 1e-9
