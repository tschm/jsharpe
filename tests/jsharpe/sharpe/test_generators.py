"""Tests for :mod:`jsharpe.sharpe.generators` (synthetic data, autocorrelation).

Assertions target the statistical properties the generators promise: the sample
Sharpe ratio of generated data, recovered autocorrelation, and the shape /
symmetry / clustering structure of random correlation matrices.
"""
# ruff: noqa: N806

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from jsharpe import (
    autocorrelation,
    generate_autocorrelated_non_gaussian_data,
    generate_non_gaussian_data,
    get_random_correlation_matrix,
)


@pytest.mark.parametrize("name", ["gaussian", "mild", "moderate", "severe"])
def test_generate_non_gaussian_data_sr0_shift(name):
    """Generated non-Gaussian data should have a sample SR close to the requested SR0."""
    rng = np.random.default_rng(0)
    X = generate_non_gaussian_data(4000, 1, SR0=0.2, name=name, rng=rng)
    sr = float(X.mean()) / float(X.std(ddof=0))
    assert sr == pytest.approx(0.2, abs=0.05)


def test_generate_non_gaussian_data_rejects_unknown_name():
    """An unknown distribution name is rejected with a ValueError."""
    with pytest.raises(ValueError, match="Unknown distribution name"):
        generate_non_gaussian_data(10, 1, name="does-not-exist")


def test_generate_autocorrelated_non_gaussian_data_recovers_rho():
    """AR(1) non-Gaussian data has mean lag-1 autocorrelation close to the target rho."""
    rng = np.random.default_rng(0)
    N, n, rho = 800, 4, 0.3
    X = generate_autocorrelated_non_gaussian_data(
        N, n, SR0=0.0, name="mild", rho=rho, gaussian_autocorrelation=0.0, rng=rng
    )
    assert X.shape == (N, n)
    assert autocorrelation(X) == pytest.approx(rho, abs=0.08)


def test_generate_autocorrelated_non_gaussian_data_rho_none_uses_gaussian_autocorrelation():
    """When rho is None the gaussian_autocorrelation argument is used instead."""
    rng = np.random.default_rng(42)
    X = generate_autocorrelated_non_gaussian_data(
        200, 2, SR0=0.0, name="gaussian", gaussian_autocorrelation=0.2, rng=rng
    )
    assert X.shape == (200, 2)


def test_get_random_correlation_matrix_structure():
    """Random correlation matrix is symmetric with unit diagonal and in-range cluster labels."""
    rng = np.random.default_rng(1)
    C, X, clusters = get_random_correlation_matrix(
        number_of_trials=30, effective_number_of_trials=5, number_of_observations=200, noise=0.05, rng=rng
    )
    assert C.shape == (30, 30)
    assert X.shape == (200, 30)
    assert clusters.shape == (30,)
    assert np.allclose(C, C.T)
    assert np.allclose(np.diag(C), 1)
    assert np.all(np.abs(C) <= 1)
    assert clusters.min() >= 0
    assert clusters.max() < 5


def test_get_random_correlation_matrix_blocks_are_non_empty():
    """Every one of the requested clusters is populated (no empty block)."""
    rng = np.random.default_rng(3)
    _, _, clusters = get_random_correlation_matrix(
        number_of_trials=40, effective_number_of_trials=6, number_of_observations=100, noise=0.1, rng=rng
    )
    assert len(np.unique(clusters)) == 6


def test_autocorrelation_of_iid_data_is_near_zero():
    """Independent Gaussian columns have mean lag-1 autocorrelation near zero."""
    np.random.seed(42)
    X = np.random.normal(size=(2000, 5))
    assert abs(autocorrelation(X)) < 0.1


@pytest.mark.property
@settings(deadline=None, max_examples=75)
@given(
    seed=st.integers(min_value=0, max_value=2**31 - 1),
    number_of_trials=st.integers(min_value=4, max_value=24),
    effective_number_of_trials=st.integers(min_value=2, max_value=8),
    noise=st.floats(min_value=0.01, max_value=1.0),
)
def test_get_random_correlation_matrix_is_well_formed(seed, number_of_trials, effective_number_of_trials, noise):
    """The generated matrix is a finite, symmetric, unit-diagonal correlation matrix.

    Cluster labels are consistent with the requested block count.
    """
    effective_number_of_trials = min(effective_number_of_trials, number_of_trials)
    rng = np.random.default_rng(seed)

    C, X, clusters = get_random_correlation_matrix(
        number_of_trials=number_of_trials,
        effective_number_of_trials=effective_number_of_trials,
        number_of_observations=60,
        noise=noise,
        rng=rng,
    )

    assert C.shape == (number_of_trials, number_of_trials)
    assert np.all(np.isfinite(C))
    assert np.allclose(C, C.T)  # symmetric
    assert np.allclose(np.diag(C), 1.0)  # unit diagonal
    assert C.min() >= -1.0 - 1e-9
    assert C.max() <= 1.0 + 1e-9
    assert X.shape == (60, number_of_trials)
    assert clusters.shape == (number_of_trials,)
    assert clusters.min() >= 0
    assert clusters.max() < effective_number_of_trials
