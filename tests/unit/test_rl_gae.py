"""Tests for GAE against hand-computed expectations."""

import numpy as np

from graphrl.rl.gae import compute_gae


def test_gae_undiscounted_monte_carlo():
    adv, ret = compute_gae(
        np.array([1.0, 1.0]), np.array([0.0, 0.0]), np.array([0.0, 0.0]),
        last_value=0.0, gamma=1.0, lam=1.0,
    )
    assert np.allclose(adv, [2.0, 1.0])
    assert np.allclose(ret, [2.0, 1.0])


def test_gae_discounted():
    adv, _ = compute_gae(
        np.array([1.0, 1.0]), np.array([0.0, 0.0]), np.array([0.0, 0.0]),
        last_value=0.0, gamma=0.5, lam=0.5,
    )
    assert np.allclose(adv, [1.25, 1.0])


def test_done_blocks_bootstrap():
    adv, _ = compute_gae(
        np.array([1.0, 1.0]), np.array([0.0, 0.0]), np.array([1.0, 0.0]),
        last_value=5.0, gamma=1.0, lam=1.0,
    )
    # terminal at t=0 stops advantage from t=1 leaking back.
    assert np.allclose(adv, [1.0, 6.0])
