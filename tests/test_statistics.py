import numpy as np
from train import bootstrap_ci, permutation_p


def test_confidence_interval():
    y = np.array([0, 0, 1, 1, 0, 1, 0, 1])
    p = np.array([.1, .2, .8, .7, .3, .9, .2, .6])
    lo, hi = bootstrap_ci(y, p, n=100)
    assert 0 <= lo <= hi <= 1


def test_identical_models():
    y = np.array([0, 1, 0, 1])
    p = np.array([.1, .9, .2, .8])
    assert permutation_p(y, p, p, repeats=50) == 1


def test_zero_trials_rejected_before_training():
    import pytest
    from train import train

    with pytest.raises(ValueError, match="trials must be at least 1"):
        train(trials=0)


def test_permutation_p_is_symmetric():
    y = np.array([0, 1, 0, 1])
    better = np.array([.1, .9, .2, .8])
    worse = np.array([.9, .1, .8, .2])
    assert permutation_p(y, better, worse, repeats=100) == permutation_p(
        y, worse, better, repeats=100
    )


def test_bootstrap_interval_is_reproducible_with_same_seed():
    y = np.array([0, 1, 0, 1, 1, 0])
    scores = np.array([.4, .6, .8, .7, .2, .1])
    assert bootstrap_ci(y, scores, n=100, seed=7) == bootstrap_ci(
        y, scores, n=100, seed=7
    )


def test_resampling_requires_valid_inputs():
    import pytest

    labels = np.array([0, 1])
    scores = np.array([.1, .9])
    with pytest.raises(ValueError, match="resamples must be at least 1"):
        bootstrap_ci(labels, scores, n=0)
    with pytest.raises(ValueError, match="both classes"):
        bootstrap_ci(np.zeros(2), scores, n=10)
    with pytest.raises(ValueError, match="repeats must be at least 1"):
        permutation_p(labels, scores, scores, repeats=0)


def test_permutation_test_detects_a_strong_ranking_difference():
    labels = np.tile([0, 1], 20)
    better = np.where(labels == 1, .9, .1)
    worse = 1 - better

    p_value = permutation_p(labels, better, worse, repeats=199, seed=17)

    assert 0 < p_value < .05
