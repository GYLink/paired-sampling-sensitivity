"""Independent checks for Eqs. 1–10 using small finite pools."""
from itertools import combinations, permutations, product

import numpy as np
import pytest
from numpy.testing import assert_allclose as close

from experiments.higher_order_validation import validate
from sampling_sensitivity.prototype import (
    allocation_scores,
    allocation_states,
    prototype_scores,
)
from sampling_sensitivity.probability import (
    eligible_fraction,
    endpoint_accuracy,
    interaction,
    partial_accuracy,
    summarize,
)
from sampling_sensitivity.risk import margin_variance, prototype_risk
from sampling_sensitivity.higher_order import copying_gain


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def test_frame_prefixes_and_scores():
    rng = np.random.default_rng(153)
    x = rng.normal(size=(3, 4, 8, 6))
    q = rng.normal(size=(5, 6))
    scores = prototype_scores(x, q)
    for k, a, b in [(611, 6, 1), (332, 2, 3)]:
        for state in range(3):
            frames = np.concatenate(
                [unit(x[i, :, : a if i == state else b]) for i in range(3)], 1
            )
            close(scores[k][:, :, state], unit(q) @ unit(frames.mean(1)).T)
    assert len(allocation_states((5, 2, 1))) == 6
    assert allocation_scores(x[:2], q, (4, 1)).shape == (5, 4, 2)


def test_finite_population_and_permutation():
    rng = np.random.default_rng(71)
    pools = [unit(rng.normal(size=(n, 4))) for n in [3, 4, 5]]
    target = rng.normal(size=4)
    exact = []
    for counts in permutations((1, 2, 3)):
        subsets = [list(combinations(pool, size)) for pool, size in zip(pools, counts)]
        risk = np.mean(
            [
                np.sum((np.concatenate(sample).mean(0) - target) ** 2)
                for sample in product(*subsets)
            ]
        )
        close(prototype_risk(pools, counts, target), risk, atol=1e-12)
        exact.append(risk)
    close(prototype_risk(pools, (1, 2, 3), target, permute=True), np.mean(exact))
    with pytest.raises(ValueError):
        prototype_risk(pools, (1, 2, 4), target, permute=True)


def test_negative_slope_counterexample():
    pools = [np.array([[1.0], [1.0], [-1.0], [-1.0]])] * 3

    def risk(n):
        return prototype_risk(pools, n, [0.0], permute=True)

    close(risk((2, 2, 1)) - risk((3, 1, 1)), 2 / 75, atol=1e-14)


@pytest.mark.parametrize("n", [2, 3, 5, 10])
def test_margin_variance(n):
    rng = np.random.default_rng(141)
    scores = rng.normal(size=(8, n, 3))
    shift = rng.normal(size=(8, 3))
    independent, shared = margin_variance(scores, shift)
    residual = scores - shift[:, None, :]
    pairs = list(combinations(range(n), 2))
    close(
        independent,
        np.mean(
            [
                (residual[:, i, :, None] - residual[:, j, None, :]).var((1, 2))
                for i, j in pairs
            ],
            0,
        ),
    )
    close(shared, np.mean([(scores[:, i] - scores[:, j]).var(1) for i, j in pairs], 0))
    close(shared, margin_variance(scores)[1])
    optimum = margin_variance(scores, scores.mean(1))[0]
    assert np.all(optimum <= independent + 1e-10)


def test_three_class_illustration():
    h = np.array([[[0, 0], [1, -1], [1, -1]]])
    close(endpoint_accuracy(h, [0]), [25, 50])
    h[0, 2] = [-1, 1]
    close(endpoint_accuracy(h, [0]), [25, 0])


@pytest.mark.parametrize("n", [2, 5, 50, 100])
def test_probability_identity_and_eligibility(n):
    rng = np.random.default_rng(117)
    h = rng.integers(0, 6, size=(19, n, 3))
    y = rng.integers(n, size=len(h))
    s = summarize(h, y, batch_size=3)
    close([s["I"], s["S"]], endpoint_accuracy(h, y), atol=1e-10)
    close(s["curve"][0], s["curve"][1], atol=1e-10)
    close(s["curve"], summarize(h, y)["curve"], atol=1e-10)
    direct = []
    for a, r in product(range(3), repeat=2):
        z = h[:, :, r].copy()
        z[np.arange(len(h)), y] = h[np.arange(len(h)), y, a]
        direct.append((z.argmax(1) == y).mean() * 100)
    close(s["J"], np.mean(direct), atol=1e-11)
    assert abs(s["I"] - s["J"]) <= 100 * 2 / 3 * eligible_fraction(h, y) + 1e-10
    for rho in (0, 0.25, 0.5, 0.75, 1):
        close(copying_gain(s["curve"], rho)[0], partial_accuracy(h, y, rho), atol=1e-10)


def test_interaction_sign_and_ties():
    h = np.zeros((4, 3, 3))
    close(summarize(h, [0, 1, 2, 0])["curve"], 50)
    s = interaction(dict(I=2, J=4, S=7), dict(I=6, J=5, S=9))
    close([s["D"], s["D1"], s["D2"]], [2, 3, -1])


def test_recursion_against_enumeration():
    assert validate() < 1e-10


@pytest.mark.parametrize("labels", [[2], [0.5], [-1], []])
def test_invalid_labels(labels):
    with pytest.raises(ValueError):
        summarize(np.ones((1, 2, 3)), labels)


def test_zero_prototype():
    x = np.ones((3, 2, 6, 1))
    x[:, 0, 1:5] = -1
    with pytest.raises(ValueError):
        prototype_scores(x, [[1.0]])


def test_deletion_with_unequal_counts_and_zero_probabilities():
    from sampling_sensitivity.probability import leave_one_class_out

    rng = np.random.default_rng(84)
    h = rng.integers(-2, 3, size=(19, 5, 3))
    y = np.arange(19) % 5
    gaps = leave_one_class_out(h, y)
    for i in range(5):
        valid = y != i
        labels = y[valid] - (y[valid] > i)
        a, b = endpoint_accuracy(np.delete(h[valid], i, axis=1), labels)
        close(a - b, gaps[i], atol=1e-10)
