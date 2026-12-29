"""Attainability, identifiability and classifier decisions."""
import numpy as np
import pytest
from numpy.testing import assert_allclose as close
from scipy.optimize import linprog

from sampling_sensitivity import assignments, pair_constraints, subset_bounds, select
from sampling_sensitivity.bounds import (
    joint_bounds,
    subset_laws,
    row_space_error,
    task_bounds,
)
from sampling_sensitivity.higher_order import gain_range


@pytest.mark.parametrize("n", [2, 4, 10, 50, 100])
def test_vertical_hull_against_lp(n):
    rng = np.random.default_rng(96 + n)
    v = rng.normal(size=n + 1)
    v[1] = v[0]
    m = np.arange(n + 1)
    x = m * (m - 1) / (n * (n - 1))
    for q in [0, 1 / 6, 0.25, 0.75, 1]:
        lo, hi, left, right = subset_bounds(v, q, return_laws=True)
        for law, value, sign in [(left, lo, 1), (right, hi, -1)]:
            sol = linprog(sign * v, A_eq=np.stack([np.ones(n + 1), x]), b_eq=[1, q])
            assert sol.success and (law >= 0).all() and np.count_nonzero(law) <= 2
            close([law @ v, law @ x, law.sum()], [sol.fun * sign, q, 1], atol=1e-9)


def test_pair_inclusion_need_not_determine_the_gain():
    g = np.array([0.0, 0.0, 1.0, 0.0, 0.0])
    span = gain_range(g, 1 / 6)
    assert not span["identified"]
    close([span["lower"], span["upper"]], [0, 1])
    assert gain_range([3, 3, 4, 6, 9], 0.25)["identified"]
    assert gain_range(g, 0)["identified"]


def test_joint_witnesses_and_row_space():
    h = assignments()
    a, b = pair_constraints()
    assert a.shape == (90, 243)
    close(b[:3], [1 / 6, 1 / 12, 1 / 12])
    pair = (h[:, 0] == h[:, 1]).astype(float)
    close(joint_bounds(pair), [0.5, 0.5])
    assert row_space_error(pair) < 1e-10
    triple = ((h[:, 0] == h[:, 1]) & (h[:, 0] == h[:, 2])).astype(float)
    lo, hi, l, u = joint_bounds(triple, return_laws=True)
    assert hi > lo and row_space_error(triple) > 1e-3
    assert row_space_error(triple, q=1) < 1e-10
    for law, endpoint in [(l, lo), (u, hi)]:
        close(a @ law, b, atol=1e-9)
        close(law @ triple, endpoint, atol=1e-9)
        assert law.min() >= -1e-9


def test_shared_law_and_taskwise_laws():
    v = np.random.default_rng(503).normal(size=243)
    close(task_bounds([v, -v]), [0, 0], atol=1e-9)
    lo, hi = task_bounds([v, -v], common=False)
    assert lo < 0 < hi
    close(
        joint_bounds(v, constraints=(np.eye(243), np.full(243, 1 / 243))),
        [v.mean(), v.mean()],
        atol=1e-9,
    )
    with pytest.raises(ValueError):
        joint_bounds(v, constraints=(np.ones((1, 243)), [2]))


def test_subset_constraints_are_more_restrictive():
    laws = subset_laws()
    close(laws.sum(1), 1)
    close(laws[0], laws[1])
    a, b = pair_constraints()
    for i, j, w in [(0, 5, 0.25), (0, 3, 5 / 6), (2, 4, 0.3)]:
        close(a @ ((1 - w) * laws[i] + w * laws[j]), b, atol=1e-10)
    v = np.random.default_rng(30).normal(size=243)
    l, h = subset_bounds(laws @ v)
    low, high = joint_bounds(v)
    assert low <= l + 1e-8 and high >= h - 1e-8


@pytest.mark.parametrize("mode,width", [("joint", 243), ("subset", 7)])
def test_threshold_regret_and_tie_order(mode, width):
    values = np.ones((3, width)) * 60
    res = select(values, mode=mode)
    assert not res["certified"] and res["choice"] is None
    assert select(values, mode=mode, required=True)["choice"] == 0
    values[1] += 1
    values[2] -= 4
    res = select(values, mode=mode, delta=1)
    assert res["choice"] is None
    close(res["margins"], [-1, 1, -5])
    close(res["regret"], [1, 0, 5])
    close(res["lower"], -res["upper"].T)
    assert select(values, mode=mode, delta=0.99)["choice"] == 1
    assert select(values, mode=mode, delta=1 - 1e-9)["choice"] is None
    assert select(values, mode=mode, delta=1 - 1e-9, atol=0)["choice"] == 1


@pytest.mark.parametrize("q", [-1, 1.1, np.nan])
def test_invalid_probabilities(q):
    with pytest.raises(ValueError):
        subset_bounds([0, 0, 1], q)
    with pytest.raises(ValueError):
        pair_constraints(q)
