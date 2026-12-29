"""Integration checks. All inputs are constructed in memory or a temporary directory."""
import json
import sys

import numpy as np
import pytest
from numpy.testing import assert_allclose as close

import paired_sampling as legacy
from examples.synthetic_example import make_task, run
from experiments import sampling_sensitivity, ranking_stability
from experiments.computational_efficiency import benchmark
from experiments.disjoint_queries import evaluate_screen, screen
from experiments.recording_protocols import (
    held_day_blocks,
    session_rotations,
    split_thresholds,
)
from experiments.sampling_sensitivity import permutation_control
from experiments.ranking_stability import crossed_tasks, endpoint_ranking, held_out
from sampling_sensitivity import (
    paired_analysis,
    prototype_scores,
    assignment_accuracy,
    select,
    summarize,
)
from sampling_sensitivity.sampling import (
    encode_frames,
    frame_orders,
    nested_tasks,
    permute_sessions,
)


def test_encoding_and_matching():
    x, q, _ = make_task(5)
    unit = encode_frames(q, lambda z: z, batch_size=3)
    close(np.linalg.norm(unit, axis=1), 1)
    indices, ordered = next(frame_orders(x, 1, seed=55101))
    expected = np.random.default_rng(55101).random((1, *x.shape[:3], 1)).argsort(3)[0]
    np.testing.assert_array_equal(indices, expected[..., 0])
    close(ordered, np.take_along_axis(x, expected, axis=2))
    for row in indices.reshape(-1, x.shape[2]):
        np.testing.assert_array_equal(np.sort(row), np.arange(x.shape[2]))
    assert legacy.paired_analysis is paired_analysis


@pytest.mark.parametrize("n", [5, 10])
def test_synthetic_branches(n):
    result = run(n)
    assert result["candidates"] == ("prototype", "synthetic")
    close(result["D"], result["D1"] + result["D2"])
    close(result["D"], result["order_D"].mean())
    close(result["mcse_D"], result["order_D"].std(ddof=1) / 2)
    close(result["gain_curve"][[0, -1]], [result["delta_I"], result["delta_S"]])


@pytest.mark.parametrize("mode", ["subset", "joint"])
def test_single_law_across_orders(mode):
    rng = np.random.default_rng(99)
    x, q, y = make_task(5)
    orders = []
    expected = {611: [], 332: []}
    for _, p in frame_orders(x, 3, seed=121):
        ref = prototype_scores(p, q)
        others = {}
        for k, h in ref.items():
            other = rng.integers(-1, 2, size=h.shape)
            if mode == "joint":
                rows = [assignment_accuracy(z, y) for z in (h, other)]
                other = rows[1]
            else:
                rows = [summarize(z, y)["curve"] for z in (h, other)]
            expected[k].append(rows)
            others[k] = {"a": h, "b": other}
        orders.append((y, ref, others))
    res = paired_analysis(orders, mode=mode)
    for k in expected:
        gold = select(np.mean(expected[k], axis=0), mode=mode)
        close(res["decisions"][k]["lower"], gold["lower"])
    orders[-1][2][332] = {"b": ref[332], "a": ref[332]}
    with pytest.raises(ValueError):
        paired_analysis(orders, mode=mode)


def test_task_subsets_and_permutations():
    x, q, y = make_task(6)
    h = prototype_scores(x, q)
    tasks = nested_tasks(6, [2, 4, 6], 4, seed=11)
    assert len(tasks[6]) == 1
    for small, large in zip(tasks[2], tasks[4]):
        assert set(small) <= set(large)
    v = permutation_control([h], y, draws=5, seed=13)
    assert v["permuted"].shape == (5,)
    perm = np.tile([1, 2, 0], (6, 1))
    close(
        summarize(permute_sessions(h[611], perm), y)["curve"], summarize(h[611], y)["curve"]
    )
    with pytest.raises(ValueError):
        permute_sessions(h[611], np.zeros((6, 3), int))
    scores = np.array([[h[611], h[332]]] * 2)
    cells = crossed_tasks(scores, y, way=4, groups=2, tasks=3)
    assert cells.shape == (2, 2, 2, 2)
    close(cells[0], cells[1])
    assert crossed_tasks(scores, y, way=6).shape == (2, 1, 2, 2)


def test_ranking_changes_below_first_place():
    result = endpoint_ranking([[80, 80], [65, 60], [62, 63]])
    assert not result["changed"] and result["reversals"] == [(1, 2)]
    swapped = endpoint_ranking([[88, 70], [86, 76]])
    assert swapped["changed"]
    close([swapped["loss_I_to_S"], swapped["loss_S_to_I"]], [6, 2])


def test_split_construction():
    data = np.arange(2 * 4 * 28 * 30).reshape(2, 4, 28, 30)
    blocks = list(held_day_blocks(*data))
    assert len(blocks) == 20
    for b in blocks:
        assert b["support"].shape == (3, 5, 8)
        assert not set(b["validation"]) & set(b["test"])
        assert set(b["test"]) <= set(data[1, b["day"]].ravel())
    x = np.zeros((5, 6, 8, 4))
    splits = list(session_rotations(x, repeats=2))
    assert len(splits) == 20
    for train, held, order in splits:
        assert set(train).isdisjoint(held) and order.shape == (3, 6, 8)


def test_frozen_choice_is_not_reoptimized():
    scores = np.ones((2, 2, 243)) * 30
    scores[0, 0] += 2
    rows = held_out(scores, scores[:, ::-1, :])
    assert rows[0]["choice"] == 0 and rows[0]["certified"] and not rows[0]["retained"]
    close(rows[0]["regret"], 2)
    assert rows[1]["choice"] == 0 and not rows[1]["certified"]
    low, high = split_thresholds(rows, [0, 3])
    assert low["flags"] == low["failed"] == low["lost"] == 1
    assert high["conditional"] is None and high["abstain"] == 2


def test_disjoint_screen_and_reversals():
    x = np.ones((3, 243))
    x[0] = 0
    frozen = screen(x)
    before = frozen["values"].copy()
    check = evaluate_screen(frozen, -x)
    close(frozen["values"], before)
    assert check["missed"] == 2 and check["false_alarms"] == 1


def test_command_line_inputs(tmp_path, monkeypatch, capsys):
    x, q, y = make_task(4)
    path = tmp_path / "features.npz"
    np.savez(path, support=x, queries=q, labels=y)
    monkeypatch.setattr(sys, "argv", ["experiment", str(path), "--repeats", "1"])
    sampling_sensitivity.main()
    assert json.loads(capsys.readouterr().out)["mcse"]["D"] is None
    path = tmp_path / "blocks.npz"
    scores = np.ones((2, 2, 243))
    np.savez(path, validation=scores, test=scores)
    monkeypatch.setattr(sys, "argv", ["experiment", str(path)])
    ranking_stability.main()
    assert len(json.loads(capsys.readouterr().out)) == 2
    assert next(benchmark([4], repeats=1))[0] == 4


@pytest.mark.parametrize("n", [5, 8])
def test_paired_command(n, tmp_path, monkeypatch, capsys):
    from experiments import paired_tasks

    x, q, y = make_task(n)
    path = tmp_path / "external.npz"
    shape = (2, 243) if n == 5 else (2, len(q), n, 3)
    mock = np.zeros(shape)
    np.savez(path, support=x, queries=q, labels=y, other_611=mock, other_332=mock)
    monkeypatch.setattr(sys, "argv", ["experiment", str(path), "--required"])
    paired_tasks.main()
    result = json.loads(capsys.readouterr().out)
    assert result["candidates"] == ["prototype", "other"]
    assert result["decisions"]["611"]["choice"] in (0, 1)
    close(result["D"], result["D1"] + result["D2"])
