"""Use PSSA to compare classifier rankings on matched tasks and held-out sessions."""
from argparse import ArgumentParser
from itertools import combinations
import json

import numpy as np

from sampling_sensitivity.probability import endpoint_accuracy
from sampling_sensitivity.selection import select
from sampling_sensitivity.sampling import nested_tasks


def endpoint_ranking(accuracies, *, atol=1e-9):
    """Candidate rows in tie-priority order, columns I and S, in percent."""
    scores = np.asarray(accuracies, float)
    if (
        scores.ndim != 2
        or len(scores) < 2
        or scores.shape[1] != 2
        or not np.isfinite(scores).all()
        or atol < 0
    ):
        raise ValueError("Supply two matched endpoints per candidate")
    lead = (scores >= scores.max(axis=0) - atol).argmax(axis=0)
    reversals = []
    for i, j in combinations(range(len(scores)), 2):
        a, b = scores[i] - scores[j]
        if (a > atol and b < -atol) or (b > atol and a < -atol):
            reversals.append((i, j))
    i, s = lead
    return dict(
        winners=lead,
        changed=bool(i != s),
        reversals=reversals,
        loss_I_to_S=scores[:, 1].max() - scores[i, 1],
        loss_S_to_I=scores[:, 0].max() - scores[s, 0],
    )


def crossed_tasks(score_orders, labels, *, way, groups=20, tasks=30, seed=7731):
    """S10.3. Cross frame orders with fixed groups of random class subsets.

    Input shape (orders, candidates, queries, classes, states).
    Return cell means (orders, groups, candidates, 2) with I and S last.
    """
    h = np.asarray(score_orders)
    y = np.asarray(labels)
    if h.ndim != 5 or h.shape[2] != len(y) or y.ndim != 1 or y.dtype.kind not in "iu":
        raise ValueError("Incompatible score and label arrays")
    n = h.shape[3]
    if groups < 1 or tasks < 1 or not np.array_equal(np.unique(y), np.arange(n)):
        raise ValueError("Use positive group sizes and queries for every class")
    if way == n:
        groups = tasks = 1
    subsets = nested_tasks(n, [way], groups * tasks, seed=seed)[way]
    result = np.empty((len(h), len(subsets), h.shape[1], 2))
    for col, ids in enumerate(subsets):
        mask = np.isin(y, ids)
        local = np.searchsorted(ids, y[mask])
        for row, order in enumerate(h):
            for i, candidate in enumerate(order):
                result[row, col, i] = endpoint_accuracy(candidate[mask][:, ids, :], local)
    return result.reshape(len(h), groups, tasks, h.shape[1], 2).mean(2)


def held_out(validation, test, *, delta=0, q=0.25, atol=1e-8):
    """Freeze all validation choices before scoring them on held-out queries.

    Arrays are blocks by candidates by 243 assignments. Return the forced
    choice even for abstentions and report its certification separately.
    """
    valid = np.asarray(validation, dtype=float)
    if valid.ndim != 3 or len(valid) == 0:
        raise ValueError("Supply a nonempty series of five-way blocks")
    options = dict(mode="joint", q=q, delta=delta, required=True, atol=atol)
    frozen = [select(block, **options) for block in valid]
    test = np.asarray(test, dtype=float)
    if test.shape != valid.shape:
        raise ValueError("Keep the same blocks, ordered candidates and assignments")
    rows = []
    for decision, block in zip(frozen, test):
        i = decision["choice"]
        other = select(block, **options)
        gap = other["margins"][i]
        rows.append(
            dict(
                choice=i,
                margin=float(decision["margins"][i]),
                certified=decision["certified"],
                test_gap=float(gap),
                retained=bool(decision["certified"] and gap > delta + atol),
                regret=float(other["regret"][i]),
            )
        )
    return rows


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "scores", help="Local NumPy archive with validation and test percentages"
    )
    parser.add_argument("--delta", type=float, default=0)
    parser.add_argument("--q", type=float, default=0.25)
    args = parser.parse_args()
    with np.load(args.scores, allow_pickle=False) as data:
        rows = held_out(data["validation"], data["test"], q=args.q, delta=args.delta)
    print(json.dumps(rows, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
