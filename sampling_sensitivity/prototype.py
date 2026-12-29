"""Matched prototype scores (Eqs. 1–2)."""
import numpy as np


def _unit(x):
    a = np.asarray(x, dtype=float)
    n = np.linalg.norm(a, axis=-1, keepdims=True)
    if not np.all(np.isfinite(n)) or np.any(n == 0):
        raise ValueError("Expected finite, nonzero vectors")
    return a / n


def allocation_states(counts):
    """Distinct count assignments. For 611/332 the state is the exceptional session."""
    from itertools import permutations

    counts = tuple(counts)
    if len(counts) < 2 or any(
        not isinstance(k, (int, np.integer)) or k < 1 for k in counts
    ):
        raise ValueError("Each recording must contribute at least one frame")
    if len(counts) == 3 and len(set(counts)) == 2:
        special = next(k for k in counts if counts.count(k) == 1)
        other = next(k for k in counts if k != special)
        return [(tuple(special if i == j else other for i in range(3))) for j in range(3)]
    return sorted(set(permutations(counts)))


def allocation_scores(support, queries, counts):
    """Cosine scores for all permutations of one quota vector (Eqs. 1–2)."""
    x, q = np.asarray(support), np.asarray(queries)
    states = allocation_states(counts)
    if (
        x.ndim != 4
        or len(x) != len(states[0])
        or x.shape[2] < max(states[0])
        or q.ndim != 2
        or not len(q)
        or x.shape[1] < 2
        or x.shape[-1] != q.shape[-1]
    ):
        raise ValueError("Incompatible quotas, ordered pools or query features")
    x, q = _unit(x[:, :, : max(states[0])]), _unit(q)
    return _score_states(x, q, states)


def _score_states(x, q, states):
    scores = []
    for counts in states:
        frames = np.concatenate([x[j, :, :k] for j, k in enumerate(counts)], axis=1)
        scores.append(q @ _unit(frames.mean(axis=1)).T)
    return np.stack(scores, axis=-1)


def prototype_scores(support, queries):
    """Return {611: scores, 332: scores} for one matched frame order.

    support has shape (3 sessions, classes, frames, features), with at
    least six ordered frames per session and class. queries is (Q, features).
    Each score table has shape (Q, classes, 3 states).
    """
    x, q = np.asarray(support), np.asarray(queries)
    if (
        x.ndim != 4
        or x.shape[0] != 3
        or x.shape[1] < 2
        or x.shape[2] < 6
        or q.ndim != 2
        or not len(q)
        or x.shape[-1] != q.shape[-1]
    ):
        raise ValueError("Check the support and query shapes")
    x, q = _unit(x[:, :, :6]), _unit(q)
    return {
        k: _score_states(x, q, allocation_states(counts))
        for k, counts in ((611, (6, 1, 1)), (332, (3, 3, 2)))
    }
