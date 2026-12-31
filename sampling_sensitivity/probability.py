"""Conditional recognition probabilities (Eqs. 5, 6, 8 and 9)."""
from math import comb
import numpy as np


def _validate(scores, labels, *, three=True):
    h, y = np.asarray(scores, dtype=float), np.asarray(labels)
    if (
        h.ndim != 3
        or not h.shape[2]
        or (three and h.shape[2] != 3)
        or h.shape[1] < 2
        or not len(h)
        or not np.all(np.isfinite(h))
    ):
        raise ValueError("Check score dimensions and finite values")
    if (
        y.shape != (len(h),)
        or y.dtype.kind not in "iu"
        or np.any(y < 0)
        or np.any(y >= h.shape[1])
    ):
        raise ValueError("Use one zero-based integer class index per query")
    return h, y


def _wins(h, y):
    # Indicators that the true class beats each rival. At equal scores the smaller class index wins.
    n = h.shape[1]
    truth = h[np.arange(len(y)), y, :, None, None]
    other = h[:, None, :, :]
    wins = (truth > other) | (
        (truth == other) & (np.arange(n)[None, None, :, None] > y[:, None, None, None])
    )
    wins[np.arange(len(y)), :, y, :] = True
    return wins


def _coefficients(h, y):
    n = h.shape[1]
    wins = _wins(h, y)
    j_value = wins.all(axis=2).mean(axis=(1, 2))

    # Axes: query, true state, common state, class.
    shared = wins.transpose(0, 1, 3, 2).astype(float)
    independent = np.broadcast_to(shared.mean(2, keepdims=True), shared.shape).copy()
    independent[np.arange(len(y)), :, :, y] = 1 / 3
    shared[np.arange(len(y)), :, :, y] = np.eye(3)
    z = np.zeros((*shared.shape[:-1], n + 1))
    z[..., 0] = 1
    for j in range(n):
        z[..., 1 : j + 2] = (
            z[..., 1 : j + 2] * independent[..., j, None]
            + z[..., : j + 1] * shared[..., j, None]
        )
        z[..., 0] *= independent[..., j]
    scale = np.array([3 * comb(n, m) for m in range(n + 1)], dtype=float)
    return z.sum(axis=(1, 2)) / scale, j_value


def summarize(scores, labels, batch_size=256):
    """Return I, J, S and the subset curve A_m of a classwise score table."""
    h, y = _validate(scores, labels)
    if not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    total, j_total = np.zeros(h.shape[1] + 1), 0.0
    for start in range(0, len(h), batch_size):
        sl = slice(start, start + batch_size)
        curve, j = _coefficients(h[sl], y[sl])
        total += curve.sum(axis=0)
        j_total += j.sum()
    curve = total * (100 / len(h))
    return dict(I=curve[0], J=j_total * 100 / len(h), S=curve[-1], curve=curve)


def interaction(summary611, summary332):
    """Decompose the gain difference into rival sharing and true-class alignment."""
    i, j, s = (summary332[k] - summary611[k] for k in ("I", "J", "S"))
    return dict(delta_I=i, delta_J=j, delta_S=s, D=i - s, D1=i - j, D2=j - s)


def partial_accuracy(scores, labels, rho):
    """Eq. 8, computed directly by conditioning on the common state."""
    if not 0 <= rho <= 1:
        raise ValueError("Copy probability must be in [0,1]")
    h, y = _validate(scores, labels)
    wins = _wins(h, y)
    weights = (1 - rho) / 3 + rho * np.eye(3)
    # Sum over rival states, multiply over rivals, then average over (a, ell).
    factors = wins @ weights
    return 100 * (factors.prod(axis=2) * weights).sum(axis=(1, 2)).mean() / 3


def eligible_fraction(scores, labels):
    """S8.1: probability of the necessary event E, in [0,1]."""
    p = _wins(*_validate(scores, labels)).mean(axis=-1)
    return np.mean((p.min(axis=-1) > 0) & ((p < 1).sum(axis=-1) >= 2))


def endpoint_accuracy(scores, labels):
    """Eq. 5 with any number of equally likely states. Return percentages."""
    h, y = _validate(scores, labels, three=False)
    true = h[np.arange(len(y)), y]
    independent = 0.0
    for t in true.T:
        better = (t[:, None, None] > h) | (
            (t[:, None, None] == h)
            & (np.arange(h.shape[1])[None, :, None] > y[:, None, None])
        )
        better[np.arange(len(y)), y] = True
        independent += better.mean(axis=2).prod(axis=1).mean()
    return np.array([independent / h.shape[2], (h.argmax(1) == y[:, None]).mean()]) * 100


def leave_one_class_out(scores, labels):
    """Return I minus S (pp) after removing each class and its queries.

    Prefix/suffix products are valid when some win probabilities are zero.
    Repeating this for both allocations gives the class-deletion interaction.
    """
    h, y = _validate(scores, labels)
    n = h.shape[1]
    counts = len(y) - np.bincount(y.astype(int), minlength=n)
    if n < 3 or np.any(counts == 0):
        raise ValueError("Need at least two surviving classes and one query")
    wins = _wins(h, y)

    def without_each(x):
        left = np.ones_like(x, dtype=float)
        right = np.ones_like(left)
        left[:, 1:] = np.cumprod(x[:, :-1], axis=1)
        right[:, :-1] = np.cumprod(x[:, 1:][:, ::-1], axis=1)[:, ::-1]
        return left * right

    gap = np.zeros(n)
    for a in range(3):
        outcome = wins[:, a]
        diff = without_each(outcome.mean(2)) - without_each(outcome[:, :, a])
        diff[np.arange(len(y)), y] = 0
        gap += diff.sum(0)
    return 100 * gap / (3 * counts)
