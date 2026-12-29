"""Paired Analysis of Sampling Sensitivity in few-shot object recognition.

Implementation of Algorithm 1, using NumPy and SciPy. Inputs are supplied
by the caller. Use the same queries, class order and frame permutations
throughout. Session indices must correspond across classes.

For one order, call prototype_scores on encoded support and query frames
and pass each resulting score array to summarize. For each allocation,
average the summaries over matched orders before calling interaction or
select. Stack the averaged curves of the candidates in a fixed order for
select(..., mode="subset"). For five-way tasks stack matched vectors of
243 assignment accuracies for select(..., mode="joint"). External scoring
functions can supply either score tables or joint assignment accuracies.

Accuracy is in percent. Gaps, regrets and tolerances are percentage points.
"""

from itertools import combinations, product
from math import comb

import numpy as np
from scipy.optimize import linprog


def _unit(x):
    a = np.asarray(x, dtype=float)
    n = np.linalg.norm(a, axis=-1, keepdims=True)
    if not np.all(np.isfinite(n)) or np.any(n == 0):
        raise ValueError("Expected finite, nonzero vectors")
    return a / n


def prototype_scores(support, queries):
    """Return {611: scores, 332: scores} for one matched frame order.

    support has shape (3 sessions, classes, frames, features), with at
    least six ordered frames per session and class. queries is (Q, features).
    Each score table has shape (Q, classes, 3 states).
    """
    x, q = np.asarray(support), np.asarray(queries)
    if (x.ndim != 4 or x.shape[0] != 3 or x.shape[1] < 2 or x.shape[2] < 6
            or q.ndim != 2 or not len(q) or x.shape[-1] != q.shape[-1]):
        raise ValueError("Check the support and query shapes")
    x, q = _unit(x[:, :, :6]), _unit(q)
    result = {}
    for allocation, special, other in ((611, 6, 1), (332, 2, 3)):
        scores = []
        for state in range(3):
            frames = np.concatenate(
                [x[j, :, :(special if j == state else other)] for j in range(3)],
                axis=1,
            )
            scores.append(q @ _unit(frames.mean(axis=1)).T)
        result[allocation] = np.stack(scores, axis=-1)
    return result


def _validate(scores, labels):
    h, y = np.asarray(scores, dtype=float), np.asarray(labels)
    if (h.ndim != 3 or h.shape[2] != 3 or h.shape[1] < 2 or not len(h)
            or not np.all(np.isfinite(h))):
        raise ValueError("Expected finite scores shaped (queries, classes, 3)")
    if (y.shape != (len(h),) or y.dtype.kind not in "iu"
            or np.any(y < 0) or np.any(y >= h.shape[1])):
        raise ValueError("Use one zero-based integer class index per query")
    return h, y


def _coefficients(h, y):
    # Rival win indicators. At equal scores the smaller class index wins.
    n = h.shape[1]
    truth = h[np.arange(len(y)), y, :, None, None]
    other = h[:, None, :, :]
    wins = (truth > other) | (
        (truth == other) & (np.arange(n)[None, None, :, None] > y[:, None, None, None])
    )
    wins[np.arange(len(y)), :, y, :] = True
    j_value = wins.all(axis=2).mean(axis=(1, 2))

    # Axes: query, true state, common state, class.
    shared = wins.transpose(0, 1, 3, 2).astype(float)
    independent = np.broadcast_to(shared.mean(2, keepdims=True), shared.shape).copy()
    independent[np.arange(len(y)), :, :, y] = 1 / 3
    shared[np.arange(len(y)), :, :, y] = np.eye(3)
    z = np.zeros((*shared.shape[:-1], n + 1))
    z[..., 0] = 1
    for j in range(n):
        z[..., 1:j+2] = (z[..., 1:j+2] * independent[..., j, None]
                         + z[..., :j+1] * shared[..., j, None])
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
    return dict(delta_I=i, delta_J=j, delta_S=s, D=i-s, D1=i-j, D2=j-s)


def subset_bounds(values, q=0.25):
    """Sharp bounds at fixed pair inclusion q for uniform sharing subsets."""
    v = np.asarray(values, dtype=float)
    if v.ndim != 1 or v.size < 3 or not np.isfinite(v).all() or not 0 <= q <= 1:
        raise ValueError("Expected a finite length N+1 curve and q in [0,1]")
    n = v.size - 1
    m = np.arange(n + 1, dtype=float)
    x = m * (m - 1) / (n * (n - 1))
    if not np.isclose(v[0], v[1], rtol=0, atol=1e-9):
        raise ValueError("Subset sizes zero and one must agree")

    def lower(y):
        hull = []
        for k in range(n + 1):
            if k == 1:  # Same inclusion probability as m=0.
                continue
            while len(hull) >= 2:
                a, b = hull[-2:]
                if (y[b]-y[a])*(x[k]-x[b]) < (y[k]-y[b])*(x[b]-x[a]):
                    break
                hull.pop()
            hull.append(k)
        return float(np.interp(q, x[hull], y[hull]))

    return lower(v), -lower(-v)


def assignments():
    """Five-way state vectors in lexicographic order, last class varies fastest."""
    return np.array(list(product(range(3), repeat=5)))


def assignment_accuracy(scores, labels):
    """Five-way accuracy per assignment from classwise scores.

    For a joint fit, supply its 243 accuracies directly to select instead.
    """
    h, y = _validate(scores, labels)
    if h.shape[1] != 5:
        raise ValueError("Expected five classes")
    return np.array([100 * (h[:, np.arange(5), state].argmax(1) == y).mean()
                     for state in assignments()])


def pair_constraints(q=0.25):
    """Pairwise state marginals, with q denoting common-subset inclusion."""
    if not 0 <= q <= 1:
        raise ValueError("q must lie in [0,1]")
    states = assignments()
    rows, rhs = [], []
    for i, j in combinations(range(5), 2):
        for a, b in product(range(3), repeat=2):
            rows.append((states[:, i] == a) & (states[:, j] == b))
            rhs.append((1 - q) / 9 + (q / 3 if a == b else 0))
    return np.asarray(rows, dtype=float), np.asarray(rhs)


def _joint_bounds(v, constraints):
    bmat, rhs = constraints
    bmat = np.vstack((bmat, np.ones(len(v))))
    rhs = np.append(rhs, 1.0)

    def lower(c):
        opt = linprog(c, A_eq=bmat, b_eq=rhs, bounds=(0, None), method="highs")
        if not opt.success:
            raise ValueError(opt.message)
        dual = opt.eqlin.marginals
        if (np.max(np.abs(bmat @ opt.x - rhs)) > 1e-7
                or abs(rhs @ dual - opt.fun) > 1e-7
                or np.max(bmat.T @ dual - c) > 1e-7):
            raise ArithmeticError("Failed to verify the bound")
        return opt.fun

    return lower(v), -lower(-v)


def select(accuracies, *, mode, q=0.25, delta=0.0, required=False, constraints=None):
    """Bound paired gaps and choose a candidate, with zero-based row indices.

    Rows are ordered candidates. Columns are subset sizes 0..N in subset
    mode or the 243 states in joint mode. Optional (B, b) constraints replace
    the default pair marginals in joint mode. All candidates share one law.
    """
    v = np.asarray(accuracies, dtype=float)
    if (v.ndim != 2 or len(v) < 2 or not np.all(np.isfinite(v))
            or not np.isfinite(delta) or delta < 0):
        raise ValueError("Check candidate accuracies and nonnegative tolerance")
    if mode == "joint" and v.shape[1] == 243:
        system = pair_constraints(q) if constraints is None else constraints

        def bound(d):
            return _joint_bounds(d, system)
    elif mode == "subset" and constraints is None:
        def bound(d):
            return subset_bounds(d, q)
    else:
        raise ValueError("Use subset curves or joint five-way accuracies")

    lo = np.zeros((len(v), len(v)))
    hi = np.zeros_like(lo)
    for i, j in combinations(range(len(v)), 2):
        lo[i, j], hi[i, j] = bound(v[i] - v[j])
        lo[j, i], hi[j, i] = -hi[i, j], -lo[i, j]
    margins = np.where(np.eye(len(v), dtype=bool), np.inf, lo).min(axis=1)
    best = int(margins.argmax())
    certified = bool(margins[best] > delta + 1e-8)  # LP roundoff in percentage points
    return dict(lower=lo, upper=hi, margins=margins,
                regret=np.maximum(0, -margins),
                choice=best if certified or required else None, certified=certified)


def paired_analysis(orders, *, mode, q=0.25, delta=0.0, required=False, constraints=None):
    """Run the paired analysis on matched orders without embedding classifiers.

    Each order is (labels, reference, candidates). The reference is the
    output of prototype_scores. The candidates mapping has keys 611 and
    332, each containing an ordered mapping from candidate names to
    classwise score tables. In joint mode a candidate may instead supply
    a vector of 243 accuracies in percent, in assignments() order. Include
    the reference in candidates explicitly if it is eligible for selection.

    Use the same classes for all orders. For example, given external
    candidate scores other and prototype scores ref, both keyed by allocation:

        group = {k: {"prototype": ref[k], "other": other[k]} for k in ref}
        result = paired_analysis([(labels, ref, group)], mode="subset")

    Each order has equal weight. Bounds apply to a common law across orders.
    The return value includes the candidate names in the index order used
    by choice, regret, lower and upper. A choice of None means abstention.
    """
    keys = (611, 332)
    totals = {k: np.zeros(3) for k in keys}
    curves = {}
    names, n, count = None, None, 0
    if mode not in ("joint", "subset"):
        raise ValueError("Use joint or subset mode")
    for labels, reference, candidates in orders:
        for k in keys:
            h, y = _validate(reference[k], labels)
            if names is None:
                names, n = tuple(candidates[k]), h.shape[1]
            if tuple(candidates[k]) != names or n != h.shape[1] or len(names) < 2:
                raise ValueError("Keep the same classes and ordered candidates")
            if mode == "joint" and n != 5:
                raise ValueError("Joint mode requires five classes")
            summary = summarize(h, y)
            totals[k] += [summary["I"], summary["J"], summary["S"]]
            rows = []
            for candidate in candidates[k].values():
                a = np.asarray(candidate)
                if mode == "joint" and a.shape == (243,):
                    if not np.all((0 <= a) & (a <= 100)):
                        raise ValueError("Accuracy must be in percent")
                    rows.append(a)
                elif a.shape != h.shape:
                    raise ValueError("Use matched scores for all queries and classes")
                elif mode == "joint":
                    rows.append(assignment_accuracy(a, y))
                else:
                    stats = summary if candidate is reference[k] else summarize(a, y)
                    rows.append(stats["curve"])
            curves[k] = curves.get(k, 0.0) + np.asarray(rows, dtype=float)
        count += 1
    if not count:
        raise ValueError("Supply at least one matched order")
    means = {k: dict(zip("IJS", totals[k] / count)) for k in keys}
    decisions = {k: select(curves[k] / count, mode=mode, q=q, delta=delta,
                           required=required, constraints=constraints) for k in keys}
    return dict(candidates=names, accuracy=means, decisions=decisions,
                **interaction(means[611], means[332]))
