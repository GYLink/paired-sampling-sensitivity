"""Prop. 4 and Eq. 11. Differences are paired before optimization."""
from itertools import combinations, product
import numpy as np
from scipy.optimize import linprog
from .probability import _validate


def subset_bounds(values, q=0.25, *, return_laws=False):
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
                if (y[b] - y[a]) * (x[k] - x[b]) < (y[k] - y[b]) * (x[b] - x[a]):
                    break
                hull.pop()
            hull.append(k)
        right = max(1, int(np.searchsorted(x[hull], q)))
        a, b = hull[right - 1 : right + 1]
        w = (q - x[a]) / (x[b] - x[a])
        law = np.zeros_like(v)
        law[a], law[b] = 1 - w, w
        return float(law @ y), law

    low, minimum = lower(v)
    negative, maximum = lower(-v)
    if return_laws:
        return low, -negative, minimum, maximum
    return low, -negative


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
    return np.array(
        [100 * (h[:, np.arange(5), state].argmax(1) == y).mean() for state in assignments()]
    )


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


def joint_bounds(values, *, q=0.25, constraints=None, return_laws=False):
    """Optimize one paired difference on all 243 states. Optionally return both witnesses."""
    v = np.asarray(values, float)
    if v.shape != (243,) or not np.isfinite(v).all():
        raise ValueError("Expected one gap per assignment")
    if constraints is None:
        constraints = pair_constraints(q)
    bmat, rhs = (np.asarray(a, float) for a in constraints)
    if bmat.shape != (rhs.size, 243) or rhs.ndim != 1:
        raise ValueError("Expected a matrix with 243 columns and one target per row")
    bmat = np.vstack((bmat, np.ones(len(v))))
    rhs = np.append(rhs, 1.0)

    def lower(c):
        opt = linprog(c, A_eq=bmat, b_eq=rhs, bounds=(0, None), method="highs")
        if not opt.success:
            raise ValueError(opt.message)
        dual = opt.eqlin.marginals
        if (
            np.max(np.abs(bmat @ opt.x - rhs)) > 1e-7
            or abs(rhs @ dual - opt.fun) > 1e-7
            or np.max(bmat.T @ dual - c) > 1e-7
        ):
            raise ArithmeticError("Failed to verify the bound")
        return opt.fun, opt.x

    low, minimum = lower(v)
    negative, maximum = lower(-v)
    if return_laws:
        return low, -negative, minimum, maximum
    return low, -negative


def subset_laws():
    """Rows give Pr(assignment | m), m=0..5 for the five-way subset model.

    Count subsets whose selected states all agree with a given common draw.
    With m=0 every draw is compatible, giving the uniform distribution.
    """
    from math import comb

    states = assignments()
    counts = np.stack([(states == a).sum(axis=1) for a in range(3)], axis=1)
    rows = []
    for m in range(6):
        compatible = np.array([sum(comb(int(c), m) for c in row) for row in counts])
        rows.append(compatible / (3 * comb(5, m) * 3 ** (5 - m)))
    return np.array(rows)


def task_bounds(gaps, *, common=True, q=0.25, constraints=None):
    """S4. Optimize the task mean or allow one law per task (equal weights)."""
    rows = np.asarray(gaps, float)
    if rows.ndim != 2 or rows.shape[1] != 243 or len(rows) == 0:
        raise ValueError("Expected tasks by 243 paired differences")
    if common:
        return joint_bounds(rows.mean(0), q=q, constraints=constraints)
    intervals = [joint_bounds(row, q=q, constraints=constraints) for row in rows]
    return tuple(np.mean(intervals, axis=0))


def row_space_error(gap, *, q=0.25, constraints=None):
    """S3. Max projection residual after dropping impossible assignments.

    For the default marginals a mixture of independent and fully shared
    draws is positive everywhere unless q=1. For custom equalities, test
    feasibility per column by maximizing the mass at that assignment.
    """
    v = np.asarray(gap, float)
    if v.shape != (243,) or not np.isfinite(v).all():
        raise ValueError("Expected 243 finite gaps")
    if constraints is None:
        a, _ = pair_constraints(q)
        states = assignments()
        keep = np.ones(243, dtype=bool) if q < 1 else (states == states[:, :1]).all(1)
    else:
        a, b = constraints
        keep = []
        for e in np.eye(243):
            result = linprog(
                -e,
                A_eq=np.vstack((a, np.ones(243))),
                b_eq=np.append(b, 1.0),
                bounds=(0, None),
                method="highs",
            )
            if not result.success:
                raise ValueError(result.message)
            keep.append(-result.fun > 1e-10)
    design = np.vstack((a, np.ones(243)))[:, keep].T
    weights = np.linalg.lstsq(design, v[keep], rcond=None)[0]
    return float(np.max(np.abs(design @ weights - v[keep])))
