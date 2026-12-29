"""Decision rules for sharp paired intervals (Proposition 5)."""
from itertools import combinations
import numpy as np
from .bounds import pair_constraints, subset_bounds, joint_bounds


def select(
    accuracies, *, mode, q=0.25, delta=0.0, required=False, constraints=None, atol=1e-8
):
    """Bound paired gaps and choose a candidate, with zero-based row indices.

    Rows are ordered candidates. Columns are subset sizes 0..N in subset
    mode or the 243 states in joint mode. Optional (B, b) constraints replace
    the default pair marginals in joint mode. All candidates share one law.
    A strict lead exceeds delta plus atol in percentage points. Use atol=0
    for the mathematical threshold, or 1e-8 for the screening experiments.
    """
    v = np.asarray(accuracies, dtype=float)
    if (
        v.ndim != 2
        or len(v) < 2
        or not np.all(np.isfinite(v))
        or np.any((v < -1e-8) | (v > 100 + 1e-8))
        or not np.isfinite(atol)
        or atol < 0
        or not np.isfinite(delta)
        or delta < 0
    ):
        raise ValueError("Check candidate accuracies and nonnegative tolerance")
    if mode == "joint" and v.shape[1] == 243:
        system = pair_constraints(q) if constraints is None else constraints

        def bound(d):
            return joint_bounds(d, constraints=system)

    elif mode == "subset" and constraints is None:
        if v.shape[1] < 3 or not np.allclose(v[:, 0], v[:, 1], rtol=0, atol=1e-9):
            raise ValueError("Each curve must have A_0 = A_1")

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
    certified = bool(margins[best] > delta + atol)  # LP roundoff in percentage points
    return dict(
        lower=lo,
        upper=hi,
        margins=margins,
        regret=np.maximum(0, -margins),
        choice=best if certified or required else None,
        certified=certified,
    )
