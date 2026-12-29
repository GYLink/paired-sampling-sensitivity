"""S5. Freeze interval warnings, then check them on disjoint queries."""
import numpy as np

from sampling_sensitivity.bounds import joint_bounds, subset_laws


def _evaluate(gaps):
    gaps = np.asarray(gaps, float)
    if gaps.ndim != 2 or not len(gaps) or gaps.shape[1] != 243:
        raise ValueError("Expected one row of 243 paired gaps per comparison")
    laws = subset_laws()
    # All three have q=1/4. The reference uses independent copying, rho=1/2.
    reference = np.array([1, 5, 10, 10, 5, 1]) @ laws / 32
    mixture = 0.75 * laws[0] + 0.25 * laws[5]
    grouped = 0.25 * laws[2] + 0.75 * laws[3]
    endpoints = np.array([joint_bounds(row) for row in gaps])
    return gaps @ np.stack([reference, mixture, grouped]).T, endpoints


def screen(gaps):
    """Flag intervals containing zero. Only validation information enters."""
    values, intervals = _evaluate(gaps)
    return dict(
        values=values,
        intervals=intervals,
        flagged=(intervals[:, 0] <= 0) & (intervals[:, 1] >= 0),
    )


def evaluate_screen(frozen, gaps, *, atol=1e-8):
    """Hold the comparison order fixed. Distinguish reversal from loss of lead."""
    values, intervals = _evaluate(gaps)
    if values.shape != frozen["values"].shape:
        raise ValueError("Validation and test comparisons must match")
    original = frozen["values"][:, 0]
    reversals = original * values[:, 0] < 0
    failed = (np.sign(original)[:, None] * values).min(1) <= atol
    flagged = frozen["flagged"]
    return dict(
        values=values,
        intervals=intervals,
        reversal=reversals,
        failed=failed,
        hits=int((reversals & flagged).sum()),
        missed=int((reversals & ~flagged).sum()),
        false_alarms=int((~reversals & flagged).sum()),
    )
