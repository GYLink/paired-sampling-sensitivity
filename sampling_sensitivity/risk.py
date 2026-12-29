"""Prototype mean squared error and score interventions (Eqs. 3, 4, 7)."""
import numpy as np


def prototype_risk(pools, counts, target, *, permute=False):
    """Risk before prototype normalization. Supply unit features and a fixed target.

    Pools can have different numbers of rows. With permute=True, return the
    mean over all assignments of the counts to the recordings (Proposition 1).
    """
    pools = [np.asarray(p, dtype=float) for p in pools]
    t = np.asarray(target, dtype=float)
    n = np.asarray(counts)
    if t.ndim != 1 or not np.isfinite(t).all() or len(pools) < 2:
        raise ValueError("Supply a target vector and at least two recordings")
    for p in pools:
        if (
            p.ndim != 2
            or len(p) < 2
            or p.shape[1:] != t.shape
            or not np.allclose(np.linalg.norm(p, axis=1), 1)
        ):
            raise ValueError("Each recording must contain at least two unit vectors")
    sizes = np.array([len(p) for p in pools])
    if (
        n.shape != sizes.shape
        or n.dtype.kind not in "iu"
        or np.any(n < 1)
        or np.any(n > sizes)
        or (permute and n.max() > sizes.min())
    ):
        raise ValueError("Infeasible recording counts")
    means = np.stack([p.mean(0) for p in pools])
    variance = np.array([p.var(0, ddof=1).sum() for p in pools])
    k = n.sum()
    w = n / k
    if not permute:
        bias = w @ means - t
        return bias @ bias + (w / k - w**2 / sizes) @ variance
    g = means.var(0, ddof=1).sum()
    f = (variance / sizes).mean()
    bias = means.mean(0) - t
    return bias @ bias + variance.mean() / k - g / len(pools) + (w @ w) * (g - f)


def margin_variance(scores, shift=None):
    """Per-query average margin variances over distinct classes (Eq. 7).

    States are equiprobable. The shift is shared across classes and centered
    here. It may be a state vector or a query-by-state matrix.
    """
    s = np.asarray(scores, dtype=float)
    if s.ndim != 3 or s.shape[1] < 2 or not s.size or not np.isfinite(s).all():
        raise ValueError("Expected finite scores shaped (queries, classes, states)")
    u = s - s.mean(-1, keepdims=True)
    d = u.mean(1)
    h = (
        np.zeros_like(d)
        if shift is None
        else np.broadcast_to(np.asarray(shift, float), d.shape)
    )
    if not np.isfinite(h).all():
        raise ValueError("Expected finite shifts")
    h = h - h.mean(1, keepdims=True)
    n = s.shape[1]
    residual = ((u - d[:, None, :]) ** 2).mean((1, 2))
    return 2 * residual + 2 * ((h - d) ** 2).mean(1), 2 * n * residual / (n - 1)
