"""Uniform subsets, independent copying and Proposition 4."""
import numpy as np
from scipy.stats import binom

from .bounds import subset_bounds


def copying_gain(gain, rho):
    """Return Gamma and its derivative (Eq. 10), for scalar or vector rho."""
    g = np.asarray(gain, float)
    r = np.asarray(rho, float)
    if (
        g.ndim != 1
        or len(g) < 3
        or not np.isfinite(g).all()
        or not np.all((r >= 0) & (r <= 1))
    ):
        raise ValueError("Expected an N+1 gain vector and copying probabilities")
    n = len(g) - 1
    value = binom.pmf(np.arange(n + 1), n, r[..., None]) @ g
    derivative = n * (binom.pmf(np.arange(n), n - 1, r[..., None]) @ np.diff(g))
    return value, derivative


def gain_range(gain, q, *, atol=1e-9):
    """Sharp range and two attaining sampling laws at fixed q.

    The affine test applies to interior q. Both endpoints of [0,1] always
    determine the gain, even for non-affine curves.
    """
    g = np.asarray(gain, float)
    if not np.isfinite(atol) or atol < 0:
        raise ValueError("Invalid tolerance")
    low, high, minimum, maximum = subset_bounds(g, q, return_laws=True)
    n = len(g) - 1
    x = np.arange(n + 1, dtype=float)
    x = x * (x - 1) / (n * (n - 1))
    deviation = float(np.max(np.abs(g - ((1 - x) * g[0] + x * g[-1]))))
    return dict(
        lower=low,
        upper=high,
        lower_law=minimum,
        upper_law=maximum,
        affine_error=deviation,
        identified=q in (0, 1) or deviation <= atol,
    )
