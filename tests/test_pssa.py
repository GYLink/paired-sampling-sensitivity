"""PSSA public interface and the two cases of Corollary 2."""
import numpy as np
import pytest

import paired_sampling
from sampling_sensitivity import paired_analysis, pssa, select, subset_bounds


def test_pssa_entry_point():
    assert pssa is paired_analysis
    assert paired_sampling.pssa is paired_sampling.paired_analysis is pssa


@pytest.mark.parametrize("same_direction", [True, False])
def test_common_extrema_and_strict_tightening(same_direction):
    # Only the weight on subset size 2 varies in the objective.
    # Both curves have identical values at sizes 0 and 1.
    a = np.array([60.0, 60.0, 68.0, 60.0])
    b = np.array([52.0, 52.0, 56.0 if same_direction else 48.0, 52.0])
    q = 0.25
    la, ua = subset_bounds(a, q)
    lb, ub = subset_bounds(b, q)
    result = select([a, b], mode="subset", q=q)
    low, high = result["lower"][0, 1], result["upper"][0, 1]
    if same_direction:
        # The minimum of a and maximum of b require different laws.
        assert la - ub < low <= high < ua - lb
        np.testing.assert_allclose([low, high], [8.0, 11.0])
    else:
        # A common law attains each pair of opposing extrema.
        np.testing.assert_allclose([low, high], [la - ub, ua - lb])
        np.testing.assert_allclose([low, high], [8.0, 17.0])
