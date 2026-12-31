"""Check the PSSA recurrence and gain bounds by exhaustive enumeration."""
from itertools import combinations, product
from math import comb
import numpy as np

from sampling_sensitivity.probability import summarize, partial_accuracy
from sampling_sensitivity.higher_order import gain_range, copying_gain


def enumerate_curve(scores, labels):
    """Explicitly average over subsets, common states and independent states."""
    h = np.asarray(scores)
    n = h.shape[1]
    if n > 7:
        raise ValueError("Exhaustive validation is limited to seven classes")
    states = np.asarray(list(product(range(3), repeat=n)))
    accuracy = np.array(
        [(h[:, np.arange(n), s].argmax(1) == labels).mean() * 100 for s in states]
    )
    return np.array(
        [
            np.mean(
                [
                    accuracy[(states[:, subset] == a).all(1)].mean()
                    for subset in combinations(range(n), m)
                    for a in range(3)
                ]
            )
            for m in range(n + 1)
        ]
    )


def validate(seed=2312112):
    rng = np.random.default_rng(seed)
    worst = 0.0
    for n in range(2, 7):
        labels = rng.integers(n, size=12)
        curves = []
        for _ in range(2):
            scores = rng.integers(-2, 3, size=(len(labels), n, 3))
            curve = summarize(scores, labels)["curve"]
            exhaustive = enumerate_curve(scores, labels)
            worst = max(worst, np.abs(curve - exhaustive).max())
            np.testing.assert_allclose(curve, exhaustive, rtol=0, atol=1e-10)
            for rho in (0, 0.2, 0.61, 1):
                value, slope = copying_gain(curve, rho)
                np.testing.assert_allclose(
                    partial_accuracy(scores, labels, rho), value, rtol=0, atol=1e-10
                )
                direct = sum(
                    comb(n, m)
                    * curve[m]
                    * (
                        (m * rho ** (m - 1) * (1 - rho) ** (n - m) if m else 0)
                        - ((n - m) * rho**m * (1 - rho) ** (n - m - 1) if m < n else 0)
                    )
                    for m in range(n + 1)
                )
                np.testing.assert_allclose(slope, direct, rtol=0, atol=1e-10)
            curves.append(curve)
        gain = curves[1] - curves[0]
        m = np.arange(n + 1)
        for q in (0, 1 / 6, 0.25, 1):
            result = gain_range(gain, q)
            for side in ("lower", "upper"):
                law = result[side + "_law"]
                np.testing.assert_allclose(
                    [law.sum(), law @ (m * (m - 1) / (n * (n - 1))), law @ gain],
                    [1, q, result[side]],
                    atol=1e-10,
                    rtol=0,
                )
    return worst


if __name__ == "__main__":
    print(f"PSSA maximum recurrence error against enumeration: {validate():.3g} pp")
