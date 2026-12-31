"""Median runtime of the PSSA recurrence and hull on synthetic scores (S15)."""
from argparse import ArgumentParser
from statistics import median
from time import perf_counter
import numpy as np

from sampling_sensitivity.probability import summarize
from sampling_sensitivity.bounds import subset_bounds


def median_ms(fn, repeats):
    if repeats < 1:
        raise ValueError("Set repeats to a positive integer")
    fn()
    elapsed = []
    for _ in range(repeats):
        start = perf_counter()
        fn()
        elapsed.append(1000 * (perf_counter() - start))
    return median(elapsed)


def benchmark(sizes=(5, 10, 15, 20, 28), repeats=5, seed=34019):
    rng = np.random.default_rng(seed)
    for n in sizes:
        scores = rng.normal(size=(12, n, 3))
        labels = np.arange(12) % n

        def recurrence():
            return summarize(scores, labels)["curve"]

        curve = recurrence()
        yield n, median_ms(recurrence, repeats), median_ms(
            lambda: subset_bounds(curve), repeats
        )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--repeats", default=5, type=int)
    args = p.parse_args()
    print("classes  recurrence_ms  hull_ms")
    for n, t, u in benchmark(repeats=args.repeats):
        print(f"{n:7d}  {t:13.4f}  {u:.4f}")
