"""Measure sampling effects from ordered support pools and fixed queries."""
from argparse import ArgumentParser
import json

import numpy as np

from sampling_sensitivity.higher_order import copying_gain, gain_range
from sampling_sensitivity.probability import interaction, summarize, endpoint_accuracy
from sampling_sensitivity.prototype import prototype_scores
from sampling_sensitivity.sampling import frame_orders, permute_sessions


def sensitivity(
    pools, queries, labels, *, repeats=20, seed=55101, q=0.25, rho=(0, 0.25, 0.5, 0.75, 1)
):
    """Estimate gains on matched frame orders, then bound the mean curve."""
    summaries = {611: [], 332: []}
    draws = []
    for _, ordered in frame_orders(pools, repeats, seed=seed):
        scores = prototype_scores(ordered, queries)
        for k, h in scores.items():
            summaries[k].append(summarize(h, labels))
        draws.append(interaction(summaries[611][-1], summaries[332][-1]))
    curves = {
        k: np.mean([s["curve"] for s in rows], axis=0) for k, rows in summaries.items()
    }
    gain = curves[332] - curves[611]
    gains, slopes = copying_gain(gain, rho)
    span = gain_range(gain, q)
    means = {k: np.mean([r[k] for r in draws]) for k in draws[0]}
    errors = {
        k: np.std([r[k] for r in draws], ddof=1) / np.sqrt(repeats) if repeats > 1 else None
        for k in means
    }
    return dict(
        mean=means,
        mcse=errors,
        order_D=[r["D"] for r in draws],
        gain_curve=gain.tolist(),
        q=q,
        bounds=[span["lower"], span["upper"]],
        rho=list(rho),
        gain=gains.tolist(),
        derivative=slopes.tolist(),
    )


def permutation_control(score_orders, labels, *, draws=500, seed=84204):
    """Permute session labels independently within each object.

    Keep a permutation fixed across allocations, queries and frame orders.
    The central range describes the permutations, not population uncertainty.
    """
    orders = list(score_orders)
    if not orders or draws < 1:
        raise ValueError("Expected nonempty orders and positive draw count")
    n = orders[0][611].shape[1]
    rng = np.random.default_rng(seed)

    def estimate(p):
        effects = []
        for h in orders:
            a, b = [
                endpoint_accuracy(permute_sessions(h[k], p), labels) for k in (611, 332)
            ]
            effects.append((b[0] - a[0]) - (b[1] - a[1]))
        return np.mean(effects)

    observed = estimate(np.tile(np.arange(3), (n, 1)))
    control = np.array([estimate(rng.random((n, 3)).argsort(1)) for _ in range(draws)])
    return dict(
        observed=observed, permuted=control, central=np.quantile(control, [0.025, 0.975])
    )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "features", help="Local NumPy archive with support, queries and labels"
    )
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--seed", type=int, default=55101)
    parser.add_argument("--q", type=float, default=0.25)
    args = parser.parse_args()
    with np.load(args.features, allow_pickle=False) as data:
        result = sensitivity(
            data["support"],
            data["queries"],
            data["labels"],
            repeats=args.repeats,
            seed=args.seed,
            q=args.q,
        )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
