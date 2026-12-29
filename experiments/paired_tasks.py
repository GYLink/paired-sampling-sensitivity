"""From fixed-pool features to Algorithm 1 with external candidate scores."""
from argparse import ArgumentParser
import json
import numpy as np

from sampling_sensitivity.analysis import paired_analysis
from sampling_sensitivity.sampling import matched_orders


def evaluate(
    pools, queries, labels, candidates, *, seed=55101, q=0.25, delta=0.0, required=False
):
    """Each named entry contains an ordered sequence for each allocation.

    For each external candidate, pass {611: array, 332: array}. The first
    axis is frame order. Trailing axes are either Q x N x 3, or 243 for
    five-way accuracy vectors. Keep candidate order fixed for tie resolution.
    """
    if not candidates:
        raise ValueError("Supply at least one external candidate")
    sizes = {len(entry[k]) for entry in candidates.values() for k in (611, 332)}
    if len(sizes) != 1:
        raise ValueError("Inconsistent frame-order counts")
    repeats = sizes.pop()
    indices = iter(range(repeats))

    def external(ordered, queries):
        j = next(indices)
        return {
            k: {name: entry[k][j] for name, entry in candidates.items()} for k in (611, 332)
        }

    orders = matched_orders(pools, queries, labels, external, repeats=repeats, seed=seed)
    return paired_analysis(
        orders,
        mode="joint" if pools.shape[1] == 5 else "subset",
        q=q,
        delta=delta,
        required=required,
    )


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument(
        "archive", help="Local features with candidate arrays named NAME_611 and NAME_332"
    )
    p.add_argument("--seed", type=int, default=55101)
    p.add_argument("--q", type=float, default=0.25)
    p.add_argument("--delta", type=float, default=0.0)
    p.add_argument("--required", action="store_true")
    args = p.parse_args()
    with np.load(args.archive, allow_pickle=False) as data:
        names = [key[:-4] for key in data.files if key.endswith("_611")]
        if set(names) != {key[:-4] for key in data.files if key.endswith("_332")}:
            raise ValueError("Supply both allocations for every candidate")
        candidates = {name: {k: data[f"{name}_{k}"] for k in (611, 332)} for name in names}
        result = evaluate(
            data["support"],
            data["queries"],
            data["labels"],
            candidates,
            seed=args.seed,
            q=args.q,
            delta=args.delta,
            required=args.required,
        )
    print(
        json.dumps(result, default=lambda value: value.tolist(), allow_nan=False, indent=2)
    )


if __name__ == "__main__":
    main()
