"""Matched task aggregation and selection (Algorithm 1)."""
import numpy as np
from .probability import _validate, summarize, interaction
from .bounds import assignment_accuracy
from .selection import select


def paired_analysis(
    orders, *, mode, q=0.25, delta=0.0, required=False, constraints=None, atol=1e-8
):
    """Run the paired analysis on matched orders without embedding classifiers.

    Each order is (labels, reference, candidates). The reference is the
    output of prototype_scores. The candidates mapping has keys 611 and
    332, each containing an ordered mapping from candidate names to
    classwise score tables. In joint mode a candidate may instead supply
    a vector of 243 accuracies in percent, in assignments() order. Include
    the reference in candidates explicitly if it is eligible for selection.

    Use the same classes for all orders. For example, given external
    candidate scores other and prototype scores ref, both keyed by allocation:

        group = {k: {"prototype": ref[k], "other": other[k]} for k in ref}
        result = paired_analysis([(labels, ref, group)], mode="subset")

    Each order has equal weight. Bounds apply to a common law across orders.
    The return value includes the candidate names in the index order used
    by choice, regret, lower and upper. A choice of None means abstention.
    """
    keys = (611, 332)
    totals = {k: np.zeros(3) for k in keys}
    curves = {}
    ref_curves = {}
    draws = []
    names, n, count = None, None, 0
    if mode not in ("joint", "subset"):
        raise ValueError("Use joint or subset mode")
    for labels, reference, candidates in orders:
        for k in keys:
            h, y = _validate(reference[k], labels)
            if names is None:
                names, n = tuple(candidates[k]), h.shape[1]
            if tuple(candidates[k]) != names or n != h.shape[1] or len(names) < 2:
                raise ValueError("Keep the same number of classes and ordered candidates")
            if mode == "joint" and n != 5:
                raise ValueError("Joint mode requires five classes")
            summary = summarize(h, y)
            totals[k] += [summary["I"], summary["J"], summary["S"]]
            ref_curves[k] = ref_curves.get(k, 0.0) + summary["curve"]
            if k == 611:
                previous = summary
            else:
                draws.append(interaction(previous, summary))
            rows = []
            for candidate in candidates[k].values():
                a = np.asarray(candidate)
                if mode == "joint" and a.shape == (243,):
                    if not np.all((0 <= a) & (a <= 100)):
                        raise ValueError("Accuracy must be in percent")
                    rows.append(a)
                elif a.shape != h.shape:
                    raise ValueError("Use matched scores for all queries and classes")
                elif mode == "joint":
                    rows.append(assignment_accuracy(a, y))
                else:
                    stats = summary if candidate is reference[k] else summarize(a, y)
                    rows.append(stats["curve"])
            curves[k] = curves.get(k, 0.0) + np.asarray(rows, dtype=float)
        count += 1
    if not count:
        raise ValueError("Supply at least one matched order")
    means = {k: dict(zip("IJS", totals[k] / count)) for k in keys}
    decisions = {
        k: select(
            curves[k] / count,
            mode=mode,
            q=q,
            delta=delta,
            required=required,
            constraints=constraints,
            atol=atol,
        )
        for k in keys
    }
    gain = (ref_curves[332] - ref_curves[611]) / count
    order_d = np.array([row["D"] for row in draws])
    return dict(
        candidates=names,
        accuracy=means,
        decisions=decisions,
        gain_curve=gain,
        order_D=order_d,
        mcse_D=order_d.std(ddof=1) / np.sqrt(count) if count > 1 else None,
        **interaction(means[611], means[332])
    )
