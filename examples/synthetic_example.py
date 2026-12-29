"""Run both branches on generated features and external candidate scores."""
import numpy as np
from sampling_sensitivity import paired_analysis, assignment_accuracy
from sampling_sensitivity.sampling import matched_orders
from experiments.sampling_sensitivity import sensitivity


def make_task(classes, seed=42):
    """Generate correlated features for three sessions, in memory only."""
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(classes, 16))
    shift = rng.normal(size=(3, 1, 1, 16))
    support = centers[None, :, None, :] + shift + rng.normal(size=(3, classes, 8, 16))
    labels = np.repeat(np.arange(classes), 4)
    queries = centers[labels] + rng.normal(size=(len(labels), 16))
    return support, queries, labels


def run(classes, seed=42, repeats=4):
    support, queries, y = make_task(classes, seed)
    mode = "joint" if classes == 5 else "subset"
    rng = np.random.default_rng(seed + 1)

    def external(ordered, queries):
        # Mock external outputs, independent of labels. No model is trained.
        h = rng.normal(size=(len(queries), classes, 3))
        out = {}
        for k in (611, 332):
            s = h + rng.normal(scale=0.1, size=h.shape)
            out[k] = {"synthetic": assignment_accuracy(s, y) if mode == "joint" else s}
        return out

    orders = matched_orders(support, queries, y, external, repeats=repeats, seed=seed)
    result = paired_analysis(orders, mode=mode, delta=0.5)
    check = sensitivity(support, queries, y, repeats=repeats, seed=seed)
    np.testing.assert_allclose(check["mean"]["D"], result["D"], atol=1e-10)
    return result


if __name__ == "__main__":
    for n in (5, 10):
        out = run(n)
        print(f"{n} classes: D = {out['D']:.4f} pp, paired MCSE = {out['mcse_D']:.4f} pp")
        for k, row in out["decisions"].items():
            i = row["choice"]
            name = out["candidates"][i] if i is not None else "abstain"
            print(
                f"  {k}  gap [{row['lower'][0,1]:.3f}, {row['upper'][0,1]:.3f}] pp  {name}"
            )
