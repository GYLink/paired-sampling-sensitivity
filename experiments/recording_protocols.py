"""Leave-one-day-out sampling and matched task construction (S14–S15)."""
from itertools import combinations
import numpy as np


def session_rotations(features, *, repeats=10, seed=55103):
    """Yield frame orders within support sessions and held-out sessions for all 3/5 splits.

    features has axes (session, class, frame, feature). A split reuses both
    objects and sessions from other splits; report it as a sensitivity check.
    """
    x = np.asarray(features)
    if x.ndim != 4 or len(x) != 5 or x.shape[2] < 6 or repeats < 1:
        raise ValueError("Expected five sessions with at least six frames per pool")
    rng = np.random.default_rng(seed)
    for sessions in combinations(range(5), 3):
        held = tuple(i for i in range(5) if i not in sessions)
        for _ in range(repeats):
            order = rng.random((3, *x.shape[1:3])).argsort(-1)
            yield sessions, held, order


def held_day_blocks(
    train, test, *, seed=34018, groups=5, support=8, validation=8, target=24
):
    """Construct the five-way blocks from four days of disjoint frame IDs.

    Inputs are two sequences of four days. Each day lists the same classes
    in the same order. Its entries are pools of unique integer frame IDs.
    The test pools on the three non-held days supply validation queries.
    """
    if (
        len(train) != 4
        or len(test) != 4
        or groups < 1
        or min(support, validation, target) < 1
    ):
        raise ValueError("Expected four days and positive counts")
    n = len(train[0])
    if n < 5 * groups or any(len(d) != n for d in (*train, *test)):
        raise ValueError("Need five distinct classes per group on every day")
    rng = np.random.default_rng(seed)
    from sampling_sensitivity.bounds import subset_laws

    weights = np.array([0.75, 0, 0, 0, 0, 0.25]) @ subset_laws()
    for day in range(4):
        other = [i for i in range(4) if i != day]
        ids = rng.permutation(n)[: 5 * groups].reshape(groups, 5)
        for group, classes in enumerate(ids):
            x = np.array(
                [
                    [rng.choice(train[d][i], support, replace=False) for i in classes]
                    for d in other
                ]
            )
            val = np.concatenate(
                [
                    rng.choice(test[d][i], validation, replace=False)
                    for i in classes
                    for d in other
                ]
            )
            held = np.concatenate(
                [rng.choice(test[day][i], target, replace=False) for i in classes]
            )
            all_ids = np.concatenate((x.ravel(), val, held))
            if np.unique(all_ids).size != len(all_ids):
                raise ValueError("Repeated frame ID within a block")
            # Keep the original random stream aligned across blocks.
            draws = rng.choice(243, 100, p=weights)
            yield dict(
                day=day,
                group=group,
                classes=classes,
                support=x,
                validation=val,
                test=held,
                draws=draws,
            )


def split_thresholds(rows, thresholds=(0, 0.25, 0.5, 1), *, atol=1e-8):
    """S15. Report conditional counts separately from forced-choice regret."""
    margin = np.array([row["margin"] for row in rows])
    test = np.array([row["test_gap"] for row in rows])
    loss = np.array([row["regret"] for row in rows])
    if not len(margin):
        raise ValueError("Expected at least one block")
    for delta in thresholds:
        if not np.isfinite(delta) or delta < 0:
            raise ValueError("Tolerance must be finite and nonnegative")
        keep = margin > delta + atol
        yield dict(
            delta=delta,
            flags=int(keep.sum()),
            abstain=int((~keep).sum()),
            failed=int((keep & (test <= delta + atol)).sum()),
            lost=int((keep & (loss > atol)).sum()),
            mean=float(loss.mean()),
            peak=float(loss.max()),
            conditional=float(loss[keep].mean()) if keep.any() else None,
        )
