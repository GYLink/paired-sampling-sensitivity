"""Generate matched draws without reading files or fitting an encoder."""
import numpy as np
from .prototype import prototype_scores, _unit


def encode_frames(frames, encoder, *, batch_size=128):
    """Apply a caller-provided fixed encoder to a flat batch of frames."""
    if not len(frames) or batch_size < 1:
        raise ValueError("Use nonempty frames and a positive batch size")
    parts = []
    for i in range(0, len(frames), batch_size):
        batch = frames[i : i + batch_size]
        vectors = np.asarray(encoder(batch))
        if vectors.ndim != 2 or len(vectors) != len(batch):
            raise ValueError("The encoder must return one feature vector per frame")
        parts.append(_unit(vectors))
    return np.concatenate(parts)


def frame_orders(pools, repeats, *, seed):
    """Yield (indices, ordered pools) for shape (3, N, frames, dimensions).

    Random keys match the paper's fixed-pool frame-order generator. Both
    allocations take prefixes of the *same* permutation in each recording.
    """
    pools = np.asarray(pools)
    if (
        pools.ndim != 4
        or pools.shape[0] != 3
        or pools.shape[1] < 2
        or pools.shape[2] < 6
        or not isinstance(repeats, int)
        or repeats < 1
    ):
        raise ValueError("Check pool shape and repetition count")
    rng = np.random.default_rng(seed)
    for _ in range(repeats):
        indices = rng.random(pools.shape[:3]).argsort(axis=-1)
        yield indices, np.take_along_axis(pools, indices[..., None], axis=2)


def matched_orders(pools, queries, labels, external, *, repeats, seed):
    """Yield inputs to paired_analysis. external receives (ordered, queries).

    It returns {611: {name: array}, 332: {name: array}}. For each candidate
    use the same frame order, session convention, query and class positions.
    """
    for _, ordered in frame_orders(pools, repeats, seed=seed):
        reference = prototype_scores(ordered, queries)
        others = external(ordered, queries)
        group = {}
        for k, h in reference.items():
            if "prototype" in others[k]:
                raise ValueError("The name 'prototype' is reserved")
            group[k] = {"prototype": h, **others[k]}
        yield labels, reference, group


def nested_tasks(classes, ways, draws, *, seed=7731):
    """Sorted class subsets, nested only within each permutation (S8.3)."""
    ways = tuple(ways)
    if not ways or min(ways) < 2 or max(ways) > classes or draws < 1:
        raise ValueError("Check task sizes and draw count")
    order = np.random.default_rng(seed).random((draws, classes)).argsort(axis=1)
    return {w: np.sort(order[: 1 if w == classes else draws, :w], axis=1) for w in ways}


def permute_sessions(scores, permutation):
    """Relabel states within each class, holding its score multiset fixed."""
    h = np.asarray(scores)
    p = np.asarray(permutation)
    if (
        h.ndim != 3
        or p.shape != h.shape[1:]
        or p.dtype.kind not in "iu"
        or not np.all(np.sort(p, axis=1) == np.arange(h.shape[2]))
    ):
        raise ValueError("Use one permutation per class")
    return np.take_along_axis(h, p[None, :, :], axis=2)
