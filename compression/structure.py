"""Query-independent page reductions. Input order is the encoder's valid-row order."""

import hashlib

import numpy as np


def random_rows(x, count, key, seed):
    # Per-ID streams keep selections independent of append order and shard boundaries.
    salt = hashlib.sha256(f"{seed}:{key}".encode()).digest()
    rng = np.random.Generator(np.random.PCG64(int.from_bytes(salt[:16], "little")))
    chosen = rng.permutation(len(x))[:count]
    return x[np.sort(chosen)]


def unit(x):
    a = x.astype(np.float32)
    return a / np.linalg.norm(a, axis=1, keepdims=True)


def diverse_rows(x, count):
    """Cosine farthest-first traversal, starting nearest to the page centroid."""
    u = unit(x)
    index = int(np.argmax(np.einsum("ij,j->i", u, u.mean(axis=0))))
    nearest = np.full(len(x), -np.inf, dtype=np.float32)
    selected = np.empty(count, dtype=np.intp)
    for i in range(count):
        selected[i] = index
        # An infinite sentinel keeps even identical rows from being selected twice.
        np.maximum(nearest, np.einsum("ij,j->i", u, u[index]), out=nearest)
        nearest[index] = np.inf
        index = int(np.argmin(nearest))
    return x[np.sort(selected)]


def representatives(sums, fallback):
    # With unit input rows the mean direction is the normalized sum.
    norms = np.linalg.norm(sums, axis=1)
    cancel = norms <= 1e-6
    sums[cancel] = fallback[cancel]
    return unit(sums).astype("f2")


def pool(x, count):
    """Consecutive, balanced groups in valid token order."""
    u = unit(x)
    starts = np.arange(count) * len(x) // count
    return representatives(np.add.reduceat(u, starts, axis=0), u[starts])


def merge(x, count):
    """Assign each non-anchor to its most similar evenly spaced anchor."""
    u = unit(x)
    anchors = (2 * np.arange(count) + 1) * len(x) // (2 * count)
    centers = u[anchors]
    labels = np.empty(len(x), dtype=np.intp)
    for start in range(0, len(x), 64):
        tile = slice(start, start + 64)
        labels[tile] = np.argmax(u[tile] @ centers.T, axis=1)
    # Each anchor owns itself even if two anchors are identical.
    labels[anchors] = np.arange(count)
    sums = np.zeros_like(centers)
    np.add.at(sums, labels, u)
    return representatives(sums, centers)
