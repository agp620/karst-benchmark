"""Orthogonal variance components on complete, equally weighted factorial designs."""
from itertools import combinations
import numpy as np


def components(cube, axes):
    """Return absolute variance by factor subset for one scalar response."""
    y = np.asarray(cube, dtype=float)
    if y.ndim != len(axes) or len(set(axes)) != len(axes) or not y.size or not np.isfinite(y).all():
        raise ValueError("Supply a finite full factorial array with a unique name per axis")
    centered = y - y.mean()
    index = tuple(range(y.ndim))
    terms = {}
    for size in range(1, y.ndim+1):
        for subset in combinations(index, size):
            rest = tuple(i for i in index if i not in subset)
            marginal = np.var(centered.mean(axis=rest))
            names = tuple(axes[i] for i in subset)
            lower = sum(v for sub, v in terms.items() if set(sub).issubset(names))
            terms[names] = max(0., marginal-lower)
    np.testing.assert_allclose(sum(terms.values()), y.var(), rtol=1e-9, atol=1e-20)
    return terms
