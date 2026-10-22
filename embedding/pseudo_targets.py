"""Choose feature columns that stand in for a target when no target is known.

A label-free embedding runs in-context learning with a feature column as the target. Every
row can be a context row because the pseudo-target is known for all rows. Columns are either
classification pseudo-targets (categorical, or integer-valued with few distinct values) or
regression pseudo-targets. Columns with one distinct value or with more than MAX_CLASSES
categories are not used.
"""

from dataclasses import dataclass

import numpy as np

MAX_CLASSES = 10


@dataclass(frozen=True)
class PseudoTarget:
    column: int
    classification: bool


def pseudo_target_kind(values: np.ndarray, categorical: bool) -> bool | None:
    """Return True for classification, False for regression, None for an unusable column."""
    distinct = np.unique(values)
    if len(distinct) < 2:
        return None
    few_integers = len(distinct) <= MAX_CLASSES and np.all(distinct == np.round(distinct))
    if categorical or few_integers:
        return True if len(distinct) <= MAX_CLASSES else None
    return False


def select_pseudo_targets(
    X: np.ndarray, categorical: np.ndarray, n_targets: int, rng: np.random.Generator
) -> list[PseudoTarget]:
    candidates = []
    for column in range(X.shape[1]):
        kind = pseudo_target_kind(X[:, column], categorical[column])
        if kind is not None:
            candidates.append(PseudoTarget(column, kind))
    chosen = rng.choice(len(candidates), size=min(n_targets, len(candidates)), replace=False)
    return [candidates[i] for i in sorted(chosen)]


def split_pseudo_target(X: np.ndarray, target: PseudoTarget) -> tuple[np.ndarray, np.ndarray]:
    """Return the features without the pseudo-target column, and the pseudo-target values."""
    y = X[:, target.column]
    if target.classification:
        y = np.unique(y, return_inverse=True)[1]
    return np.delete(X, target.column, axis=1), y
