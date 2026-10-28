"""The label-free embedding protocol: pseudo-targets and out-of-fold splits.

A label-free embedding runs in-context learning with a feature column as the target. Every
row can be a context row because the pseudo-target is known for all rows. Columns are either
classification pseudo-targets (categorical, or integer-valued with few distinct values) or
regression pseudo-targets. Columns with one distinct value or with more than MAX_CLASSES
categories are not used, nor columns missing in more than MAX_MISSING of the rows. Rows are
embedded out of fold, so a row never has its own target in the context, and a row whose
pseudo-target is missing is never a context row.
"""

from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import (
    GroupKFold,
    KFold,
    StratifiedGroupKFold,
    StratifiedKFold,
)


MAX_CLASSES = 10
MAX_MISSING = 0.5


@dataclass(frozen=True)
class PseudoTarget:
    column: int
    classification: bool


def _pseudo_target_kind(values: np.ndarray, categorical: bool) -> bool | None:
    """Return True for classification, False for regression, None for an unusable column."""
    known = values[~np.isnan(values)]
    distinct = np.unique(known)
    if len(distinct) < 2 or len(known) < (1 - MAX_MISSING) * len(values):
        return None
    few_integers = len(distinct) <= MAX_CLASSES and np.all(
        distinct == np.round(distinct)
    )
    if categorical or few_integers:
        return True if len(distinct) <= MAX_CLASSES else None
    return False


def select_pseudo_targets(
    X: np.ndarray, categorical: np.ndarray, n_targets: int, rng: np.random.Generator
) -> list[PseudoTarget]:
    candidates = []
    for column in range(X.shape[1]):
        kind = _pseudo_target_kind(X[:, column], categorical[column])
        if kind is not None:
            candidates.append(PseudoTarget(column, kind))
    chosen = rng.choice(
        len(candidates), size=min(n_targets, len(candidates)), replace=False
    )
    return [candidates[i] for i in sorted(chosen)]


def pseudo_target_values(
    X: np.ndarray, target: PseudoTarget
) -> tuple[np.ndarray, int | None]:
    """The pseudo-target of each row (class codes or values, NaN if missing) and its classes."""
    y = X[:, target.column].astype(np.float64)
    if not target.classification:
        return y, None
    known = ~np.isnan(y)
    classes, codes = np.unique(y[known], return_inverse=True)
    y[known] = codes
    return y, len(classes)


def split_pseudo_target(
    X: np.ndarray, target: PseudoTarget
) -> tuple[np.ndarray, np.ndarray]:
    """Return the features without the pseudo-target column, and the pseudo-target values."""
    return np.delete(X, target.column, axis=1), pseudo_target_values(X, target)[0]


def fold_splits(
    classification: bool, n_folds: int, y: np.ndarray, groups: np.ndarray | None = None
):
    """Context and query indices per fold. Rows with a missing target are never context.

    Stratified for classification. With groups, all rows of a group share one fold.
    """
    if groups is None:
        splitter = StratifiedKFold if classification else KFold
    else:
        splitter = StratifiedGroupKFold if classification else GroupKFold
    known = ~np.isnan(y.astype(np.float64))
    strata = np.where(known, y, -1) if classification else y
    for context, query in splitter(n_folds, shuffle=True, random_state=0).split(
        y, strata, groups
    ):
        yield context[known[context]], query
