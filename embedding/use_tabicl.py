import numpy as np
import torch
from sklearn.base import clone, is_classifier
from sklearn.model_selection import KFold, StratifiedKFold
from tabicl import TabICLClassifier, TabICLRegressor

TabICL = TabICLClassifier | TabICLRegressor


def predict_with_embeddings(model: TabICL, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Run a fitted TabICL model on X once.

    Return the predictions (class probabilities for a classifier) and the embeddings
    of shape (n_samples, n_estimators * d_model). An embedding is the input of the
    ICL decoder, with the fitted rows as context.
    """
    n_context = model.n_samples_in_
    hidden = []

    def capture(_module, inputs, _output):
        rows = inputs[0]
        is_full_context_not_hierarchical_class_subset = rows.shape[1] == n_context + len(X)
        if is_full_context_not_hierarchical_class_subset:
            hidden.append(rows[:, n_context:].float().cpu())

    handle = model.model_.icl_predictor.decoder.register_forward_hook(capture)
    try:
        predictions = model.predict_proba(X) if is_classifier(model) else model.predict(X)
    finally:
        handle.remove()

    embeddings = torch.cat(hidden).movedim(0, 1).flatten(1).numpy()
    assert embeddings.shape[0] == len(X)
    return predictions, embeddings


def out_of_fold_embeddings(model: TabICL, X: np.ndarray, y: np.ndarray, n_folds: int) -> np.ndarray:
    """Embed the training rows without their own labels in the context."""
    folds = (
        StratifiedKFold(n_folds, shuffle=True, random_state=0)
        if is_classifier(model)
        else KFold(n_folds, shuffle=True, random_state=0)
    )
    embeddings = None
    for context, query in folds.split(X, y):
        fold_model = clone(model).fit(X[context], y[context])
        _, fold_embeddings = predict_with_embeddings(fold_model, X[query])
        if embeddings is None:
            embeddings = np.empty((len(X), fold_embeddings.shape[1]), dtype=np.float32)
        embeddings[query] = fold_embeddings
    return embeddings
