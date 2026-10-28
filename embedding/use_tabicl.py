import argparse

import numpy as np
import torch
from sklearn.base import clone, is_classifier
from tabicl import TabICLClassifier, TabICLRegressor
from torch_geometric.data import Data

from embedding.graph_data import GraphTask
from embedding.label_free import fold_splits, select_pseudo_targets, split_pseudo_target
from embedding.relational_data import RelationalTask


TabICL = TabICLClassifier | TabICLRegressor


def predict_with_embeddings(
    model: TabICL, X: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Run a fitted TabICL model on X once.

    Return the predictions (class probabilities for a classifier) and the embeddings
    of shape (n_samples, n_estimators * d_model). An embedding is the input of the
    ICL decoder, with the fitted rows as context.
    """
    n_context = model.n_samples_in_
    hidden = []

    def capture(_module, inputs, _output):
        rows = inputs[0]
        is_full_context_not_hierarchical_class_subset = rows.shape[
            1
        ] == n_context + len(X)
        if is_full_context_not_hierarchical_class_subset:
            hidden.append(rows[:, n_context:].float().cpu())

    handle = model.model_.icl_predictor.decoder.register_forward_hook(capture)
    try:
        predictions = (
            model.predict_proba(X) if is_classifier(model) else model.predict(X)
        )
    finally:
        handle.remove()

    embeddings = torch.cat(hidden).movedim(0, 1).flatten(1).numpy()
    assert embeddings.shape[0] == len(X)
    return predictions, embeddings


def out_of_fold_embeddings(
    model: TabICL,
    X: np.ndarray,
    y: np.ndarray,
    n_folds: int,
    groups: np.ndarray | None = None,
) -> np.ndarray:
    """Embed the training rows without their own labels in the context."""
    embeddings = None
    for context, query in fold_splits(is_classifier(model), n_folds, y, groups):
        fold_model = clone(model).fit(X[context], y[context])
        _, fold_embeddings = predict_with_embeddings(fold_model, X[query])
        if embeddings is None:
            embeddings = np.empty((len(X), fold_embeddings.shape[1]), dtype=np.float32)
        embeddings[query] = fold_embeddings
    return embeddings


def label_free_embeddings(
    X: np.ndarray,
    categorical: np.ndarray,
    n_targets: int,
    n_estimators: int,
    n_folds: int,
    seed: int,
) -> np.ndarray:
    """Embed every row without a task target.

    Each pseudo-target is a feature column that TabICL predicts from the other columns.
    The rows are embedded out of fold, so a row never has its own pseudo-target value in
    the context. The embeddings of all pseudo-targets are concatenated:
    shape (n_rows, n_targets * n_estimators * d_model).
    """
    embeddings = []
    for target in select_pseudo_targets(
        X, categorical, n_targets, np.random.default_rng(seed)
    ):
        X_in, y = split_pseudo_target(X, target)
        tabicl_type = TabICLClassifier if target.classification else TabICLRegressor
        model = tabicl_type(n_estimators=n_estimators, random_state=seed, use_amp=True)
        embeddings.append(out_of_fold_embeddings(model, X_in, y, n_folds))
    return np.concatenate(embeddings, axis=1)


class Runner:
    """TabICL on the node features of a graph. The graph is not used."""

    def __init__(self, data: GraphTask, args: argparse.Namespace, seed: int):
        self.args = args
        self.seed = seed
        self.tabicl_type = (
            TabICLRegressor if data.task == "regression" else TabICLClassifier
        )

    def _fit(self, graph: Data, n_estimators: int) -> TabICL:
        model = self.tabicl_type(
            n_estimators=n_estimators, random_state=self.seed, use_amp=True
        )
        context = graph.train_mask.numpy()
        return model.fit(graph.x.numpy()[context], graph.y.numpy()[context])

    def predict(
        self, graph: Data, nodes: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray | None]:
        model = self._fit(graph, self.args.n_estimators)
        prediction = model.predict_proba if is_classifier(model) else model.predict
        return prediction(graph.x.numpy()[nodes]), getattr(model, "classes_", None)

    def embed(self, graph: Data) -> np.ndarray:
        model = self._fit(graph, self.args.embedding_estimators)
        return predict_with_embeddings(model, graph.x.numpy())[1]

    def out_of_fold(self, graph: Data, nodes: np.ndarray) -> np.ndarray:
        model = self.tabicl_type(
            n_estimators=self.args.embedding_estimators,
            random_state=self.seed,
            use_amp=True,
        )
        X, y = graph.x.numpy()[nodes], graph.y.numpy()[nodes]
        return out_of_fold_embeddings(model, X, y, self.args.n_folds)

    def label_free(self, graph: Data) -> np.ndarray:
        return label_free_embeddings(
            graph.x.numpy(),
            graph.x_categorical_mask.numpy(),
            self.args.pseudo_targets,
            self.args.embedding_estimators,
            self.args.n_folds,
            self.seed,
        )


class RelBenchRunner:
    """TabICL on the typed attributes of the entity row of each example. No related tables."""

    def __init__(self, data: RelationalTask, args: argparse.Namespace, seed: int):
        self.data = data
        self.args = args
        self.seed = seed
        self.tabicl_type = (
            TabICLRegressor if data.task == "regression" else TabICLClassifier
        )
        train = data.examples["train"]
        size = min(args.context_size, len(train.y))
        self.context = np.random.default_rng(seed).choice(
            len(train.y), size, replace=False
        )

    def _model(self, n_estimators: int) -> TabICL:
        return self.tabicl_type(
            n_estimators=n_estimators, random_state=self.seed, use_amp=True
        )

    def _fit(self, n_estimators: int) -> TabICL:
        train = self.data.examples["train"]
        X = self.data.X[train.entity[self.context]]
        return self._model(n_estimators).fit(X, train.y[self.context])

    def _features(self, split: str) -> np.ndarray:
        return self.data.X[self.data.examples[split].entity]

    def predict(self, split: str) -> np.ndarray:
        model = self._fit(self.args.n_estimators)
        prediction = model.predict_proba if is_classifier(model) else model.predict
        return prediction(self._features(split))

    def embed(self, split: str) -> np.ndarray:
        model = self._fit(self.args.embedding_estimators)
        return predict_with_embeddings(model, self._features(split))[1]

    def out_of_fold_train(self) -> np.ndarray:
        train = self.data.examples["train"]
        model = self._model(self.args.embedding_estimators)
        X = self._features("train")
        return out_of_fold_embeddings(
            model, X, train.y, self.args.n_folds, train.entity
        )

    def label_free(self) -> dict[str, np.ndarray]:
        """Embed each distinct entity once; examples of an entity share its embedding."""
        rows = self.data.entity_rows()
        embeddings = label_free_embeddings(
            self.data.X[rows],
            self.data.categorical,
            self.args.pseudo_targets,
            self.args.embedding_estimators,
            self.args.n_folds,
            self.seed,
        )
        return {
            split: embeddings[np.searchsorted(rows, examples.entity)]
            for split, examples in self.data.examples.items()
        }
