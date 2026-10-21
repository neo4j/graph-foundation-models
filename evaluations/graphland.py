"""Evaluate TabICL on the node features of a GraphLand dataset, without the graph.

Compare three models on the val and test nodes:
- TabICL end to end, with the train nodes as context.
- A linear model on the TabICL embeddings.
- A linear model on the raw node features.

The val nodes select the regularization of the linear models, so only the test scores are unbiased.

Run:
    uv run python -m evaluations.graphland --name artnet-views --split THI
"""

import argparse
from functools import partial

import numpy as np
from sklearn.metrics import accuracy_score, average_precision_score, r2_score
from sklearn.preprocessing import StandardScaler
from tabicl import TabICLClassifier, TabICLRegressor
from torch_geometric.data import Data
from torch_geometric.datasets import GraphLandDataset

from embedding.use_tabicl import out_of_fold_embeddings, predict_with_embeddings
from evaluations.linear_models import fit_linear, predict, raw_feature_preprocessor

PARTS = ("train", "val", "test")


def load_graphland(
    name: str, split: str
) -> tuple[str, dict[str, tuple[np.ndarray, np.ndarray]], Data]:
    """Return the task, the (features, targets) of the labeled nodes in each part, and one graph.

    The features are raw: no scaling, and categorical features stay as integer codes.
    GraphLandDataset always imputes missing numerical values.
    """
    dataset = GraphLandDataset(
        "data/graphland",
        name,
        split,
        numerical_features_transform=None,
        fraction_features_transform=None,
        categorical_features_transform=None,
        regression_targets_transform=None,
    )
    if split == "THI":
        snapshots = {part: (graph, graph.mask) for part, graph in zip(PARTS, dataset, strict=True)}
    else:
        graph = dataset[0]
        snapshots = {part: (graph, graph[f"{part}_mask"]) for part in PARTS}

    target_type = np.float32 if dataset.task == "regression" else np.int64
    parts = {
        part: (graph.x[mask].numpy(), graph.y[mask].numpy().astype(target_type))
        for part, (graph, mask) in snapshots.items()
    }
    return dataset.task, parts, dataset[0]


def score(task: str, model, y: np.ndarray, prediction: np.ndarray) -> float:
    """Use the GraphLand metrics: AP for binary, accuracy for multiclass, R² for regression."""
    match task:
        case "binary_classification":
            return average_precision_score(y, prediction[:, 1])
        case "multiclass_classification":
            return accuracy_score(y, model.classes_[prediction.argmax(axis=1)])
        case "regression":
            return r2_score(y, prediction)


def evaluate(name: str, split: str, n_estimators: int, n_folds: int) -> None:
    task, parts, graph = load_graphland(name, split)
    X_train, y_train = parts["train"]
    print(
        f"{name} {split} {task}: " + ", ".join(f"{part} {len(y)}" for part, (_, y) in parts.items())
    )

    tabicl_type = TabICLRegressor if task == "regression" else TabICLClassifier
    tabicl = tabicl_type(n_estimators=n_estimators, random_state=0).fit(X_train, y_train)
    tabicl_outputs = {
        part: predict_with_embeddings(tabicl, parts[part][0]) for part in ("val", "test")
    }

    embeddings = {part: embedding for part, (_, embedding) in tabicl_outputs.items()}
    embeddings["train"] = out_of_fold_embeddings(tabicl, X_train, y_train, n_folds)
    regression = task == "regression"
    val_score = partial(score, task)
    embedding_model = fit_linear(
        StandardScaler(),
        regression,
        (embeddings["train"], y_train),
        (embeddings["val"], parts["val"][1]),
        val_score,
    )
    raw_model = fit_linear(
        raw_feature_preprocessor(graph.x_categorical_mask.numpy()),
        regression,
        parts["train"],
        parts["val"],
        val_score,
    )

    for part in ("val", "test"):
        X, y = parts[part]
        scores = {
            "TabICL": score(task, tabicl, y, tabicl_outputs[part][0]),
            "LR on TabICL embeddings": score(
                task, embedding_model, y, predict(embedding_model, embeddings[part])
            ),
            "LR on raw features": score(task, raw_model, y, predict(raw_model, X)),
        }
        for model_name, value in scores.items():
            print(f"{part:>4}  {model_name:<24} {value:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--name", default="artnet-views", choices=list(GraphLandDataset.GRAPHLAND_DATASETS)
    )
    parser.add_argument("--split", default="THI", choices=["RL", "RH", "TH", "THI"])
    parser.add_argument("--n-estimators", type=int, default=2)
    parser.add_argument("--n-folds", type=int, default=5)
    args = parser.parse_args()
    evaluate(args.name, args.split, args.n_estimators, args.n_folds)
