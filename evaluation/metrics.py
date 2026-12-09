import json
import logging
import math
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from sklearn.base import BaseEstimator, clone
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor

from inference.transforms import standardize_f64
from model.graph_fm import RegressionBins


BASELINES = {
    "class shares": DummyClassifier(strategy="prior"),
    "logistic regression": LogisticRegression(max_iter=1000),
    "gradient boosting": HistGradientBoostingClassifier(random_state=0),
    "random forest": RandomForestClassifier(random_state=0),
    "MLP": MLPClassifier(random_state=0),
    "kNN": KNeighborsClassifier(),
}
REGRESSION_BASELINES = {
    "train mean": DummyRegressor(),
    "ridge": Ridge(),
    "gradient boosting": HistGradientBoostingRegressor(random_state=0),
    "random forest": RandomForestRegressor(random_state=0),
    "MLP": MLPRegressor(random_state=0),
    "kNN": KNeighborsRegressor(),
}

logger = logging.getLogger(__name__)


def standardize_targets(y: torch.Tensor, num_train: int) -> torch.Tensor:
    """Scale a regression target with the mean and std of the first `num_train` targets, the train targets. Classes stay as they are."""
    if not y.is_floating_point():
        return y
    y_train = y[:num_train]
    return (y - y_train.mean()) / y_train.std()


def standardize(x: torch.Tensor, num_train: int) -> torch.Tensor:
    """Drop the features that are constant in the first `num_train` nodes, the train nodes, scale the other features in float64 with the mean and std of the finite train values, and clamp to [-100, 100]."""
    return standardize_f64(x, num_train).float()


def num_classes(y: torch.Tensor) -> int:
    """The number of classes of the targets `y`, 0 for a regression target."""
    return 0 if y.is_floating_point() else int(y.max()) + 1


def is_task(y: torch.Tensor, task: str) -> bool:
    """Whether the targets `y` are of the `task`: regression, binary or multiclass."""
    return {0: "regression", 2: "binary"}.get(num_classes(y), "multiclass") == task


def class_probabilities(logits: torch.Tensor, y_train: torch.Tensor) -> torch.Tensor:
    """Softmax of the logits (num_test, max_classes) over the classes of the train targets only."""
    return logits[:, : num_classes(y_train)].softmax(dim=1)


def one_vs_one_roc_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    """The mean over the pairs of classes in `labels` of the mean ROC-AUC of the scores (num_test, num_classes) of the two classes on the test nodes of the pair: roc_auc_score with multi_class="ovo", also when a class has no test node."""
    pair_scores = []
    for a, b in combinations(np.unique(labels), 2):
        pair = (labels == a) | (labels == b)
        pair_scores.append(
            (
                roc_auc_score(labels[pair] == a, scores[pair, a])
                + roc_auc_score(labels[pair] == b, scores[pair, b])
            )
            / 2
        )
    return float(np.mean(pair_scores))


def classification_metrics(
    probs: torch.Tensor, y_train: torch.Tensor, y_test: torch.Tensor
) -> dict[str, float]:
    """Loss, accuracy, ROC-AUC, loss reduction, and for two classes average precision (AP), of the class probabilities (num_test, num_classes) of one graph.

    The loss clips the probabilities at 1e-6, so that a few confident errors of a baseline do not
    make its loss infinite. The loss reduction is the loss of a class-frequency-weighted flat
    baseline minus the loss of the model. For more than two classes, ROC-AUC is the macro mean over one-to-one
    (see one_vs_one_roc_auc). ROC-AUC and AP need two classes in the test targets, and are left out otherwise.
    """
    loss = -probs[torch.arange(len(y_test)), y_test].clamp(min=1e-6).log().mean()
    class_shares = torch.bincount(y_train, minlength=probs.shape[1]) / len(y_train)
    baseline_loss = -class_shares[y_test].log().mean()
    binary = probs.shape[1] == 2
    labels = y_test.cpu().numpy()
    scores = probs.double().cpu().numpy()
    ranked = len(np.unique(labels)) > 1
    metrics = {
        "loss": loss.item(),
        "accuracy": (probs.argmax(dim=1) == y_test).float().mean().item(),
    }
    if ranked:
        metrics["roc_auc"] = (
            roc_auc_score(labels, scores[:, 1])
            if binary
            else one_vs_one_roc_auc(labels, scores)
        )
    metrics["loss_reduction"] = (baseline_loss - loss).item()
    if binary and ranked:
        metrics["ap"] = average_precision_score(labels, scores[:, 1])
    return metrics


def regression_metrics(
    y_pred: torch.Tensor, y_train: torch.Tensor, y_test: torch.Tensor
) -> dict[str, float]:
    """RMSE and R² of the point predictions (num_test,) of one graph, in the standardized scale of the targets. R² is relative to the mean of the train targets."""
    squared_errors = ((y_pred - y_test) ** 2).mean()
    baseline_squared_errors = ((y_train.mean() - y_test) ** 2).mean()
    return {
        "rmse": squared_errors.sqrt().item(),
        "r2": (1 - squared_errors / baseline_squared_errors).item(),
    }


def bin_metrics(
    probs: torch.Tensor, y_test: torch.Tensor, bins: RegressionBins
) -> dict[str, float]:
    """Loss and loss reduction of the bin probabilities (num_test, num_bins) of a regression target.

    The loss is the cross-entropy of the bin of the target, clipped at 1e-6. The loss
    reduction is the loss of the standard normal, log(num_bins), minus the loss of the model.
    """
    targets = bins.index(y_test)
    loss = -probs[torch.arange(len(y_test)), targets].clamp(min=1e-6).log().mean()
    return {
        "loss": loss.item(),
        "loss_reduction": (math.log(probs.shape[1]) - loss).item(),
    }


def model_metrics(
    logits: torch.Tensor, y: torch.Tensor, num_train: int, bins: RegressionBins
) -> dict[str, float]:
    """Metrics of the logits of the model on the test targets of one graph, the targets `y` after the first `num_train`.

    Classification uses the class probabilities, regression the bin probabilities and their mean.
    """
    logits = logits.to(bins.centers.device)
    y = y.to(logits.device)
    y_train, y_test = y[:num_train], y[num_train:]
    if y.is_floating_point():
        probs = logits.softmax(dim=1)
        return regression_metrics(bins.mean(probs), y_train, y_test) | bin_metrics(
            probs, y_test, bins
        )
    return classification_metrics(class_probabilities(logits, y_train), y_train, y_test)


def task_baselines(y: torch.Tensor) -> dict[str, BaseEstimator]:
    """The scikit-learn baselines of the task of the targets `y`."""
    return REGRESSION_BASELINES if y.is_floating_point() else BASELINES


def baseline_metrics(
    baseline: BaseEstimator, x: torch.Tensor, y: torch.Tensor, num_train: int
) -> dict[str, float]:
    """Metrics of a scikit-learn baseline fitted on the first `num_train` of the features `x` and targets `y` with the default settings. Missing values are 0, the mean."""
    x = x.nan_to_num().numpy()
    y_train, y_test = y[:num_train], y[num_train:]
    fitted = clone(baseline).fit(x[:num_train], y_train.numpy())
    if y.is_floating_point():
        y_pred = torch.from_numpy(fitted.predict(x[num_train:])).float()
        return regression_metrics(y_pred, y_train, y_test)
    probs = torch.from_numpy(fitted.predict_proba(x[num_train:])).float()
    return classification_metrics(probs, y_train, y_test)


def mean_metrics(metrics: list[dict[str, float]]) -> dict[str, float]:
    """Mean of each metric that all the metric dicts have."""
    keys = [key for key in metrics[0] if all(key in m for m in metrics)]
    return {key: sum(m[key] for m in metrics) / len(metrics) for key in keys}


def group_means(records: list[dict[str, object]]) -> dict[str, dict[str, float]]:
    """Mean metrics of each group of graphs, and over all graphs."""
    groups = defaultdict(list)
    for record in records:
        groups[record["group"]].append(record["metrics"])
    results = {group: mean_metrics(metrics) for group, metrics in groups.items()}
    results["mean"] = mean_metrics([record["metrics"] for record in records])
    return results


def format_metrics(metrics: dict[str, float]) -> str:
    """One line with the name and value of each metric."""
    return "  ".join(f"{key} {value:.4f}" for key, value in metrics.items())


def log_evaluation(
    name: str,
    model_name: str,
    step: int,
    records: list[dict[str, object]],
    path: Path,
    metadata: dict[str, object] | None = None,
) -> None:
    """Log the mean metrics of each group of the validation set `name`, and append the record of each graph to the JSON lines file `path`.

    A group whose graphs share no metric, such as the mean over classification and
    regression graphs, is not logged. Optional `metadata` is merged into each JSON line.
    """
    for group, metrics in group_means(records).items():
        if metrics:
            logger.info(f"  {name} {group}: {format_metrics(metrics)}")
    extra = metadata or {}
    with open(path, "a") as f:
        for record in records:
            line = {"set": name, "model": model_name, "step": step, **extra, **record}
            f.write(json.dumps(line) + "\n")
