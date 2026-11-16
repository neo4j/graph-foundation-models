import json
import logging
import math
import random
import warnings
from collections import defaultdict
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.base import BaseEstimator, clone
from sklearn.datasets import (
    fetch_california_housing,
    fetch_openml,
    load_breast_cancer,
    load_diabetes,
    load_digits,
    load_iris,
    load_wine,
)
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor

from model.graph_fm import GraphFM
from model.tabular_fm import RegressionBins
from priors.generate_table import TableGenerator


PRIOR_TABLES_DIR = Path(__file__).parents[1] / "data" / "validation" / "prior"
TALENT_DIR = Path(__file__).parents[1] / "data" / "talent"
PRIOR_FEATURE_RANGES = {"few features": (2, 10), "many features": (30, 100)}
PRIOR_TASKS = ("binary", "multiclass", "regression")
PRIOR_NUM_ROWS = (128, 215, 362, 609, 1024, 2048, 4096)
PRIOR_TABLES_PER_NUM_ROWS = 5
REAL_DATASETS = {
    "iris": partial(load_iris, return_X_y=True),
    "wine": partial(load_wine, return_X_y=True),
    "breast cancer": partial(load_breast_cancer, return_X_y=True),
    "digits": partial(load_digits, return_X_y=True),
    "diabetes": partial(fetch_openml, data_id=37, return_X_y=True, as_frame=False),
    "banknote": partial(fetch_openml, data_id=1462, return_X_y=True, as_frame=False),
    "vehicle": partial(fetch_openml, data_id=54, return_X_y=True, as_frame=False),
    "segment": partial(fetch_openml, data_id=40984, return_X_y=True, as_frame=False),
}
REAL_REGRESSION_DATASETS = {
    "diabetes progression": partial(load_diabetes, return_X_y=True),
    "california housing": partial(fetch_california_housing, return_X_y=True),
    "cpu small": partial(fetch_openml, data_id=562, return_X_y=True, as_frame=False),
}
MAX_REAL_ROWS = 4000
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

Table = tuple[str, torch.Tensor, torch.Tensor, int]

logger = logging.getLogger(__name__)


def standardize_targets(y: torch.Tensor, num_train: int) -> torch.Tensor:
    """Scale a regression target with the mean and std of the train rows. Classes stay as they are."""
    if not y.is_floating_point():
        return y
    y_train = y[:num_train]
    return (y - y_train.mean()) / y_train.std()


def num_classes(y: torch.Tensor) -> int:
    """The number of classes of the targets `y`, 0 for a regression target."""
    return 0 if y.is_floating_point() else int(y.max()) + 1


def class_probabilities(logits: torch.Tensor, y_train: torch.Tensor) -> torch.Tensor:
    """Softmax of the logits (num_test, max_classes) over the classes of the table only."""
    return logits[:, : num_classes(y_train)].softmax(dim=1)


def classification_metrics(
    probs: torch.Tensor, y_train: torch.Tensor, y_test: torch.Tensor
) -> dict[str, float]:
    """Loss, accuracy, ROC-AUC, loss reduction, and for two classes average precision (AP), of the class probabilities (num_test, num_classes) of one table.

    The loss clips the probabilities at 1e-6, so that a few confident errors of a baseline do not
    make its loss infinite. The loss reduction is the loss of a class-frequency-weighted flat
    baseline minus the loss of the model. For multiclass tables, ROC-AUC is the macro mean over one-to-one.
    """
    loss = -probs[torch.arange(len(y_test)), y_test].clamp(min=1e-6).log().mean()
    class_shares = torch.bincount(y_train, minlength=probs.shape[1]) / len(y_train)
    baseline_loss = -class_shares[y_test].log().mean()
    binary = probs.shape[1] == 2
    labels = y_test.cpu().numpy()
    scores = (probs[:, 1] if binary else probs).double().cpu().numpy()
    metrics = {
        "loss": loss.item(),
        "accuracy": (probs.argmax(dim=1) == y_test).float().mean().item(),
        "roc_auc": roc_auc_score(labels, scores, multi_class="ovo"),
        "loss_reduction": (baseline_loss - loss).item(),
    }
    if binary:
        metrics["ap"] = average_precision_score(labels, scores)
    return metrics


def regression_metrics(
    y_pred: torch.Tensor, y_train: torch.Tensor, y_test: torch.Tensor
) -> dict[str, float]:
    """RMSE and R² of the point predictions (num_test,) of one table, in the standardized scale of the targets. R² is relative to the mean of the train rows."""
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
    """Metrics of the logits of the model on the test rows of one table with targets `y`.

    Classification uses the class probabilities, regression the bin probabilities and their mean.
    """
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
    """Metrics of a scikit-learn baseline fitted on the train rows with the default settings. Missing cells are 0, the mean."""
    x = x.nan_to_num().numpy()
    y_train, y_test = y[:num_train], y[num_train:]
    fitted = clone(baseline).fit(x[:num_train], y_train.numpy())
    if y.is_floating_point():
        y_pred = torch.from_numpy(fitted.predict(x[num_train:])).float()
        return regression_metrics(y_pred, y_train, y_test)
    probs = torch.from_numpy(fitted.predict_proba(x[num_train:])).float()
    return classification_metrics(probs, y_train, y_test)


def table_record(table: Table, metrics: dict[str, float]) -> dict[str, object]:
    """The group, the size and the metrics of one table."""
    group, x, y, num_train = table
    return {
        "group": group,
        "num_rows": len(x),
        "num_features": x.shape[1],
        "num_classes": num_classes(y),
        "num_train": num_train,
        "metrics": metrics,
    }


def mean_metrics(metrics: list[dict[str, float]]) -> dict[str, float]:
    """Mean of each metric that all the metric dicts have."""
    keys = [key for key in metrics[0] if all(key in m for m in metrics)]
    return {key: sum(m[key] for m in metrics) / len(metrics) for key in keys}


def group_means(records: list[dict[str, object]]) -> dict[str, dict[str, float]]:
    """Mean metrics of each group of tables, and over all tables."""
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
    name: str, model_name: str, step: int, records: list[dict[str, object]], path: Path
) -> None:
    """Log the mean metrics of each group of the validation set `name`, and append the record of each table to the JSON lines file `path`."""
    for group, metrics in group_means(records).items():
        logger.info(f"  {name} {group}: {format_metrics(metrics)}")
    with open(path, "a") as f:
        for record in records:
            line = {"set": name, "model": model_name, "step": step, **record}
            f.write(json.dumps(line) + "\n")


def task_table_generator(
    data_config: dict[str, dict[str, object]], task: str, **table_config: object
) -> TableGenerator:
    """A table generator of the config whose targets are of the `task` in PRIOR_TASKS, with `table_config` overrides."""
    table_config = (
        data_config["table"]
        | {"regression_prob": float(task == "regression")}
        | table_config
    )
    return TableGenerator(**table_config, scm_config=data_config["scm"])


def is_task(y: torch.Tensor, task: str) -> bool:
    """Whether the targets `y` are of the `task` in PRIOR_TASKS."""
    return {0: "regression", 2: "binary"}.get(num_classes(y), "multiclass") == task


def _generate_table(
    table_generator: TableGenerator, num_rows: int, task: str
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """A table with `num_rows` rows and targets of the `task`: features, standardized targets and num_train."""
    while True:
        x, y, _, num_train, _ = table_generator.generate(num_rows=num_rows)
        if is_task(y, task):
            return x, standardize_targets(y, num_train), num_train


def make_prior_tables(
    data_config: dict[str, dict[str, object]], seed: int = 0
) -> list[Table]:
    """Tables from the prior for each group of few or many features, and binary, multiclass or regression targets.

    Each group has PRIOR_TABLES_PER_NUM_ROWS tables for each number of rows in PRIOR_NUM_ROWS,
    with half of the rows as train rows. Tables with more rows than the training tables
    (`max_rows`) are in separate groups, to measure how the model generalizes to more rows.
    """
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002
    torch.manual_seed(seed)
    tables = []
    for features, (min_features, max_features) in PRIOR_FEATURE_RANGES.items():
        for task in PRIOR_TASKS:
            table_generator = task_table_generator(
                data_config,
                task,
                min_features=min_features,
                max_features=max_features,
                train_share_range=[0.5, 0.5],
            )
            for num_rows in PRIOR_NUM_ROWS:
                group = f"{features}, {task}"
                if num_rows > data_config["table"]["max_rows"]:
                    group += f", >{data_config['table']['max_rows']} rows"
                for _ in range(PRIOR_TABLES_PER_NUM_ROWS):
                    tables.append(
                        (group, *_generate_table(table_generator, num_rows, task))
                    )
    return tables


def load_prior_tables(
    data_config: dict[str, dict[str, object]], name: str
) -> list[Table]:
    """Load the fixed prior tables of the config `name`, or make and save them if they do not exist yet."""
    path = PRIOR_TABLES_DIR / f"{name}.pt"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(make_prior_tables(data_config), path)
    return torch.load(path)


def standardize(x: torch.Tensor, num_train: int) -> torch.Tensor:
    """Drop the columns that are constant in the train rows, and scale the other columns with the mean and std of the train cells that are not missing."""
    x_train = x[:num_train]
    counts = x_train.isfinite().sum(dim=0)
    mean = x_train.nan_to_num().sum(dim=0) / counts
    std = ((x_train - mean).nan_to_num() ** 2).sum(dim=0).div(counts - 1).sqrt()
    keep = std > 0
    return (x[:, keep] - mean[keep]) / std[keep]


def load_real_tables(seed: int = 0) -> list[Table]:
    """Real tables from scikit-learn and OpenML, with half of the rows as train rows.

    Classification tables have all classes in both halves. Tables with more than
    MAX_REAL_ROWS rows get a random subset of the rows.
    """
    tables = []
    for name, load in (REAL_DATASETS | REAL_REGRESSION_DATASETS).items():
        x, y = load()
        regression = name in REAL_REGRESSION_DATASETS
        y = y.astype(np.float32) if regression else np.unique(y, return_inverse=True)[1]
        if len(y) > MAX_REAL_ROWS:
            rows = np.random.default_rng(seed).choice(
                len(y), MAX_REAL_ROWS, replace=False
            )
            x, y = x[rows], y[rows]
        x_train, x_test, y_train, y_test = train_test_split(
            x, y, test_size=0.5, stratify=None if regression else y, random_state=seed
        )
        x = torch.tensor(np.concatenate([x_train, x_test]), dtype=torch.float32)
        y = torch.tensor(np.concatenate([y_train, y_test]))
        num_train = len(y_train)
        tables.append(
            (
                name,
                standardize(x, num_train),
                standardize_targets(y, num_train),
                num_train,
            )
        )
    return tables


def baseline_records(tables: list[Table]) -> dict[str, list[dict[str, object]]]:
    """The records of the baselines of the task of each table (see baseline_metrics)."""
    records = defaultdict(list)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for table in tables:
            _, x, y, num_train = table
            for name, baseline in task_baselines(y).items():
                metrics = baseline_metrics(baseline, x, y, num_train)
                records[name].append(table_record(table, metrics))
    return records


@torch.no_grad()
def evaluate(
    model: nn.Module, tables: list[Table], device: torch.device, seed: int = 0
) -> list[dict[str, object]]:
    """The record of the model on each table. A GraphFM sees a table as a graph without edges.

    The column IDs are drawn with a fixed seed, so the results of different steps can be compared.
    The random state of training does not change.
    """
    model.eval()
    no_edges = torch.empty(2, 0, dtype=torch.long, device=device)
    records = []
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        for table in tables:
            _, x, y, num_train = table
            inputs = (x.to(device), y[:num_train].to(device))
            logits = (
                model(*inputs, no_edges)
                if isinstance(model, GraphFM)
                else model(*inputs)
            )
            metrics = model_metrics(logits, y, num_train, model.bins)
            records.append(table_record(table, metrics))
    return records


def _ordinal_codes(train: np.ndarray, test: np.ndarray) -> list[np.ndarray]:
    """The codes of one categorical column, in the sorted order of the train categories.

    A test category that is not in train gets the code of the most frequent train
    category, as in TALENT.
    """
    categories, codes, counts = np.unique(
        train, return_inverse=True, return_counts=True
    )
    positions = np.searchsorted(categories, test).clip(max=len(categories) - 1)
    test_codes = np.where(categories[positions] == test, positions, counts.argmax())
    return [codes, test_codes]


def load_talent_table(directory: Path) -> Table:
    """One TALENT dataset as a table. The validation split is not used.
    Categorical columns (missing values included) become codes (see _ordinal_codes).
    The columns and a regression target are standardized with the train rows.
    """
    with open(directory / "info.json") as f:
        info = json.load(f)
    splits = ("train", "test")
    parts = []
    if info["n_num_features"]:
        parts.append(
            [
                np.load(directory / f"N_{split}.npy", allow_pickle=True).astype(
                    np.float32
                )
                for split in splits
            ]
        )
    if info["n_cat_features"]:
        train, test = [
            np.load(directory / f"C_{split}.npy", allow_pickle=True).astype(str)
            for split in splits
        ]
        codes = [_ordinal_codes(train[:, j], test[:, j]) for j in range(train.shape[1])]
        parts.append(
            [np.stack([c[i] for c in codes], axis=1).astype(np.float32) for i in (0, 1)]
        )
    x = np.concatenate([np.concatenate([p[i] for p in parts], axis=1) for i in (0, 1)])
    y_train, y_test = [
        np.load(directory / f"y_{split}.npy", allow_pickle=True) for split in splits
    ]
    y = np.concatenate([y_train, y_test])
    if info["task_type"] == "regression":
        y = y.astype(np.float32)
    else:
        y = np.unique(y, return_inverse=True)[1]
    x, y, num_train = torch.from_numpy(x), torch.from_numpy(y), len(y_train)
    return (
        directory.name,
        standardize(x, num_train),
        standardize_targets(y, num_train),
        num_train,
    )


def load_talent_tables(max_classes: int, max_rows: int | None = None) -> list[Table]:
    """The TALENT datasets in TALENT_DIR with at most `max_classes` classes and `max_rows` train plus test rows, by name (see load_talent_table)."""
    tables = [load_talent_table(d) for d in sorted(TALENT_DIR.iterdir())]
    return [
        t
        for t in tables
        if num_classes(t[2]) <= max_classes
        and (max_rows is None or len(t[1]) <= max_rows)
    ]
