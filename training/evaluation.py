import random
import warnings
from collections import defaultdict
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.base import clone
from sklearn.datasets import (
    fetch_openml,
    load_breast_cancer,
    load_digits,
    load_iris,
    load_wine,
)
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier

from priors.generate_table import TableGenerator


PRIOR_TABLES_DIR = Path(__file__).parents[1] / "data" / "validation" / "prior"
PRIOR_FEATURE_RANGES = {"few features": (2, 10), "many features": (30, 100)}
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
BASELINES = {
    "class shares": DummyClassifier(strategy="prior"),
    "logistic regression": LogisticRegression(max_iter=1000),
    "gradient boosting": HistGradientBoostingClassifier(random_state=0),
    "random forest": RandomForestClassifier(random_state=0),
    "MLP": MLPClassifier(random_state=0),
    "kNN": KNeighborsClassifier(),
}

Table = tuple[str, torch.Tensor, torch.Tensor, int]


def class_probabilities(logits: torch.Tensor, y_train: torch.Tensor) -> torch.Tensor:
    """Softmax of the logits (num_test, max_classes) over the classes of the table only."""
    return logits[:, : int(y_train.max()) + 1].softmax(dim=1)


def table_metrics(
    probs: torch.Tensor, y_train: torch.Tensor, y_test: torch.Tensor
) -> dict[str, float]:
    """Loss, accuracy, ROC-AUC and loss reduction of the class probabilities (num_test, num_classes) of one table.

    The loss clips the probabilities at 1e-6, so that a few confident errors of a baseline do not
    make its loss infinite. The loss reduction is the loss of a class-frequency-weighted flat
    baseline minus the loss of the model. For multiclass tables, ROC-AUC is the macro mean over one-to-one.
    """
    loss = -probs[torch.arange(len(y_test)), y_test].clamp(min=1e-6).log().mean()
    class_shares = torch.bincount(y_train, minlength=probs.shape[1]) / len(y_train)
    baseline_loss = -class_shares[y_test].log().mean()
    scores = probs[:, 1] if probs.shape[1] == 2 else probs
    return {
        "loss": loss.item(),
        "accuracy": (probs.argmax(dim=1) == y_test).float().mean().item(),
        "roc_auc": roc_auc_score(
            y_test.numpy(), scores.double().numpy(), multi_class="ovo"
        ),
        "loss_reduction": (baseline_loss - loss).item(),
    }


def table_record(table: Table, probs: torch.Tensor) -> dict[str, object]:
    """The group, the size and the metrics of the class probabilities of one table."""
    group, x, y, num_train = table
    return {
        "group": group,
        "num_rows": len(x),
        "num_features": x.shape[1],
        "num_classes": probs.shape[1],
        "num_train": num_train,
        "metrics": table_metrics(probs, y[:num_train], y[num_train:]),
    }


def mean_metrics(metrics: list[dict[str, float]]) -> dict[str, float]:
    """Mean of each metric over a list of metric dicts with the same keys."""
    return {key: sum(m[key] for m in metrics) / len(metrics) for key in metrics[0]}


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


def _generate_table(
    table_generator: TableGenerator, num_rows: int, binary: bool
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """A table with `num_rows` rows and a binary or multiclass target: features, targets and num_train."""
    x, y, _, num_train, _ = table_generator.generate(num_rows=num_rows)
    while (y.max().item() == 1) != binary:
        x, y, _, num_train, _ = table_generator.generate(num_rows=num_rows)
    return x, y, num_train


def make_prior_tables(
    data_config: dict[str, dict[str, object]], seed: int = 0
) -> list[Table]:
    """Tables from the prior for each group of few or many features, and binary or multiclass targets.

    Each group has PRIOR_TABLES_PER_NUM_ROWS tables for each number of rows in PRIOR_NUM_ROWS,
    with half of the rows as train rows. Tables with more rows than the training tables
    (`max_rows`) are in separate groups, to measure how the model generalizes to more rows.
    """
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002
    torch.manual_seed(seed)
    tables = []
    for features, (min_features, max_features) in PRIOR_FEATURE_RANGES.items():
        table_config = data_config["table"] | {
            "min_features": min_features,
            "max_features": max_features,
            "train_share_range": [0.5, 0.5],
        }
        table_generator = TableGenerator(**table_config, scm_config=data_config["scm"])
        for binary in (True, False):
            for num_rows in PRIOR_NUM_ROWS:
                group = f"{features}, {'binary' if binary else 'multiclass'}"
                if num_rows > data_config["table"]["max_rows"]:
                    group += f", >{data_config['table']['max_rows']} rows"
                for _ in range(PRIOR_TABLES_PER_NUM_ROWS):
                    tables.append(
                        (group, *_generate_table(table_generator, num_rows, binary))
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
    """Drop the columns that are constant in the train rows, and scale the other columns with the mean and std of the train rows."""
    x_train = x[:num_train]
    std = x_train.std(dim=0)
    keep = std > 0
    return (x[:, keep] - x_train.mean(dim=0)[keep]) / std[keep]


def load_real_tables(seed: int = 0) -> list[Table]:
    """Real tables from scikit-learn and OpenML, with half of the rows as train rows and all classes in both halves."""
    tables = []
    for name, load in REAL_DATASETS.items():
        x, y = load()
        y = np.unique(y, return_inverse=True)[1]
        x_train, x_test, y_train, y_test = train_test_split(
            x, y, test_size=0.5, stratify=y, random_state=seed
        )
        x = torch.tensor(np.concatenate([x_train, x_test]), dtype=torch.float32)
        y = torch.tensor(np.concatenate([y_train, y_test]))
        tables.append((name, standardize(x, len(y_train)), y, len(y_train)))
    return tables


def baseline_records(tables: list[Table]) -> dict[str, list[dict[str, object]]]:
    """The records of each baseline on each table, fitted on the train rows with the default scikit-learn settings. Missing cells are 0, the mean."""
    records = defaultdict(list)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for table in tables:
            _, x, y, num_train = table
            x = x.nan_to_num()
            for name, baseline in BASELINES.items():
                fitted = clone(baseline).fit(
                    x[:num_train].numpy(), y[:num_train].numpy()
                )
                probs = torch.from_numpy(fitted.predict_proba(x[num_train:].numpy()))
                records[name].append(table_record(table, probs.float()))
    return records


@torch.no_grad()
def evaluate(
    model: nn.Module, tables: list[Table], device: torch.device, seed: int = 0
) -> list[dict[str, object]]:
    """The record of the model on each table.

    The column IDs are drawn with a fixed seed, so the results of different steps can be compared.
    The random state of training does not change.
    """
    model.eval()
    records = []
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        for table in tables:
            _, x, y, num_train = table
            logits = model(x.to(device), y[:num_train].to(device))
            probs = class_probabilities(logits, y[:num_train]).cpu()
            records.append(table_record(table, probs))
    return records
