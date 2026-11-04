import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.datasets import load_breast_cancer, load_digits, load_iris, load_wine
from sklearn.model_selection import train_test_split

from priors.generate_table import TableGenerator


PRIOR_TABLES_PATH = (
    Path(__file__).parents[1] / "data" / "validation" / "prior" / "tables.pt"
)
PRIOR_FEATURE_RANGES = {"few features": (2, 10), "many features": (30, 100)}
REAL_DATASETS = {
    "iris": load_iris,
    "wine": load_wine,
    "breast cancer": load_breast_cancer,
    "digits": load_digits,
}

Table = tuple[str, torch.Tensor, torch.Tensor, int]


def table_metrics(
    logits: torch.Tensor, y_train: torch.Tensor, y_test: torch.Tensor
) -> dict[str, float]:
    """Loss, accuracy and loss reduction of the test logits (num_test, max_classes) of one table.

    The loss reduction is the loss of a class-frequency-weighted flat baseline minus the loss of the model.
    """
    loss = F.cross_entropy(logits, y_test)
    class_shares = torch.bincount(y_train, minlength=logits.shape[1]) / len(y_train)
    baseline_loss = -class_shares[y_test].log().mean()
    return {
        "loss": loss.item(),
        "accuracy": (logits.argmax(dim=1) == y_test).float().mean().item(),
        "loss_reduction": (baseline_loss - loss).item(),
    }


def mean_metrics(metrics: list[dict[str, float]]) -> dict[str, float]:
    """Mean of each metric over a list of metric dicts with the same keys."""
    return {key: sum(m[key] for m in metrics) / len(metrics) for key in metrics[0]}


def format_metrics(metrics: dict[str, float]) -> str:
    """One line with the name and value of each metric."""
    return "  ".join(f"{key} {value:.4f}" for key, value in metrics.items())


def make_prior_tables(
    data_config: dict[str, dict[str, object]], seed: int = 0
) -> list[Table]:
    """One table from the prior for each group of few or many features, and binary or multiclass targets."""
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002
    torch.manual_seed(seed)
    tables = []
    for features, (min_features, max_features) in PRIOR_FEATURE_RANGES.items():
        table_config = data_config["table"] | {
            "min_features": min_features,
            "max_features": max_features,
        }
        table_generator = TableGenerator(**table_config, scm_config=data_config["scm"])
        for binary in (True, False):
            x, y, _, num_train, _ = table_generator.generate()
            while (y.max().item() == 1) != binary:
                x, y, _, num_train, _ = table_generator.generate()
            classes = "binary" if binary else "multiclass"
            tables.append((f"{features}, {classes}", x, y, num_train))
    return tables


def load_prior_tables(data_config: dict[str, dict[str, object]]) -> list[Table]:
    """Load the fixed prior tables, or make and save them if they do not exist yet."""
    if not PRIOR_TABLES_PATH.exists():
        PRIOR_TABLES_PATH.parent.mkdir(parents=True, exist_ok=True)
        torch.save(make_prior_tables(data_config), PRIOR_TABLES_PATH)
    return torch.load(PRIOR_TABLES_PATH)


def standardize(x: torch.Tensor, num_train: int) -> torch.Tensor:
    """Drop the columns that are constant in the train rows, and scale the other columns with the mean and std of the train rows."""
    x_train = x[:num_train]
    std = x_train.std(dim=0)
    keep = std > 0
    return (x[:, keep] - x_train.mean(dim=0)[keep]) / std[keep]


def load_real_tables(seed: int = 0) -> list[Table]:
    """Small real tables from scikit-learn, with half of the rows as train rows and all classes in both halves."""
    tables = []
    for name, load in REAL_DATASETS.items():
        x, y = load(return_X_y=True)
        x_train, x_test, y_train, y_test = train_test_split(
            x, y, test_size=0.5, stratify=y, random_state=seed
        )
        x = torch.tensor(np.concatenate([x_train, x_test]), dtype=torch.float32)
        y = torch.tensor(np.concatenate([y_train, y_test]))
        tables.append((name, standardize(x, len(y_train)), y, len(y_train)))
    return tables


@torch.no_grad()
def evaluate(
    model: nn.Module, tables: list[Table], device: torch.device, seed: int = 0
) -> dict[str, dict[str, float]]:
    """Mean metrics of each group of tables, and over all tables.

    The column IDs are drawn with a fixed seed, so the results of different steps can be compared.
    The random state of training does not change.
    """
    model.eval()
    groups = defaultdict(list)
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        for group, x, y, num_train in tables:
            x, y = x.to(device), y.to(device)
            logits = model(x, y[:num_train])
            groups[group].append(table_metrics(logits, y[:num_train], y[num_train:]))
    results = {group: mean_metrics(metrics) for group, metrics in groups.items()}
    results["mean"] = mean_metrics([m for metrics in groups.values() for m in metrics])
    return results
