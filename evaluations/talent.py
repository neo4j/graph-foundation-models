"""Evaluate TabICLv2 and linear and MLP baselines on the TALENT benchmark.

TabICL follows the protocol of TALENT's `tabicl_v2` method (`SklearnFoundationMethod`):
- The train split (64%) is the context. TabICL does not use the val split.
- Missing numerical values get the train mean. Missing categorical values get a new category.
- Categorical features are ordinal codes fit on train. Unknown codes get the train mode.
- Regression targets are standardized with train statistics. RMSE and MAE use the original scale.
- TabICL uses 32 estimators, AMP, and `random_state` = seed. TALENT runs seeds 0 to 14.

The baselines are a linear model (logistic regression or ridge) and a two-layer MLP, on
the same preprocessed data:
- On TabICL embeddings (`--model tabicl`). The embeddings are the decoder input of TabICL,
  standardized. With `--embedding label-free` (default), no task labels are used: feature
  columns act as pseudo-targets, and all rows are embedded out of fold (see
  embedding/label_free.py). With `--embedding task`, the train rows and labels are the
  context, and the train rows are embedded out of fold.
- On raw features (`--model raw`): numerical features get a quantile transform to a normal
  distribution, and categorical features get one-hot encoding. Both are fit on train.
- The val split selects the regularization or learning rate by accuracy or RMSE, as in
  TALENT tuning.

A run that goes out of GPU memory writes an error line and the next dataset starts.

Run from the repository root:
    uv run python -m evaluations.talent --model tabicl --sizes small --n-seeds 1
    uv run python -m evaluations.talent --model raw --sizes small --n-seeds 1
"""

import argparse
import functools
import json
import time
import urllib.request
import zipfile
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    log_loss,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder, StandardScaler
from tabicl import TabICLClassifier, TabICLRegressor

from embedding.use_tabicl import (
    label_free_embeddings,
    out_of_fold_embeddings,
    predict_with_embeddings,
)
from evaluations.linear_models import fit_linear, predict, raw_feature_preprocessor
from evaluations.neural_models import fit_mlp

TALENT_URL = "https://huggingface.co/datasets/LAMDA-Tabular/TALENT/resolve/main/dataset-latest.zip"
TALENT_DIR = Path("data/talent")
RESULTS_DIR = Path("outputs/talent")
MODELS = {
    "tabicl": ("tabicl", "lr_tabicl_embeddings", "mlp_tabicl_embeddings"),
    "raw": ("lr_raw_features", "mlp_raw_features"),
}
SMALL_MAX_TRAIN_ROWS = 10_000
PARTS = ("train", "val", "test")
CATEGORICAL_NAN = ["nan", "NaN", "", "None"]
UNKNOWN_CODE = np.iinfo("int64").max - 3


def download_talent() -> None:
    zip_path = TALENT_DIR.with_suffix(".zip")
    TALENT_DIR.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(TALENT_URL, zip_path)
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(TALENT_DIR.parent)
    (TALENT_DIR.parent / "data").rename(TALENT_DIR)
    zip_path.unlink()
    assert len(list(TALENT_DIR.iterdir())) == 300


def load_part(directory: Path, prefix: str, part: str) -> np.ndarray | None:
    path = directory / f"{prefix}_{part}.npy"
    return np.load(path, allow_pickle=True) if path.exists() else None


def numerical_features(N: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    N = {part: values.astype(float) for part, values in N.items()}
    train_mean = np.nan_to_num(np.nanmean(N["train"], axis=0))
    for values in N.values():
        rows, columns = np.where(np.isnan(values))
        values[rows, columns] = train_mean[columns]
    return N


def categorical_features(C: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    C = {
        part: np.where(np.isin(v.astype(str), CATEGORICAL_NAN), "___null___", v.astype(str))
        for part, v in C.items()
    }
    encoder = OrdinalEncoder(
        handle_unknown="use_encoded_value", unknown_value=UNKNOWN_CODE, dtype="int64"
    )
    encoder.fit(C["train"])
    C = {part: encoder.transform(values) for part, values in C.items()}
    train_mode = np.array([np.bincount(column).argmax() for column in C["train"].T])
    for part in ("val", "test"):
        rows, columns = np.where(C[part] == UNKNOWN_CODE)
        C[part][rows, columns] = train_mode[columns]
    return C


@dataclass
class TalentDataset:
    task: str
    X: dict[str, np.ndarray]
    y: dict[str, np.ndarray]
    y_std: float
    categorical: np.ndarray


def load_talent(name: str) -> TalentDataset:
    directory = TALENT_DIR / name
    task = json.loads((directory / "info.json").read_text())["task_type"]
    features, categorical = [], []
    for prefix, transform in (("N", numerical_features), ("C", categorical_features)):
        if (directory / f"{prefix}_train.npy").exists():
            features.append(transform({part: load_part(directory, prefix, part) for part in PARTS}))
            categorical.append(np.full(features[-1]["train"].shape[1], prefix == "C"))
    X = {
        part: np.concatenate([f[part] for f in features], axis=1).astype(np.float64)
        for part in PARTS
    }
    categorical = np.concatenate(categorical)

    y = {part: load_part(directory, "y", part) for part in PARTS}
    if task == "regression":
        y = {part: values.astype(float) for part, values in y.items()}
        mean, std = y["train"].mean(), y["train"].std() or 1.0
        y = {part: (values - mean) / std for part, values in y.items()}
        return TalentDataset(task, X, y, std, categorical)
    encoder = LabelEncoder().fit(y["train"])
    y = {part: encoder.transform(values) for part, values in y.items()}
    return TalentDataset(task, X, y, 1.0, categorical)


def metrics(task: str, y: np.ndarray, prediction: np.ndarray, y_std: float) -> dict[str, float]:
    if task == "regression":
        return {
            "rmse": root_mean_squared_error(y, prediction) * y_std,
            "mae": mean_absolute_error(y, prediction) * y_std,
            "r2": r2_score(y, prediction),
        }
    scores = {
        "accuracy": accuracy_score(y, prediction.argmax(axis=1)),
        "log_loss": log_loss(y, prediction, labels=np.arange(prediction.shape[1])),
    }
    if task == "binclass":
        scores["auc"] = roc_auc_score(y, prediction[:, 1])
    return scores


def selection_score(task: str, _model, y: np.ndarray, prediction: np.ndarray) -> float:
    if task == "regression":
        return -root_mean_squared_error(y, prediction)
    return accuracy_score(y, prediction.argmax(axis=1))


def evaluate(name: str, seed: int, args: argparse.Namespace) -> dict:
    data = load_talent(name)
    train, val, test = ((data.X[part], data.y[part]) for part in PARTS)
    regression = data.task == "regression"
    tabicl_type = TabICLRegressor if regression else TabICLClassifier
    val_score = partial(selection_score, data.task)

    def tabicl() -> np.ndarray:
        model = tabicl_type(n_estimators=args.n_estimators, random_state=seed, use_amp=True)
        return predict(model.fit(*train), test[0])

    def task_embeddings() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        model = tabicl_type(n_estimators=args.embedding_estimators, random_state=seed, use_amp=True)
        model.fit(*train)
        _, val_embeddings = predict_with_embeddings(model, val[0])
        _, test_embeddings = predict_with_embeddings(model, test[0])
        return out_of_fold_embeddings(model, *train, args.n_folds), val_embeddings, test_embeddings

    def label_free() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        X = np.concatenate([train[0], val[0], test[0]])
        embeddings = label_free_embeddings(
            X,
            data.categorical,
            args.pseudo_targets,
            args.embedding_estimators,
            args.n_folds,
            seed,
        )
        return np.split(embeddings, np.cumsum([len(train[1]), len(val[1])]))

    def embeddings() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        embed = task_embeddings if args.embedding == "task" else label_free
        return embed()

    def on_embeddings(fit) -> np.ndarray:
        train_embeddings, val_embeddings, test_embeddings = embeddings()
        train_val = (train_embeddings, train[1]), (val_embeddings, val[1])
        return predict(fit(StandardScaler(), regression, *train_val, val_score), test_embeddings)

    def on_raw_features(fit) -> np.ndarray:
        preprocessor = raw_feature_preprocessor(data.categorical)
        return predict(fit(preprocessor, regression, train, val, val_score), test[0])

    if args.model == "tabicl":
        embeddings = functools.cache(embeddings)
        methods = {
            "tabicl": tabicl,
            "lr_tabicl_embeddings": partial(on_embeddings, fit_linear),
            "mlp_tabicl_embeddings": partial(on_embeddings, partial(fit_mlp, seed=seed)),
        }
    else:
        methods = {
            "lr_raw_features": partial(on_raw_features, fit_linear),
            "mlp_raw_features": partial(on_raw_features, partial(fit_mlp, seed=seed)),
        }
    result = {
        "dataset": name,
        "task": data.task,
        "seed": seed,
        "n_train": len(train[1]),
        "n_test": len(test[1]),
    }
    for model_name, fit_predict in methods.items():
        start = time.perf_counter()
        prediction = fit_predict()
        result[model_name] = {
            "seconds": time.perf_counter() - start,
            **metrics(data.task, test[1], prediction, data.y_std),
        }
    return result


def select_datasets(names: list[str] | None, sizes: list[str]) -> list[str]:
    """A dataset is small when it has at most SMALL_MAX_TRAIN_ROWS train rows."""
    if names:
        return names
    selected = []
    for name in sorted(path.name for path in TALENT_DIR.iterdir()):
        n_train = len(np.load(TALENT_DIR / name / "y_train.npy", allow_pickle=True))
        size = "small" if n_train <= SMALL_MAX_TRAIN_ROWS else "large"
        if size in sizes:
            selected.append(name)
    return selected


def results_path(args: argparse.Namespace) -> Path:
    if args.model == "raw":
        return RESULTS_DIR / "raw.jsonl"
    embedding = (
        f"embedding{args.embedding_estimators}"
        if args.embedding == "task"
        else f"pseudo{args.pseudo_targets}x{args.embedding_estimators}"
    )
    return RESULTS_DIR / f"tabicl{args.n_estimators}_{embedding}_folds{args.n_folds}.jsonl"


def run(names: list[str], args: argparse.Namespace) -> None:
    path = results_path(args)
    path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if path.exists():
        for line in path.read_text().splitlines():
            result = json.loads(line)
            if "error" not in result and MODELS[args.model][-1] in result:
                done.add((result["dataset"], result["seed"]))

    for name in names:
        for seed in range(args.n_seeds):
            if (name, seed) in done:
                continue
            try:
                result = evaluate(name, seed, args)
                metric = "rmse" if result["task"] == "regression" else "accuracy"
                models = MODELS[args.model]
                scores = "  ".join(f"{model} {result[model][metric]:.4f}" for model in models)
                print(f"{name} seed {seed} {metric}: {scores}", flush=True)
            except torch.cuda.OutOfMemoryError:
                result = {"dataset": name, "seed": seed, "error": "OutOfMemoryError"}
                print(f"{name} seed {seed}: out of GPU memory", flush=True)
            torch.cuda.empty_cache()
            with path.open("a") as results:
                results.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=list(MODELS), required=True)
    parser.add_argument("--sizes", nargs="+", choices=["small", "large"], default=["small"])
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument("--embedding", choices=["label-free", "task"], default="label-free")
    parser.add_argument("--n-seeds", type=int, default=15)
    parser.add_argument("--n-estimators", type=int, default=32)
    parser.add_argument("--embedding-estimators", type=int, default=1)
    parser.add_argument("--pseudo-targets", type=int, default=4)
    parser.add_argument("--n-folds", type=int, default=5)
    args = parser.parse_args()
    if not TALENT_DIR.exists():
        download_talent()
    run(select_datasets(args.datasets, args.sizes), args)
