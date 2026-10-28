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
import json
import time
import urllib.request
import zipfile
from dataclasses import dataclass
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
from evaluations.baseline_models import (
    MLP,
    MLP_EPOCHS,
    MLP_PATIENCE,
    LinearModel,
    output_dim,
    preprocessed,
    raw_feature_preprocessor,
    row_batches,
)


TALENT_URL = "https://huggingface.co/datasets/LAMDA-Tabular/TALENT/resolve/main/dataset-latest.zip"
TALENT_DIR = Path("data/talent")
RESULTS_DIR = Path("outputs/talent")
MODELS = {
    "tabicl": ("tabicl", "lr_tabicl_embeddings", "mlp_tabicl_embeddings"),
    "raw": ("lr_raw_features", "mlp_raw_features"),
}
SMALL_MAX_TRAIN_ROWS = 10_000
SPLITS = ("train", "val", "test")
CATEGORICAL_NAN = ["nan", "NaN", "", "None"]
UNKNOWN_CODE = np.iinfo("int64").max - 3


def _download_talent() -> None:
    zip_path = TALENT_DIR.with_suffix(".zip")
    TALENT_DIR.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(TALENT_URL, zip_path)
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(TALENT_DIR.parent)
    (TALENT_DIR.parent / "data").rename(TALENT_DIR)
    zip_path.unlink()
    assert len(list(TALENT_DIR.iterdir())) == 300


def _load_split(directory: Path, prefix: str, split: str) -> np.ndarray | None:
    path = directory / f"{prefix}_{split}.npy"
    return np.load(path, allow_pickle=True) if path.exists() else None


@dataclass
class TalentDataset:
    task: str
    X: dict[str, np.ndarray]
    y: dict[str, np.ndarray]
    y_std: float
    categorical: np.ndarray


def _load_talent(name: str) -> TalentDataset:
    directory = TALENT_DIR / name
    task = json.loads((directory / "info.json").read_text())["task_type"]
    features, categorical = [], []
    if (directory / "N_train.npy").exists():
        N = {
            split: _load_split(directory, "N", split).astype(float) for split in SPLITS
        }
        train_mean = np.nan_to_num(np.nanmean(N["train"], axis=0))
        for values in N.values():
            rows, columns = np.where(np.isnan(values))
            values[rows, columns] = train_mean[columns]
        features.append(N)
        categorical.append(np.zeros(N["train"].shape[1], dtype=bool))
    if (directory / "C_train.npy").exists():
        C = {split: _load_split(directory, "C", split).astype(str) for split in SPLITS}
        C = {
            split: np.where(np.isin(v, CATEGORICAL_NAN), "___null___", v)
            for split, v in C.items()
        }
        encoder = OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=UNKNOWN_CODE,
            dtype="int64",
        )
        encoder.fit(C["train"])
        C = {split: encoder.transform(values) for split, values in C.items()}
        train_mode = np.array([np.bincount(column).argmax() for column in C["train"].T])
        for split in ("val", "test"):
            rows, columns = np.where(C[split] == UNKNOWN_CODE)
            C[split][rows, columns] = train_mode[columns]
        features.append(C)
        categorical.append(np.ones(C["train"].shape[1], dtype=bool))
    X = {
        split: np.concatenate([f[split] for f in features], axis=1).astype(np.float64)
        for split in SPLITS
    }
    categorical = np.concatenate(categorical)

    y = {split: _load_split(directory, "y", split) for split in SPLITS}
    if task == "regression":
        y = {split: values.astype(float) for split, values in y.items()}
        mean, std = y["train"].mean(), y["train"].std() or 1.0
        y = {split: (values - mean) / std for split, values in y.items()}
        return TalentDataset(task, X, y, std, categorical)
    encoder = LabelEncoder().fit(y["train"])
    y = {split: encoder.transform(values) for split, values in y.items()}
    return TalentDataset(task, X, y, 1.0, categorical)


def _evaluate(name: str, seed: int, args: argparse.Namespace) -> dict:
    data = _load_talent(name)
    X, y = data.X, data.y
    regression = data.task == "regression"
    tabicl_type = TabICLRegressor if regression else TabICLClassifier
    result = {
        "dataset": name,
        "task": data.task,
        "seed": seed,
        "n_train": len(y["train"]),
        "n_test": len(y["test"]),
    }

    def val_score(prediction: np.ndarray) -> float:
        if regression:
            return -root_mean_squared_error(y["val"], prediction)
        return accuracy_score(y["val"], prediction.argmax(axis=1))

    def scores(prediction: np.ndarray) -> dict[str, float]:
        if regression:
            return {
                "rmse": root_mean_squared_error(y["test"], prediction) * data.y_std,
                "mae": mean_absolute_error(y["test"], prediction) * data.y_std,
                "r2": r2_score(y["test"], prediction),
            }
        labels = np.arange(prediction.shape[1])
        test_scores = {
            "accuracy": accuracy_score(y["test"], prediction.argmax(axis=1)),
            "log_loss": log_loss(y["test"], prediction, labels=labels),
        }
        if data.task == "binclass":
            test_scores["auc"] = roc_auc_score(y["test"], prediction[:, 1])
        return test_scores

    if args.model == "tabicl":
        start = time.perf_counter()
        model = tabicl_type(
            n_estimators=args.n_estimators, random_state=seed, use_amp=True
        )
        model.fit(X["train"], y["train"])
        prediction = (
            model.predict(X["test"]) if regression else model.predict_proba(X["test"])
        )
        result["tabicl"] = {
            "seconds": time.perf_counter() - start,
            **scores(prediction),
        }

        start = time.perf_counter()
        if args.embedding == "task":
            model = tabicl_type(
                n_estimators=args.embedding_estimators, random_state=seed, use_amp=True
            )
            model.fit(X["train"], y["train"])
            features = {
                "train": out_of_fold_embeddings(
                    model, X["train"], y["train"], args.n_folds
                ),
                "val": predict_with_embeddings(model, X["val"])[1],
                "test": predict_with_embeddings(model, X["test"])[1],
            }
        else:
            embeddings = label_free_embeddings(
                np.concatenate([X[split] for split in SPLITS]),
                data.categorical,
                args.pseudo_targets,
                args.embedding_estimators,
                args.n_folds,
                seed,
            )
            chunks = np.split(embeddings, np.cumsum([len(y["train"]), len(y["val"])]))
            features = dict(zip(SPLITS, chunks, strict=True))
        result["embedding_seconds"] = time.perf_counter() - start
        inputs = "tabicl_embeddings"
        preprocessor = StandardScaler()
    else:
        inputs = "raw_features"
        features = X
        preprocessor = raw_feature_preprocessor(data.categorical)

    preprocessor.fit(features["train"])
    rows = {
        split: preprocessed(preprocessor, features[split], args.device)
        for split in SPLITS
    }
    mlp_batches = row_batches(rows, y)
    start = time.perf_counter()
    lr = LinearModel(regression).fit(rows["train"], y["train"], rows["val"], val_score)
    prediction = lr.predict(rows["test"])
    result[f"lr_{inputs}"] = {
        "seconds": time.perf_counter() - start,
        **scores(prediction),
    }
    start = time.perf_counter()
    mlp = MLP(rows["train"].shape[1], output_dim(regression, y["train"])).to(
        args.device
    )
    mlp.fit(
        mlp_batches, y["train"], regression, val_score, seed, MLP_EPOCHS, MLP_PATIENCE
    )
    prediction = mlp.predict(mlp_batches, "test")
    result[f"mlp_{inputs}"] = {
        "seconds": time.perf_counter() - start,
        **scores(prediction),
    }
    return result


def _run(args: argparse.Namespace) -> None:
    """Evaluate every pending (dataset, seed). A dataset is small with at most
    SMALL_MAX_TRAIN_ROWS train rows.
    """
    if args.model == "raw":
        path = RESULTS_DIR / "raw.jsonl"
    else:
        embedding = (
            f"embedding{args.embedding_estimators}"
            if args.embedding == "task"
            else f"pseudo{args.pseudo_targets}x{args.embedding_estimators}"
        )
        path = (
            RESULTS_DIR
            / f"tabicl{args.n_estimators}_{embedding}_folds{args.n_folds}.jsonl"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if path.exists():
        for line in path.read_text().splitlines():
            result = json.loads(line)
            if "error" not in result and MODELS[args.model][-1] in result:
                done.add((result["dataset"], result["seed"]))

    names = args.datasets
    if not names:
        names = []
        for name in sorted(path.name for path in TALENT_DIR.iterdir()):
            n_train = len(np.load(TALENT_DIR / name / "y_train.npy", allow_pickle=True))
            if ("small" if n_train <= SMALL_MAX_TRAIN_ROWS else "large") in args.sizes:
                names.append(name)
    for name in names:
        for seed in range(args.n_seeds):
            if (name, seed) in done:
                continue
            try:
                result = _evaluate(name, seed, args)
                metric = "rmse" if result["task"] == "regression" else "accuracy"
                models = MODELS[args.model]
                scores = "  ".join(
                    f"{model} {result[model][metric]:.4f}" for model in models
                )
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
    parser.add_argument(
        "--sizes", nargs="+", choices=["small", "large"], default=["small"]
    )
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument(
        "--embedding", choices=["label-free", "task"], default="label-free"
    )
    parser.add_argument("--n-seeds", type=int, default=15)
    parser.add_argument("--n-estimators", type=int, default=32)
    parser.add_argument("--embedding-estimators", type=int, default=1)
    parser.add_argument("--pseudo-targets", type=int, default=4)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if not TALENT_DIR.exists():
        _download_talent()
    _run(args)
