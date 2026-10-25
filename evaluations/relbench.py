"""Evaluate a foundation model and two linear baselines on RelBench entity tasks.

An example is an entity at a timestamp, and its target comes from later database rows. Each
model sees only rows dated before the example's timestamp:
- TabICL sees the typed attributes of the entity row only (no related tables). A table's
  time column is part of the temporal protocol, not an attribute: it is never a feature of
  the entity row or a pseudo-target.
- GraphPFN sees one graph made of the sampled, time-respecting neighborhoods of the
  context and query examples, with the features of all tables padded into one matrix.
- Kumo Relational samples the same kind of neighborhoods itself.

Three methods are scored on the val and test examples with the RelBench metrics (ROC-AUC
for binary classification, MAE for regression; nMAE divides by the train target std):
- The foundation model end to end, with at most --context-size train examples as context.
- A linear model on embeddings of the examples (label-free by default, see
  embedding/label_free.py; out of fold with all examples of an entity in one fold).
- A linear model on the entity attributes.
A task whose entity table has no usable column (only names, free text or identifiers) gets an
error line, because the last two methods are undefined for it. The task lists leave out the
known cases: rel-trial/site-success, rel-avito/user-visits, rel-avito/user-clicks,
rel-stack/user-engagement, rel-stack/user-badge, rel-amazon/user-churn and rel-amazon/user-ltv.

Train examples are capped at --max-examples (random). Val and test are used in full. The val
examples select the regularization of the linear models, so only the test scores are
unbiased. One line per task and seed goes to a file in outputs/relbench; finished runs are
skipped. Each run is a subprocess, and a run that fails writes an error line.

Run from the repository root:
    uv run python -m evaluations.relbench --model tabicl --tasks rel-f1/driver-dnf
    uv run --project envs/graphpfn python -m evaluations.relbench --model graphpfn
    uv run --project envs/kumo python -m evaluations.relbench --model kumo
"""

import argparse
import importlib
import json
import subprocess
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np
import relbench
import torch
from sklearn.metrics import (
    average_precision_score,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.preprocessing import StandardScaler

from embedding.label_free import select_pseudo_targets
from embedding.relational_data import Examples, RelationalTask, Table, typed_columns
from evaluations.linear_models import fit_linear, predict, raw_feature_preprocessor

RESULTS_DIR = Path("outputs/relbench")
PARTS = ("train", "val", "test")
TASK_SIZES = {
    "small": [
        "rel-f1/driver-dnf",
        "rel-f1/driver-top3",
        "rel-f1/driver-position",
        "rel-trial/study-outcome",
        "rel-trial/study-adverse",
        "rel-event/user-repeat",
        "rel-event/user-ignore",
        "rel-event/user-attendance",
        "rel-avito/ad-ctr",
    ],
    "large": [
        "rel-stack/post-votes",
        "rel-hm/user-churn",
        "rel-hm/item-sales",
        "rel-amazon/item-churn",
        "rel-amazon/item-ltv",
    ],
}
DEFAULT_ESTIMATORS = {"tabicl": 32, "graphpfn": 10, "kumo": 8}
DEFAULT_CONTEXT_SIZE = {"tabicl": 10_000, "graphpfn": 1_000, "kumo": 10_000}


def load_relbench(dataset: str, task_name: str, max_examples: int, seed: int) -> RelationalTask:
    data = relbench.load_dataset(dataset)
    task = data.load_task(task_name)
    db = task.get_db(upto_test_timestamp=False)
    tables = {
        name: Table(table.df, table.pkey_col, dict(table.fkey_col_to_pkey_table), table.time_col)
        for name, table in db.table_dict.items()
    }
    entity = tables[task.entity_table]
    row_of = {key: row for row, key in enumerate(entity.df[entity.key].to_numpy())}
    regression = task.task_type.value == "regression"

    examples = {}
    for part in PARTS:
        df = task.get_table(part, mask_input_cols=False).df
        if part == "train" and len(df) > max_examples:
            df = df.sample(max_examples, random_state=seed)
        y = df[task.target_col].to_numpy()
        examples[part] = Examples(
            np.array([row_of[key] for key in df[task.entity_col].to_numpy()]),
            df[task.time_col].to_numpy(dtype="datetime64[ns]"),
            y.astype(np.float32) if regression else y.astype(np.int64),
        )
    y_train = task.get_table("train", mask_input_cols=False).df[task.target_col].to_numpy()
    keys = {entity.key, *entity.foreign_keys, entity.time}
    X, categorical, columns = typed_columns(entity.df, keys)
    return RelationalTask(
        tables,
        task.entity_table,
        task.task_type.value,
        None if regression else len(np.unique(y_train)),
        float(y_train.std()) if regression else 1.0,
        examples,
        X,
        categorical,
        columns,
    )


def metrics(task: RelationalTask, y: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    """The RelBench metric comes first in each dict."""
    if task.task == "regression":
        mae = mean_absolute_error(y, prediction)
        return {
            "mae": mae,
            "nmae": mae / task.y_std,
            "rmse": root_mean_squared_error(y, prediction),
            "r2": r2_score(y, prediction),
        }
    return {
        "roc_auc": roc_auc_score(y, prediction[:, 1]),
        "average_precision": average_precision_score(y, prediction[:, 1]),
    }


def score(task: RelationalTask, _model, y: np.ndarray, prediction: np.ndarray) -> float:
    value = next(iter(metrics(task, y, prediction).values()))
    return -value if task.task == "regression" else value


def evaluate(data: RelationalTask, runner, args: argparse.Namespace) -> dict:
    regression = data.task == "regression"
    y = {part: data.examples[part].y for part in PARTS}
    x = {part: data.X[data.examples[part].entity] for part in PARTS}
    val_score = partial(score, data)
    result = {part: {"n_examples": len(y[part])} for part in PARTS}

    start = time.perf_counter()
    for part in ("val", "test"):
        result[part][args.model] = metrics(data, y[part], runner.predict(part))
    result["seconds"] = {args.model: time.perf_counter() - start}

    start = time.perf_counter()
    if args.embedding == "task":
        embeddings = {"train": runner.out_of_fold_train()}
        for part in ("val", "test"):
            embeddings[part] = runner.embed(part)
    else:
        embeddings = runner.label_free()
    linear = fit_linear(
        StandardScaler(),
        regression,
        (embeddings["train"], y["train"]),
        (embeddings["val"], y["val"]),
        val_score,
        args.device,
    )
    result["seconds"]["lr_embeddings"] = time.perf_counter() - start
    result["embedding_dim"] = embeddings["train"].shape[1]

    start = time.perf_counter()
    raw = fit_linear(
        raw_feature_preprocessor(data.categorical),
        regression,
        (x["train"], y["train"]),
        (x["val"], y["val"]),
        val_score,
        args.device,
    )
    result["seconds"]["lr_raw_features"] = time.perf_counter() - start

    for part in ("val", "test"):
        result[part]["lr_embeddings"] = metrics(data, y[part], predict(linear, embeddings[part]))
        result[part]["lr_raw_features"] = metrics(data, y[part], predict(raw, x[part]))
    return result


def results_path(args: argparse.Namespace) -> Path:
    embedding = (
        f"embedding{args.embedding_estimators}"
        if args.embedding == "task"
        else f"pseudo{args.pseudo_targets}x{args.embedding_estimators}"
    )
    return RESULTS_DIR / f"{args.model}{args.n_estimators}_{embedding}_folds{args.n_folds}.jsonl"


def write_result(path: Path, result: dict) -> None:
    with path.open("a") as results:
        results.write(json.dumps(result) + "\n")


def evaluate_run(name: str, seed: int, args: argparse.Namespace) -> None:
    dataset, task_name = name.split("/")
    data = load_relbench(dataset, task_name, args.max_examples, seed)
    result = {"task": name, "task_type": data.task, "seed": seed}
    if not select_pseudo_targets(data.X, data.categorical, 1, np.random.default_rng(0)):
        print(f"{name}: no usable column in the entity table", flush=True)
        write_result(results_path(args), {**result, "error": "no usable entity column"})
        return
    runner = importlib.import_module(f"embedding.use_{args.model}").RelBenchRunner(data, args, seed)
    try:
        result.update(evaluate(data, runner, args))
        scores = "  ".join(
            f"{model} {next(iter(values.values())):.4f}"
            for model, values in result["test"].items()
            if model != "n_examples"
        )
        print(f"{name} seed {seed} test: {scores}", flush=True)
    except torch.cuda.OutOfMemoryError:
        result["error"] = "OutOfMemoryError"
        print(f"{name} seed {seed}: out of GPU memory", flush=True)
    write_result(results_path(args), result)


def run(args: argparse.Namespace) -> None:
    """Run every pending (task, seed) in its own subprocess."""
    path = results_path(args)
    path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if path.exists():
        for line in path.read_text().splitlines():
            result = json.loads(line)
            if "error" not in result:
                done.add((result["task"], result["seed"]))

    names = args.tasks or [name for size in args.sizes for name in TASK_SIZES[size]]
    for name in names:
        for seed in range(args.n_seeds):
            if (name, seed) in done:
                continue
            command = [sys.executable, "-m", "evaluations.relbench", *sys.argv[1:]]
            code = subprocess.run([*command, "--run", name, str(seed)]).returncode
            if code != 0:
                print(f"{name} seed {seed}: exit code {code}", flush=True)
                write_result(path, {"task": name, "seed": seed, "error": f"exit code {code}"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=list(DEFAULT_ESTIMATORS), required=True)
    parser.add_argument("--sizes", nargs="+", choices=list(TASK_SIZES), default=["small"])
    parser.add_argument("--tasks", nargs="+")
    parser.add_argument("--run", nargs=2, metavar=("TASK", "SEED"), help=argparse.SUPPRESS)
    parser.add_argument("--embedding", choices=["label-free", "task"], default="label-free")
    parser.add_argument("--n-seeds", type=int, default=1)
    parser.add_argument("--n-estimators", type=int)
    parser.add_argument("--embedding-estimators", type=int, default=1)
    parser.add_argument("--pseudo-targets", type=int, default=4)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--max-examples", type=int, default=20_000)
    parser.add_argument("--context-size", type=int)
    parser.add_argument("--num-neighbors", type=int, nargs="+", default=[16, 16])
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.n_estimators is None:
        args.n_estimators = DEFAULT_ESTIMATORS[args.model]
    if args.context_size is None:
        args.context_size = DEFAULT_CONTEXT_SIZE[args.model]
    if args.run:
        evaluate_run(args.run[0], int(args.run[1]), args)
    else:
        run(args)
