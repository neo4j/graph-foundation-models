"""Evaluate a foundation model and two linear baselines on GraphLand datasets.

The foundation model is TabICL, which sees the node features only, GraphPFN, which sees the
features and the graph, or Kumo Relational, which sees the graph as a nodes table and an edges
table. Three methods are scored on the val and test nodes with the GraphLand metrics (average
precision for binary, accuracy for multiclass, R² for regression):
- The foundation model end to end, with the labeled train nodes as context.
- A linear model on node embeddings of the foundation model.
- A linear model on the raw node features.

Embeddings come from the target token of a query node, which is the input of the prediction
head. Two methods:
- label-free (default): no task labels are used. Feature columns act as pseudo-targets, and
  every node is embedded out of fold. The linear model is then a probe of the embeddings.
- task: the labeled train nodes are the context. Train nodes are embedded out of fold.

The splits RL, RH and TH are transductive: one graph, and all nodes are in it. THI is
inductive: three snapshots of a growing graph. Each node is predicted and embedded in the
snapshot of its part, with the labeled train nodes of that snapshot as context, and the
feature transforms are fit on the train snapshot.

The val nodes select the regularization of the linear models, so only the test scores are
unbiased. One line per dataset, split and seed is appended to a file in outputs/graphland,
and finished runs are skipped. Each run is a subprocess, because DGL can end the process
when the GPU runs out of memory. A run that fails writes an error line, and the next run
starts. Datasets are grouped by size: small (at most 60K nodes and 1M edges), large (at
most 170K nodes), huge (over 1M nodes).

Run from the repository root:
    uv run python -m evaluations.graphland --model tabicl --names tolokers-2 --splits RL
    uv run --project envs/graphpfn python -m evaluations.graphland --model graphpfn
    uv run --project envs/kumo python -m evaluations.graphland --model kumo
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
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.preprocessing import StandardScaler
from torch_geometric.datasets import GraphLandDataset

from embedding.graph_data import GraphData, Snapshot
from evaluations.linear_models import fit_linear, predict, raw_feature_preprocessor

RESULTS_DIR = Path("outputs/graphland")
PARTS = ("train", "val", "test")
DATASET_SIZES = {
    "small": ["tolokers-2", "artnet-exp", "artnet-views", "city-roads-M"],
    "large": [
        "hm-categories",
        "hm-prices",
        "avazu-ctr",
        "city-reviews",
        "city-roads-L",
        "twitch-views",
    ],
    "huge": ["pokec-regions", "web-topics", "web-fraud", "web-traffic"],
}
NO_TEMPORAL_SPLIT = {"city-reviews", "city-roads-M", "city-roads-L", "web-traffic"}
DEFAULT_ESTIMATORS = {"tabicl": 32, "graphpfn": 10, "kumo": 8}


def load_graphland(name: str, split: str) -> GraphData:
    """Load raw features: no scaling, and categorical features stay as integer codes.

    Classification labels become integers, with -1 for unlabeled nodes.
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
    regression = dataset.task == "regression"
    y = dataset[-1].y.numpy()
    n_classes = None if regression else len(np.unique(y[~np.isnan(y)]))

    def snapshot(graph, context, part) -> Snapshot:
        y = graph.y.numpy()
        if not regression:
            y = np.where(np.isnan(y), -1, y).astype(np.int64)
        return Snapshot(graph.x.numpy(), y, graph.edge_index, context, part)

    if split == "THI":
        graphs = dict(zip(PARTS, dataset, strict=True))
        train_ids = graphs["train"].cross_snapshot_node_id[graphs["train"].mask].numpy()
        snapshots = {
            part: snapshot(
                graph,
                np.isin(graph.cross_snapshot_node_id.numpy(), train_ids),
                graph.mask.numpy(),
            )
            for part, graph in graphs.items()
        }
    else:
        graph = dataset[0]
        snapshots = {
            part: snapshot(graph, graph.train_mask.numpy(), graph[f"{part}_mask"].numpy())
            for part in PARTS
        }
    graph = dataset[0]
    return GraphData(
        dataset.task,
        n_classes,
        graph.x_numerical_mask.numpy(),
        graph.x_fraction_mask.numpy(),
        graph.x_categorical_mask.numpy(),
        snapshots,
    )


def metrics(task: str, y: np.ndarray, prediction: np.ndarray, classes=None) -> dict[str, float]:
    """The GraphLand metric comes first in each dict."""
    match task:
        case "binary_classification":
            return {
                "average_precision": average_precision_score(y, prediction[:, 1]),
                "roc_auc": roc_auc_score(y, prediction[:, 1]),
            }
        case "multiclass_classification":
            return {"accuracy": accuracy_score(y, classes[prediction.argmax(axis=1)])}
        case "regression":
            return {
                "r2": r2_score(y, prediction),
                "rmse": root_mean_squared_error(y, prediction),
                "mae": mean_absolute_error(y, prediction),
            }


def score(task: str, model, y: np.ndarray, prediction: np.ndarray) -> float:
    return next(iter(metrics(task, y, prediction, getattr(model, "classes_", None)).values()))


def task_embeddings(runner, snapshots: dict[str, Snapshot]) -> dict[str, np.ndarray]:
    train = snapshots["train"]
    embeddings = {"train": runner.out_of_fold(train, np.flatnonzero(train.part))}
    for part in ("val", "test"):
        embeddings[part] = runner.embed(snapshots[part])[snapshots[part].part]
    return embeddings


def label_free_embeddings(runner, snapshots: dict[str, Snapshot]) -> dict[str, np.ndarray]:
    """Embed each distinct snapshot once. Transductive splits share one snapshot."""
    embedded = {}
    embeddings = {}
    for part, snapshot in snapshots.items():
        if id(snapshot.x) not in embedded:
            embedded[id(snapshot.x)] = runner.label_free(snapshot)
        embeddings[part] = embedded[id(snapshot.x)][snapshot.part]
    return embeddings


def evaluate(data: GraphData, runner, args: argparse.Namespace) -> dict:
    regression = data.task == "regression"
    x = {part: snapshot.x[snapshot.part] for part, snapshot in data.snapshots.items()}
    y = {part: snapshot.y[snapshot.part] for part, snapshot in data.snapshots.items()}
    val_score = partial(score, data.task)
    result = {part: {"n_nodes": len(y[part])} for part in PARTS}

    start = time.perf_counter()
    for part in ("val", "test"):
        prediction, classes = runner.predict(data.snapshots[part])
        result[part][args.model] = metrics(data.task, y[part], prediction, classes)
    result["seconds"] = {args.model: time.perf_counter() - start}

    start = time.perf_counter()
    embed = task_embeddings if args.embedding == "task" else label_free_embeddings
    embeddings = embed(runner, data.snapshots)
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

    classes = getattr(linear, "classes_", None)
    for part in ("val", "test"):
        prediction = predict(linear, embeddings[part])
        result[part]["lr_embeddings"] = metrics(data.task, y[part], prediction, classes)
        prediction = predict(raw, x[part])
        result[part]["lr_raw_features"] = metrics(data.task, y[part], prediction, classes)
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


def evaluate_run(name: str, split: str, seed: int, args: argparse.Namespace) -> None:
    data = load_graphland(name, split)
    runner = importlib.import_module(f"embedding.use_{args.model}").Runner(data, args, seed)
    result = {"dataset": name, "split": split, "task": data.task, "seed": seed}
    try:
        result.update(evaluate(data, runner, args))
        scores = "  ".join(
            f"{model} {next(iter(values.values())):.4f}"
            for model, values in result["test"].items()
            if model != "n_nodes"
        )
        print(f"{name} {split} seed {seed} test: {scores}", flush=True)
    except torch.cuda.OutOfMemoryError:
        result["error"] = "OutOfMemoryError"
        print(f"{name} {split} seed {seed}: out of GPU memory", flush=True)
    write_result(results_path(args), result)


def run(args: argparse.Namespace) -> None:
    """Run every pending (dataset, split, seed) in its own subprocess."""
    path = results_path(args)
    path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if path.exists():
        for line in path.read_text().splitlines():
            result = json.loads(line)
            if "error" not in result:
                done.add((result["dataset"], result["split"], result["seed"]))

    names = args.names or [name for size in args.sizes for name in DATASET_SIZES[size]]
    for name in names:
        for split in args.splits:
            if split in ("TH", "THI") and name in NO_TEMPORAL_SPLIT:
                continue
            for seed in range(args.n_seeds):
                if (name, split, seed) in done:
                    continue
                command = [sys.executable, "-m", "evaluations.graphland", *sys.argv[1:]]
                code = subprocess.run([*command, "--run", name, split, str(seed)]).returncode
                if code != 0:
                    print(f"{name} {split} seed {seed}: exit code {code}", flush=True)
                    error = {"dataset": name, "split": split, "seed": seed}
                    write_result(path, {**error, "error": f"exit code {code}"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=list(DEFAULT_ESTIMATORS), required=True)
    parser.add_argument("--sizes", nargs="+", choices=list(DATASET_SIZES), default=["small"])
    parser.add_argument("--names", nargs="+")
    parser.add_argument("--splits", nargs="+", default=["RL", "THI"])
    parser.add_argument("--run", nargs=3, metavar=("NAME", "SPLIT", "SEED"), help=argparse.SUPPRESS)
    parser.add_argument("--embedding", choices=["label-free", "task"], default="label-free")
    parser.add_argument("--n-seeds", type=int, default=1)
    parser.add_argument("--n-estimators", type=int)
    parser.add_argument("--embedding-estimators", type=int, default=1)
    parser.add_argument("--pseudo-targets", type=int, default=4)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-neighbors", type=int, nargs="+", default=[16, 16])
    parser.add_argument("--context-size", type=int, default=10_000)
    args = parser.parse_args()
    if args.n_estimators is None:
        args.n_estimators = DEFAULT_ESTIMATORS[args.model]
    if args.run:
        evaluate_run(args.run[0], args.run[1], int(args.run[2]), args)
    else:
        run(args)
