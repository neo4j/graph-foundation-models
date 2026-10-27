"""Evaluate a foundation model and its baselines on GraphLand datasets.

The foundation model is TabICL, which sees the node features only, GraphPFN, which sees the
features and the graph, or Kumo Relational, which sees the graph as a nodes table and an edges
table. The methods are scored on the val and test nodes with the GraphLand metrics (average
precision for binary, accuracy for multiclass, R² for regression):
- The foundation model end to end, with the labeled train nodes as context.
- A linear model, a two-layer MLP and a two-layer GraphSAGE on node embeddings of the
  foundation model (`--model tabicl|graphpfn|kumo`).
- The same three models on the raw node features (`--model raw`, no foundation model).
The GraphSAGE models see every node of the graph, with the edges made undirected.

Embeddings come from the target token of a query node, which is the input of the prediction
head. Two methods:
- label-free (default): no task labels are used. Feature columns act as pseudo-targets, and
  every node is embedded out of fold. The linear model is then a probe of the embeddings.
- task: the labeled train nodes are the context. Train nodes are embedded out of fold.

The split types RL, RH and TH are transductive: one graph, and all nodes are in it. THI is
inductive: three snapshots of a growing graph. Each node is predicted and embedded in the
snapshot of its split, with the labeled train nodes of that snapshot as context, and the
feature transforms are fit on the train snapshot.

The val nodes select the regularization or learning rate of the baselines and stop their
training early, so only the test scores are unbiased. One line per dataset, split type and
seed is appended to a file in outputs/graphland, and finished runs are skipped. Each run is a
subprocess, because DGL can end the process when the GPU runs out of memory. A run that
fails writes an error line, and the next run starts. Datasets are grouped by size: small (at
most 60K nodes and 1M edges), large (at most 170K nodes), huge (over 1M nodes).

Run from the repository root:
    uv run python -m evaluations.graphland --model raw
    uv run python -m evaluations.graphland --model tabicl --names tolokers-2 --split-types RL
    uv run --project envs/graphpfn python -m evaluations.graphland --model graphpfn
    uv run --project envs/kumo python -m evaluations.graphland --model kumo
"""

import argparse
import importlib
import json
import subprocess
import sys
import time
from collections.abc import Iterable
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
from torch import Tensor
from torch_geometric.datasets import GraphLandDataset
from torch_geometric.utils import to_undirected

from embedding.graph_data import GraphData, Snapshot
from evaluations.baseline_models import (
    MLP,
    MLP_EPOCHS,
    MLP_PATIENCE,
    SAGE_EPOCHS,
    SAGE_PATIENCE,
    Batch,
    GraphSAGE,
    LinearModel,
    Rows,
    output_dim,
    raw_feature_preprocessor,
)

RESULTS_DIR = Path("outputs/graphland")
SPLITS = ("train", "val", "test")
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


def load_graphland(name: str, split_type: str) -> GraphData:
    """Load raw features: no scaling, and categorical features stay as integer codes.

    Classification labels become integers, with -1 for unlabeled nodes.
    """
    dataset = GraphLandDataset(
        "data/graphland",
        name,
        split_type,
        numerical_features_transform=None,
        fraction_features_transform=None,
        categorical_features_transform=None,
        regression_targets_transform=None,
    )
    regression = dataset.task == "regression"
    y = dataset[-1].y.numpy()
    n_classes = None if regression else len(np.unique(y[~np.isnan(y)]))

    def snapshot(graph, context, split_mask) -> Snapshot:
        y = graph.y.numpy()
        if not regression:
            y = np.where(np.isnan(y), -1, y).astype(np.int64)
        return Snapshot(graph.x.numpy(), y, graph.edge_index, context, split_mask)

    if split_type == "THI":
        graphs = dict(zip(SPLITS, dataset, strict=True))
        train_ids = graphs["train"].cross_snapshot_node_id[graphs["train"].mask].numpy()
        snapshots = {
            split: snapshot(
                graph,
                np.isin(graph.cross_snapshot_node_id.numpy(), train_ids),
                graph.mask.numpy(),
            )
            for split, graph in graphs.items()
        }
    else:
        graph = dataset[0]
        snapshots = {
            split: snapshot(graph, graph.train_mask.numpy(), graph[f"{split}_mask"].numpy())
            for split in SPLITS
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


class NodeGraphs:
    """Full-batch graphs of a node task: one graph per split; transductive splits share one.

    `features[split]` holds every node of the split's snapshot, `nodes[split]` the nodes that
    the split scores, and `y[split]` their targets. The features go through the fitted
    `preprocessor` and the edges become undirected, once per distinct graph.
    """

    def __init__(
        self,
        features: dict[str, np.ndarray],
        edge_index: dict[str, Tensor],
        nodes: dict[str, np.ndarray],
        y: dict[str, np.ndarray],
        preprocessor,
        device: str,
    ):
        device = torch.device(device)
        tensors = {}
        self.inputs = {}
        for split in features:
            if id(features[split]) not in tensors:
                x = preprocessor.transform(features[split]).astype(np.float32)
                edges = to_undirected(edge_index[split])
                tensors[id(features[split])] = torch.from_numpy(x).to(device), edges.to(device)
            x, edges = tensors[id(features[split])]
            self.inputs[split] = (x, edges, torch.as_tensor(nodes[split], device=device))
        self.y = y
        self.in_dim = self.inputs["train"][0].shape[1]

    def targets(self, split: str) -> np.ndarray:
        return self.y[split]

    def batches(self, split: str, rng: np.random.Generator | None = None) -> Iterable[Batch]:
        yield self.inputs[split], self.y[split]


def evaluate(data: GraphData, runner, args: argparse.Namespace, seed: int) -> dict:
    regression = data.task == "regression"
    snapshots = data.snapshots
    nodes = {split: np.flatnonzero(snapshot.split_mask) for split, snapshot in snapshots.items()}
    y = {split: snapshot.y[nodes[split]] for split, snapshot in snapshots.items()}
    result = {split: {"n_nodes": len(y[split])} for split in SPLITS}
    result["seconds"] = {}

    def val_score(model, y_val: np.ndarray, prediction: np.ndarray) -> float:
        classes = getattr(model, "classes_", None)
        return next(iter(metrics(data.task, y_val, prediction, classes).values()))

    if args.model == "raw":
        inputs = "raw_features"
        features = {split: snapshot.x for split, snapshot in snapshots.items()}
        preprocessor = raw_feature_preprocessor(data.categorical)
    else:
        start = time.perf_counter()
        for split in ("val", "test"):
            prediction, classes = runner.predict(snapshots[split])
            result[split][args.model] = metrics(data.task, y[split], prediction, classes)
        result["seconds"][args.model] = time.perf_counter() - start

        start = time.perf_counter()
        embed = runner.label_free if args.embedding == "label-free" else runner.embed
        if snapshots["train"].x is snapshots["test"].x:
            features = dict.fromkeys(SPLITS, embed(snapshots["train"]))
        else:
            features = {split: embed(snapshot) for split, snapshot in snapshots.items()}
        if args.embedding == "task":
            train = nodes["train"]
            features["train"][train] = runner.out_of_fold(snapshots["train"], train)
        result["seconds"]["embeddings"] = time.perf_counter() - start
        result["embedding_dim"] = features["train"].shape[1]
        inputs = "embeddings"
        preprocessor = StandardScaler()

    rows = Rows(
        preprocessor, {split: features[split][nodes[split]] for split in SPLITS}, y, args.device
    )
    out_dim = output_dim(regression, y["train"])
    start = time.perf_counter()
    lr = LinearModel(regression).fit(rows, val_score)
    result["seconds"][f"lr_{inputs}"] = time.perf_counter() - start
    start = time.perf_counter()
    mlp = MLP(rows.in_dim, out_dim).to(args.device)
    mlp.fit(rows, regression, val_score, seed, MLP_EPOCHS, MLP_PATIENCE)
    result["seconds"][f"mlp_{inputs}"] = time.perf_counter() - start
    start = time.perf_counter()
    graphs = NodeGraphs(
        features,
        {split: snapshot.edge_index for split, snapshot in snapshots.items()},
        nodes,
        y,
        preprocessor,
        args.device,
    )
    sage = GraphSAGE(graphs.in_dim, out_dim).to(args.device)
    sage.fit(graphs, regression, val_score, seed, SAGE_EPOCHS, SAGE_PATIENCE)
    result["seconds"][f"sage_{inputs}"] = time.perf_counter() - start

    for method, model, model_data in (("lr", lr, rows), ("mlp", mlp, rows), ("sage", sage, graphs)):
        classes = getattr(model, "classes_", None)
        for split in ("val", "test"):
            prediction = model.predict(model_data, split)
            result[split][f"{method}_{inputs}"] = metrics(data.task, y[split], prediction, classes)
    return result


def results_path(args: argparse.Namespace) -> Path:
    if args.model == "raw":
        return RESULTS_DIR / "raw.jsonl"
    embedding = (
        f"embedding{args.embedding_estimators}"
        if args.embedding == "task"
        else f"pseudo{args.pseudo_targets}x{args.embedding_estimators}"
    )
    return RESULTS_DIR / f"{args.model}{args.n_estimators}_{embedding}_folds{args.n_folds}.jsonl"


def evaluate_run(name: str, split_type: str, seed: int, args: argparse.Namespace) -> None:
    data = load_graphland(name, split_type)
    runner = None
    if args.model != "raw":
        runner = importlib.import_module(f"embedding.use_{args.model}").Runner(data, args, seed)
    result = {"dataset": name, "split_type": split_type, "task": data.task, "seed": seed}
    try:
        result.update(evaluate(data, runner, args, seed))
        scores = "  ".join(
            f"{model} {next(iter(values.values())):.4f}"
            for model, values in result["test"].items()
            if model != "n_nodes"
        )
        print(f"{name} {split_type} seed {seed} test: {scores}", flush=True)
    except torch.cuda.OutOfMemoryError:
        result["error"] = "OutOfMemoryError"
        print(f"{name} {split_type} seed {seed}: out of GPU memory", flush=True)
    with results_path(args).open("a") as results:
        results.write(json.dumps(result) + "\n")


def run(args: argparse.Namespace) -> None:
    """Run every pending (dataset, split type, seed) in its own subprocess.

    A run is done when its line has no error and has the GraphSAGE baseline, which older
    lines lack.
    """
    path = results_path(args)
    path.parent.mkdir(parents=True, exist_ok=True)
    sage = "sage_raw_features" if args.model == "raw" else "sage_embeddings"
    done = set()
    if path.exists():
        for line in path.read_text().splitlines():
            result = json.loads(line)
            if "error" not in result and sage in result["test"]:
                done.add((result["dataset"], result["split_type"], result["seed"]))

    names = args.names or [name for size in args.sizes for name in DATASET_SIZES[size]]
    for name in names:
        for split_type in args.split_types:
            if split_type in ("TH", "THI") and name in NO_TEMPORAL_SPLIT:
                continue
            for seed in range(args.n_seeds):
                if (name, split_type, seed) in done:
                    continue
                command = [sys.executable, "-m", "evaluations.graphland", *sys.argv[1:]]
                code = subprocess.run([*command, "--run", name, split_type, str(seed)]).returncode
                if code != 0:
                    print(f"{name} {split_type} seed {seed}: exit code {code}", flush=True)
                    error = {"dataset": name, "split_type": split_type, "seed": seed}
                    with path.open("a") as results:
                        results.write(json.dumps({**error, "error": f"exit code {code}"}) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=[*DEFAULT_ESTIMATORS, "raw"], required=True)
    parser.add_argument("--sizes", nargs="+", choices=list(DATASET_SIZES), default=["small"])
    parser.add_argument("--names", nargs="+")
    parser.add_argument("--split-types", nargs="+", default=["RL", "THI"])
    parser.add_argument(
        "--run", nargs=3, metavar=("NAME", "SPLIT_TYPE", "SEED"), help=argparse.SUPPRESS
    )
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
        args.n_estimators = DEFAULT_ESTIMATORS.get(args.model)
    if args.run:
        evaluate_run(args.run[0], args.run[1], int(args.run[2]), args)
    else:
        run(args)
