"""Evaluate a foundation model and its baselines on RelBench entity tasks.

An example is an entity at a timestamp, and its target comes from later database rows. Each
model sees only rows dated before the example's timestamp:
- TabICL sees the typed attributes of the entity row only (no related tables). A table's
  time column is part of the temporal protocol, not an attribute: it is never a feature of
  the entity row or a pseudo-target.
- GraphPFN sees one graph made of the sampled, time-respecting neighborhoods of the
  context and query examples, with the features of all tables padded into one matrix.
- Kumo Relational samples the same kind of neighborhoods itself.

The methods are scored on the val and test examples with the RelBench metrics (ROC-AUC
for binary classification, MAE for regression; nMAE divides by the train target std):
- The foundation model end to end, with at most --context-size train examples as context.
- A linear model and a two-layer MLP on embeddings of the examples (label-free by default,
  see embedding/label_free.py; out of fold with all examples of an entity in one fold), or
  on the entity attributes (`--model raw`, no foundation model).
- A two-layer GraphSAGE on the time-respecting neighborhoods of the examples, with the
  padded features of all tables, like GraphPFN sees them. With `--model raw` the entity
  node has its attributes; otherwise it has the example's embedding.
A task whose entity table has no usable column (only names, free text or identifiers) gets an
error line, because the baselines are undefined for it. The task lists leave out the
known cases: rel-trial/site-success, rel-avito/user-visits, rel-avito/user-clicks,
rel-stack/user-engagement, rel-stack/user-badge, rel-amazon/user-churn and rel-amazon/user-ltv.

Train examples are capped at --max-examples (random). Val and test are used in full. The val
examples select the regularization or learning rate of the baselines and stop their
training early, so only the test scores are unbiased. One line per task and seed goes to a
file in outputs/relbench; finished runs are skipped. Each run is a subprocess, and a run that
fails writes an error line.

Run from the repository root:
    uv run python -m evaluations.relbench --model raw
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
from collections.abc import Callable, Iterable
from functools import partial
from pathlib import Path

import numpy as np
import relbench
import torch
from sklearn.base import clone
from sklearn.metrics import (
    average_precision_score,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.preprocessing import StandardScaler
from torch import Tensor
from torch_geometric.utils import to_undirected

from embedding.label_free import select_pseudo_targets
from embedding.relational_data import (
    Examples,
    PaddedFeatures,
    RelationalTask,
    Subgraph,
    Table,
    TemporalSampler,
    typed_columns,
)
from evaluations.linear_models import fit_linear, predict, raw_feature_preprocessor
from evaluations.neural_models import (
    Batch,
    Batches,
    GraphSAGE,
    NeuralModel,
    fit_mlp,
    fit_neural,
)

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
RELATIONAL_BATCH = 512
RELATIONAL_EPOCHS, RELATIONAL_PATIENCE = 20, 5


def database_tables(db) -> dict[str, Table]:
    return {
        name: Table(table.df, table.pkey_col, dict(table.fkey_col_to_pkey_table), table.time_col)
        for name, table in db.table_dict.items()
    }


def load_relbench(dataset: str, task_name: str, max_examples: int, seed: int) -> RelationalTask:
    data = relbench.load_dataset(dataset)
    task = data.load_task(task_name)
    tables = database_tables(task.get_db(upto_test_timestamp=False))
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


class RelationalGraphs:
    """Mini-batch GraphSAGE on a relational task.

    A batch holds the time-respecting neighborhoods of some examples (see
    `embedding.relational_data`), with the entity rows as the output nodes and the padded
    features of all tables, preprocessed as the raw features are. With `embeddings`, the
    entity node of each example gets the example's embedding instead of its raw features.
    """

    def __init__(
        self,
        data: RelationalTask,
        num_neighbors: list[int],
        embeddings: dict[str, np.ndarray] | None,
        device: str,
    ):
        self.entity_table = data.entity_table
        self.num_neighbors = num_neighbors
        self.device = torch.device(device)
        self.examples, self.rows = data.stacked()
        self.sampler = TemporalSampler(data.tables)
        self.padded = PaddedFeatures(data.tables)
        X = self.features(self.rows["train"])[1]
        self.preprocessor = raw_feature_preprocessor(self.padded.categorical).fit(X)
        self.in_dim = self.preprocessor.transform(X[:1]).shape[1]
        self.embeddings, self.entity_dim = None, None
        if embeddings is not None:
            scaler = StandardScaler().fit(embeddings["train"])
            scaled = [scaler.transform(embeddings[part]) for part in data.examples]
            self.embeddings = np.concatenate(scaled).astype(np.float32)
            self.entity_dim = self.embeddings.shape[1]

    def features(self, rows: np.ndarray) -> tuple[Subgraph, np.ndarray]:
        times = self.examples.time[rows]
        subgraph = self.sampler.sample(
            self.entity_table, self.examples.entity[rows], times, self.num_neighbors
        )
        return subgraph, self.padded.features(subgraph, times)

    def inputs(self, rows: np.ndarray) -> tuple[Tensor, ...]:
        """GraphSAGE inputs for the neighborhoods of the given examples, on the device."""
        subgraph, X = self.features(rows)
        x = torch.from_numpy(self.preprocessor.transform(X).astype(np.float32))
        edge_index = to_undirected(torch.from_numpy(subgraph.edge_index))
        inputs = [x, edge_index, torch.arange(len(rows))]
        if self.embeddings is not None:
            inputs.append(torch.from_numpy(self.embeddings[rows]))
        return tuple(tensor.to(self.device) for tensor in inputs)

    def batches(self, part: str, shuffle: bool = False, seed: int = 0) -> Batches:
        rows = self.rows[part]

        def generate() -> Iterable[Batch]:
            order = np.random.default_rng(seed).permutation(rows) if shuffle else rows
            for start in range(0, len(rows), RELATIONAL_BATCH):
                batch = order[start : start + RELATIONAL_BATCH]
                yield self.inputs(batch), self.examples.y[batch]

        return generate

    def fit(self, regression: bool, score: Callable, seed: int) -> NeuralModel:
        return fit_neural(
            lambda out_dim: GraphSAGE(self.in_dim, out_dim, self.entity_dim),
            regression,
            self.batches("train", shuffle=True, seed=seed),
            self.batches("val"),
            self.examples.y[self.rows["train"]],
            self.examples.y[self.rows["val"]],
            score,
            self.device,
            seed,
            RELATIONAL_EPOCHS,
            RELATIONAL_PATIENCE,
        )


def evaluate(data: RelationalTask, runner, args: argparse.Namespace, seed: int) -> dict:
    regression = data.task == "regression"
    y = {part: data.examples[part].y for part in PARTS}
    val_score = partial(score, data)
    result = {part: {"n_examples": len(y[part])} for part in PARTS}
    result["seconds"] = {}

    def baselines(name: str, x: dict[str, np.ndarray], preprocessor, embeddings) -> None:
        """Linear, MLP and GraphSAGE models. `x[part]` are the features of the examples."""
        train, val = (x["train"], y["train"]), (x["val"], y["val"])
        for prefix, fit in (("lr", fit_linear), ("mlp", partial(fit_mlp, seed=seed))):
            start = time.perf_counter()
            model = fit(clone(preprocessor), regression, train, val, val_score, args.device)
            result["seconds"][f"{prefix}_{name}"] = time.perf_counter() - start
            for part in ("val", "test"):
                result[part][f"{prefix}_{name}"] = metrics(data, y[part], predict(model, x[part]))
        start = time.perf_counter()
        graphs = RelationalGraphs(data, args.num_neighbors, embeddings, args.device)
        sage = graphs.fit(regression, val_score, seed)
        result["seconds"][f"sage_{name}"] = time.perf_counter() - start
        for part in ("val", "test"):
            prediction = sage.predict(graphs.batches(part))
            result[part][f"sage_{name}"] = metrics(data, y[part], prediction)

    if args.model == "raw":
        x = {part: data.X[data.examples[part].entity] for part in PARTS}
        baselines("raw_features", x, raw_feature_preprocessor(data.categorical), None)
        return result

    start = time.perf_counter()
    for part in ("val", "test"):
        result[part][args.model] = metrics(data, y[part], runner.predict(part))
    result["seconds"][args.model] = time.perf_counter() - start

    start = time.perf_counter()
    if args.embedding == "task":
        embeddings = {"train": runner.out_of_fold_train()}
        for part in ("val", "test"):
            embeddings[part] = runner.embed(part)
    else:
        embeddings = runner.label_free()
    result["seconds"]["embeddings"] = time.perf_counter() - start
    result["embedding_dim"] = embeddings["train"].shape[1]
    baselines("embeddings", embeddings, StandardScaler(), embeddings)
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


def complete(result: dict, args: argparse.Namespace) -> bool:
    """A finished run with the current methods. Older lines lack the GraphSAGE baseline."""
    name = "raw_features" if args.model == "raw" else "embeddings"
    return "error" not in result and f"sage_{name}" in result["test"]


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
    runner = None
    if args.model != "raw":
        module = importlib.import_module(f"embedding.use_{args.model}")
        runner = module.RelBenchRunner(data, args, seed)
    try:
        result.update(evaluate(data, runner, args, seed))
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
            if complete(result, args):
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
    parser.add_argument("--model", choices=[*DEFAULT_ESTIMATORS, "raw"], required=True)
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
        args.n_estimators = DEFAULT_ESTIMATORS.get(args.model)
    if args.context_size is None:
        args.context_size = DEFAULT_CONTEXT_SIZE.get(args.model)
    if args.run:
        evaluate_run(args.run[0], int(args.run[1]), args)
    else:
        run(args)
