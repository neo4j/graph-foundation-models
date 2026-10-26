"""Evaluate baselines on RelBench recommendation tasks.

An example is a source entity at a timestamp. Its targets are the destination entities it
links to in the window after the timestamp. A method ranks the candidate destination rows
for each example, and RelBench scores the top k with MAP@k. The candidates of a part are
all destination rows, dated at or before the part's timestamp when the destination table has
a time column. The train examples are those of the last train window, capped at
--max-examples at random. Val and test are used in full.

Methods:
- popularity: the k most frequent destinations in the earlier target tables (the full train
  table for val, train and val for test). past_visit: the source's own most frequent past
  destinations first, then the popular ones.
- mlp and sage: two-tower models. A source tower and a destination tower give vectors
  whose dot product scores a pair. An mlp tower takes the typed attributes of the row
  (`--model raw`) or the label-free embedding of the example (`--model
  tabicl|graphpfn|kumo`) through one linear layer. A sage tower encodes the
  time-respecting neighborhood of the example with GraphSAGE, as evaluations/relbench.py
  does, with the embedding on the entity node when there is one. Training is a softmax
  over the positive destination and --negatives random train candidates. The val MAP stops
  training early and selects the learning rate.
Tasks whose source or destination table has no usable column are left out
(condition-sponsor-run, site-sponsor-run, user-post-comment, the rel-amazon tasks), and so
is user-ad-visit with its six million destination rows.

One line per task and seed goes to a file in outputs/relbench_links; each run is a subprocess.

Run from the repository root:
    uv run python -m evaluations.relbench_links --model raw
    uv run python -m evaluations.relbench_links --model tabicl --tasks rel-f1/driver-circuit-compete
    uv run --project envs/graphpfn python -m evaluations.relbench_links --model graphpfn
    uv run --project envs/kumo python -m evaluations.relbench_links --model kumo
"""

import argparse
import importlib
import json
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import relbench
import torch
from sklearn.preprocessing import StandardScaler
from torch import Tensor, nn
from torch.nn.functional import cross_entropy

from embedding.label_free import select_pseudo_targets
from embedding.relational_data import Examples, RelationalTask, Table, typed_columns
from evaluations.linear_models import raw_feature_preprocessor
from evaluations.neural_models import HIDDEN, LEARNING_RATES, WEIGHT_DECAY, GraphSAGE
from evaluations.relbench import (
    DEFAULT_CONTEXT_SIZE,
    DEFAULT_ESTIMATORS,
    RelationalGraphs,
    database_tables,
    write_result,
)

RESULTS_DIR = Path("outputs/relbench_links")
PARTS = ("train", "val", "test")
TASK_SIZES = {
    "small": ["rel-f1/driver-circuit-compete"],
    "large": ["rel-hm/user-item-purchase", "rel-stack/post-post-related"],
}
BATCH_PAIRS = 512
ENCODE_ROWS = 2048
SCORE_ROWS = 4096
RETRIEVAL_EPOCHS, RETRIEVAL_PATIENCE = 20, 5


@dataclass
class Recommendation:
    """A recommendation task: source examples, candidate destination examples, targets."""

    task: relbench.base.RecommendationTask
    src: RelationalTask
    dst: RelationalTask
    pairs: np.ndarray
    frames: dict[str, pd.DataFrame]
    targets: dict

    @property
    def k(self) -> int:
        return self.task.eval_k


def entity_task(table_name: str, tables: dict[str, Table], examples: dict) -> RelationalTask:
    table = tables[table_name]
    X, categorical, columns = typed_columns(table.df, {table.key, *table.foreign_keys, table.time})
    return RelationalTask(
        tables, table_name, "regression", None, 1.0, examples, X, categorical, columns
    )


def load_recommendation(
    dataset: str, task_name: str, max_examples: int, seed: int
) -> Recommendation:
    data = relbench.load_dataset(dataset)
    task = data.load_task(task_name)
    tables = database_tables(task.get_db(upto_test_timestamp=False))
    src_table, dst_table = tables[task.src_entity_table], tables[task.dst_entity_table]
    src_rows = pd.Index(src_table.df[src_table.key])
    dst_rows = pd.Index(dst_table.df[dst_table.key])
    targets = {part: task.get_table(part, mask_input_cols=False) for part in PARTS}
    frames = {part: table.df for part, table in targets.items()}
    train = frames["train"]
    last = train[train[task.time_col] == train[task.time_col].max()]
    if len(last) > max_examples:
        last = last.sample(max_examples, random_state=seed)
    parts = {"train": last, "val": frames["val"], "test": frames["test"]}
    targets["train"] = relbench.base.Table(
        last, targets["train"].fkey_col_to_pkey_table, None, None
    )

    src_examples, dst_examples = {}, {}
    for part, df in parts.items():
        times = df[task.time_col].to_numpy(dtype="datetime64[ns]")
        entity = src_rows.get_indexer(df[task.src_entity_col])
        src_examples[part] = Examples(entity, times, np.zeros(len(df), dtype=np.float32))
        candidates = np.arange(len(dst_table.df))
        if dst_table.time:
            dated = dst_table.df[dst_table.time].to_numpy(dtype="datetime64[ns]")
            candidates = candidates[dated <= times.max()]
        dst_times = np.full(len(candidates), times.max(), dtype="datetime64[ns]")
        dst_examples[part] = Examples(candidates, dst_times, np.zeros(len(candidates), np.float32))

    sources = np.repeat(np.arange(len(last)), last[task.dst_entity_col].map(len).to_numpy())
    destinations = dst_rows.get_indexer(np.concatenate(last[task.dst_entity_col].to_list()))
    positions = np.searchsorted(dst_examples["train"].entity, destinations)
    return Recommendation(
        task,
        entity_task(task.src_entity_table, tables, src_examples),
        entity_task(task.dst_entity_table, tables, dst_examples),
        np.stack([sources, positions]),
        frames,
        targets,
    )


def history(rec: Recommendation, part: str) -> pd.DataFrame:
    """The target rows dated before the part, one row per (source, destination)."""
    earlier = [rec.frames["train"]] + ([rec.frames["val"]] if part == "test" else [])
    task = rec.task
    return pd.concat(earlier)[[task.src_entity_col, task.dst_entity_col]].explode(
        task.dst_entity_col
    )


def popularity(rec: Recommendation, part: str) -> np.ndarray:
    top = history(rec, part)[rec.task.dst_entity_col].value_counts().index[: rec.k].to_numpy()
    return np.tile(top, (len(rec.frames[part]), 1))


def past_visit(rec: Recommendation, part: str) -> np.ndarray:
    task = rec.task
    popular = popularity(rec, part)[0]
    counts = history(rec, part).value_counts()
    own = counts.reset_index().groupby(task.src_entity_col)[task.dst_entity_col].agg(list)
    prediction = np.empty((len(rec.frames[part]), rec.k), dtype=popular.dtype)
    for row, source in enumerate(rec.frames[part][task.src_entity_col]):
        visited = own.get(source, [])[: rec.k]
        filler = popular[~np.isin(popular, visited)]
        prediction[row] = np.concatenate([visited, filler])[: rec.k]
    return prediction


def mean_average_precision(rec: Recommendation, part: str, prediction: np.ndarray) -> dict:
    return rec.task.evaluate(prediction, rec.targets[part])


class RowInputs:
    """Tower inputs that are one vector per example: attributes or embeddings."""

    def __init__(self, features: dict[str, np.ndarray], device: torch.device):
        self.x = torch.from_numpy(np.concatenate([features[part] for part in PARTS])).to(device)
        sizes = np.cumsum([0, *(len(features[part]) for part in PARTS)])
        self.rows = {part: np.arange(sizes[i], sizes[i + 1]) for i, part in enumerate(PARTS)}
        self.in_dim = self.x.shape[1]
        self.entity_dim = None

    def inputs(self, rows: np.ndarray) -> tuple[Tensor]:
        return (self.x[torch.from_numpy(rows).to(self.x.device)],)


def tower(source, graph: bool) -> nn.Module:
    if graph:
        return GraphSAGE(source.in_dim, HIDDEN, source.entity_dim)
    return nn.Sequential(nn.Linear(source.in_dim, HIDDEN), nn.ReLU())


class Retriever:
    """Two towers whose dot product scores a (source example, destination example) pair."""

    def __init__(self, src, dst, graph: bool, learning_rate: float, device: str, seed: int):
        self.src, self.dst = src, dst
        self.graph = graph
        self.learning_rate = learning_rate
        self.device = torch.device(device)
        self.seed = seed

    def fit(
        self, pairs: np.ndarray, n_negatives: int, score: Callable[["Retriever"], float]
    ) -> "Retriever":
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self.src_tower = tower(self.src, self.graph).to(self.device)
        self.dst_tower = tower(self.dst, self.graph).to(self.device)
        parameters = [*self.src_tower.parameters(), *self.dst_tower.parameters()]
        optimizer = torch.optim.AdamW(parameters, lr=self.learning_rate, weight_decay=WEIGHT_DECAY)
        candidates = self.dst.rows["train"]
        best, bad_epochs = -np.inf, 0
        for _ in range(RETRIEVAL_EPOCHS):
            self.src_tower.train()
            self.dst_tower.train()
            order = rng.permutation(pairs.shape[1])
            for start in range(0, len(order), BATCH_PAIRS):
                sources, positives = pairs[:, order[start : start + BATCH_PAIRS]]
                negatives = rng.choice(candidates, n_negatives)
                s = self.src_tower(*self.src.inputs(sources))
                d = self.dst_tower(*self.dst.inputs(np.concatenate([positives, negatives])))
                positive = (s * d[: len(sources)]).sum(dim=1, keepdim=True)
                logits = torch.cat([positive, s @ d[len(sources) :].T], dim=1)
                optimizer.zero_grad()
                cross_entropy(
                    logits, torch.zeros(len(sources), dtype=torch.long, device=self.device)
                ).backward()
                optimizer.step()
            value = score(self)
            if value > best:
                best, bad_epochs = value, 0
                state = [
                    {name: tensor.clone() for name, tensor in tower.state_dict().items()}
                    for tower in (self.src_tower, self.dst_tower)
                ]
            else:
                bad_epochs += 1
                if bad_epochs == RETRIEVAL_PATIENCE:
                    break
        self.src_tower.load_state_dict(state[0])
        self.dst_tower.load_state_dict(state[1])
        self.val_score = best
        return self

    @torch.no_grad()
    def encode(self, tower: nn.Module, source, rows: np.ndarray) -> Tensor:
        tower.eval()
        return torch.cat(
            [
                tower(*source.inputs(rows[start : start + ENCODE_ROWS]))
                for start in range(0, len(rows), ENCODE_ROWS)
            ]
        )

    @torch.no_grad()
    def predict(self, part: str, k: int) -> np.ndarray:
        """The positions of the top k candidates of the part for each of its examples."""
        d = self.encode(self.dst_tower, self.dst, self.dst.rows[part])
        s = self.encode(self.src_tower, self.src, self.src.rows[part])
        top = [
            torch.topk(s[start : start + SCORE_ROWS] @ d.T, k, dim=1).indices.cpu()
            for start in range(0, len(s), SCORE_ROWS)
        ]
        return torch.cat(top).numpy()


def fit_retriever(src, dst, graph: bool, pairs, n_negatives, score, device, seed) -> Retriever:
    models = [
        Retriever(src, dst, graph, learning_rate, device, seed).fit(pairs, n_negatives, score)
        for learning_rate in LEARNING_RATES
    ]
    return max(models, key=lambda model: model.val_score)


def evaluate(rec: Recommendation, runners, args: argparse.Namespace, seed: int) -> dict:
    result = {part: {"n_examples": len(rec.frames[part])} for part in ("val", "test")}
    result["seconds"] = {}
    device = torch.device(args.device)
    dst_ids = (
        rec.dst.tables[rec.dst.entity_table].df[rec.dst.tables[rec.dst.entity_table].key].to_numpy()
    )

    def score(model: Retriever, part: str) -> dict:
        positions = model.predict(part, rec.k)
        prediction = dst_ids[rec.dst.examples[part].entity[positions]]
        return mean_average_precision(rec, part, prediction)

    def baselines(name: str, rows: tuple, graphs: tuple) -> None:
        for prefix, graph, (src, dst) in (("mlp", False, rows), ("sage", True, graphs)):
            start = time.perf_counter()
            model = fit_retriever(
                src,
                dst,
                graph,
                rec.pairs,
                args.negatives,
                lambda m: score(m, "val")["map"],
                device,
                seed,
            )
            result["seconds"][f"{prefix}_{name}"] = time.perf_counter() - start
            for part in ("val", "test"):
                result[part][f"{prefix}_{name}"] = score(model, part)

    if args.model == "raw":
        start = time.perf_counter()
        for method in (popularity, past_visit):
            for part in ("val", "test"):
                result[part][method.__name__] = mean_average_precision(rec, part, method(rec, part))
        result["seconds"]["heuristics"] = time.perf_counter() - start
        rows = []
        for data in (rec.src, rec.dst):
            preprocessor = raw_feature_preprocessor(data.categorical)
            preprocessor.fit(data.X[data.examples["train"].entity])
            features = {
                part: preprocessor.transform(data.X[examples.entity]).astype(np.float32)
                for part, examples in data.examples.items()
            }
            rows.append(RowInputs(features, device))
        graphs = [
            RelationalGraphs(data, args.num_neighbors, None, device) for data in (rec.src, rec.dst)
        ]
        baselines("raw_features", tuple(rows), tuple(graphs))
        return result

    start = time.perf_counter()
    embeddings = [runner.label_free() for runner in runners]
    result["seconds"]["embeddings"] = time.perf_counter() - start
    result["embedding_dim"] = [e["train"].shape[1] for e in embeddings]
    rows = []
    for e in embeddings:
        scaler = StandardScaler().fit(e["train"])
        rows.append(
            RowInputs(
                {part: scaler.transform(e[part]).astype(np.float32) for part in PARTS}, device
            )
        )
    graphs = [
        RelationalGraphs(data, args.num_neighbors, e, device)
        for data, e in zip((rec.src, rec.dst), embeddings, strict=True)
    ]
    baselines("embeddings", tuple(rows), tuple(graphs))
    return result


def results_path(args: argparse.Namespace) -> Path:
    if args.model == "raw":
        return RESULTS_DIR / "raw.jsonl"
    embedding = f"pseudo{args.pseudo_targets}x{args.embedding_estimators}"
    return RESULTS_DIR / f"{args.model}_{embedding}_folds{args.n_folds}.jsonl"


def evaluate_run(name: str, seed: int, args: argparse.Namespace) -> None:
    dataset, task_name = name.split("/")
    rec = load_recommendation(dataset, task_name, args.max_examples, seed)
    result = {"task": name, "seed": seed}
    for data in (rec.src, rec.dst):
        if not select_pseudo_targets(data.X, data.categorical, 1, np.random.default_rng(0)):
            print(f"{name}: no usable column in table {data.entity_table}", flush=True)
            write_result(
                results_path(args), {**result, "error": f"no usable column in {data.entity_table}"}
            )
            return
    runners = None
    if args.model != "raw":
        module = importlib.import_module(f"embedding.use_{args.model}")
        runners = [module.RelBenchRunner(data, args, seed) for data in (rec.src, rec.dst)]
    try:
        result.update(evaluate(rec, runners, args, seed))
        scores = "  ".join(
            f"{method} {values['map']:.4f}"
            for method, values in result["test"].items()
            if method != "n_examples"
        )
        print(f"{name} seed {seed} test MAP: {scores}", flush=True)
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
            command = [sys.executable, "-m", "evaluations.relbench_links", *sys.argv[1:]]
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
    parser.add_argument("--n-seeds", type=int, default=1)
    parser.add_argument("--negatives", type=int, default=256)
    parser.add_argument("--max-examples", type=int, default=20_000)
    parser.add_argument("--embedding-estimators", type=int, default=1)
    parser.add_argument("--pseudo-targets", type=int, default=4)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--context-size", type=int)
    parser.add_argument("--num-neighbors", type=int, nargs="+", default=[16, 16])
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    args.n_estimators = DEFAULT_ESTIMATORS.get(args.model)
    if args.context_size is None:
        args.context_size = DEFAULT_CONTEXT_SIZE.get(args.model)
    if args.run:
        evaluate_run(args.run[0], int(args.run[1]), args)
    else:
        run(args)
