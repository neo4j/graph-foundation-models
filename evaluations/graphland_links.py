"""Link prediction on GraphLand graphs: heuristics, and models on raw features or embeddings.

One graph per GraphLand family: artnet-exp stands for artnet, hm-categories for hm and
web-topics for web. The road graphs are left out: a planar graph with degree at most four
makes link prediction degenerate. Two splits:
- random: the undirected edges are shuffled and split 85/5/10. The train edges are the
  known graph of every part.
- cold: the three THI snapshots of the growing graph. New nodes bring new edges. The val
  positives are the edges of the val snapshot that the train snapshot lacks, and its known
  graph is the train snapshot edges over the val snapshot nodes. The test positives are the
  new edges of the test snapshot, and its known graph is the val snapshot edges. The train
  positives are the train snapshot edges.
A case is a positive pair against --negatives random second nodes that are not adjacent to
the first node in the full graph of the part. At most --max-pairs positives per part are
scored (MRR, Hits@10, Hits@50).

Methods:
- common_neighbors, adamic_adar, resource_allocation: the known graph only (`--model raw`).
- mlp and sage on the raw node features (`--model raw`), or on label-free node embeddings
  computed on the known graph (`--model tabicl|graphpfn|kumo`). The pair scorer is the
  same for all: the Hadamard product of two node vectors through an MLP. mlp takes the
  input through one linear layer; sage encodes it with GraphSAGE over the known graph.
The val cases stop training early and select the learning rate. One line per graph, split
and seed goes to a file in outputs/graphland_links; each run is a subprocess.

Run from the repository root:
    uv run python -m evaluations.graphland_links --model raw
    uv run python -m evaluations.graphland_links --model tabicl --names tolokers-2
    uv run --project envs/graphpfn python -m evaluations.graphland_links --model graphpfn
    uv run --project envs/kumo python -m evaluations.graphland_links --model kumo
"""

import argparse
import importlib
import json
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.base import clone
from sklearn.preprocessing import StandardScaler
from torch import Tensor
from torch_geometric.datasets import GraphLandDataset
from torch_geometric.utils import to_undirected

from embedding.graph_data import GraphData, Snapshot
from evaluations.graphland import DEFAULT_ESTIMATORS, NO_TEMPORAL_SPLIT, per_distinct
from evaluations.linear_models import raw_feature_preprocessor
from evaluations.link_models import (
    LinkGraph,
    adjacency,
    case_nodes,
    fit_link,
    heuristic_scores,
    pair_keys,
    ranking_metrics,
    sample_negatives,
    split_scores,
)

RESULTS_DIR = Path("outputs/graphland_links")
PARTS = ("train", "val", "test")
GRAPH_SIZES = {
    "small": ["tolokers-2", "artnet-exp"],
    "large": ["hm-categories", "avazu-ctr", "city-reviews", "twitch-views"],
    "huge": ["pokec-regions", "web-topics"],
}
FRACTIONS = {"val": 0.05, "test": 0.10}
SPLITS = ("random", "cold")


@dataclass
class LinkPart:
    """The known graph of one part and its positive pairs. Nodes are indexed in this graph."""

    x: np.ndarray
    edge_index: Tensor
    pairs: np.ndarray
    negatives: np.ndarray | None
    context: np.ndarray


@dataclass
class LinkData:
    numerical: np.ndarray
    fraction: np.ndarray
    categorical: np.ndarray
    parts: dict[str, LinkPart]


def load_dataset(name: str, split: str) -> GraphLandDataset:
    return GraphLandDataset(
        "data/graphland",
        name,
        split,
        numerical_features_transform=None,
        fraction_features_transform=None,
        categorical_features_transform=None,
        regression_targets_transform=None,
    )


def undirected_pairs(edge_index: Tensor) -> np.ndarray:
    """Each undirected edge once, as (smaller node, larger node)."""
    src, dst = to_undirected(edge_index).numpy()
    return np.stack([src, dst])[:, src < dst]


def both_directions(pairs: np.ndarray) -> Tensor:
    return torch.from_numpy(np.concatenate([pairs, pairs[::-1]], axis=1))


def all_keys(pairs: np.ndarray, n_nodes: int) -> np.ndarray:
    return np.sort(np.concatenate([pair_keys(*pairs, n_nodes), pair_keys(*pairs[::-1], n_nodes)]))


def cases(
    pairs: np.ndarray, full: np.ndarray, n_nodes: int, args: argparse.Namespace, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """At most --max-pairs positives, each with its negatives from the full graph."""
    rng = np.random.default_rng(seed)
    if pairs.shape[1] > args.max_pairs:
        pairs = pairs[:, np.sort(rng.choice(pairs.shape[1], args.max_pairs, replace=False))]
    negatives = sample_negatives(pairs, all_keys(full, n_nodes), n_nodes, args.negatives, rng)
    return pairs, negatives


def random_split(name: str, args: argparse.Namespace, seed: int) -> LinkData:
    dataset = load_dataset(name, "RL")
    graph = dataset[0]
    pairs = undirected_pairs(graph.edge_index)
    order = np.random.default_rng(seed).permutation(pairs.shape[1])
    n_val, n_test = (int(FRACTIONS[part] * len(order)) for part in ("val", "test"))
    held = {"val": pairs[:, order[:n_val]], "test": pairs[:, order[n_val : n_val + n_test]]}
    train = pairs[:, order[n_val + n_test :]]
    x = graph.x.numpy()
    known = both_directions(train)
    context = np.ones(len(x), dtype=bool)
    parts = {"train": LinkPart(x, known, train, None, context)}
    for part, positives in held.items():
        parts[part] = LinkPart(x, known, *cases(positives, pairs, len(x), args, seed), context)
    return LinkData(
        graph.x_numerical_mask.numpy(),
        graph.x_fraction_mask.numpy(),
        graph.x_categorical_mask.numpy(),
        parts,
    )


def cold_split(name: str, args: argparse.Namespace, seed: int) -> LinkData:
    dataset = load_dataset(name, "THI")
    graphs = [dataset[i] for i in range(3)]
    ids = [graph.cross_snapshot_node_id.numpy() for graph in graphs]
    pairs = [undirected_pairs(graph.edge_index) for graph in graphs]
    x = [graph.x.numpy() for graph in graphs]

    def mapped(earlier: int, later: int) -> np.ndarray:
        """The pairs of an earlier snapshot in the node indices of a later one."""
        position = np.empty(ids[later].max() + 1, dtype=np.int64)
        position[ids[later]] = np.arange(len(ids[later]))
        return position[ids[earlier][pairs[earlier]]]

    def new_pairs(later: int, known: np.ndarray) -> np.ndarray:
        n_nodes = len(x[later])
        keys = pair_keys(*pairs[later], n_nodes)
        return pairs[later][:, ~np.isin(keys, pair_keys(*known, n_nodes), kind="sort")]

    known = {"val": mapped(0, 1), "test": mapped(1, 2)}
    context = {"val": np.isin(ids[1], ids[0]), "test": np.isin(ids[2], ids[0])}
    train_edges = both_directions(known["val"])
    parts = {"train": LinkPart(x[1], train_edges, known["val"], None, context["val"])}
    for part, later in (("val", 1), ("test", 2)):
        positives = new_pairs(later, known[part])
        pairs_part, negatives = cases(positives, pairs[later], len(x[later]), args, seed)
        edges = parts["train"].edge_index if part == "val" else both_directions(known[part])
        parts[part] = LinkPart(x[later], edges, pairs_part, negatives, context[part])
    graph = dataset[0]
    return LinkData(
        graph.x_numerical_mask.numpy(),
        graph.x_fraction_mask.numpy(),
        graph.x_categorical_mask.numpy(),
        parts,
    )


def snapshots(data: LinkData) -> dict[str, Snapshot]:
    """One snapshot per distinct known graph, for the embedding runners."""
    made = {}
    for link in data.parts.values():
        key = (id(link.x), id(link.edge_index))
        if key not in made:
            n_nodes = len(link.x)
            zeros = np.zeros(n_nodes, dtype=np.float32)
            ones = np.ones(n_nodes, dtype=bool)
            made[key] = Snapshot(link.x, zeros, link.edge_index, link.context, ones)
    return {part: made[(id(link.x), id(link.edge_index))] for part, link in data.parts.items()}


def evaluate(data: LinkData, runner, args: argparse.Namespace, seed: int) -> dict:
    parts = data.parts
    result = {part: {"n_pairs": parts[part].pairs.shape[1]} for part in ("val", "test")}
    result["seconds"] = {}
    device = torch.device(args.device)
    edges = per_distinct(
        {part: link.edge_index for part, link in parts.items()}, lambda e: e.to(device)
    )

    def baselines(name: str, full: dict[str, np.ndarray], preprocessor) -> None:
        train = parts["train"]
        fitted = clone(preprocessor).fit(full["train"][train.context])
        x = per_distinct(
            full, lambda a: torch.from_numpy(fitted.transform(a).astype(np.float32)).to(device)
        )
        graphs = {}
        for part, link in parts.items():
            pairs = torch.from_numpy(link.pairs).to(device)
            negatives = link.negatives
            if negatives is not None:
                negatives = torch.from_numpy(negatives).to(device)
            graphs[part] = LinkGraph(x[part], edges[part], pairs, negatives)
        in_dim = x["train"].shape[1]
        for prefix, graph in (("mlp", False), ("sage", True)):
            start = time.perf_counter()
            model = fit_link(in_dim, graph, graphs["train"], graphs["val"], device, seed)
            result["seconds"][f"{prefix}_{name}"] = time.perf_counter() - start
            for part in ("val", "test"):
                result[part][f"{prefix}_{name}"] = model.evaluate(graphs[part])

    if args.model == "raw":
        start = time.perf_counter()
        for part in ("val", "test"):
            link = parts[part]
            src, dst = case_nodes(link.pairs, link.negatives)
            scores = heuristic_scores(adjacency(link.edge_index, len(link.x)), src, dst)
            for name, values in scores.items():
                result[part][name] = ranking_metrics(*split_scores(values, link.pairs.shape[1]))
        result["seconds"]["heuristics"] = time.perf_counter() - start
        raw = {part: link.x for part, link in parts.items()}
        baselines("raw_features", raw, raw_feature_preprocessor(data.categorical))
        return result

    start = time.perf_counter()
    embeddings = per_distinct(snapshots(data), runner.label_free)
    result["seconds"]["embeddings"] = time.perf_counter() - start
    result["embedding_dim"] = embeddings["train"].shape[1]
    baselines("embeddings", embeddings, StandardScaler())
    return result


def results_path(args: argparse.Namespace) -> Path:
    if args.model == "raw":
        return RESULTS_DIR / "raw.jsonl"
    embedding = f"pseudo{args.pseudo_targets}x{args.embedding_estimators}"
    return RESULTS_DIR / f"{args.model}_{embedding}_folds{args.n_folds}.jsonl"


def write_result(path: Path, result: dict) -> None:
    with path.open("a") as results:
        results.write(json.dumps(result) + "\n")


def evaluate_run(name: str, split: str, seed: int, args: argparse.Namespace) -> None:
    data = (random_split if split == "random" else cold_split)(name, args, seed)
    runner = None
    if args.model != "raw":
        graph_data = GraphData(
            "regression", None, data.numerical, data.fraction, data.categorical, snapshots(data)
        )
        module = importlib.import_module(f"embedding.use_{args.model}")
        runner = module.Runner(graph_data, args, seed)
    result = {"dataset": name, "split": split, "seed": seed}
    try:
        result.update(evaluate(data, runner, args, seed))
        scores = "  ".join(
            f"{method} {values['mrr']:.4f}"
            for method, values in result["test"].items()
            if method != "n_pairs"
        )
        print(f"{name} {split} seed {seed} test MRR: {scores}", flush=True)
    except torch.cuda.OutOfMemoryError:
        result["error"] = "OutOfMemoryError"
        print(f"{name} {split} seed {seed}: out of GPU memory", flush=True)
    write_result(results_path(args), result)


def run(args: argparse.Namespace) -> None:
    """Run every pending (graph, split, seed) in its own subprocess."""
    path = results_path(args)
    path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if path.exists():
        for line in path.read_text().splitlines():
            result = json.loads(line)
            if "error" not in result:
                done.add((result["dataset"], result["split"], result["seed"]))

    names = args.names or [name for size in args.sizes for name in GRAPH_SIZES[size]]
    for name in names:
        for split in args.splits:
            if split == "cold" and name in NO_TEMPORAL_SPLIT:
                continue
            for seed in range(args.n_seeds):
                if (name, split, seed) in done:
                    continue
                command = [sys.executable, "-m", "evaluations.graphland_links", *sys.argv[1:]]
                code = subprocess.run([*command, "--run", name, split, str(seed)]).returncode
                if code != 0:
                    print(f"{name} {split} seed {seed}: exit code {code}", flush=True)
                    error = {"dataset": name, "split": split, "seed": seed}
                    write_result(path, {**error, "error": f"exit code {code}"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=[*DEFAULT_ESTIMATORS, "raw"], required=True)
    parser.add_argument("--sizes", nargs="+", choices=list(GRAPH_SIZES), default=["small"])
    parser.add_argument("--names", nargs="+")
    parser.add_argument("--splits", nargs="+", choices=SPLITS, default=SPLITS)
    parser.add_argument("--run", nargs=3, metavar=("NAME", "SPLIT", "SEED"), help=argparse.SUPPRESS)
    parser.add_argument("--n-seeds", type=int, default=1)
    parser.add_argument("--negatives", type=int, default=500)
    parser.add_argument("--max-pairs", type=int, default=20_000)
    parser.add_argument("--embedding-estimators", type=int, default=1)
    parser.add_argument("--pseudo-targets", type=int, default=4)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-neighbors", type=int, nargs="+", default=[16, 16])
    parser.add_argument("--context-size", type=int, default=10_000)
    args = parser.parse_args()
    args.n_estimators = DEFAULT_ESTIMATORS.get(args.model)
    if args.run:
        evaluate_run(args.run[0], args.run[1], int(args.run[2]), args)
    else:
        run(args)
