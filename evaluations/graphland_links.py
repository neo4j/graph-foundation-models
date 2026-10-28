"""Link prediction on GraphLand graphs: heuristics, and models on raw features or embeddings.

One graph per GraphLand family: artnet-exp stands for artnet, hm-categories for hm and
web-topics for web. The road graphs are left out: a planar graph with degree at most four
makes link prediction degenerate. Two split types:
- random: the undirected edges are shuffled and split 85/5/10. The train edges are the
  known graph of every split.
- cold: the three THI snapshots of the growing graph. New nodes bring new edges. The val
  positives are the edges of the val snapshot that the train snapshot lacks, and its known
  graph is the train snapshot edges over the val snapshot nodes. The test positives are the
  new edges of the test snapshot, and its known graph is the val snapshot edges. The train
  positives are the train snapshot edges.
A case is a positive pair against --negatives random second nodes that are not adjacent to
the first node in the full graph of the split. At most --max-pairs positives per split are
scored (MRR, Hits@10, Hits@50).

Methods:
- common_neighbors, adamic_adar, resource_allocation: the known graph only (`--model raw`).
- mlp and sage on the raw node features (`--model raw`), or on label-free node embeddings
  computed on the known graph (`--model tabicl|graphpfn|kumo`). The pair scorer is the
  same for all: the Hadamard product of two node vectors through an MLP. mlp takes the
  input through one linear layer; sage encodes it with GraphSAGE over the known graph.
The val cases stop training early and select the learning rate. One line per graph, split
type and seed goes to a file in outputs/graphland_links; each run is a subprocess.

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
from functools import partial
from pathlib import Path

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch import Tensor
from torch_geometric.data import Data

from embedding.graph_data import GraphTask, apply_per_graph
from evaluations.baseline_models import (
    LEARNING_RATES,
    adjacency,
    preprocessed,
    raw_feature_preprocessor,
)
from evaluations.graphland import (
    DEFAULT_ESTIMATORS,
    NO_TEMPORAL_SPLIT,
    graphland_dataset,
)
from evaluations.link_models import (
    LinkGraph,
    LinkPredictor,
    case_nodes,
    heuristic_scores,
    pair_keys,
    ranking_metrics,
    sample_negatives,
    split_scores,
)


RESULTS_DIR = Path("outputs/graphland_links")
SPLITS = ("train", "val", "test")
GRAPH_SIZES = {
    "small": ["tolokers-2", "artnet-exp"],
    "large": ["hm-categories", "avazu-ctr", "city-reviews", "twitch-views"],
    "huge": ["pokec-regions", "web-topics"],
}
FRACTIONS = {"val": 0.05, "test": 0.10}
SPLIT_TYPES = ("random", "cold")


@dataclass
class LinkSplit:
    """The known graph of one split and its positive pairs. Nodes are indexed in this graph.

    The train mask of the graph marks the context nodes of the label-free embeddings.
    """

    graph: Data
    pairs: np.ndarray
    negatives: np.ndarray | None


def _undirected_pairs(edge_index: Tensor) -> np.ndarray:
    """Each edge of an undirected graph once, as (smaller node, larger node)."""
    src, dst = edge_index.numpy()
    return np.stack([src, dst])[:, src < dst]


def _known_graph(graph: Data, pairs: np.ndarray, train_mask: np.ndarray) -> Data:
    """The nodes of `graph` with the known pairs as undirected edges."""
    return Data(
        x=graph.x,
        edge_index=torch.from_numpy(np.concatenate([pairs, pairs[::-1]], axis=1)),
        train_mask=torch.from_numpy(train_mask),
        x_numerical_mask=graph.x_numerical_mask,
        x_fraction_mask=graph.x_fraction_mask,
        x_categorical_mask=graph.x_categorical_mask,
    )


def _cases(
    pairs: np.ndarray,
    full: np.ndarray,
    n_nodes: int,
    args: argparse.Namespace,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """At most --max-pairs positives, each with its negatives from the full graph."""
    rng = np.random.default_rng(seed)
    if pairs.shape[1] > args.max_pairs:
        pairs = pairs[
            :, np.sort(rng.choice(pairs.shape[1], args.max_pairs, replace=False))
        ]
    full_keys = np.sort(
        np.concatenate([pair_keys(*full, n_nodes), pair_keys(*full[::-1], n_nodes)])
    )
    negatives = sample_negatives(pairs, full_keys, n_nodes, args.negatives, rng)
    return pairs, negatives


def _random_split(
    name: str, args: argparse.Namespace, seed: int
) -> dict[str, LinkSplit]:
    graph = graphland_dataset(name, "RL")[0]
    n_nodes = graph.num_nodes
    pairs = _undirected_pairs(graph.edge_index)
    order = np.random.default_rng(seed).permutation(pairs.shape[1])
    n_val, n_test = (int(FRACTIONS[split] * len(order)) for split in ("val", "test"))
    held = {
        "val": pairs[:, order[:n_val]],
        "test": pairs[:, order[n_val : n_val + n_test]],
    }
    train = pairs[:, order[n_val + n_test :]]
    known = _known_graph(graph, train, np.ones(n_nodes, dtype=bool))
    splits = {"train": LinkSplit(known, train, None)}
    for split, positives in held.items():
        splits[split] = LinkSplit(known, *_cases(positives, pairs, n_nodes, args, seed))
    return splits


def _cold_split(name: str, args: argparse.Namespace, seed: int) -> dict[str, LinkSplit]:
    graphs = list(graphland_dataset(name, "THI"))
    ids = [graph.cross_snapshot_node_id.numpy() for graph in graphs]
    pairs = [_undirected_pairs(graph.edge_index) for graph in graphs]

    def mapped(earlier: int, later: int) -> np.ndarray:
        """The pairs of an earlier snapshot in the node indices of a later one."""
        position = np.empty(ids[later].max() + 1, dtype=np.int64)
        position[ids[later]] = np.arange(len(ids[later]))
        return position[ids[earlier][pairs[earlier]]]

    known = {"val": mapped(0, 1), "test": mapped(1, 2)}
    known_graphs = {
        split: _known_graph(graphs[later], known[split], np.isin(ids[later], ids[0]))
        for split, later in (("val", 1), ("test", 2))
    }
    splits = {"train": LinkSplit(known_graphs["val"], known["val"], None)}
    for split, later in (("val", 1), ("test", 2)):
        n_nodes = graphs[later].num_nodes
        keys = pair_keys(*pairs[later], n_nodes)
        new = ~np.isin(keys, pair_keys(*known[split], n_nodes), kind="sort")
        cases = _cases(pairs[later][:, new], pairs[later], n_nodes, args, seed)
        splits[split] = LinkSplit(known_graphs[split], *cases)
    return splits


def _evaluate(
    splits: dict[str, LinkSplit], runner, args: argparse.Namespace, seed: int
) -> dict:
    graphs = {split: link.graph for split, link in splits.items()}
    result = {
        split: {"n_pairs": splits[split].pairs.shape[1]} for split in ("val", "test")
    }
    result["seconds"] = {}
    device = torch.device(args.device)

    if args.model == "raw":
        start = time.perf_counter()
        for split in ("val", "test"):
            link = splits[split]
            src, dst = case_nodes(link.pairs, link.negatives)
            scores = heuristic_scores(
                link.graph.edge_index, link.graph.num_nodes, src, dst
            )
            for name, values in scores.items():
                result[split][name] = ranking_metrics(
                    *split_scores(values, link.pairs.shape[1])
                )
        result["seconds"]["heuristics"] = time.perf_counter() - start
        inputs = "raw_features"
        features = apply_per_graph(
            Tensor.numpy, {split: graph.x for split, graph in graphs.items()}
        )
        preprocessor = raw_feature_preprocessor(
            graphs["train"].x_categorical_mask.numpy()
        )
    else:
        start = time.perf_counter()
        features = apply_per_graph(runner.label_free, graphs)
        result["seconds"]["embeddings"] = time.perf_counter() - start
        result["embedding_dim"] = features["train"].shape[1]
        inputs = "embeddings"
        preprocessor = StandardScaler()

    preprocessor.fit(features["train"][graphs["train"].train_mask.numpy()])
    x = apply_per_graph(partial(preprocessed, preprocessor, device=device), features)
    adjacencies = apply_per_graph(
        lambda graph: adjacency(graph.edge_index, graph.num_nodes).to(device), graphs
    )
    link_graphs = {}
    for split, link in splits.items():
        pairs = torch.from_numpy(link.pairs).to(device)
        negatives = (
            None
            if link.negatives is None
            else torch.from_numpy(link.negatives).to(device)
        )
        link_graphs[split] = LinkGraph(x[split], adjacencies[split], pairs, negatives)
    for method, graph in (("mlp", False), ("sage", True)):
        start = time.perf_counter()
        models = [
            LinkPredictor(
                link_graphs["train"].x.shape[1], graph, learning_rate, device, seed
            ).fit(link_graphs["train"], link_graphs["val"])
            for learning_rate in LEARNING_RATES
        ]
        model = max(models, key=lambda model: model.val_score)
        result["seconds"][f"{method}_{inputs}"] = time.perf_counter() - start
        for split in ("val", "test"):
            result[split][f"{method}_{inputs}"] = model.evaluate(link_graphs[split])
    return result


def _results_path(args: argparse.Namespace) -> Path:
    if args.model == "raw":
        return RESULTS_DIR / "raw.jsonl"
    embedding = f"pseudo{args.pseudo_targets}x{args.embedding_estimators}"
    return RESULTS_DIR / f"{args.model}_{embedding}_folds{args.n_folds}.jsonl"


def _evaluate_run(
    name: str, split_type: str, seed: int, args: argparse.Namespace
) -> None:
    splits = (_random_split if split_type == "random" else _cold_split)(
        name, args, seed
    )
    runner = None
    if args.model != "raw":
        graphs = {split: link.graph for split, link in splits.items()}
        data = GraphTask("link_prediction", None, graphs)
        runner = importlib.import_module(f"embedding.use_{args.model}").Runner(
            data, args, seed
        )
    result = {"dataset": name, "split_type": split_type, "seed": seed}
    try:
        result.update(_evaluate(splits, runner, args, seed))
        scores = "  ".join(
            f"{method} {values['mrr']:.4f}"
            for method, values in result["test"].items()
            if method != "n_pairs"
        )
        print(f"{name} {split_type} seed {seed} test MRR: {scores}", flush=True)
    except torch.cuda.OutOfMemoryError:
        result["error"] = "OutOfMemoryError"
        print(f"{name} {split_type} seed {seed}: out of GPU memory", flush=True)
    with _results_path(args).open("a") as results:
        results.write(json.dumps(result) + "\n")


def _run(args: argparse.Namespace) -> None:
    """Run every pending (graph, split type, seed) in its own subprocess."""
    path = _results_path(args)
    path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if path.exists():
        for line in path.read_text().splitlines():
            result = json.loads(line)
            if "error" not in result:
                done.add((result["dataset"], result["split_type"], result["seed"]))

    names = args.names or [name for size in args.sizes for name in GRAPH_SIZES[size]]
    for name in names:
        for split_type in args.split_types:
            if split_type == "cold" and name in NO_TEMPORAL_SPLIT:
                continue
            for seed in range(args.n_seeds):
                if (name, split_type, seed) in done:
                    continue
                command = [
                    sys.executable,
                    "-m",
                    "evaluations.graphland_links",
                    *sys.argv[1:],
                ]
                code = subprocess.run(
                    [*command, "--run", name, split_type, str(seed)]
                ).returncode
                if code != 0:
                    print(
                        f"{name} {split_type} seed {seed}: exit code {code}", flush=True
                    )
                    error = {"dataset": name, "split_type": split_type, "seed": seed}
                    with path.open("a") as results:
                        results.write(
                            json.dumps({**error, "error": f"exit code {code}"}) + "\n"
                        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=[*DEFAULT_ESTIMATORS, "raw"], required=True)
    parser.add_argument(
        "--sizes", nargs="+", choices=list(GRAPH_SIZES), default=["small"]
    )
    parser.add_argument("--names", nargs="+")
    parser.add_argument(
        "--split-types", nargs="+", choices=SPLIT_TYPES, default=SPLIT_TYPES
    )
    parser.add_argument(
        "--run", nargs=3, metavar=("NAME", "SPLIT_TYPE", "SEED"), help=argparse.SUPPRESS
    )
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
        _evaluate_run(args.run[0], args.run[1], int(args.run[2]), args)
    else:
        _run(args)
