import logging
import os
import random
import time
import warnings
from collections import defaultdict
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.exceptions import ConvergenceWarning
from torch.utils.data import DataLoader, Dataset, Subset
from torch_geometric.data import Data
from torch_geometric.datasets import (
    Actor,
    Amazon,
    Coauthor,
    GraphLandDataset,
    HeterophilousGraphDataset,
    Planetoid,
    WikiCS,
)
from torch_geometric.nn.models import LabelPropagation
from torch_geometric.utils import scatter, to_undirected

from evaluation.metrics import (
    baseline_metrics,
    classification_metrics,
    format_metrics,
    is_task,
    model_metrics,
    num_classes,
    standardize,
    standardize_targets,
    task_baselines,
)
from evaluation.timing import TOTAL, ForwardTimer
from inference.ensemble import predict
from inference.transforms import MAX_FEATURES, MAX_RAW_FEATURES, pca_features
from priors.generate_graph import generate_graph, link_pair_counts, sample_link_pairs
from priors.generate_nodes import NodeGenerator
from training import distributed


logger = logging.getLogger(__name__)

PRIOR_GRAPHS_DIR = Path(__file__).parents[1] / "data" / "validation" / "graph_prior"
GRAPHLAND_DIR = Path(__file__).parents[1] / "data" / "graphland"
PYG_DIR = Path(__file__).parents[1] / "data" / "pyg"
PYG_DATASETS = {
    "cora": partial(Planetoid, PYG_DIR, "Cora"),
    "citeseer": partial(Planetoid, PYG_DIR, "CiteSeer"),
    "pubmed": partial(Planetoid, PYG_DIR, "PubMed"),
    "coauthor cs": partial(Coauthor, PYG_DIR, "CS"),
    "coauthor physics": partial(Coauthor, PYG_DIR, "Physics"),
    "actor": partial(Actor, PYG_DIR / "actor"),
    "amazon computers": partial(Amazon, PYG_DIR, "Computers"),
    "amazon photo": partial(Amazon, PYG_DIR, "Photo"),
    "wiki-cs": partial(WikiCS, PYG_DIR / "wiki-cs", is_undirected=True),
    "roman-empire": partial(HeterophilousGraphDataset, PYG_DIR, "Roman-empire"),
    "amazon-ratings": partial(HeterophilousGraphDataset, PYG_DIR, "Amazon-ratings"),
    "minesweeper": partial(HeterophilousGraphDataset, PYG_DIR, "Minesweeper"),
    "tolokers": partial(HeterophilousGraphDataset, PYG_DIR, "Tolokers"),
    "questions": partial(HeterophilousGraphDataset, PYG_DIR, "Questions"),
}
VALIDATION_DATASETS = ("cora", "amazon computers")
VALIDATION_SPLIT_DATASETS = ("minesweeper",)
BASIC_DATASETS = (
    "amazon-ratings",
    "pubmed",
    "questions",
    "wiki-cs",
    "minesweeper",
    "tolokers",
    "roman-empire",
)
HETEROPHILIC_DATASETS = (
    "roman-empire",
    "amazon-ratings",
    "minesweeper",
    "tolokers",
    "questions",
)
VALIDATION_LINK_DATASETS = ("cora", "amazon photo")
VALIDATION_GRAPHLAND_DATASETS = ("tolokers-2", "artnet-views")
LINK_DATASETS = ("cora", "citeseer", "pubmed")
NUM_RANDOM_SPLITS = 10
GRAPHLAND_DATASETS = (
    "tolokers-2",
    "city-reviews",
    "artnet-exp",
    "hm-prices",
    "avazu-ctr",
    "city-roads-M",
    "city-roads-L",
    "twitch-views",
    "artnet-views",
    "hm-categories",
    "pokec-regions",
    "web-topics",
)
NUM_NEIGHBOR_HOPS = 2
PRIOR_FEATURE_RANGES = {"few features": (2, 10), "many features": (30, 100)}
PRIOR_TASKS = ("binary", "multiclass", "regression", "links", "hard links")
PRIOR_NUM_NODES = (128, 512, 1024, 2048, 8192, 20480)
PRIOR_TRAIN_SHARE = 0.5
PRIOR_TRAIN_SHARES = {PRIOR_TRAIN_SHARE: PRIOR_NUM_NODES, 0.1: (8192, 20480)}
PRIOR_GRAPHS_PER_NUM_NODES = 5
PRIOR_WORKERS = 8
LINK_HOLDOUT_SHARE = 0.1
LINK_CONTEXT_SHARE = 0.5
MAX_LINK_PAIRS = 4096
BENCHMARK_LINK_SPLIT = {
    "holdout_share": 0.15,
    "context_share": 1 / 3,
    "max_pairs": None,
}

Graph = tuple[
    str, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, int, int
]


def graph_record(graph: Graph, metrics: dict[str, float]) -> dict[str, object]:
    """The group, the size and the metrics of one graph. For a link task, num_train and num_test count pairs."""
    group, x, y, edge_index, _, num_train, num_test = graph
    return {
        "group": group,
        "num_nodes": len(x),
        "num_edges": edge_index.shape[1],
        "num_features": x.shape[1],
        "num_classes": num_classes(y[: num_train + num_test]),
        "num_train": num_train,
        "num_test": num_test,
        "metrics": metrics,
    }


def task_node_generator(
    data_config: dict[str, dict[str, object]], task: str, **node_config: object
) -> NodeGenerator:
    """A node generator of the config whose targets are of the `task` in PRIOR_TASKS, with `node_config` overrides."""
    node_config = (
        data_config["nodes"]
        | {"regression_prob": float(task == "regression")}
        | node_config
    )
    return NodeGenerator(**node_config, scm_config=data_config["scm"])


def _generate_graph(
    node_generator: NodeGenerator,
    graph_config: dict[str, object],
    num_nodes: int,
    task: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, int, int]:
    """A graph with `num_nodes` nodes and targets of the `task` in PRIOR_TASKS: features, standardized targets, edge index, pairs, num_train and num_test (all other nodes or pairs). The negatives of "hard links" are at distance two.

    A graph whose generation fails is logged and skipped, as in training.
    """
    is_link_task = task in ("links", "hard links")
    graph_config = graph_config | {
        "link_prob": float(is_link_task),
        "hard_share_range": [float(task == "hard links")] * 2,
    }
    while True:
        try:
            x, y, edge_index, pairs, num_train, _ = generate_graph(
                node_generator, graph_config, num_nodes
            )
        except Exception:
            logger.exception("skipped a validation graph that failed to generate")
            continue
        if pairs is not None if is_link_task else is_task(y, task):
            y = standardize_targets(y, num_train)
            return x, y, edge_index, pairs, num_train, len(y) - num_train


class PriorValidationGraphs(Dataset):
    """The graphs of the prior validation set, as a map-style dataset so that DataLoader workers make them in parallel.

    The graphs are in groups of few or many features (PRIOR_FEATURE_RANGES), binary,
    multiclass, regression, link or hard-negative link targets (PRIOR_TASKS), a number
    of nodes in PRIOR_NUM_NODES and a share of train nodes, or of context pairs, in
    PRIOR_TRAIN_SHARES: half for all sizes, and a tenth for the large sizes, where half
    the nodes are so many labels that most tasks are solved. Each group has
    PRIOR_GRAPHS_PER_NUM_NODES graphs. The groups by number of nodes show how the model
    does on the sizes of each training stage and beyond them.
    Graph i is made with the seed `seed` * len + i, so the set does not depend on the
    number of workers or on the process that makes each graph.
    """

    def __init__(self, data_config: dict[str, dict[str, object]], seed: int):
        self.data_config = data_config
        self.seed = seed
        self.items = [
            (features, task, num_nodes, train_share)
            for features in PRIOR_FEATURE_RANGES
            for task in PRIOR_TASKS
            for train_share, sizes in PRIOR_TRAIN_SHARES.items()
            for num_nodes in sizes
            for _ in range(PRIOR_GRAPHS_PER_NUM_NODES)
        ]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> Graph:
        features, task, num_nodes, train_share = self.items[index]
        seed = self.seed * len(self) + index
        random.seed(seed)
        np.random.seed(seed)  # noqa: NPY002
        torch.manual_seed(seed)
        min_features, max_features = PRIOR_FEATURE_RANGES[features]
        node_generator = task_node_generator(
            self.data_config,
            task,
            min_features=min_features,
            max_features=max_features,
            train_share_range=[train_share, train_share],
        )
        graph = _generate_graph(
            node_generator, self.data_config["graph"], num_nodes, task
        )
        group = f"{features}, {task}, {num_nodes} nodes"
        if train_share != PRIOR_TRAIN_SHARE:
            group += f", {train_share:.0%} train"
        return (group, *graph)


def make_prior_graphs(
    data_config: dict[str, dict[str, object]], seed: int = 0
) -> list[Graph]:
    """The graphs of PriorValidationGraphs, in index order, made by worker processes.

    The graphs are shared over the processes of a distributed run, which all call this
    together, and gathered. Each process has at most PRIOR_WORKERS workers, so that the
    large graphs, which are made with dense matrices, fit in memory.
    """
    dataset = PriorValidationGraphs(data_config, seed)
    indices = distributed.shard(list(range(len(dataset))))
    loader = DataLoader(
        Subset(dataset, indices),
        batch_size=None,
        num_workers=min(PRIOR_WORKERS, os.cpu_count() // distributed.world_size()),
    )
    graphs = distributed.gather(list(zip(indices, loader, strict=True)))
    return [graph for _, graph in sorted(graphs, key=lambda pair: pair[0])]


def load_prior_graphs(
    data_config: dict[str, dict[str, object]], name: str
) -> list[Graph]:
    """Load the fixed prior graphs of the config `name`, or make and save them if they do not exist yet (see make_prior_graphs, which all processes of a distributed run call together)."""
    path = PRIOR_GRAPHS_DIR / f"{name}.pt"
    if path.exists():
        return torch.load(path)
    graphs = make_prior_graphs(data_config)
    if distributed.is_main():
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(graphs, path)
    return graphs


def ordered_graph(
    name: str,
    data: Data,
    order: torch.Tensor,
    num_train: int,
    num_test: int,
    *,
    raw_targets: bool = False,
) -> Graph:
    """The graph `data` with its nodes in `order`: the first `num_train` are the train nodes and the next `num_test` the test nodes.

    The edge index follows the order. The features are prepared for inference (see
    load_features) using the train nodes. Set raw_targets to retain the original target units.
    """
    new_ids = torch.empty_like(order)
    new_ids[order] = torch.arange(len(order))
    x = load_features(data.x[order], num_train)
    y = data.y[order]
    if not raw_targets:
        y = standardize_targets(y, num_train)
    return name, x, y, new_ids[data.edge_index], None, num_train, num_test


def _stratified_split(
    name: str, data: Data, seed: int, train_share: float, validation_share: float
) -> Graph:
    """The graph `data` with a random split stratified by class: `train_share` of the nodes of each class are train nodes, `validation_share` are validation nodes, and the rest are test nodes.

    The train nodes come first, then the test nodes, then the validation nodes, which stay
    in the graph but are not scored.
    """
    generator = np.random.default_rng(seed)
    y = data.y.numpy()
    parts = [[], [], []]
    for label in np.unique(y):
        nodes = generator.permutation(np.flatnonzero(y == label))
        cuts = np.round(
            len(nodes) * np.array([train_share, train_share + validation_share])
        )
        for part, chunk in zip(parts, np.split(nodes, cuts.astype(int)), strict=True):
            part.append(chunk)
    train, validation, test = (np.concatenate(part) for part in parts)
    order = torch.from_numpy(np.concatenate([train, test, validation]))
    return ordered_graph(name, data, order, len(train), len(test))


def _mask_split(
    name: str, data: Data, train_mask: torch.Tensor, test_mask: torch.Tensor
) -> Graph:
    """The graph `data` with the train and test nodes of the given masks, and the other nodes unscored after them."""
    unscored = ~(train_mask | test_mask)
    order = torch.cat(
        [mask.nonzero().flatten() for mask in (train_mask, test_mask, unscored)]
    )
    return ordered_graph(name, data, order, int(train_mask.sum()), int(test_mask.sum()))


def load_graphland_graphs(
    names: tuple[str, ...] = GRAPHLAND_DATASETS,
    split: str = "RL",
) -> list[Graph]:
    """GraphLand graphs with the official masks of the requested transductive split.

    The validation nodes and the nodes without a label stay in the graph but are not
    scored. Numeric features are raw, with the missing values set to the most frequent value
    by the loader, categorical features are codes.
    Classification targets are classes, regression targets raw.
    """
    graphs = []
    for name in names:
        data = _graphland_data(name, split)
        graphs.append(_mask_split(name, data, data.train_mask, data.test_mask))
    return graphs


def _graphland_data(name: str, split: str = "RL") -> Data:
    """The GraphLand graph `name` with its requested split masks and raw features (see load_graphland_graphs)."""
    dataset = GraphLandDataset(
        GRAPHLAND_DIR,
        name,
        split=split,
        numerical_features_transform=None,
        fraction_features_transform=None,
        categorical_features_transform=None,
        regression_targets_transform=None,
    )
    data = dataset[0]
    if dataset.task != "regression":
        data.y = data.y.nan_to_num().long()
    return data


def _pyg_data(name: str) -> Data:
    """The PyG graph `name` with undirected edges."""
    data = PYG_DATASETS[name]()[0]
    data.edge_index = to_undirected(data.edge_index, num_nodes=len(data.y))
    return data


def reduce_features(x: torch.Tensor, num_train: int) -> torch.Tensor:
    """The node features `x` (num_nodes, num_features) reduced to PCA_DIMS principal components fit on the first `num_train` nodes when there are more than MAX_FEATURES, twice as many as the prior has at most."""
    return x if x.shape[1] <= MAX_FEATURES else pca_features(x, num_train)


def load_features(x: torch.Tensor, num_train: int) -> torch.Tensor:
    """The node features `x` (num_nodes, num_features) for inference: reduced (reduce_features) and standardized over the first `num_train` nodes, except that more than MAX_FEATURES and at most MAX_RAW_FEATURES features are passed as loaded, for inference.ensemble.predict to reduce and standardize per member."""
    if MAX_FEATURES < x.shape[1] <= MAX_RAW_FEATURES:
        return x
    return standardize(reduce_features(x, num_train), num_train)


def load_pyg_graphs(
    names: tuple[str, ...],
    train_share: float | None = None,
    validation_share: float = 0.0,
    num_splits: int = NUM_RANDOM_SPLITS,
) -> list[Graph]:
    """PyG graphs, with the first `num_splits` of the splits that come with the dataset, or with `train_share` `num_splits` random splits stratified by class (see _stratified_split)."""
    graphs = []
    for name in names:
        data = _pyg_data(name)
        if train_share is None:
            splits = [
                _mask_split(name, data, data.train_mask[:, i], data.test_mask[:, i])
                for i in range(min(num_splits, data.train_mask.shape[1]))
            ]
        else:
            splits = [
                _stratified_split(name, data, seed, train_share, validation_share)
                for seed in range(num_splits)
            ]
        graphs += splits
    return graphs


def _edge_split(
    name: str,
    data: Data,
    seed: int,
    hard_share: float,
    holdout_share: float,
    context_share: float,
    max_pairs: int | None,
) -> Graph:
    """The graph `data` as a link task: `holdout_share` of its edges held out as pairs with as many non-edges, a share `hard_share` of them hard, `context_share` of the pairs as context pairs, at most `max_pairs` pairs (see sample_link_pairs)."""
    with distributed.fork_rng():
        torch.manual_seed(seed)
        num_undirected = int((data.edge_index[0] < data.edge_index[1]).sum())
        edge_index, pairs, y, num_train = sample_link_pairs(
            data.edge_index,
            len(data.x),
            *link_pair_counts(num_undirected, holdout_share, context_share, max_pairs),
            hard_share,
        )
    x = load_features(data.x, len(data.x))
    return name, x, y, edge_index, pairs, num_train, len(y) - num_train


def load_link_graphs(
    names: tuple[str, ...],
    num_splits: int = NUM_RANDOM_SPLITS,
    hard_share: float = 0.0,
    holdout_share: float = LINK_HOLDOUT_SHARE,
    context_share: float = LINK_CONTEXT_SHARE,
    max_pairs: int | None = MAX_LINK_PAIRS,
) -> list[Graph]:
    """PyG or GraphLand graphs, as link tasks with `num_splits` random edge splits, with a share `hard_share` of hard negatives (see _edge_split).

    The defaults are the validation split; BENCHMARK_LINK_SPLIT is the 85%/5%/10%
    train/validation/test edge split with the validation edges as context.
    """
    graphs = []
    for name in names:
        data = _pyg_data(name) if name in PYG_DATASETS else _graphland_data(name)
        data.edge_index = to_undirected(data.edge_index, num_nodes=len(data.x))
        graphs += [
            _edge_split(
                name,
                data,
                seed,
                hard_share,
                holdout_share,
                context_share,
                max_pairs,
            )
            for seed in range(num_splits)
        ]
    return graphs


def pair_features(
    x: torch.Tensor, edge_index: torch.Tensor, pairs: torch.Tensor
) -> torch.Tensor:
    """Features of the node `pairs` (2, num_pairs) for the baselines: the absolute differences of the node features, the degrees of the two nodes (their sum and absolute difference) and the common-neighbor count, Adamic-Adar and Jaccard scores."""
    num_nodes = len(x)
    adjacency = torch.zeros(num_nodes, num_nodes)
    adjacency[edge_index[0], edge_index[1]] = 1
    degrees = adjacency.sum(dim=1)
    u, v = pairs
    common = adjacency[u] * adjacency[v]
    num_common = common.sum(dim=1)
    adamic_adar = (common / degrees.clamp(min=2).log()).sum(dim=1)
    jaccard = num_common / (degrees[u] + degrees[v] - num_common).clamp(min=1)
    counts = torch.stack(
        [
            degrees[u] + degrees[v],
            (degrees[u] - degrees[v]).abs(),
            num_common,
            adamic_adar,
            jaccard,
        ],
        dim=1,
    )
    return torch.cat([(x[u] - x[v]).abs(), counts], dim=1)


def neighbor_means(
    x: torch.Tensor, edge_index: torch.Tensor, num_hops: int
) -> torch.Tensor:
    """The node features and their means over the neighbors at 1 to `num_hops` hops, side by side.

    Each hop takes the mean of the previous hop over the neighbors. Nodes without neighbors get 0.
    """
    source, target = edge_index
    hops = [x]
    for _ in range(num_hops):
        hops.append(
            scatter(hops[-1][source], target, dim=0, dim_size=len(x), reduce="mean")
        )
    return torch.cat(hops, dim=1)


def label_propagation_probs(
    y_train: torch.Tensor, edge_index: torch.Tensor, num_nodes: int
) -> torch.Tensor:
    """Class probabilities of the test nodes from the train labels spread over the edges (Zhou et al., 2004).

    The train nodes come first. Test nodes that no label reaches get the class shares of the
    train nodes.
    """
    num_train = len(y_train)
    y = torch.cat([y_train, y_train.new_zeros(num_nodes - num_train)])
    is_train = torch.arange(num_nodes) < num_train
    scores = LabelPropagation(num_layers=50, alpha=0.9)(y, edge_index, is_train)
    scores = scores[num_train:]
    totals = scores.sum(dim=1, keepdim=True)
    class_shares = torch.bincount(y_train) / num_train
    return torch.where(totals > 0, scores / totals.clamp(min=1e-12), class_shares)


def baseline_records(graphs: list[Graph]) -> dict[str, list[dict[str, object]]]:
    """The records of the baselines of the task of each graph (see baseline_metrics).

    The feature baselines see only the node features. "gradient boosting, neighbor means" also
    sees the neighbor means of the features (see neighbor_means), and "label propagation",
    for classification only, sees only the train labels and the edges. On a link task, the
    classification baselines see the pair features (see pair_features).
    """
    records = defaultdict(list)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for graph in graphs:
            _, x, y, edge_index, pairs, num_train, num_test = graph
            num_scored = num_train + num_test
            baselines = task_baselines(y)
            if pairs is not None:
                features = pair_features(x, edge_index, pairs)
                for name, baseline in baselines.items():
                    metrics = baseline_metrics(baseline, features, y, num_train)
                    records[name].append(graph_record(graph, metrics))
                continue
            for name, baseline in baselines.items():
                metrics = baseline_metrics(
                    baseline, x[:num_scored], y[:num_scored], num_train
                )
                records[name].append(graph_record(graph, metrics))
            metrics = baseline_metrics(
                baselines["gradient boosting"],
                neighbor_means(x, edge_index, NUM_NEIGHBOR_HOPS)[:num_scored],
                y[:num_scored],
                num_train,
            )
            records["gradient boosting, neighbor means"].append(
                graph_record(graph, metrics)
            )
            if not y.is_floating_point():
                probs = label_propagation_probs(y[:num_train], edge_index, len(y))
                metrics = classification_metrics(
                    probs[:num_test], y[:num_train], y[num_train:num_scored]
                )
                records["label propagation"].append(graph_record(graph, metrics))
    return records


@torch.no_grad()
def evaluate(
    model: nn.Module,
    graphs: list[Graph],
    device: torch.device,
    seed: int | None = 0,
    *,
    num_estimators: int = 1,
    raw_targets: bool = False,
    timing: bool = False,
) -> list[dict[str, object]]:
    """The record of the model on each graph, with the index of the graph as "split" and its "seed". A graph that runs out of GPU memory is skipped with a warning.

    The feature IDs of each graph are drawn with `seed`, so the results of different steps
    can be compared, or with the index of the graph when `seed` is None, so that the splits
    of a dataset are runs with different seeds. The logits are the mean over the ensemble
    of `num_estimators` (see inference.ensemble.predict), one forward pass for 1, or the
    decoded output code for more classes than the model has class embeddings. For raw
    regression targets, standardize with the context labels and also report RMSE in
    original units. With `timing`, the record also has the seconds of the prediction, of
    the forward passes by module group (see ForwardTimer) and of the metrics, and the peak
    GPU memory in GiB, all logged. The random state of training does not change.
    """
    model.eval()
    records = []
    timer = ForwardTimer(model) if timing else None
    cuda = device.type == "cuda"
    for index, graph in enumerate(graphs):
        graph_seed = index if seed is None else seed
        group, x, y, edge_index, pairs, num_train, num_test = graph
        if raw_targets:
            target_std = y[:num_train].std().item()
            y = standardize_targets(y, num_train)
        if timing:
            timer.reset()
            if cuda:
                torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        try:
            logits = predict(
                model,
                x,
                y[:num_train],
                edge_index,
                pairs,
                num_test,
                device,
                num_estimators,
                graph_seed,
            )
        except torch.OutOfMemoryError:
            logger.warning(f"{group}: out of GPU memory, skipped")
            torch.cuda.empty_cache()
            continue
        if timing:
            seconds = timer.seconds() | {"predict": time.perf_counter() - start}
        start = time.perf_counter()
        metrics = model_metrics(
            logits, y[: num_train + num_test], num_train, model.bins
        )
        if raw_targets:
            metrics["rmse_raw"] = metrics["rmse"] * target_std
        record = graph_record(graph, metrics) | {
            "split": index,
            "seed": graph_seed,
            "num_estimators": num_estimators,
        }
        if timing:
            seconds["metrics"] = time.perf_counter() - start
            record["timing"] = seconds
            if cuda:
                record["gpu_gib"] = torch.cuda.max_memory_allocated(device) / 2**30
            logger.info(
                f"  {group} split {index} seed {graph_seed}: {len(x)} nodes, "
                f"{edge_index.shape[1]} edges, {x.shape[1]} features, "
                f"{num_train} train, {num_test} test, {num_estimators} estimators, "
                f"{TOTAL} {seconds[TOTAL]:.3f} s ({format_metrics(seconds)}), "
                f"gpu {record.get('gpu_gib', 0.0):.2f} GiB, {format_metrics(metrics)}"
            )
        records.append(record)
    if timing:
        timer.remove()
    return records
