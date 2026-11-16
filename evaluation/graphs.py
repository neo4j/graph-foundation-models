import random
import warnings
from collections import defaultdict
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import train_test_split
from torch_geometric.data import Data
from torch_geometric.datasets import (
    Amazon,
    GraphLandDataset,
    HeterophilousGraphDataset,
    Planetoid,
)
from torch_geometric.nn.models import LabelPropagation
from torch_geometric.utils import scatter

from evaluation.tables import (
    PRIOR_FEATURE_RANGES,
    PRIOR_NUM_ROWS,
    PRIOR_TABLES_PER_NUM_ROWS,
    PRIOR_TASKS,
    baseline_metrics,
    classification_metrics,
    is_task,
    model_metrics,
    num_classes,
    standardize,
    standardize_targets,
    task_baselines,
    task_table_generator,
)
from priors.generate_graph import generate_graph
from priors.generate_table import TableGenerator


PRIOR_GRAPHS_DIR = Path(__file__).parents[1] / "data" / "validation" / "graph_prior"
GRAPHLAND_DIR = Path(__file__).parents[1] / "data" / "graphland"
PYG_DIR = Path(__file__).parents[1] / "data" / "pyg"
REAL_GRAPHS = {
    "cora": partial(Planetoid, PYG_DIR, "Cora"),
    "amazon computers": partial(Amazon, PYG_DIR, "Computers"),
    "amazon photo": partial(Amazon, PYG_DIR, "Photo"),
    "minesweeper": partial(HeterophilousGraphDataset, PYG_DIR, "Minesweeper"),
}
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
)
NUM_NEIGHBOR_HOPS = 2

Graph = tuple[str, torch.Tensor, torch.Tensor, torch.Tensor, int, int]


def graph_record(graph: Graph, metrics: dict[str, float]) -> dict[str, object]:
    """The group, the size and the metrics of one graph."""
    group, x, y, edge_index, num_train, num_test = graph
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


def _generate_graph(
    table_generator: TableGenerator,
    graph_config: dict[str, object],
    num_nodes: int,
    task: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    """A graph with `num_nodes` nodes and targets of the `task`: features, standardized targets, edge index, num_train and num_test (all other nodes)."""
    while True:
        x, y, edge_index, num_train, _ = generate_graph(
            table_generator, graph_config, num_nodes
        )
        if is_task(y, task):
            y = standardize_targets(y, num_train)
            return x, y, edge_index, num_train, num_nodes - num_train


def make_prior_graphs(
    data_config: dict[str, dict[str, object]], seed: int = 0
) -> list[Graph]:
    """Graphs from the prior for each group of few or many features, and binary, multiclass or regression targets.

    The groups and the numbers of nodes are the same as for the prior tables (see
    make_prior_tables), with half of the nodes as train nodes. Graphs with more nodes than the
    training graphs (`max_rows`) are in separate groups.
    """
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002
    torch.manual_seed(seed)
    graphs = []
    for features, (min_features, max_features) in PRIOR_FEATURE_RANGES.items():
        for task in PRIOR_TASKS:
            table_generator = task_table_generator(
                data_config,
                task,
                min_features=min_features,
                max_features=max_features,
                train_share_range=[0.5, 0.5],
            )
            for num_nodes in PRIOR_NUM_ROWS:
                group = f"{features}, {task}"
                if num_nodes > data_config["table"]["max_rows"]:
                    group += f", >{data_config['table']['max_rows']} nodes"
                for _ in range(PRIOR_TABLES_PER_NUM_ROWS):
                    graph = _generate_graph(
                        table_generator, data_config["graph"], num_nodes, task
                    )
                    graphs.append((group, *graph))
    return graphs


def load_prior_graphs(
    data_config: dict[str, dict[str, object]], name: str
) -> list[Graph]:
    """Load the fixed prior graphs of the config `name`, or make and save them if they do not exist yet."""
    path = PRIOR_GRAPHS_DIR / f"{name}.pt"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(make_prior_graphs(data_config), path)
    return torch.load(path)


def _ordered_graph(
    name: str, data: Data, order: torch.Tensor, num_train: int, num_test: int
) -> Graph:
    """The graph `data` with its nodes in `order`: the first `num_train` are the train nodes and the next `num_test` the test nodes.

    The edge index follows the order. The features and a regression target are standardized
    with the train nodes.
    """
    new_ids = torch.empty_like(order)
    new_ids[order] = torch.arange(len(order))
    x = standardize(data.x[order], num_train)
    y = standardize_targets(data.y[order], num_train)
    return name, x, y, new_ids[data.edge_index], num_train, num_test


def load_real_graphs(seed: int = 0) -> list[Graph]:
    """Real classification graphs, with half of the nodes as train nodes and all classes in both halves."""
    graphs = []
    for name, load in REAL_GRAPHS.items():
        data = load()[0]
        data.y = data.y.unique(return_inverse=True)[1]
        train_nodes, test_nodes = train_test_split(
            np.arange(len(data.y)),
            test_size=0.5,
            stratify=data.y.numpy(),
            random_state=seed,
        )
        order = torch.from_numpy(np.concatenate([train_nodes, test_nodes]))
        graphs.append(
            _ordered_graph(name, data, order, len(train_nodes), len(test_nodes))
        )
    return graphs


def load_graphland_graphs(names: tuple[str, ...] = GRAPHLAND_DATASETS) -> list[Graph]:
    """GraphLand with RL split. Missing cells set to the most frequent value by the loader, categorical features are codes.
    """
    graphs = []
    for name in names:
        dataset = GraphLandDataset(
            GRAPHLAND_DIR,
            name,
            split="RL",
            numerical_features_transform=None,
            fraction_features_transform=None,
            categorical_features_transform=None,
            regression_targets_transform=None,
        )
        data = dataset[0]
        if dataset.task != "regression":
            data.y = data.y.nan_to_num().long()
        unscored = ~(data.train_mask | data.test_mask)
        order = torch.cat(
            [
                mask.nonzero().flatten()
                for mask in (data.train_mask, data.test_mask, unscored)
            ]
        )
        num_train, num_test = int(data.train_mask.sum()), int(data.test_mask.sum())
        graphs.append(_ordered_graph(name, data, order, num_train, num_test))
    return graphs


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

    The table baselines see only the node features. "gradient boosting, neighbor means" also
    sees the neighbor means of the features (see neighbor_means), and "label propagation",
    for classification only, sees only the train labels and the edges.
    """
    records = defaultdict(list)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for graph in graphs:
            _, x, y, edge_index, num_train, num_test = graph
            num_scored = num_train + num_test
            baselines = task_baselines(y)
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
    model: nn.Module, graphs: list[Graph], device: torch.device, seed: int = 0
) -> list[dict[str, object]]:
    """The record of the model on each graph.

    The column IDs are drawn with a fixed seed, so the results of different steps can be compared.
    The random state of training does not change.
    """
    model.eval()
    records = []
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        for graph in graphs:
            _, x, y, edge_index, num_train, num_test = graph
            logits = model(
                x.to(device), y[:num_train].to(device), edge_index.to(device)
            )
            metrics = model_metrics(
                logits[:num_test], y[: num_train + num_test], num_train, model.bins
            )
            records.append(graph_record(graph, metrics))
    return records
