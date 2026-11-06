import random
import warnings
from collections import defaultdict
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.base import BaseEstimator, clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import train_test_split
from torch_geometric.datasets import (
    Amazon,
    GraphLandDataset,
    HeterophilousGraphDataset,
    Planetoid,
)
from torch_geometric.nn.models import LabelPropagation
from torch_geometric.utils import scatter

from priors.generate_graph import generate_graph
from priors.generate_table import TableGenerator
from training.evaluation import (
    BASELINES,
    PRIOR_FEATURE_RANGES,
    PRIOR_NUM_ROWS,
    PRIOR_TABLES_PER_NUM_ROWS,
    class_probabilities,
    standardize,
    table_metrics,
)


PRIOR_GRAPHS_DIR = Path(__file__).parents[1] / "data" / "validation" / "graph_prior"
GRAPHLAND_DIR = Path(__file__).parents[1] / "data" / "graphland"
PYG_DIR = Path(__file__).parents[1] / "data" / "pyg"
REAL_GRAPHS = {
    "cora": partial(Planetoid, PYG_DIR, "Cora"),
    "amazon computers": partial(Amazon, PYG_DIR, "Computers"),
    "amazon photo": partial(Amazon, PYG_DIR, "Photo"),
    "minesweeper": partial(HeterophilousGraphDataset, PYG_DIR, "Minesweeper"),
    "tolokers-2": partial(
        GraphLandDataset,
        GRAPHLAND_DIR,
        "tolokers-2",
        split="RH",
        numerical_features_transform=None,
        fraction_features_transform=None,
        categorical_features_transform=None,
        regression_targets_transform=None,
    ),
}
NUM_NEIGHBOR_HOPS = 2

Graph = tuple[str, torch.Tensor, torch.Tensor, torch.Tensor, int]


def graph_record(graph: Graph, probs: torch.Tensor) -> dict[str, object]:
    """The group, the size and the metrics of the class probabilities of the test nodes of one graph."""
    group, x, y, edge_index, num_train = graph
    return {
        "group": group,
        "num_nodes": len(x),
        "num_edges": edge_index.shape[1],
        "num_features": x.shape[1],
        "num_classes": probs.shape[1],
        "num_train": num_train,
        "metrics": table_metrics(probs, y[:num_train], y[num_train:]),
    }


def _generate_graph(
    table_generator: TableGenerator,
    graph_config: dict[str, object],
    num_nodes: int,
    binary: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """A graph with `num_nodes` nodes and a binary or multiclass target: features, targets, edge index and num_train."""
    x, y, edge_index, num_train, _ = generate_graph(
        table_generator, graph_config, num_nodes
    )
    while (y.max().item() == 1) != binary:
        x, y, edge_index, num_train, _ = generate_graph(
            table_generator, graph_config, num_nodes
        )
    return x, y, edge_index, num_train


def make_prior_graphs(
    data_config: dict[str, dict[str, object]], seed: int = 0
) -> list[Graph]:
    """Graphs from the prior for each group of few or many features, and binary or multiclass targets.

    The groups and the numbers of nodes are the same as for the prior tables (see
    make_prior_tables), with half of the nodes as train nodes. Graphs with more nodes than the
    training graphs (`max_rows`) are in separate groups.
    """
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002
    torch.manual_seed(seed)
    graphs = []
    for features, (min_features, max_features) in PRIOR_FEATURE_RANGES.items():
        table_config = data_config["table"] | {
            "min_features": min_features,
            "max_features": max_features,
            "train_share_range": [0.5, 0.5],
        }
        table_generator = TableGenerator(**table_config, scm_config=data_config["scm"])
        for binary in (True, False):
            for num_nodes in PRIOR_NUM_ROWS:
                group = f"{features}, {'binary' if binary else 'multiclass'}"
                if num_nodes > data_config["table"]["max_rows"]:
                    group += f", >{data_config['table']['max_rows']} nodes"
                for _ in range(PRIOR_TABLES_PER_NUM_ROWS):
                    graph = _generate_graph(
                        table_generator, data_config["graph"], num_nodes, binary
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


def load_real_graphs(seed: int = 0) -> list[Graph]:
    """Real graphs, with half of the nodes as train nodes and all classes in both halves.

    The nodes are reordered so that the train nodes come first, and the edge index follows.
    """
    graphs = []
    for name, load in REAL_GRAPHS.items():
        data = load()[0]
        y = data.y.unique(return_inverse=True)[1]
        train_nodes, test_nodes = train_test_split(
            np.arange(len(y)), test_size=0.5, stratify=y.numpy(), random_state=seed
        )
        order = torch.from_numpy(np.concatenate([train_nodes, test_nodes]))
        new_ids = torch.empty_like(order)
        new_ids[order] = torch.arange(len(order))
        x = standardize(data.x[order], len(train_nodes))
        graphs.append((name, x, y[order], new_ids[data.edge_index], len(train_nodes)))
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


def _fit_probabilities(
    baseline: BaseEstimator, x: torch.Tensor, y: torch.Tensor, num_train: int
) -> torch.Tensor:
    """Class probabilities of the test rows from a scikit-learn model fitted on the train rows."""
    fitted = clone(baseline).fit(x[:num_train].numpy(), y[:num_train].numpy())
    return torch.from_numpy(fitted.predict_proba(x[num_train:].numpy())).float()


def baseline_records(graphs: list[Graph]) -> dict[str, list[dict[str, object]]]:
    """The records of each baseline on each graph.

    The table baselines see only the node features. "gradient boosting, neighbor means" also
    sees the neighbor means of the features (see neighbor_means), and "label propagation" sees
    only the train labels and the edges.
    """
    records = defaultdict(list)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for graph in graphs:
            _, x, y, edge_index, num_train = graph
            for name, baseline in BASELINES.items():
                probs = _fit_probabilities(baseline, x, y, num_train)
                records[name].append(graph_record(graph, probs))
            probs = _fit_probabilities(
                BASELINES["gradient boosting"],
                neighbor_means(x, edge_index, NUM_NEIGHBOR_HOPS),
                y,
                num_train,
            )
            records["gradient boosting, neighbor means"].append(
                graph_record(graph, probs)
            )
            probs = label_propagation_probs(y[:num_train], edge_index, len(y))
            records["label propagation"].append(graph_record(graph, probs))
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
            _, x, y, edge_index, num_train = graph
            logits = model(
                x.to(device), y[:num_train].to(device), edge_index.to(device)
            )
            probs = class_probabilities(logits, y[:num_train]).cpu()
            records.append(graph_record(graph, probs))
    return records
