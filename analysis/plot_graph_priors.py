import random
from pathlib import Path

import matplotlib.pyplot as plt
import networkx
import numpy as np
import torch
from matplotlib.collections import LineCollection

from analysis.plot_table_priors import (
    CLASS_COLORS,
    INK,
    MUTED_INK,
    SURFACE,
    settings_title,
    style_panel,
)
from priors.generate_graph import GRAPH_BASE_CONFIG_PATH, generate_graph
from priors.generate_table import TableGenerator, load_data_config


EDGE_COLOR = "#a8a7a2"


def sample_2d_graph(
    table_generator: TableGenerator, graph_config: dict[str, object]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, object]]:
    """A graph with exactly 2 node features, and its settings. Graphs that lost a constant feature are sampled again."""
    while True:
        x, y, edge_index, _, settings = generate_graph(table_generator, graph_config)
        if x.shape[1] == 2:
            return x, y, edge_index, settings


def graph_title(settings: dict[str, object]) -> str:
    """One line that names the topology settings of a graph, and a second line for the neighbor settings."""
    if settings["graph_type"] == "dc_sbm":
        shape = f"SBM, {settings['num_blocks']} blocks, in/out {settings['in_out_ratio']:.2g}"
        if settings["degree_shape"] is not None:
            shape = f"DC-{shape}, shape {settings['degree_shape']:.2g}"
    if settings["graph_type"] == "small_world":
        shape = f"small world, rewire {settings['rewire_prob']:.2g}"
    if settings["graph_type"] == "spatial":
        shape = (
            "kNN" if settings["covariate"] else f"spatial kNN, {settings['num_dims']}D"
        )
    if settings["covariate"]:
        shares = " ".join(
            f"{name} {share:.2f}"
            for name, share in settings["covariate_shares"].items()
        )
        shape = f"covariate {shape}, {shares}"
    title = f"{shape}, degree {settings['avg_degree']:.1f}"
    if not settings["covariate"] and settings["neighbor_strength"] > 0:
        aggregators = " ".join(
            f"{name} {share:.2f}"
            for name, share in settings["aggregator_shares"].items()
        )
        title = f"{title}\nneighbor strength {settings['neighbor_strength']:.2g}, {aggregators}"
    return title


def spring_layout(edge_index: torch.Tensor, num_nodes: int) -> np.ndarray:
    """Node positions of shape (num_nodes, 2) from a force-directed layout, where linked nodes are close."""
    graph = networkx.Graph()
    graph.add_nodes_from(range(num_nodes))
    graph.add_edges_from(edge_index.T.tolist())
    positions = networkx.spring_layout(graph, seed=0)
    return np.array([positions[node] for node in range(num_nodes)])


def plot_graph(
    ax: plt.Axes, positions: np.ndarray, edge_index: torch.Tensor, colors: list[str]
) -> None:
    """Draw the edges as thin lines and the nodes as points colored by class."""
    edges = LineCollection(
        positions[edge_index.T.numpy()], colors=EDGE_COLOR, linewidths=0.3, alpha=0.4
    )
    ax.add_collection(edges)
    ax.scatter(positions[:, 0], positions[:, 1], c=colors, s=5, linewidths=0, zorder=2)


def plot_graphs(
    num_grid_rows: int, num_grid_columns: int, num_nodes: int, path: Path
) -> None:
    """Plot a grid of graphs with 2 node features and classes.

    Each graph has two panels: its node features as in the table plots, and its topology
    drawn with a force-directed layout. Both color the nodes by class.
    """
    data_config = load_data_config(GRAPH_BASE_CONFIG_PATH)
    table_config = data_config["table"] | {
        "min_rows": num_nodes,
        "max_rows": num_nodes,
        "min_features": 2,
        "max_features": 2,
        "max_classes": len(CLASS_COLORS),
    }
    table_generator = TableGenerator(**table_config, scm_config=data_config["scm"])
    figure = plt.figure(
        figsize=(4.4 * num_grid_columns, 2.6 * num_grid_rows + 0.9),
        facecolor=SURFACE,
    )
    header, body = figure.subfigures(
        2, 1, height_ratios=[0.9, 2.6 * num_grid_rows], facecolor=SURFACE
    )
    for subfigure in body.subfigures(num_grid_rows, num_grid_columns).flat:
        x, y, edge_index, settings = sample_2d_graph(
            table_generator, data_config["graph"]
        )
        colors = [CLASS_COLORS[label] for label in y.tolist()]
        feature_ax, graph_ax = subfigure.subplots(1, 2)
        feature_ax.scatter(x[:, 0], x[:, 1], c=colors, s=4, linewidths=0, alpha=0.8)
        plot_graph(graph_ax, spring_layout(edge_index, num_nodes), edge_index, colors)
        style_panel(feature_ax)
        style_panel(graph_ax)
        num_classes = y.unique().numel()
        subfigure.suptitle(
            f"{graph_title(settings['graph'])}\n{settings_title(settings['table'], num_classes)}",
            fontsize=7.5,
            color=MUTED_INK,
        )
        subfigure.subplots_adjust(
            left=0.03, right=0.97, bottom=0.03, top=0.78, wspace=0.06
        )
    header.suptitle(
        "Synthetic graphs with 2 node features and classes",
        color=INK,
        x=0.01,
        y=0.92,
        ha="left",
    )
    header.text(
        0.01,
        0.2,
        f"Each pair is one graph with {num_nodes} nodes. Left: node feature 1 against feature 2, as in "
        "the table plots. Right: the edges, drawn so that linked nodes are close. Color is the class "
        "of a node in both panels. Title: topology, average degree; SCM settings of the node table. "
        "Covariate graphs link nodes by covariates that mix the features x, the target y and hidden SCM "
        "values z, with the shares in the title. In other graphs, node values depend on the neighbors in the SCM "
        "with the neighbor strength in the title, or are independent of the topology without it.",
        fontsize=8.5,
        color=MUTED_INK,
        wrap=True,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150, facecolor=SURFACE)


if __name__ == "__main__":
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    plot_graphs(
        4, 3, 256, Path(__file__).parents[1] / "outputs" / "priors" / "graphs_2d.png"
    )
