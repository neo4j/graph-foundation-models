import random
from pathlib import Path

import matplotlib.pyplot as plt
import networkx
import numpy as np
import torch
from matplotlib.collections import LineCollection

from priors.generate_graph import generate_graph
from priors.generate_nodes import NodeGenerator, load_data_config
from priors.scm import UNIT_TYPES


CLASS_COLORS = ["#2a78d6", "#eb6834", "#1baf7a"]
SURFACE, MUTED_INK = "#fcfcfb", "#52514e"
EDGE_COLOR = "#a8a7a2"
POSITIVE_COLOR, NEGATIVE_COLOR = "#2a78d6", "#d8352b"
NUM_SHOWN_PAIRS = 25
REGRESSION_COLORMAP = plt.get_cmap("Blues")
TOPOLOGY_NAMES = {
    "dc_sbm": "SBM",
    "geometric": "geometric",
    "growth": "growth",
    "affiliation": "affiliation",
}
DAG_NAMES = {"layered": "layered", "cauchy": "cauchy", "growing_network": "growing"}
UNIT_NAMES = dict(
    zip(UNIT_TYPES, ["mlp", "tree", "prod", "lin", "quad", "gp", "disc", "em"])
)
TASK_CONFIGS = {
    "classification": {"regression_prob": 0.0, "max_classes": len(CLASS_COLORS)},
    "regression": {"regression_prob": 1.0},
    "links": {"regression_prob": 0.0},
}
SETTING_NAMES = (
    "topology: SBM, geometric, growth or affiliation, with 'DC-' for degree weights",
    "target average degree",
    "topology parameter: block size / mixing share, with 'p' for partner blocks (SBM); "
    "rewiring probability and dimensions when sampled without covariates (geometric); "
    "triad closure probability (growth); membership rate (affiliation)",
    "coupling: 'nod' with the share of each covariate source (x features, y target, z hidden) "
    "for a topology from the nodes; 'top' or 'cau' with the number of neighbor weight groups, share of "
    "variables and max rounds for nodes that aggregate over a topology sampled first or "
    "from the causes; "
    "'ind' for independent",
    "DAG type and number of variables of the SCM",
    "activation",
    "unit types",
    "weight std",
    "weight dropout rate, or 'block' for block-wise sparsity",
)
TARGET_SETTING_NAMES = {
    "classification": "target converter mode and number of classes",
    "regression": None,
    "links": "share of held-out edges",
}
CAPTIONS = {
    "classification": (
        "Each pair of panels is one graph with {num_nodes} nodes from the graph prior. Left: node feature 1 against "
        "feature 2, standardized. Right: the edges, drawn with a force-directed layout so that linked nodes are "
        "close. Color is the class of a node in both panels."
    ),
    "regression": (
        "Each pair of panels is one graph with {num_nodes} nodes from the graph prior, with a regression target. "
        "Left: node feature 1 against feature 2, standardized. Right: the edges, drawn with a force-directed layout. "
        "Color is the rank of the target of a node, light for low and dark for high values."
    ),
    "links": (
        "Each pair of panels is one graph with {num_nodes} nodes from the graph prior, as a link task. Left: node "
        "feature 1 against feature 2, standardized. Right: the edges that the model sees in gray, drawn with a "
        "force-directed layout of all edges, with up to {num_pairs} of the held-out edges (positive pairs) in blue and "
        "up to {num_pairs} of the sampled non-edges (negative pairs) in red."
    ),
}


def sample_2d_graph(
    node_generator: NodeGenerator, graph_config: dict[str, object], task: str
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, dict[str, object]
]:
    """A graph of the `task` with exactly 2 node features: features, targets, edge index, pairs and settings.

    Graphs that lost a constant feature, or that are not a link task when `task` is "links", are sampled again.
    """
    while True:
        x, y, edge_index, pairs, _, settings = generate_graph(
            node_generator, graph_config
        )
        if x.shape[1] == 2 and (pairs is not None) == (task == "links"):
            return x, y, edge_index, pairs, settings


def shares_text(shares: dict[str, float]) -> str:
    """Shares as 'x:0.17 y:0.83'."""
    return " ".join(f"{name}:{share:.2f}" for name, share in shares.items())


def settings_values(
    settings: dict[str, object], task: str, y: torch.Tensor
) -> list[str]:
    """The values of the settings in SETTING_NAMES, then the target setting of the `task` if it has one."""
    graph, nodes = settings["graph"], settings["nodes"]
    graph_type = graph["graph_type"]
    topology = f"{'DC-' if graph['degree_shape'] is not None else ''}{TOPOLOGY_NAMES[graph_type]}"
    if graph_type == "dc_sbm":
        parameter = f"{graph['block_size']:.0f}/{graph['mixing']:.2g}{'p' if graph['block_partner'] else ''}"
    elif graph_type == "geometric":
        parameter = f"{graph['rewire_prob']:.2g}"
        if graph["coupling"] in (None, "topology"):
            parameter += f" {graph['num_dims']}D"
    elif graph_type == "growth":
        parameter = f"{graph['triad_prob']:.2g}"
    else:
        parameter = f"{graph['memberships']:.2g}"
    if graph["coupling"] == "nodes":
        shares = graph["covariate_shares"]
        coupling = f"nod {shares_text({name: shares[name] for name in sorted(shares)})}"
    elif graph["coupling"] is None:
        coupling = "ind"
    else:
        coupling = (
            f"{graph['coupling'][:3]} {graph['neighbor_weight_groups']} "
            f"{graph['neighbor_share']:.2g} {graph['neighbor_steps']}"
        )
    unit_types = [
        UNIT_NAMES[name]
        for name, share in zip(UNIT_TYPES, nodes["unit_type_shares"])
        if share > 0
    ]
    values = [
        topology,
        f"{graph['avg_degree']:.1f}",
        parameter,
        coupling,
        f"{'+'.join(DAG_NAMES[d['dag_type']] for d in nodes['dags'])} {len(nodes['parents'])}",
        nodes["activation"],
        "+".join(unit_types),
        f"{nodes['init_std']:.2g}",
        "block" if nodes["block_wise"] else f"{nodes['dropout_prob']:.2f}",
    ]
    if task == "classification":
        values.append(f"{nodes['converters'][0]['mode']} {y.unique().numel()}")
    elif task == "links":
        values.append(f"{graph['link_holdout']:.2g}")
    return values


def style_panel(ax: plt.Axes) -> None:
    """Give a panel a square box, no ticks and light spines."""
    ax.set_facecolor(SURFACE)
    ax.set_box_aspect(1)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color("#d9d8d4")


def spring_layout(edge_index: torch.Tensor, num_nodes: int) -> np.ndarray:
    """Node positions of shape (num_nodes, 2) from a force-directed layout, where linked nodes are close."""
    graph = networkx.Graph()
    graph.add_nodes_from(range(num_nodes))
    graph.add_edges_from(edge_index.T.tolist())
    positions = networkx.spring_layout(graph, seed=0)
    return np.array([positions[node] for node in range(num_nodes)])


def plot_edges(
    ax: plt.Axes,
    positions: np.ndarray,
    edge_index: torch.Tensor,
    color: str,
    width: float,
    alpha: float,
) -> None:
    """Draw the edges as lines between the node positions."""
    ax.add_collection(
        LineCollection(
            positions[edge_index.T.numpy()], colors=color, linewidths=width, alpha=alpha
        )
    )


def node_colors(task: str, y: torch.Tensor) -> list[str] | np.ndarray | str:
    """The color of each node: its class, its target value on a sequential colormap, or one color for links."""
    if task == "classification":
        return [CLASS_COLORS[label] for label in y.tolist()]
    if task == "regression":
        ranks = y.argsort().argsort() / (len(y) - 1)
        return REGRESSION_COLORMAP(0.25 + 0.75 * ranks.numpy())
    return MUTED_INK


def plot_graphs(
    task: str, num_grid_rows: int, num_grid_columns: int, num_nodes: int, path: Path
) -> None:
    """Plot a grid of graphs of the `task` with 2 node features, and save it as .png and .pdf.

    Each graph has two panels: its node features, and its topology drawn with a force-directed
    layout. Above them are the values of the settings in SETTING_NAMES, in brackets.
    """
    data_config = load_data_config()
    node_config = (
        data_config["nodes"]
        | {
            "min_nodes": num_nodes,
            "max_nodes": num_nodes,
            "min_features": 2,
            "max_features": 2,
        }
        | TASK_CONFIGS[task]
    )
    graph_config = data_config["graph"] | {"link_prob": float(task == "links")}
    node_generator = NodeGenerator(**node_config, scm_config=data_config["scm"])
    figure = plt.figure(
        figsize=(4.4 * num_grid_columns, 2.85 * num_grid_rows), facecolor=SURFACE
    )
    for subfigure in figure.subfigures(num_grid_rows, num_grid_columns).flat:
        x, y, edge_index, pairs, settings = sample_2d_graph(
            node_generator, graph_config, task
        )
        colors = node_colors(task, y)
        feature_ax, graph_ax = subfigure.subplots(1, 2)
        feature_ax.scatter(x[:, 0], x[:, 1], c=colors, s=4, linewidths=0, alpha=0.8)
        layout_edges = (
            edge_index
            if pairs is None
            else torch.cat([edge_index, pairs[:, y == 1]], dim=1)
        )
        positions = spring_layout(layout_edges, num_nodes)
        plot_edges(graph_ax, positions, edge_index, EDGE_COLOR, 0.3, 0.4)
        if pairs is not None:
            for label, color, alpha in (
                (0, NEGATIVE_COLOR, 0.6),
                (1, POSITIVE_COLOR, 0.9),
            ):
                shown = (y == label).nonzero().flatten()[:NUM_SHOWN_PAIRS]
                plot_edges(graph_ax, positions, pairs[:, shown], color, 0.7, alpha)
        graph_ax.scatter(
            positions[:, 0], positions[:, 1], c=colors, s=5, linewidths=0, zorder=2
        )
        style_panel(feature_ax)
        style_panel(graph_ax)
        values = settings_values(settings, task, y)
        subfigure.suptitle(
            " | ".join(values[:4])
            + "\n"
            + " | ".join(values[4:7])
            + "\n"
            + " | ".join(values[7:]),
            fontsize=7,
            color=MUTED_INK,
        )
        subfigure.subplots_adjust(
            left=0.03, right=0.97, bottom=0.03, top=0.76, wspace=0.06
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=200, facecolor=SURFACE)
    figure.savefig(path.with_suffix(".pdf"), facecolor=SURFACE)
    plt.close(figure)


if __name__ == "__main__":
    num_nodes = 256
    output_dir = Path(__file__).parents[1] / "outputs" / "priors"
    for task in TASK_CONFIGS:
        random.seed(0)
        np.random.seed(0)
        torch.manual_seed(0)
        plot_graphs(task, 4, 3, num_nodes, output_dir / f"graphs_{task}.png")
        print(
            f"{task}: {CAPTIONS[task].format(num_nodes=num_nodes, num_pairs=NUM_SHOWN_PAIRS)}\n"
        )
    for task, target_name in TARGET_SETTING_NAMES.items():
        print(f"Settings above each {task} graph, separated by '|', in order:")
        for i, name in enumerate(filter(None, (*SETTING_NAMES, target_name)), 1):
            print(f"  {i}. {name}")
        print()
