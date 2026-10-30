import math
import random

import torch
from torch_geometric.utils import remove_self_loops, to_undirected

from priors.generate_table import TableGenerator


GRAPH_TYPES = ("dc_sbm", "small_world", "spatial")
AVG_DEGREE_RANGE = (1.0, 30.0)
MAX_BLOCKS = 10
BLOCK_SIZE_CONCENTRATION_RANGE = (0.5, 10.0)
IN_OUT_RATIO_RANGE = (0.1, 100.0)
DEGREE_CORRECTED_PROB = 0.5
DEGREE_SHAPE_RANGE = (1.5, 3.0)
REWIRE_PROB_RANGE = (0.001, 1.0)
SPATIAL_DIMS_RANGE = (2, 3)
KNN_DEGREE_FACTOR = 1.2


def _log_uniform(low: float, high: float) -> float:
    """Sample a value from a log-uniform distribution on [low, high]."""
    return math.exp(random.uniform(math.log(low), math.log(high)))


def sample_graph_settings() -> dict[str, object]:
    """Sample the settings of a DC-SBM, a small-world or a spatial graph."""
    settings = {
        "graph_type": random.choice(GRAPH_TYPES),
        "avg_degree": _log_uniform(*AVG_DEGREE_RANGE),
    }
    if settings["graph_type"] == "dc_sbm":
        settings["num_blocks"] = random.randint(1, MAX_BLOCKS)
        settings["block_size_concentration"] = _log_uniform(
            *BLOCK_SIZE_CONCENTRATION_RANGE
        )
        settings["in_out_ratio"] = _log_uniform(*IN_OUT_RATIO_RANGE)
        settings["degree_shape"] = (
            _log_uniform(*DEGREE_SHAPE_RANGE)
            if random.random() < DEGREE_CORRECTED_PROB
            else None
        )
    if settings["graph_type"] == "small_world":
        settings["rewire_prob"] = _log_uniform(*REWIRE_PROB_RANGE)
    if settings["graph_type"] == "spatial":
        settings["num_dims"] = random.randint(*SPATIAL_DIMS_RANGE)
    return settings


def _sample_degree_weights(num_nodes: int, degree_shape: float | None) -> torch.Tensor:
    """Per-node weights with mean 1 that set how many edges a node gets, relative to the others.

    The weights come from Pareto(1, degree_shape), so a small shape gives a few hubs with
    many edges. The degrees then follow a power law with exponent about degree_shape + 1.
    """
    if degree_shape is None:
        return torch.ones(num_nodes) # falls back to SBM
    weights = torch.distributions.Pareto(1.0, degree_shape).sample((num_nodes,))
    return weights / weights.mean()


def sample_dc_sbm(
    num_nodes: int,
    avg_degree: float,
    num_blocks: int,
    block_size_concentration: float,
    in_out_ratio: float,
    degree_shape: float | None,
) -> torch.Tensor:
    """Sample an undirected degree-corrected SBM (DC-SBM).

    The block shares come from Dirichlet(block_size_concentration), so a small concentration
    gives blocks of very different sizes. An edge inside a block is `in_out_ratio` times as
    likely as an edge between two blocks: above 1 the blocks are communities, below 1 nodes
    link mostly to other blocks. The probability of an edge is also multiplied by the degree
    weights of its two nodes. The edge probabilities are scaled to give `avg_degree` on
    average. Without `degree_shape` it is a plain SBM, and with one block also an ER graph.
    One block with `degree_shape` gives a Chung-Lu graph.

    """
    block_shares = torch.distributions.Dirichlet(
        torch.full((num_blocks,), block_size_concentration)
    ).sample()
    blocks = torch.multinomial(block_shares, num_nodes, replacement=True)
    weights = _sample_degree_weights(num_nodes, degree_shape)
    block_probs = 1 + (in_out_ratio - 1) * torch.eye(num_blocks)
    relative_probs = (
        block_probs[blocks][:, blocks] * weights[:, None] * weights[None, :]
    )
    edge_probs = relative_probs * avg_degree * num_nodes / relative_probs.sum()
    # slow, num_nodes^2 because it's drawn every node pair
    edge_index = torch.bernoulli(edge_probs.clamp(max=1.0).triu(diagonal=1)).nonzero().T
    return to_undirected(edge_index, num_nodes=num_nodes)


def sample_small_world(
    num_nodes: int, avg_degree: float, rewire_prob: float
) -> torch.Tensor:
    """Sample an undirected Watts-Strogatz graph.

    Each node on a ring links to its round(avg_degree / 2) next nodes on each side. Then each
    edge has its end moved to a random node with `rewire_prob`. Self loops and duplicate
    edges from the rewiring are removed.
    """
    half_degree = max(1, round(avg_degree / 2))
    source = torch.arange(num_nodes).repeat_interleave(half_degree)
    target = (source + torch.arange(1, half_degree + 1).repeat(num_nodes)) % num_nodes
    rewired = torch.rand(len(target)) < rewire_prob
    target[rewired] = torch.randint(num_nodes, (int(rewired.sum()),))
    edge_index = remove_self_loops(torch.stack([source, target]))[0]
    return to_undirected(edge_index, num_nodes=num_nodes)


def sample_spatial(num_nodes: int, avg_degree: float, num_dims: int) -> torch.Tensor:
    """Sample an undirected kNN graph of random points in space.
    """
    num_neighbors = max(1, round(avg_degree / KNN_DEGREE_FACTOR))
    points = torch.rand(num_nodes, num_dims)
    distances = torch.cdist(points, points).fill_diagonal_(math.inf)
    neighbors = distances.topk(num_neighbors, largest=False).indices
    source = torch.arange(num_nodes).repeat_interleave(num_neighbors)
    edge_index = torch.stack([source, neighbors.flatten()])
    return to_undirected(edge_index, num_nodes=num_nodes)


def sample_topology(num_nodes: int, settings: dict[str, object]) -> torch.Tensor:
    """Sample a graph with the given settings. Return its edge index of shape (2, num_edges)."""
    if settings["graph_type"] == "dc_sbm":
        edge_index = sample_dc_sbm(
            num_nodes,
            settings["avg_degree"],
            settings["num_blocks"],
            settings["block_size_concentration"],
            settings["in_out_ratio"],
            settings["degree_shape"],
        )
    if settings["graph_type"] == "small_world":
        edge_index = sample_small_world(
            num_nodes, settings["avg_degree"], settings["rewire_prob"]
        )
    if settings["graph_type"] == "spatial":
        edge_index = sample_spatial(
            num_nodes, settings["avg_degree"], settings["num_dims"]
        )
    # shuffle the node ids to avoid leakage
    return torch.randperm(num_nodes)[edge_index]


def generate_graph(
    table_generator: TableGenerator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, dict[str, object]]:
    """Generate one graph: node features (num_nodes, num_features), node targets (num_nodes,), edge index (2, num_edges), num_train and the settings.
    Feautures (plus targets) and topology are independent of each other and uncorrelated.
    """
    x, y, num_train, table_settings = table_generator.generate()
    graph_settings = sample_graph_settings()
    edge_index = sample_topology(table_generator.num_rows, graph_settings)
    return (
        x,
        y,
        edge_index,
        num_train,
        {"table": table_settings, "graph": graph_settings},
    )


if __name__ == "__main__":
    x, y, edge_index, num_train, settings = generate_graph(TableGenerator())
    print(x.shape, y.shape, edge_index.shape, num_train, settings["graph"])
