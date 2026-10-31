import math
import random

import torch
from torch_geometric.utils import remove_self_loops, to_undirected

from priors.generate_table import TableGenerator


GRAPH_TYPES = ("dc_sbm", "small_world", "spatial")
AVG_DEGREE_RANGE = (1.0, 30.0)
MAX_BLOCKS = 10
BLOCK_SIZE_CONCENTRATION_RANGE = (0.5, 10.0)
COVARIATE_PROB = 0.5
IN_OUT_RATIO_RANGE = (0.1, 100.0)
DEGREE_CORRECTED_PROB = 0.5
DEGREE_SHAPE_RANGE = (1.5, 3.0)
REWIRE_PROB_RANGE = (0.001, 1.0)
SPATIAL_DIMS_RANGE = (2, 3)
FEATURE_WEIGHT_RANGE = (0.1, 10.0)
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
        settings["covariate_blocks"] = random.random() < COVARIATE_PROB
        settings["degree_shape"] = (
            _log_uniform(*DEGREE_SHAPE_RANGE)
            if random.random() < DEGREE_CORRECTED_PROB
            else None
        )
    if settings["graph_type"] == "small_world":
        settings["rewire_prob"] = _log_uniform(*REWIRE_PROB_RANGE)
    if settings["graph_type"] == "spatial":
        settings["covariate_points"] = random.random() < COVARIATE_PROB
        if not settings["covariate_points"]:
            settings["num_dims"] = random.randint(*SPATIAL_DIMS_RANGE)
    return settings


def _sample_degree_weights(num_nodes: int, degree_shape: float | None) -> torch.Tensor:
    """Per-node weights with mean 1 that set how many edges a node gets, relative to the others.

    The weights come from Pareto(1, degree_shape), so a small shape gives a few hubs with
    many edges. The degrees then follow a power law with exponent about degree_shape + 1.
    """
    if degree_shape is None:
        return torch.ones(num_nodes)  # falls back to SBM
    weights = torch.distributions.Pareto(1.0, degree_shape).sample((num_nodes,))
    return weights / weights.mean()


def sample_blocks(
    x: torch.Tensor,
    num_blocks: int,
    block_size_concentration: float,
    covariate_blocks: bool,
) -> torch.Tensor:
    """Sample the block of each node, of shape (num_nodes,).

    The block shares come from Dirichlet(block_size_concentration), so a small concentration
    gives blocks of very different sizes. Without `covariate_blocks`, the blocks are random and
    independent of the node features `x`. With it, the nodes are sorted by a random linear
    combination of their features and cut into blocks with these shares, as in a covariate
    SBM. Nodes in one block then have similar values of this combination.
    """
    block_shares = torch.distributions.Dirichlet(
        torch.full((num_blocks,), block_size_concentration)
    ).sample()
    if not covariate_blocks:
        return torch.multinomial(block_shares, len(x), replacement=True)
    projection = x @ torch.randn(x.shape[1])
    # the categorical columns are represented as floats (scaled to N(0, 1)), so they won't dominate.
    # but there is an implict ordering of the categorical columns - fix.
    quantiles = projection.argsort().argsort() / len(x)
    return torch.bucketize(quantiles, block_shares.cumsum(0)[:-1], right=True)
    # the clustering does not appear very strong? maybe need to cluster over multiple projections (i.e centers)?


def sample_dc_sbm(
    blocks: torch.Tensor,
    avg_degree: float,
    in_out_ratio: float,
    degree_shape: float | None,
) -> torch.Tensor:
    """Sample an undirected degree-corrected SBM (DC-SBM) on nodes with the given blocks.

    An edge inside a block is `in_out_ratio` times as likely as an edge between two blocks:
    above 1 the blocks are communities, below 1 nodes link mostly to other blocks. The
    probability of an edge is also multiplied by the degree weights of its two nodes. The edge
    probabilities are scaled to give `avg_degree` on average. Without `degree_shape` it is a
    plain SBM, and with one block also an ER graph. One block with `degree_shape` gives a
    Chung-Lu graph.
    """
    num_nodes = len(blocks)
    weights = _sample_degree_weights(num_nodes, degree_shape)
    same_block = blocks[:, None] == blocks[None, :]
    relative_probs = (
        (1 + (in_out_ratio - 1) * same_block) * weights[:, None] * weights[None, :]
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
    # shuffle the node ids to avoid leakage
    edge_index = torch.randperm(num_nodes)[edge_index]
    return to_undirected(edge_index, num_nodes=num_nodes)


def sample_feature_points(x: torch.Tensor) -> torch.Tensor:
    """A random subset of the features with random weights.

    The number of kept features is uniform from 2 to num_features (1 if there is only 1).
    Each kept feature is multiplied by a log-uniform weight in FEATURE_WEIGHT_RANGE.
    """
    num_features = x.shape[1]
    num_kept = random.randint(min(2, num_features), num_features)
    kept = torch.randperm(num_features)[:num_kept]
    log_weights = torch.empty(num_kept).uniform_(*map(math.log, FEATURE_WEIGHT_RANGE))
    return x[:, kept] * log_weights.exp()


def sample_spatial(points: torch.Tensor, avg_degree: float) -> torch.Tensor:
    """Sample an undirected kNN graph of the given points, of shape (num_nodes, num_dims)."""
    num_nodes = len(points)
    num_neighbors = max(1, round(avg_degree / KNN_DEGREE_FACTOR))
    distances = torch.cdist(points, points).fill_diagonal_(math.inf)
    neighbors = distances.topk(num_neighbors, largest=False).indices
    source = torch.arange(num_nodes).repeat_interleave(num_neighbors)
    edge_index = torch.stack([source, neighbors.flatten()])
    return to_undirected(edge_index, num_nodes=num_nodes)


def sample_topology(x: torch.Tensor, settings: dict[str, object]) -> torch.Tensor:
    """Sample a graph with the given settings on nodes with features `x`. Return its edge index of shape (2, num_edges)."""
    num_nodes = len(x)
    if settings["graph_type"] == "dc_sbm":
        blocks = sample_blocks(
            x,
            settings["num_blocks"],
            settings["block_size_concentration"],
            settings["covariate_blocks"],
        )
        edge_index = sample_dc_sbm(
            blocks,
            settings["avg_degree"],
            settings["in_out_ratio"],
            settings["degree_shape"],
        )
    if settings["graph_type"] == "small_world":
        edge_index = sample_small_world(
            num_nodes, settings["avg_degree"], settings["rewire_prob"]
        )
    if settings["graph_type"] == "spatial":
        points = (
            sample_feature_points(x)
            if settings["covariate_points"]
            else torch.rand(num_nodes, settings["num_dims"])
        )
        edge_index = sample_spatial(points, settings["avg_degree"])
    return edge_index


def generate_graph(
    table_generator: TableGenerator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, dict[str, object]]:
    """Generate one graph: node features (num_nodes, num_features), node targets (num_nodes,), edge index (2, num_edges), num_train and the settings.
    In a covariate SBM, the features set the blocks and so the topology. In a feature kNN
    graph, a weighted subset of the features are the points. In all other graphs, the
    features (plus targets) and the topology are independent.
    """
    x, y, num_train, table_settings = table_generator.generate()
    graph_settings = sample_graph_settings()
    edge_index = sample_topology(x, graph_settings)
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
