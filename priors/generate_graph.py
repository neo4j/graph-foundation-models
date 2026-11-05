import math
import random
from functools import partial

import torch
from torch_geometric.utils import remove_self_loops, to_undirected

from priors.generate_table import TableGenerator, load_data_config


GRAPH_TYPES = ("dc_sbm", "small_world", "spatial")
COVARIATE_GRAPH_TYPES = ("dc_sbm", "spatial")
AVG_DEGREE_RANGE = (1.0, 30.0)
MAX_BLOCKS = 10
BLOCK_SIZE_CONCENTRATION_RANGE = (0.5, 10.0)
COVARIATE_PROB = 0.5
COVARIATE_SOURCES = ("x", "y", "z")
NEIGHBOR_PROB = 0.5
NEIGHBOR_STRENGTH_RANGE = (0.1, 10.0)
AGGREGATORS = ("mean", "amax", "sum")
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
    """Sample the settings of a DC-SBM, a small-world or a spatial graph.

    A DC-SBM or a spatial graph is a covariate graph with COVARIATE_PROB: its topology then
    depends on node covariates, made from the features x, the target y and the hidden values
    z. A random non-empty set of these sources is used, with shares from a flat Dirichlet.
    All other graphs have an independent topology. With NEIGHBOR_PROB, the node values then
    depend on the neighbors in the SCM, with a log-uniform strength in NEIGHBOR_STRENGTH_RANGE
    and shares of the AGGREGATORS from a flat Dirichlet.
    When strength is 0, the node values are independent of the topology.
    """
    graph_type = random.choice(GRAPH_TYPES)
    settings = {
        "graph_type": graph_type,
        "avg_degree": _log_uniform(*AVG_DEGREE_RANGE),
        "covariate": graph_type in COVARIATE_GRAPH_TYPES
        and random.random() < COVARIATE_PROB,
    }
    if settings["covariate"]:
        sources = random.sample(
            COVARIATE_SOURCES, random.randint(1, len(COVARIATE_SOURCES))
        )
        shares = torch.distributions.Dirichlet(torch.ones(len(sources))).sample()
        settings["covariate_shares"] = dict(zip(sources, shares.tolist(), strict=True))
    elif random.random() < NEIGHBOR_PROB:
        settings["neighbor_strength"] = _log_uniform(*NEIGHBOR_STRENGTH_RANGE)
        shares = torch.distributions.Dirichlet(torch.ones(len(AGGREGATORS))).sample()
        settings["aggregator_shares"] = dict(
            zip(AGGREGATORS, shares.tolist(), strict=True)
        )
    else:
        settings["neighbor_strength"] = 0.0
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
        if not settings["covariate"]:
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
    num_nodes: int,
    num_blocks: int,
    block_size_concentration: float,
    covariates: torch.Tensor | None,
) -> torch.Tensor:
    """Sample the block of each node, of shape (num_nodes,).

    The block shares come from Dirichlet(block_size_concentration), so a small concentration
    gives blocks of very different sizes. Without `covariates`, the blocks are random. With
    them, the nodes are sorted by a random linear combination of their covariates and cut into
    blocks with these shares, as in a covariate SBM. Nodes in one block then have similar
    values of this combination.
    """
    block_shares = torch.distributions.Dirichlet(
        torch.full((num_blocks,), block_size_concentration)
    ).sample()
    if covariates is None:
        return torch.multinomial(block_shares, num_nodes, replacement=True)
    projection = covariates @ torch.randn(covariates.shape[1])
    # the categorical columns are represented as floats (scaled to N(0, 1)), so they won't dominate.
    # but there is an implict ordering of the categorical columns - fix.
    quantiles = projection.argsort().argsort() / num_nodes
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


def sample_weighted_columns(values: torch.Tensor) -> torch.Tensor:
    """A random subset of the columns with random weights.

    The number of kept columns is uniform from 2 to num_columns (1 if there is only 1).
    Each kept column is multiplied by a log-uniform weight in FEATURE_WEIGHT_RANGE.
    """
    num_columns = values.shape[1]
    num_kept = random.randint(min(2, num_columns), num_columns)
    kept = torch.randperm(num_columns)[:num_kept]
    log_weights = torch.empty(num_kept).uniform_(*map(math.log, FEATURE_WEIGHT_RANGE))
    return values[:, kept] * log_weights.exp()


def _unit_variance(values: torch.Tensor) -> torch.Tensor:
    """Scale the columns together, so that their variances sum to 1."""
    return values / values.var(dim=0).sum().sqrt().clamp(min=1e-6)


def sample_covariates(
    sources: dict[str, torch.Tensor], shares: dict[str, float]
) -> torch.Tensor:
    """Node covariates that the topology depends on, of shape (num_nodes, num_covariates).

    They are weighted columns of each source in `shares` concatenated. Each part (x,y,z) is scaled to
    a total variance of 1, then by the square root of its share. So a source makes up its
    share of the squared distance between two random nodes on average.
    """
    parts = [
        _unit_variance(sample_weighted_columns(sources[name])) * math.sqrt(share)
        for name, share in shares.items()
    ]
    return torch.cat(parts, dim=1)


def sample_spatial(points: torch.Tensor, avg_degree: float) -> torch.Tensor:
    """Sample an undirected kNN graph of the given points, of shape (num_nodes, num_dims)."""
    num_nodes = len(points)
    num_neighbors = max(1, round(avg_degree / KNN_DEGREE_FACTOR))
    distances = torch.cdist(points, points).fill_diagonal_(math.inf)
    neighbors = distances.topk(num_neighbors, largest=False).indices
    source = torch.arange(num_nodes).repeat_interleave(num_neighbors)
    edge_index = torch.stack([source, neighbors.flatten()])
    return to_undirected(edge_index, num_nodes=num_nodes)


def sample_topology(
    num_nodes: int, settings: dict[str, object], covariates: torch.Tensor | None
) -> torch.Tensor:
    """Sample a graph with the given settings. Return its edge index of shape (2, num_edges).

    A DC-SBM or a spatial graph uses the node `covariates` if there are any.
    """
    if settings["graph_type"] == "dc_sbm":
        blocks = sample_blocks(
            num_nodes,
            settings["num_blocks"],
            settings["block_size_concentration"],
            covariates,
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
            covariates
            if covariates is not None
            else torch.rand(num_nodes, settings["num_dims"])
        )
        edge_index = sample_spatial(points, settings["avg_degree"])
    return edge_index


def aggregate_neighbors(
    values: torch.Tensor,
    edge_index: torch.Tensor,
    aggregator_shares: dict[str, float],
    strength: float,
) -> torch.Tensor:
    """Aggregate the values of the neighbors of each node, with one random aggregator per column.

    Each column of `values` (num_nodes, num_columns) gets the mean, the max (amax) or the sum
    over the neighbors, with probabilities `aggregator_shares`. The sum is divided by the average degree,
    so that it has the scale of the mean at a node of average degree.
    Nodes without neighbors get a 0 contribution, so it's the original SCM values.
    The result is multiplied by `strength`.
    """
    source, target = edge_index
    shares = torch.tensor(list(aggregator_shares.values()))
    choices = torch.multinomial(shares, values.shape[1], replacement=True)
    aggregated = torch.zeros_like(values)
    for index, aggregator in enumerate(aggregator_shares):
        columns = choices == index
        messages = values[:, columns][source]
        if aggregator == "sum":
            messages = messages * len(values) / len(source)
        aggregated[:, columns] = torch.zeros_like(values[:, columns]).scatter_reduce(
            0,
            target[:, None].expand_as(messages),
            messages,
            aggregator,
            include_self=False,
        )
    return strength * aggregated


def generate_graph(
    table_generator: TableGenerator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, dict[str, object]]:
    """Generate one graph: node features (num_nodes, num_features), node targets (num_nodes,), edge index (2, num_edges), num_train and the settings.
    In a covariate SBM, the covariates set the blocks and so the topology.
    In a covariate kNN graph, the covariates are the points.
    The covariates mix the features, the target and the hidden SCM values, which share causes with the features and the target.
    In all other graphs, the topology is sampled first, independently. Then the table is
    generated on it, where each node also depends on its neighbors with `neighbor_strength`.
    With strength 0, the features (plus targets) and the topology are independent.
    """
    num_nodes = table_generator.sample_num_rows()
    graph_settings = sample_graph_settings()
    if graph_settings["covariate"]:
        x, y, z, num_train, table_settings = table_generator.generate(num_rows=num_nodes)
        sources = {"x": x, "y": y[:, None].float(), "z": z}
        covariates = sample_covariates(sources, graph_settings["covariate_shares"])
        edge_index = sample_topology(num_nodes, graph_settings, covariates)
    else:
        edge_index = sample_topology(num_nodes, graph_settings, None)
        aggregate = (
            partial(
                aggregate_neighbors,
                edge_index=edge_index,
                aggregator_shares=graph_settings["aggregator_shares"],
                strength=graph_settings["neighbor_strength"],
            )
            if graph_settings["neighbor_strength"] > 0
            else None
        )
        x, y, z, num_train, table_settings = table_generator.generate(aggregate, num_nodes)
    return (
        x,
        y,
        edge_index,
        num_train,
        {"table": table_settings, "graph": graph_settings},
    )


if __name__ == "__main__":
    x, y, edge_index, num_train, settings = generate_graph(TableGenerator.from_config(load_data_config()))
    print(x.shape, y.shape, edge_index.shape, num_train, settings["graph"])
