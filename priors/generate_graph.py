import math
import random
from functools import partial

import torch
from torch_geometric.utils import negative_sampling, remove_self_loops, to_undirected

from priors.generate_table import (
    BASE_CONFIG_PATH,
    Sources,
    TableGenerator,
    load_data_config,
)
from priors.utils import log_uniform


GRAPH_BASE_CONFIG_PATH = BASE_CONFIG_PATH.with_name("graph_base.toml")
COVARIATE_GRAPH_TYPES = ("dc_sbm", "spatial")
FEATURE_WEIGHT_RANGE = (0.1, 10.0)
KNN_DEGREE_FACTOR = 1.2
KNN_TIE_NOISE = 1e-2


def sample_graph_settings(
    graph_types: list[str],
    avg_degree_range: list[float],
    covariate_prob: float,
    covariate_sources: list[str],
    neighbor_prob: float,
    neighbor_strength_range: list[float],
    aggregators: list[str],
    num_blocks_range: list[int],
    block_size_concentration_range: list[float],
    in_out_ratio_range: list[float],
    degree_corrected_prob: float,
    degree_shape_range: list[float],
    rewire_prob_range: list[float],
    spatial_dims_range: list[int],
    link_prob: float,
    link_holdout_range: list[float],
    max_link_pairs: int,
) -> dict[str, object]:
    """Sample the settings of one graph, from the [data.graph] settings of the config.

    The graph is a DC-SBM ("dc_sbm"), a small-world ("small_world") or a spatial ("spatial")
    graph, uniform over `graph_types`. All *_range settings are log-uniform, except the
    integer ones, which are uniform.
    A DC-SBM or a spatial graph is a covariate graph with `covariate_prob`: its topology then
    depends on node covariates, made from the latent sources of the table: the units behind
    the features x and the target y, and the hidden units z (see TableGenerator.generate). A
    random non-empty set of the `covariate_sources` is used, with shares from a flat Dirichlet.
    All other graphs have an independent topology. With `neighbor_prob`, the node values then
    depend on the neighbors in the SCM, with a strength in `neighbor_strength_range`
    and shares of the `aggregators` from a flat Dirichlet.
    When strength is 0, the node values are independent of the topology.
    With `link_prob`, the graph is a link task (see sample_link_pairs): a share of its edges in
    `link_holdout_range` is held out as pairs to predict, with at most `max_link_pairs` pairs.
    """
    graph_type = random.choice(graph_types)
    settings = {
        "graph_type": graph_type,
        "avg_degree": log_uniform(*avg_degree_range),
        "covariate": graph_type in COVARIATE_GRAPH_TYPES
        and random.random() < covariate_prob,
        "link": random.random() < link_prob,
    }
    if settings["link"]:
        settings["link_holdout"] = log_uniform(*link_holdout_range)
        settings["max_link_pairs"] = max_link_pairs
    if settings["covariate"]:
        sources = random.sample(
            covariate_sources, random.randint(1, len(covariate_sources))
        )
        shares = torch.distributions.Dirichlet(torch.ones(len(sources))).sample()
        settings["covariate_shares"] = dict(zip(sources, shares.tolist(), strict=True))
    elif random.random() < neighbor_prob:
        settings["neighbor_strength"] = log_uniform(*neighbor_strength_range)
        shares = torch.distributions.Dirichlet(torch.ones(len(aggregators))).sample()
        settings["aggregator_shares"] = dict(
            zip(aggregators, shares.tolist(), strict=True)
        )
    else:
        settings["neighbor_strength"] = 0.0
    if settings["graph_type"] == "dc_sbm":
        settings["num_blocks"] = random.randint(*num_blocks_range)
        settings["block_size_concentration"] = log_uniform(
            *block_size_concentration_range
        )
        settings["in_out_ratio"] = log_uniform(*in_out_ratio_range)
        settings["degree_shape"] = (
            log_uniform(*degree_shape_range)
            if random.random() < degree_corrected_prob
            else None
        )
    if settings["graph_type"] == "small_world":
        settings["rewire_prob"] = log_uniform(*rewire_prob_range)
    if settings["graph_type"] == "spatial":
        if not settings["covariate"]:
            settings["num_dims"] = random.randint(*spatial_dims_range)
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
    quantiles = projection.argsort().argsort() / num_nodes
    return torch.bucketize(quantiles, block_shares.cumsum(0)[:-1], right=True)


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


def sample_weighted_columns(
    values: torch.Tensor, features: torch.Tensor
) -> torch.Tensor:
    """The columns of a random subset of the features, with random weights.

    `features` has the feature of each column of `values`; a feature can span several columns.
    The number of kept features is uniform from 2 to the number of features (1 if there is
    only 1). The columns of a kept feature are multiplied by a log-uniform weight in
    FEATURE_WEIGHT_RANGE, divided by the square root of its number of columns, so that a
    feature counts as one column.
    """
    num_features = int(features.max()) + 1
    num_kept = random.randint(min(2, num_features), num_features)
    weights = torch.zeros(num_features)
    weights[torch.randperm(num_features)[:num_kept]] = (
        torch.empty(num_kept).uniform_(*map(math.log, FEATURE_WEIGHT_RANGE)).exp()
    )
    column_weights = (weights / torch.bincount(features).sqrt())[features]
    kept = column_weights > 0
    return values[:, kept] * column_weights[kept]


def _unit_variance(values: torch.Tensor) -> torch.Tensor:
    """Scale the columns together, so that their variances sum to 1."""
    return values / values.var(dim=0).sum().sqrt().clamp(min=1e-6)


def sample_covariates(sources: Sources, shares: dict[str, float]) -> torch.Tensor:
    """Node covariates that the topology depends on, of shape (num_nodes, num_covariates).

    They are weighted columns of each latent source in `shares` concatenated (see
    sample_weighted_columns). Each part (x, y, z) is scaled to a total variance of 1, then by
    the square root of its share. So a source makes up its share of the squared distance
    between two random nodes on average.
    """
    parts = [
        _unit_variance(sample_weighted_columns(*sources[name])) * math.sqrt(share)
        for name, share in shares.items()
    ]
    return torch.cat(parts, dim=1)


def sample_spatial(points: torch.Tensor, avg_degree: float) -> torch.Tensor:
    """Sample an undirected kNN graph of the given points, of shape (num_nodes, num_dims).

    Small noise on the points breaks the ties between equal points, so that nodes with the
    same covariates get random neighbors among themselves.
    """
    num_nodes = len(points)
    num_neighbors = max(1, round(avg_degree / KNN_DEGREE_FACTOR))
    points = points + KNN_TIE_NOISE * points.std() * torch.randn_like(points)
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


def sample_link_pairs(
    edge_index: torch.Tensor,
    num_nodes: int,
    holdout_share: float,
    context_share: float,
    max_pairs: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Hold out `holdout_share` of the undirected edges as positive pairs, and sample as many non-edges as negative pairs.

    Return the remaining edges (2, num_remaining) in both directions, the pairs (2, num_pairs),
    their labels (num_pairs,) with 1 for an edge, and the number of context pairs, about
    `context_share` of the pairs, which come first. The pairs alternate edge and non-edge, so
    the context pairs and the test pairs both have both labels. At most `max_pairs` pairs are
    made, and fewer when the graph has fewer edges or non-edges.
    """
    source, target = edge_index[:, edge_index[0] < edge_index[1]]
    num_held = min(max(2, round(holdout_share * len(source))), max_pairs // 2)
    negatives = negative_sampling(edge_index, num_nodes, num_held)
    num_held = min(num_held, negatives.shape[1])
    order = torch.randperm(len(source))
    held, kept = order[:num_held], order[num_held:]
    positives = torch.stack([source[held], target[held]])
    pairs = torch.stack([positives, negatives[:, :num_held]], dim=2).flatten(1)
    labels = torch.tensor([1, 0]).repeat(num_held)
    remaining = to_undirected(
        torch.stack([source[kept], target[kept]]), num_nodes=num_nodes
    )
    num_context = min(max(1, round(context_share * num_held)), num_held - 1)
    return remaining, pairs, labels, 2 * num_context


def generate_graph(
    table_generator: TableGenerator,
    graph_config: dict[str, object],
    num_nodes: int | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    int,
    dict[str, object],
]:
    """Generate one graph: node features (num_nodes, num_features), targets, edge index (2, num_edges), pairs, num_train and the settings.

    For a node task, the targets (num_nodes,) are the node targets, `pairs` is None and
    `num_train` is the number of train nodes, which come first. For a link task, the node
    targets are dropped: `pairs` (2, num_pairs) are node pairs, the targets (num_pairs,) are 1
    for an edge and 0 for a non-edge, `num_train` is the number of context pairs, which come
    first, and the edge index has the remaining edges only (see sample_link_pairs). The
    context share of the pairs is drawn from `table_generator.train_share_range`.
    A graph with fewer than two edges stays a node task.
    The graph settings are sampled from `graph_config`, the [data.graph] settings of the config.
    Without `num_nodes`, the number of nodes is sampled with `table_generator.sample_num_rows`.
    In a covariate SBM, the covariates set the blocks and so the topology.
    In a covariate kNN graph, the covariates are the points. The covariates mix the latent
    sources of the table (see sample_covariates): the SCM units behind the features and the
    target, and the hidden units, which share causes with them.
    In all other graphs, the topology is sampled first, independently. Then the table is
    generated on it, where each node also depends on its neighbors with `neighbor_strength`.
    With strength 0, the features (plus targets) and the topology are independent.
    """
    if num_nodes is None:
        num_nodes = table_generator.sample_num_rows()
    graph_settings = sample_graph_settings(**graph_config)
    if graph_settings["covariate"]:
        x, y, sources, num_train, table_settings = table_generator.generate(
            num_rows=num_nodes
        )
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
        x, y, _, num_train, table_settings = table_generator.generate(
            aggregate, num_nodes
        )
    pairs = None
    if graph_settings["link"] and edge_index.shape[1] >= 4:
        edge_index, pairs, y, num_train = sample_link_pairs(
            edge_index,
            num_nodes,
            graph_settings["link_holdout"],
            random.uniform(*table_generator.train_share_range),
            graph_settings["max_link_pairs"],
        )
    return (
        x,
        y,
        edge_index,
        pairs,
        num_train,
        {"table": table_settings, "graph": graph_settings},
    )


if __name__ == "__main__":
    data_config = load_data_config(GRAPH_BASE_CONFIG_PATH)
    x, y, edge_index, pairs, num_train, settings = generate_graph(
        TableGenerator.from_config(data_config), data_config["graph"]
    )
    print(x.shape, y.shape, edge_index.shape, pairs, num_train, settings["graph"])
