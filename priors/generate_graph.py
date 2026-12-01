import copy
import math
import random
from collections.abc import Callable

import torch
from torch_geometric.utils import negative_sampling, remove_self_loops, to_undirected

from priors.generate_nodes import (
    NodeGenerator,
    Sources,
    load_data_config,
)
from priors.utils import log_uniform, log_uniform_int, standardize


FEATURE_WEIGHT_RANGE = (0.1, 10.0)
KNN_DEGREE_FACTOR = 1.2
KNN_TIE_NOISE = 1e-2
MAX_COVARIATE_DIMS = 64
DISTANCE_BLOCK = 1024
CANDIDATE_GROUPS = 1024
SMALL_GROUP = 64
MAX_REDRAWS = 20
FEATURE_MARGIN = 4


def sample_graph_settings(
    graph_types: list[str],
    avg_degree_range: list[float],
    degree_corrected_prob: float,
    degree_shape_range: list[float],
    coupling_probs: dict[str, float],
    covariate_sources: list[str],
    neighbor_weight_groups_range: list[int],
    neighbor_weight_concentration: float,
    neighbor_share_range: list[float],
    target_neighbor_share_range: list[float],
    neighbor_steps_range: list[int],
    aggregators: list[str],
    block_size_range: list[float],
    block_size_concentration_range: list[float],
    mixing_range: list[float],
    block_partner_prob: float,
    num_dims_range: list[int],
    rewire_prob_range: list[float],
    triad_prob_range: list[float],
    lengthscale_range: list[float],
    memberships_range: list[float],
    link_prob: float,
    link_holdout_range: list[float],
    max_link_pairs: int,
    hard_share_range: list[float],
    edge_noise_range: list[float],
    link_edge_noise_range: list[float],
) -> dict[str, object]:
    """Sample the settings of one graph, from the [data.graph] settings of the config.

    The graph is a DC-SBM, a geometric graph, a grown graph or an affiliation graph, uniform
    over `graph_types`.
    All *_range settings are log-uniform, except the integer ones, which are uniform.
    With `degree_corrected_prob`, the graph has degree weights with a shape in
    `degree_shape_range` (see _sample_degree_weights), so a few nodes are hubs.
    The coupling of the topology and the nodes is one of `coupling_probs`, or none with the remaining probability.
    With coupling "nodes", the topology depends on a random non-empty set of the `covariate_sources` of the nodes, with
    shares from a flat Dirichlet. With coupling "topology" or "causes", the values of the
    nodes aggregate those of the neighbors (see sample_neighbor_aggregation), with node weights
    in a number of groups in `neighbor_weight_groups_range`, log-uniform, from
    Beta(`neighbor_weight_concentration`), a share of the variables in `neighbor_share_range`,
    a share of the variable of the target in `target_neighbor_share_range`, at most a number of
    rounds in `neighbor_steps_range` and shares of the `aggregators` from a flat Dirichlet.

    A DC-SBM has a mean block size in `block_size_range`, a block size concentration
    in `block_size_concentration_range`, a mixing share in `mixing_range` and, with
    `block_partner_prob`, a partner block for each block instead of communities. A geometric
    graph without covariates has uniform points in a number of dimensions in `num_dims_range`,
    and a rewiring probability in `rewire_prob_range`. A grown graph has a triad closure
    probability in `triad_prob_range` and, with covariates, a lengthscale in `lengthscale_range`.
    An affiliation graph has a mean number of groups per node in `memberships_range` and the
    same lengthscale.
    With `link_prob`, the graph is a link task (see sample_link_pairs): a share of its edges in
    `link_holdout_range` is held out as pairs to predict, with at most `max_link_pairs` pairs,
    and a share of the negative pairs in `hard_share_range`, triangular with its mode in the
    middle, is at distance two instead of uniform.
    The edges the model sees are perturbed (see perturb_edges) with a share in
    `edge_noise_range`, or in `link_edge_noise_range` for a link task.
    """
    graph_type = random.choice(graph_types)
    coupling = random.choices(
        [*coupling_probs, None],
        [*coupling_probs.values(), 1 - sum(coupling_probs.values())],
    )[0]
    settings = {
        "graph_type": graph_type,
        "avg_degree": log_uniform(*avg_degree_range),
        "degree_shape": log_uniform(*degree_shape_range)
        if random.random() < degree_corrected_prob
        else None,
        "coupling": coupling,
        "link": random.random() < link_prob,
    }
    if settings["link"]:
        settings["link_holdout"] = log_uniform(*link_holdout_range)
        settings["max_link_pairs"] = max_link_pairs
        settings["hard_share"] = random.triangular(*hard_share_range)
    settings["edge_noise"] = log_uniform(
        *(link_edge_noise_range if settings["link"] else edge_noise_range)
    )
    if coupling == "nodes":
        sources = random.sample(
            covariate_sources, random.randint(1, len(covariate_sources))
        )
        shares = torch.distributions.Dirichlet(torch.ones(len(sources))).sample()
        settings["covariate_shares"] = dict(zip(sources, shares.tolist(), strict=True))
    if coupling in ("topology", "causes"):
        settings["neighbor_weight_groups"] = log_uniform_int(
            *neighbor_weight_groups_range
        )
        settings["neighbor_weight_concentration"] = neighbor_weight_concentration
        settings["neighbor_share"] = log_uniform(*neighbor_share_range)
        settings["target_neighbor_share"] = log_uniform(*target_neighbor_share_range)
        settings["neighbor_steps"] = random.randint(*neighbor_steps_range)
        shares = torch.distributions.Dirichlet(torch.ones(len(aggregators))).sample()
        settings["aggregator_shares"] = dict(
            zip(aggregators, shares.tolist(), strict=True)
        )
    if graph_type == "dc_sbm":
        settings["block_size"] = log_uniform(*block_size_range)
        settings["block_size_concentration"] = log_uniform(
            *block_size_concentration_range
        )
        settings["mixing"] = log_uniform(*mixing_range)
        settings["block_partner"] = random.random() < block_partner_prob
    if graph_type == "geometric":
        settings["num_dims"] = random.randint(*num_dims_range)
        settings["rewire_prob"] = log_uniform(*rewire_prob_range)
    if graph_type == "growth":
        settings["triad_prob"] = log_uniform(*triad_prob_range)
    if graph_type == "affiliation":
        settings["memberships"] = log_uniform(*memberships_range)
    if graph_type in ("growth", "affiliation"):
        settings["lengthscale"] = log_uniform(*lengthscale_range)
    return settings


def _sample_degree_weights(num_nodes: int, degree_shape: float | None) -> torch.Tensor:
    """Per-node weights with mean 1 that set how many edges a node gets, relative to the others.

    The weights come from Pareto(1, degree_shape), so a small shape gives a few hubs with
    many edges. The degrees then follow a power law with exponent about degree_shape + 1.
    Without `degree_shape`, all weights are 1.
    """
    if degree_shape is None:
        return torch.ones(num_nodes)
    weights = torch.distributions.Pareto(1.0, degree_shape).sample((num_nodes,))
    return weights / weights.mean()


def sample_blocks(
    num_nodes: int,
    num_blocks: int,
    block_size_concentration: float,
    covariates: torch.Tensor | None,
) -> torch.Tensor:
    """Sample the block of each node, of shape (num_nodes,).

    With `covariates`, the covariates of `num_blocks` random distinct nodes are the block
    centers, fewer if there are fewer distinct nodes, and each node is in the block of its
    nearest center. So a block is a region of the covariate space, and nodes with the same
    covariates are in the same block. Without covariates, or with one distinct node, the block
    shares come from Dirichlet(block_size_concentration), so a small concentration gives blocks
    of very different sizes, and the blocks are random.
    """
    if covariates is not None and len(points := covariates.unique(dim=0)) > 1:
        centers = points[torch.randperm(len(points))[:num_blocks]]
        return torch.cdist(covariates, centers).argmin(dim=1)
    block_shares = torch.distributions.Dirichlet(
        torch.full((num_blocks,), block_size_concentration)
    ).sample()
    return torch.multinomial(block_shares, num_nodes, replacement=True)


def sample_dc_sbm(
    blocks: torch.Tensor,
    avg_degree: float,
    mixing: float,
    partner: bool,
    degree_shape: float | None,
) -> torch.Tensor:
    """Sample an undirected degree-corrected SBM (DC-SBM) on nodes with the given blocks.

    Each block has one dense partner block: itself, so the blocks are communities, or with
    `partner` the block that a random permutation maps it to, which can be itself, so some
    blocks link mostly to another block. A share `mixing` of the edges is between a block and
    its other blocks, and the rest between a block and its partner, as the mixing parameter of
    Lancichinetti et al. (2008); when only one of the two kinds of node pairs exists, as
    with one non-empty block, all edges are of that kind. The
    probability of an edge is also proportional to the degree weights of its two nodes (see
    _sample_degree_weights), and the probabilities are scaled to give `avg_degree` on average.
    Without `degree_shape`, it is a plain SBM.
    The edges are sampled per pair of blocks, in time linear in the number of edges: their
    number is Poisson with the expected number of edges between the two blocks, and each end
    is a node of its block drawn by degree weight. Self loops and duplicate edges are dropped.
    """
    num_nodes, num_blocks = len(blocks), int(blocks.max()) + 1
    affinity = torch.eye(num_blocks, dtype=torch.bool)
    if partner:
        affinity = affinity[torch.randperm(num_blocks)]
        affinity = affinity | affinity.T
    weights = _sample_degree_weights(num_nodes, degree_shape)
    block_weights = torch.zeros(num_blocks).index_add_(0, blocks, weights)
    pair_weights = block_weights[:, None] * block_weights[None, :]
    pair_weights -= (
        torch.zeros(num_blocks).index_add_(0, blocks, weights.square()).diag()
    )
    dense_weights, sparse_weights = pair_weights * affinity, pair_weights * ~affinity
    if dense_weights.any() and sparse_weights.any():
        dense_weights = dense_weights / dense_weights.sum()
        sparse_weights = sparse_weights / sparse_weights.sum()
        expected = (1 - mixing) * dense_weights + mixing * sparse_weights
    else:
        expected = pair_weights / pair_weights.sum()
    expected = (expected * avg_degree * num_nodes).triu() * (
        1 - torch.eye(num_blocks) / 2
    )
    counts = torch.poisson(expected).long()
    pairs = counts.nonzero()
    counts = counts[pairs[:, 0], pairs[:, 1]]
    order = blocks.argsort()
    starts = torch.searchsorted(blocks[order], torch.arange(num_blocks + 1))
    cumulative = torch.cat([torch.zeros(1), weights[order].cumsum(dim=0)])

    def draw_nodes(node_blocks: torch.Tensor) -> torch.Tensor:
        low, high = cumulative[starts[node_blocks]], cumulative[starts[node_blocks + 1]]
        values = low + torch.rand(len(node_blocks)) * (high - low)
        positions = torch.searchsorted(cumulative, values, right=True) - 1
        return order[positions.clamp(starts[node_blocks], starts[node_blocks + 1] - 1)]

    source = draw_nodes(pairs[:, 0].repeat_interleave(counts))
    target = draw_nodes(pairs[:, 1].repeat_interleave(counts))
    edge_index = remove_self_loops(torch.stack([source, target]))[0]
    return to_undirected(edge_index, num_nodes=num_nodes)


def _nearest_nodes(
    points: torch.Tensor, num_neighbors: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The `num_neighbors[i]` nearest other points of each point i, as a source and a target index.

    The distances are computed DISTANCE_BLOCK points at a time, so the memory stays small.
    """
    num_nodes = len(points)
    sources, targets = [], []
    for start in range(0, num_nodes, DISTANCE_BLOCK):
        nodes = torch.arange(start, min(start + DISTANCE_BLOCK, num_nodes))
        distances = torch.cdist(points[nodes], points)
        distances[nodes - start, nodes] = math.inf
        k = min(int(num_neighbors[nodes].max()), num_nodes - 1)
        nearest = distances.topk(k, largest=False).indices
        kept = torch.arange(k) < num_neighbors[nodes, None]
        sources.append(nodes[:, None].expand_as(nearest)[kept])
        targets.append(nearest[kept])
    return torch.cat(sources), torch.cat(targets)


def sample_geometric(
    points: torch.Tensor,
    avg_degree: float,
    degree_shape: float | None,
    rewire_prob: float,
) -> torch.Tensor:
    """Sample an undirected graph that links each of the `points` (num_nodes, num_dims) to its nearest points, with shortcuts.

    Node i links to its k_i nearest nodes, with k_i its degree weight (see
    _sample_degree_weights) times avg_degree / KNN_DEGREE_FACTOR, rounded and at least 1. So
    without degree weights it is a kNN graph, and with them a few hubs link to a whole region.
    Then each link has its end moved to a uniform random node with `rewire_prob`, as in a
    Watts-Strogatz graph: on points in one dimension, a small probability gives a small world,
    and a probability of 1 gives a random graph. Small noise on the points breaks the ties
    between equal points, so that nodes with the same covariates get random neighbors among
    themselves. Self loops and duplicate links are removed.
    """
    num_nodes = len(points)
    num_neighbors = (
        (
            _sample_degree_weights(num_nodes, degree_shape)
            * avg_degree
            / KNN_DEGREE_FACTOR
        )
        .round()
        .long()
        .clamp(1, num_nodes - 1)
    )
    points = points + KNN_TIE_NOISE * points.std() * torch.randn_like(points)
    source, target = _nearest_nodes(points, num_neighbors)
    rewired = torch.rand(len(target)) < rewire_prob
    target[rewired] = torch.randint(num_nodes, (int(rewired.sum()),))
    edge_index = remove_self_loops(torch.stack([source, target]))[0]
    return to_undirected(edge_index, num_nodes=num_nodes)


def sample_growth(
    num_nodes: int,
    avg_degree: float,
    degree_shape: float | None,
    triad_prob: float,
    covariates: torch.Tensor | None,
    lengthscale: float,
) -> torch.Tensor:
    """Sample an undirected graph that grows one node at a time, as in Holme and Kim (2002).

    It starts as a clique of m + 1 nodes, with m = round(avg_degree / 2). Each new node links to
    m existing nodes. The first link goes to a node chosen with probability proportional to
    its degree plus a = (degree_shape - 2) * m, preferential attachment, so the degrees follow
    a power law with exponent degree_shape + 1 (Dorogovtsev et al. 2000). Without
    `degree_shape`, the choice is uniform and the degrees have an exponential tail. Each next
    link closes a triangle with `triad_prob`: it goes to a random neighbor of the last chosen
    node that the new node is not linked to yet, when there is one. Otherwise it is chosen like
    the first link. With `covariates` (num_nodes, num_covariates), the probability of a node is
    also multiplied by exp(-d^2 / (2 lengthscale^2)), with d the distance between its
    covariates and those of the new node, so a new node links to similar nodes. The nodes
    arrive in a random order, so the node ids do not give the order of arrival. The nodes are
    chosen with the Gumbel-top-k trick, which samples without replacement in one step.
    The squared distances come from the inner products of the covariates, computed
    DISTANCE_BLOCK new nodes at a time.
    """
    m = max(1, round(avg_degree / 2))
    attractiveness = (degree_shape - 2) * m if degree_shape is not None else None
    order = torch.randperm(num_nodes)
    if covariates is not None:
        covariates = covariates[order]
        squared_norms = covariates.square().sum(dim=1)
    neighbors = [set(range(m + 1)) - {i} for i in range(m + 1)]
    neighbors += [set() for _ in range(num_nodes - m - 1)]
    degree = torch.full((num_nodes,), float(m))
    edges = [(i, j) for i in range(m + 1) for j in range(i)]
    for v in range(m + 1, num_nodes):
        logits = torch.zeros(v)
        if attractiveness is not None:
            logits = (degree[:v] + attractiveness).log()
        if covariates is not None:
            row = (v - m - 1) % DISTANCE_BLOCK
            if row == 0:
                block = (
                    covariates[v : v + DISTANCE_BLOCK]
                    @ covariates[: v + DISTANCE_BLOCK].T
                )
            squared_distances = (
                squared_norms[:v] + squared_norms[v] - 2 * block[row, :v]
            )
            logits = logits - squared_distances.clamp(min=0) / (2 * lengthscale**2)
        gumbel = -torch.empty(v).exponential_().log()
        candidates = iter((logits + gumbel).topk(min(v, 2 * m)).indices.tolist())
        last = None
        for _ in range(m):
            open_neighbors = set()
            if last is not None and random.random() < triad_prob:
                open_neighbors = neighbors[last] - neighbors[v] - {v}
            if open_neighbors:
                target = random.choice(tuple(open_neighbors))
            else:
                target = next(c for c in candidates if c not in neighbors[v])
            neighbors[v].add(target)
            neighbors[target].add(v)
            degree[target] += 1
            edges.append((v, target))
            last = target
    edge_index = order[torch.tensor(edges).T]
    return to_undirected(edge_index, num_nodes=num_nodes)


def sample_affiliation(
    num_nodes: int,
    avg_degree: float,
    degree_shape: float | None,
    memberships: float,
    covariates: torch.Tensor | None,
    lengthscale: float,
) -> torch.Tensor:
    """Sample an undirected graph as the projection of a bipartite graph of nodes and groups: two nodes are linked when they share a group, as authors share papers.

    Each node is in one group plus a Poisson number of groups, with mean `memberships` - 1
    times its degree weight (see _sample_degree_weights), with `memberships` at most
    avg_degree. The groups have avg_degree / memberships + 1 members on average, so the
    average degree is about `avg_degree` when the groups do not overlap, and a node in
    several groups links them, as in a co-authorship graph. A node draws its groups
    without replacement with probabilities proportional to the degree weights of the groups,
    so with a shape a few groups are large, and, with `covariates`
    (num_nodes, num_covariates), to exp(-d^2 / (2 lengthscale^2)), with d the distance between
    its covariates and those of a random node, the center of the group, so the groups are
    homophilous (see _draw_shared_groups and _draw_nearby_groups). A group links each
    member to at most avg_degree random other members, as a dataset thresholds a large
    group, and when the groups still give more than avg_degree * num_nodes / 2 pairs, a
    uniform share of the pairs is kept (see _group_pairs). Duplicate links are merged.
    """
    memberships = min(memberships, avg_degree)
    group_size = avg_degree / memberships + 1
    num_groups = max(1, round(num_nodes * memberships / group_size))
    group_logits = _sample_degree_weights(num_groups, degree_shape).log()
    node_weights = _sample_degree_weights(num_nodes, degree_shape)
    counts = 1 + torch.poisson((memberships - 1) * node_weights).long()
    counts = counts.clamp(max=num_groups)
    if covariates is None:
        members, groups = _draw_shared_groups(group_logits, counts)
    else:
        members, groups = _draw_nearby_groups(
            group_logits, counts, covariates, lengthscale
        )
    order = groups.argsort()
    members, groups = members[order], groups[order]
    sizes = torch.bincount(groups, minlength=num_groups)
    keep_probs = (avg_degree / (sizes - 1).clamp(min=1)).clamp(max=1.0)
    num_pairs = (keep_probs * sizes * (sizes - 1) / 2).sum().item()
    keep_probs = keep_probs * min(1.0, avg_degree * num_nodes / 2 / num_pairs)
    edge_index = _group_pairs(members, groups, sizes, keep_probs)
    return to_undirected(edge_index, num_nodes=num_nodes)


def _draw_shared_groups(
    group_logits: torch.Tensor, counts: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Each node draws its count of distinct groups with probabilities proportional to exp(`group_logits`), the same for all nodes.

    The draws are with replacement, in time linear in their number, and a node that drew a
    group twice draws again, up to MAX_REDRAWS times, which gives the draws without
    replacement, as the groups are many and no group holds most of the probability.
    Return the node and the group of each membership.
    """
    probabilities = group_logits.softmax(dim=0)
    nodes = torch.arange(len(counts)).repeat_interleave(counts)
    groups = torch.multinomial(probabilities, len(nodes), replacement=True)
    for _ in range(MAX_REDRAWS):
        keys = nodes * len(probabilities) + groups
        order = keys.argsort()
        duplicate = torch.zeros(len(keys), dtype=torch.bool)
        duplicate[order[1:]] = keys[order[1:]] == keys[order[:-1]]
        if not duplicate.any():
            return nodes, groups
        groups[duplicate] = torch.multinomial(
            probabilities, int(duplicate.sum()), replacement=True
        )
    return nodes[~duplicate], groups[~duplicate]


def _draw_nearby_groups(
    group_logits: torch.Tensor,
    counts: torch.Tensor,
    covariates: torch.Tensor,
    lengthscale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Each node draws its count of distinct groups with probabilities proportional to exp(`group_logits` - d^2 / (2 `lengthscale`^2)), with d its distance to the center of the group, a random node.

    The logits of a block of DISTANCE_BLOCK nodes are one matrix product, as the squared
    norms of the nodes do not change their draws. Each node draws among its
    CANDIDATE_GROUPS best groups, which hold nearly all of its probability, as the kernel
    falls off fast over so many groups, by the Gumbel-top-k trick: the top of the logits
    plus Gumbel noise is a draw without replacement. Return the node and the group of each
    membership.
    """
    centers = covariates[torch.randint(len(covariates), (len(group_logits),))]
    scale = 1 / (2 * lengthscale**2)
    biases = group_logits - scale * centers.square().sum(dim=1)
    keys = 2 * scale * centers.T
    members, groups = [], []
    for nodes in torch.arange(len(counts)).split(DISTANCE_BLOCK):
        logits = torch.addmm(biases, covariates[nodes], keys)
        num_drawn = int(counts[nodes].max())
        num_candidates = min(len(group_logits), max(CANDIDATE_GROUPS, num_drawn))
        candidate_logits, candidates = logits.topk(num_candidates, dim=1)
        uniform = torch.rand_like(candidate_logits).clamp(min=1e-20)
        drawn = (
            (candidate_logits - (-uniform.log()).log()).topk(num_drawn, dim=1).indices
        )
        kept = torch.arange(num_drawn) < counts[nodes, None]
        members.append(nodes[:, None].expand_as(drawn)[kept])
        groups.append(candidates.gather(1, drawn)[kept])
    return torch.cat(members), torch.cat(groups)


def _group_pairs(
    members: torch.Tensor,
    groups: torch.Tensor,
    sizes: torch.Tensor,
    keep_probs: torch.Tensor,
) -> torch.Tensor:
    """The kept pairs (2, num_pairs) of members of the same group, from the memberships sorted by group.

    The groups of at most SMALL_GROUP members list all their pairs, and each pair is kept
    with the probability of its group. A larger group has too many pairs to list, so it
    draws a Poisson number of random member pairs with the same mean, which are distinct
    but for a few duplicates and self pairs, which are dropped.
    """
    small = sizes[groups] <= SMALL_GROUP
    small_members, small_groups = members[small], groups[small]
    edges = []
    for offset in range(1, min(SMALL_GROUP, int(sizes.max()))):
        same = small_groups[offset:] == small_groups[:-offset]
        pairs = torch.stack(
            [small_members[:-offset][same], small_members[offset:][same]]
        )
        kept = torch.rand(pairs.shape[1]) < keep_probs[small_groups[offset:][same]]
        edges.append(pairs[:, kept])
    starts = sizes.cumsum(dim=0) - sizes
    large = (sizes > SMALL_GROUP).nonzero().flatten()
    expected = keep_probs[large] * sizes[large] * (sizes[large] - 1) / 2
    group = large.repeat_interleave(torch.poisson(expected).long())
    ends = torch.stack(
        [
            starts[group] + (torch.rand(len(group)) * sizes[group]).long()
            for _ in range(2)
        ]
    )
    edges.append(members[ends[:, ends[0] != ends[1]]])
    return torch.cat(edges, dim=1)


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


def reduce_covariates(covariates: torch.Tensor) -> torch.Tensor:
    """The `covariates` (num_nodes, num_covariates) projected on their top MAX_COVARIATE_DIMS principal components when they have more columns.

    The projection keeps most of the variance, so the distances between nodes change little,
    and the topology samplers, whose cost grows with the number of columns, stay fast.
    """
    if covariates.shape[1] <= MAX_COVARIATE_DIMS:
        return covariates
    centered = covariates - covariates.mean(dim=0)
    num_components = min(MAX_COVARIATE_DIMS, len(covariates))
    _, _, components = torch.pca_lowrank(centered, num_components, center=False)
    return centered @ components


def sample_topology(
    num_nodes: int, settings: dict[str, object], covariates: torch.Tensor | None
) -> torch.Tensor:
    """Sample a graph with the given settings. Return its edge index of shape (2, num_edges).

    A DC-SBM has num_nodes / block_size blocks, at least 2, from the node `covariates` if there
    are any. A geometric graph uses the covariates as its points, a grown graph links similar
    nodes and an affiliation graph groups similar nodes. Wide covariates are reduced first (see
    reduce_covariates).
    """
    if covariates is not None:
        covariates = reduce_covariates(covariates)
    if settings["graph_type"] == "dc_sbm":
        blocks = sample_blocks(
            num_nodes,
            max(2, round(num_nodes / settings["block_size"])),
            settings["block_size_concentration"],
            covariates,
        )
        return sample_dc_sbm(
            blocks,
            settings["avg_degree"],
            settings["mixing"],
            settings["block_partner"],
            settings["degree_shape"],
        )
    if settings["graph_type"] == "geometric":
        points = (
            covariates
            if covariates is not None
            else torch.rand(num_nodes, settings["num_dims"])
        )
        return sample_geometric(
            points,
            settings["avg_degree"],
            settings["degree_shape"],
            settings["rewire_prob"],
        )
    if settings["graph_type"] == "affiliation":
        return sample_affiliation(
            num_nodes,
            settings["avg_degree"],
            settings["degree_shape"],
            settings["memberships"],
            covariates,
            settings["lengthscale"],
        )
    return sample_growth(
        num_nodes,
        settings["avg_degree"],
        settings["degree_shape"],
        settings["triad_prob"],
        covariates,
        settings["lengthscale"],
    )


def aggregate_neighbors(
    values: torch.Tensor,
    edge_index: torch.Tensor,
    aggregator_shares: dict[str, float],
    neighbor_weights: torch.Tensor,
    neighbor_share: float,
    neighbor_steps: int,
) -> torch.Tensor:
    """Replace the values of each node by a weighted mix of its values and the aggregated values of its neighbors, with probability `neighbor_share`.

    Each column of `values` (num_nodes, num_columns) gets the mean, the max (amax) or the sum
    over the neighbors, with probabilities `aggregator_shares`. The sum is divided by the
    average degree, so that it has the scale of the mean at a node of average degree. Node i
    with neighbors becomes (1 - neighbor_weights[i]) times its values plus neighbor_weights[i]
    times the aggregated values, and a node without neighbors keeps its values. This is repeated
    a uniform number of rounds in [1, neighbor_steps].
    With probability 1 - `neighbor_share`, all values are returned unchanged.
    """
    if random.random() >= neighbor_share:
        return values
    source, target = edge_index
    shares = torch.tensor(list(aggregator_shares.values()))
    choices = torch.multinomial(shares, values.shape[1], replacement=True)
    has_neighbors = torch.zeros(len(values), dtype=torch.bool)
    has_neighbors[target] = True
    neighbor_weights = neighbor_weights[:, None] * has_neighbors[:, None]
    for _ in range(random.randint(1, neighbor_steps)):
        aggregated = torch.zeros_like(values)
        for index, aggregator in enumerate(aggregator_shares):
            columns = choices == index
            messages = values[:, columns][source]
            if aggregator == "sum":
                messages = messages * len(values) / len(source)
            aggregated[:, columns] = torch.zeros_like(
                values[:, columns]
            ).scatter_reduce(
                0,
                target[:, None].expand_as(messages),
                messages,
                aggregator,
                include_self=False,
            )
        values = (1 - neighbor_weights) * values + neighbor_weights * aggregated
    return values


def sample_neighbor_aggregation(
    edge_index: torch.Tensor, num_nodes: int, settings: dict[str, object]
) -> Callable[[torch.Tensor, bool], torch.Tensor]:
    """The function that aggregates the values of the neighbors of each node in the SCM (see aggregate_neighbors), with the given graph settings.

    The nodes are in `neighbor_weight_groups` random groups, each with its own weight from
    Beta(c, c) with c = `neighbor_weight_concentration`. So one group gives all nodes the
    same weight, many groups give each node its own, and a concentration below 1 favors
    weights near 0 (no aggregation) and near 1 (neighbors only). The variable of the target
    is aggregated with its own share, so the target can stay a function of the node alone
    while the features aggregate, or the reverse.
    """
    concentration = settings["neighbor_weight_concentration"]
    group_weights = torch.distributions.Beta(concentration, concentration).sample(
        (settings["neighbor_weight_groups"],)
    )
    neighbor_weights = group_weights[torch.randint(len(group_weights), (num_nodes,))]

    def aggregate(values: torch.Tensor, is_target: bool) -> torch.Tensor:
        """The aggregated `values` of a variable, the one of the target with `is_target`."""
        return aggregate_neighbors(
            values,
            edge_index,
            settings["aggregator_shares"],
            neighbor_weights,
            settings["target_neighbor_share" if is_target else "neighbor_share"],
            settings["neighbor_steps"],
        )

    return aggregate


def distance_two_negatives(
    edge_index: torch.Tensor, num_nodes: int, positives: torch.Tensor
) -> torch.Tensor:
    """A hard negative pair (2, num_positives) for each positive pair: one of its two nodes, at random, paired with a random node at distance two from it, a neighbor of a neighbor that is not a neighbor.
    A node without such a node gets a random non-neighbor instead. A node adjacent to all
    other nodes is not kept, the other node of the pair is; if both are, the pair gets a
    random node.
    """
    num_positives = positives.shape[1]
    adjacency = torch.sparse_coo_tensor(
        edge_index, torch.ones(edge_index.shape[1]), (num_nodes, num_nodes)
    ).coalesce()
    degrees = torch.bincount(edge_index[0], minlength=num_nodes)
    keep_source = torch.rand(num_positives) < 0.5
    keep_source ^= (
        degrees[torch.where(keep_source, positives[0], positives[1])] >= num_nodes - 1
    )
    kept = torch.where(keep_source, positives[0], positives[1])
    rows = adjacency.index_select(0, kept)
    non_adjacent = rows.to_dense() == 0
    non_adjacent[torch.arange(num_positives), kept] = False
    candidates = (torch.sparse.mm(rows, adjacency).to_dense() > 0) & non_adjacent
    has_candidates = candidates.any(dim=1, keepdim=True)
    weights = torch.where(has_candidates, candidates, non_adjacent).float()
    weights = torch.where(weights.any(dim=1, keepdim=True), weights, 1.0)
    others = torch.multinomial(weights, 1).squeeze(1)
    return torch.where(
        keep_source, torch.stack([kept, others]), torch.stack([others, kept])
    )


def sample_negatives(
    edge_index: torch.Tensor, num_nodes: int, num_negatives: int
) -> torch.Tensor:
    """Exactly `num_negatives` distinct uniform non-edges (2, num_negatives), drawn in up to MAX_REDRAWS rounds.

    Raise ValueError when the graph does not give that many non-edges.
    """
    negatives = torch.empty(2, 0, dtype=torch.long)
    for _ in range(MAX_REDRAWS):
        drawn = negative_sampling(edge_index, num_nodes, num_negatives).long()
        negatives = torch.cat([negatives, drawn], dim=1).unique(dim=1)
        if negatives.shape[1] >= num_negatives:
            return negatives[:, torch.randperm(negatives.shape[1])[:num_negatives]]
    raise ValueError(f"fewer than {num_negatives} non-edges")


def sample_link_pairs(
    edge_index: torch.Tensor,
    num_nodes: int,
    num_held: int,
    num_context: int,
    hard_share: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Hold out `num_held` undirected edges as positive pairs, and sample as many non-edges as negative pairs.

    Return the remaining edges (2, num_remaining) in both directions, the pairs
    (2, 2 * num_held), their labels (2 * num_held,) with 1 for an edge, and the number of
    context pairs, 2 * `num_context`, which come first. The pairs alternate edge and non-edge,
    so the context pairs and the test pairs both have both labels. The negatives are uniform
    non-edges, except a share `hard_share` of them, for random positives, which are at
    distance two from one of the nodes of their positive (see distance_two_negatives).
    Raise ValueError when the graph has no more than `num_held` undirected edges, or not
    enough non-edges.
    """
    source, target = edge_index[:, edge_index[0] < edge_index[1]]
    if len(source) <= num_held:
        raise ValueError(f"no more than {num_held} undirected edges")
    order = torch.randperm(len(source))
    num_hard = round(hard_share * num_held)
    uniform = sample_negatives(edge_index, num_nodes, num_held - num_hard)
    held = order[:num_held]
    positives = torch.stack([source[held], target[held]])
    assignment = torch.randperm(num_held)
    hard_ids, uniform_ids = assignment[:num_hard], assignment[num_hard:]
    negatives = torch.empty_like(positives)
    negatives[:, hard_ids] = distance_two_negatives(
        edge_index, num_nodes, positives[:, hard_ids]
    )
    negatives[:, uniform_ids] = uniform
    kept = order[num_held:]
    pairs = torch.stack([positives, negatives], dim=2).flatten(1)
    labels = torch.tensor([1, 0]).repeat(num_held)
    remaining = to_undirected(
        torch.stack([source[kept], target[kept]]), num_nodes=num_nodes
    )
    return remaining, pairs, labels, 2 * num_context


def link_pair_counts(
    num_edges: int, holdout_share: float, context_share: float, max_pairs: int | None
) -> tuple[int, int]:
    """The number of held-out edges of a link task, `holdout_share` of its `num_edges` undirected edges but at most half of `max_pairs`, if any, and the number of context positives, `context_share` of them (see sample_link_pairs)."""
    num_held = max(2, round(holdout_share * num_edges))
    if max_pairs is not None:
        num_held = min(num_held, max_pairs // 2)
    return num_held, min(max(1, round(context_share * num_held)), num_held - 1)


def perturb_edges(
    edge_index: torch.Tensor,
    true_edge_index: torch.Tensor,
    num_nodes: int,
    rate: float,
) -> torch.Tensor:
    """Remove a share `rate` of the undirected edges of `edge_index`, uniform, and add as many uniform non-edges of `true_edge_index`. Return the edges in both directions.

    The additions are non-edges of the true graph, so that for a link task no held-out edge
    is added back. With no addition, negative_sampling gives a float tensor, cast back.
    """
    source, target = edge_index[:, edge_index[0] < edge_index[1]]
    num_perturbed = round(rate * len(source))
    kept = torch.randperm(len(source))[num_perturbed:]
    added = negative_sampling(true_edge_index, num_nodes, num_perturbed).long()
    perturbed = torch.cat([torch.stack([source[kept], target[kept]]), added], dim=1)
    return to_undirected(perturbed, num_nodes=num_nodes)


def generate_graph(
    node_generator: NodeGenerator,
    graph_config: dict[str, object],
    num_nodes: int | None = None,
    link_counts: tuple[int, int] | None = None,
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
    context share of the pairs is drawn like the train share of the nodes, or the numbers of
    held-out edges and of context positives are given as `link_counts` (see link_pair_counts).
    A link task on a graph with too few edges or non-edges raises ValueError.
    The edge index is perturbed last (see perturb_edges), after the SCM and after the link
    split: the nodes come from the true topology and the pairs are labeled by it, and the
    model sees a noisy view of it.
    The graph settings are sampled from [data.graph].
    The nodes come from `node_generator`. The coupling of the nodes and the topology is one of:

    - "nodes": the nodes are generated first, and the topology depends on their latent values
      (see sample_covariates): the SCM units behind the features, the target and the hidden
      units.
    - "topology": the topology is sampled first, and the values of the nodes aggregate those
      of the neighbors in the SCM (see sample_neighbor_aggregation).
    - "causes": the topology depends on the causes of the SCM, standardized and scaled to a
      total variance of 1 like the covariates of the nodes, and the values of the nodes
      aggregate those of the neighbors.
    - None: the nodes and the topology are independent.
    """
    if num_nodes is None:
        num_nodes = node_generator.sample_num_nodes()
    settings = sample_graph_settings(**graph_config)
    if settings["coupling"] == "causes":
        num_train = round(num_nodes * log_uniform(*node_generator.train_share_range))
        while True:
            scm, causes, scm_settings = node_generator.sample_model(num_nodes)
            covariates = _unit_variance(standardize(causes))
            edge_index = sample_topology(num_nodes, settings, covariates)
            aggregate = sample_neighbor_aggregation(edge_index, num_nodes, settings)
            nodes = node_generator.make_nodes(
                scm, causes, scm_settings, num_train, aggregate
            )
            if nodes is not None:
                break
    elif settings["coupling"] == "topology":
        edge_index = sample_topology(num_nodes, settings, None)
        aggregate = sample_neighbor_aggregation(edge_index, num_nodes, settings)
        nodes = node_generator.generate(aggregate, num_nodes)
    else:
        nodes = node_generator.generate(num_nodes=num_nodes)
        covariates = None
        if settings["coupling"] == "nodes":
            sources = nodes[2]
            covariates = sample_covariates(sources, settings["covariate_shares"])
        edge_index = sample_topology(num_nodes, settings, covariates)
    x, y, _, num_train, node_settings = nodes
    pairs = None
    true_edge_index = edge_index
    if settings["link"]:
        if link_counts is None:
            link_counts = link_pair_counts(
                int((edge_index[0] < edge_index[1]).sum()),
                settings["link_holdout"],
                log_uniform(*node_generator.train_share_range),
                settings["max_link_pairs"],
            )
        edge_index, pairs, y, num_train = sample_link_pairs(
            edge_index, num_nodes, *link_counts, settings["hard_share"]
        )
    edge_index = perturb_edges(
        edge_index, true_edge_index, num_nodes, settings["edge_noise"]
    )
    return (
        x,
        y,
        edge_index,
        pairs,
        num_train,
        {"nodes": node_settings, "graph": settings},
    )


def sample_step_settings(
    nodes_config: dict[str, object], seed: int
) -> dict[str, object]:
    """The settings shared by all graphs of one training step, drawn from `seed`, so that the step batches its graphs: the number of nodes, log-uniform in [min_nodes, max_nodes], and the number of features, uniform in [min_features, max_features] of `nodes_config`, as for one graph (see NodeGenerator)."""
    rng = random.Random(seed)
    low, high = nodes_config["min_nodes"], nodes_config["max_nodes"]
    return {
        "num_nodes": round(math.exp(rng.uniform(math.log(low), math.log(high)))),
        "num_features": rng.randint(
            nodes_config["min_features"], nodes_config["max_features"]
        ),
    }


def sample_batch_settings(
    nodes_config: dict[str, object],
    graph_config: dict[str, object],
    step_settings: dict[str, object],
    seed: int,
) -> dict[str, object]:
    """The settings shared by the graphs of one micro-batch of a step with `step_settings` (see sample_step_settings), drawn from `seed`, with the step settings.

    The train share is log-uniform in train_share_range of `nodes_config`, the average
    degree is log-uniform in avg_degree_range of `graph_config`, and the task is "links"
    with link_prob of `graph_config`, else "regression" with regression_prob, else
    "classification". A link micro-batch holds out a log-uniform link_holdout share of the
    edges of a graph with the step's number of nodes and the average degree, at most half
    of max_link_pairs, and its train share of them are context positives (see
    link_pair_counts); the numbers are in "link_counts". As the graphs of the micro-batch
    all have the average degree, each has about that share of its edges held out.
    """
    rng = random.Random(seed)

    def log_uniform(low: float, high: float) -> float:
        return math.exp(rng.uniform(math.log(low), math.log(high)))

    train_share = log_uniform(*nodes_config["train_share_range"])
    avg_degree = log_uniform(*graph_config["avg_degree_range"])
    if rng.random() < graph_config["link_prob"]:
        task = "links"
    elif rng.random() < nodes_config["regression_prob"]:
        task = "regression"
    else:
        task = "classification"
    link_counts = None
    if task == "links":
        link_counts = link_pair_counts(
            round(step_settings["num_nodes"] * avg_degree / 2),
            log_uniform(*graph_config["link_holdout_range"]),
            train_share,
            graph_config["max_link_pairs"],
        )
    return step_settings | {
        "train_share": train_share,
        "avg_degree": avg_degree,
        "task": task,
        "link_counts": link_counts,
    }


def generate_step_graph(
    node_generator: NodeGenerator,
    graph_config: dict[str, object],
    settings: dict[str, object],
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    int,
    dict[str, object],
]:
    """Generate one graph with the `settings` of its micro-batch (see sample_batch_settings): its number of nodes and features, train share, average degree, task and link counts.

    The graph is drawn with FEATURE_MARGIN more features than the step's number, since
    constant features are dropped (see NodeGenerator.make_nodes), and its shuffled
    features are cut to that number. Raise ValueError when it still has fewer.
    """
    num_features = settings["num_features"]
    generator = copy.copy(node_generator)
    generator.min_features = generator.max_features = num_features + FEATURE_MARGIN
    generator.train_share_range = [settings["train_share"]] * 2
    generator.regression_prob = float(settings["task"] == "regression")
    graph_config = graph_config | {
        "link_prob": float(settings["task"] == "links"),
        "avg_degree_range": [settings["avg_degree"]] * 2,
    }
    x, *rest = generate_graph(
        generator, graph_config, settings["num_nodes"], settings["link_counts"]
    )
    if x.shape[1] < num_features:
        raise ValueError(f"{x.shape[1]} features, fewer than {num_features}")
    return (x[:, :num_features], *rest)


if __name__ == "__main__":
    data_config = load_data_config()
    x, y, edge_index, pairs, num_train, settings = generate_graph(
        NodeGenerator.from_config(data_config), data_config["graph"]
    )
    print(x.shape, y.shape, edge_index.shape, pairs, num_train, settings["graph"])
