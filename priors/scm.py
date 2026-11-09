import math
import random
from collections.abc import Callable

import torch
from scipy.stats import truncnorm


class GaussianNoise(torch.nn.Module):
    """Add zero-mean Gaussian noise with one std per node."""

    # Possibly remove - redundant?

    def __init__(self, std: torch.Tensor):
        super().__init__()
        self.register_buffer("std", std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + torch.randn_like(x) * self.std


NODE_TYPES = ("mlp", "tree", "product")


def random_trees(
    x: torch.Tensor, weight: torch.Tensor, num_trees: int, depth: int
) -> torch.Tensor:
    """The values of random tree ensembles on the inputs `x`, one ensemble per row of `weight`, of shape (num_rows, len(weight)).

    Each tree is oblivious: all splits at one depth use the same input and threshold. Node j splits
    on input i with probability proportional to |weight[j, i]|, so it splits only on its parents
    (on any input if it has none). A threshold is the value of a random row. The leaf values are
    N(0, 1), and the sum over the trees is divided by sqrt(num_trees), so the values have unit variance.
    """
    num_nodes = len(weight)
    split_inputs = torch.multinomial(
        weight.abs() + 1e-12, num_trees * depth, replacement=True
    )
    split_inputs = split_inputs.view(num_nodes, num_trees, depth)
    thresholds = x[torch.randint(len(x), split_inputs.shape), split_inputs]
    leaves = ((x[:, split_inputs] > thresholds) * 2 ** torch.arange(depth)).sum(dim=-1)
    leaf_values = torch.randn(num_nodes, num_trees, 2**depth)
    values = leaf_values[
        torch.arange(num_nodes)[:, None], torch.arange(num_trees), leaves
    ]
    return values.sum(dim=-1) / math.sqrt(num_trees)


class Layer(torch.nn.Module):
    """A layer of SCM nodes. Each node computes its value from its parents among the inputs.

    The nodes share one weight matrix: row j has the weights of the parents of node j.
    Node j is one of the NODE_TYPES:

    - mlp: activation(w_j x + b_j + noise).
    - tree: trees(x) + noise, with `random_trees` on its parents and no activation.
    - product: its mlp value times the value of another random node of the layer, its partner.

    The layer also has a neighbor linear map without bias. It is used only when the rows are the
    nodes of a graph, so that a row also depends on the rows of its neighbors.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        activation: torch.nn.Module,
        noise_std: torch.Tensor,
        node_types: torch.Tensor,
        num_trees: int,
        tree_depth: int,
    ):
        super().__init__()
        # bias is torch default, not sampled
        self.linear = torch.nn.Linear(in_dim, out_dim)
        self.neighbor_linear = torch.nn.Linear(in_dim, out_dim, bias=False)
        self.noise = GaussianNoise(noise_std)
        self.activation = activation
        self.num_trees = num_trees
        self.tree_depth = tree_depth
        self.register_buffer("is_tree", node_types == NODE_TYPES.index("tree"))
        self.register_buffer("is_product", node_types == NODE_TYPES.index("product"))
        self.register_buffer(
            "partners", torch.randint(out_dim, (int(self.is_product.sum()),))
        )

    def forward(
        self,
        x: torch.Tensor,
        aggregate: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """The values of the nodes, of shape (num_rows, out_dim). See SCM.forward for `aggregate`."""
        hidden = self.linear(x)
        hidden[:, self.is_tree] = random_trees(
            x, self.linear.weight[self.is_tree], self.num_trees, self.tree_depth
        )
        if aggregate is not None:
            hidden = hidden + self.neighbor_linear(aggregate(x))
        hidden = self.noise(hidden)
        values = torch.where(self.is_tree, hidden, self.activation(hidden))
        values[:, self.is_product] *= values[:, self.partners]
        return values


class SCM(torch.nn.Module):
    """A SCM is layers of nodes (see Layer).

    The first layer reads the causes. With `skip_edges`, each later layer reads the causes and the
    nodes of all earlier layers. Otherwise, it reads only the nodes of the layer before it.
    """

    def __init__(self, layers: list[Layer], skip_edges: bool):
        super().__init__()
        self.layers = torch.nn.ModuleList(layers)
        self.skip_edges = skip_edges

    def forward(
        self,
        causes: torch.Tensor,
        aggregate: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """The values of all nodes: the outputs of all layers, side by side.

        With `aggregate`, the rows are the nodes of a graph. It maps values of shape
        (num_rows, num_columns) to the aggregated values of the neighbors of each row, of the
        same shape. Each layer then adds its neighbor linear map of the aggregated input,
        before the noise and the activation.
        """
        x, outputs = causes, []
        for layer in self.layers:
            outputs.append(layer(x, aggregate))
            x = torch.cat([x, outputs[-1]], dim=1) if self.skip_edges else outputs[-1]
        return torch.cat(outputs, dim=1)


def _log_uniform_mean_std(
    min_mean: float, max_mean: float, min_std: float = 0.01, max_std: float = 1.0
) -> tuple[float, float]:
    """Sample a mean and a std from log-uniform distributions. The std is relative to the mean."""
    mean = math.exp(random.uniform(math.log(min_mean), math.log(max_mean)))
    std = mean * math.exp(random.uniform(math.log(min_std), math.log(max_std)))
    return mean, std


def trunc_norm_log_uniform(min_mean: float, max_mean: float):
    """A TNLU distribution: a normal truncated at 0, with a log-uniform mean and std."""
    mean, std = _log_uniform_mean_std(min_mean, max_mean)
    return truncnorm(-mean / std, math.inf, loc=mean, scale=std)


def sample_tnlu(min_mean: float, max_mean: float, lower_bound: float) -> float:
    """Sample a value from TNLU(min_mean, max_mean), shifted by `lower_bound`."""
    return lower_bound + trunc_norm_log_uniform(min_mean, max_mean).rvs()


def _sample_weights(scm: SCM, std: float) -> None:
    """Sample the weights of each linear layer from N(0, std^2). Keep the default biases."""
    for module in scm.modules():
        if isinstance(module, torch.nn.Linear):
            torch.nn.init.normal_(module.weight, std=std)


def _block_mask(shape: torch.Size) -> torch.Tensor:
    """A mask that keeps a random number of equal blocks on the diagonal of a matrix."""
    n_blocks = random.randint(1, math.ceil(math.sqrt(min(shape))))
    rows, columns = shape[0] // n_blocks, shape[1] // n_blocks
    mask = torch.zeros(shape)
    for block in range(n_blocks):
        mask[
            block * rows : (block + 1) * rows, block * columns : (block + 1) * columns
        ] = 1
    return mask


@torch.no_grad()
def _sparsify(scm: SCM, block_wise: bool, dropout_prob: float) -> None:
    """Drop edges of the SCM by setting their weights to zero.

    With `block_wise`, each weight matrix keeps only blocks on its diagonal. Otherwise, each
    weight is dropped with `dropout_prob`, except in the first layer. The kept weights are
    divided by sqrt(keep probability), so the std of the layer outputs stays about the same.

    Example masks of a 6x6 weight matrix, where x is a kept weight and . a dropped weight::

        block_wise, 3 blocks     not block_wise, dropout_prob = 0.5
        x x . . . .              x . x x . .
        x x . . . .              . . x . x x
        . . x x . .              x x . . . x
        . . x x . .              . x x . x .
        . . . . x x              x . . x . .
        . . . . x x              . x . x x x
    """
    linears = [
        module for module in scm.modules() if isinstance(module, torch.nn.Linear)
    ]
    for i, linear in enumerate(linears):
        if block_wise:
            mask = _block_mask(linear.weight.shape)
            keep_prob = mask.mean().item()
        else:
            keep_prob = 1 - dropout_prob if i > 0 else 1.0
            mask = torch.bernoulli(torch.full_like(linear.weight, keep_prob))
        linear.weight *= mask / math.sqrt(keep_prob)


def sample_scm_settings(
    num_features: int,
    num_causes_tnlu: list[float],
    num_hidden_layers_tnlu: list[float],
    hidden_dim_tnlu: list[float],
    noise_std_tnlu: list[float],
    init_std_tnlu: list[float],
    cause_modes: list[str],
    activations: list[str],
    block_wise_prob: float,
    max_dropout_prob: float,
    dropout_beta_range: list[float],
    skip_edges_prob: float,
    node_type_table_probs: dict[str, float],
    num_trees_range: list[int],
    tree_depth_range: list[int],
) -> dict[str, object]:
    """Sample the settings of one SCM, from the [data.scm] settings of the config.

    The SCM has at least 2 * num_features nodes to pick the features and the target from.
    (why 2x redundancy? follow TabICL/PFNv1)
    Each node type other than mlp is in the SCM with its probability in `node_type_table_probs`.
    The shares of the node types in the SCM are from a flat Dirichlet. The number of trees is
    log-uniform in `num_trees_range`, and the tree depth is uniform in `tree_depth_range`.
    """
    num_hidden_layers = round(sample_tnlu(*num_hidden_layers_tnlu))
    hidden_dim = round(sample_tnlu(*hidden_dim_tnlu))
    node_types = ["mlp"] + [
        name for name, prob in node_type_table_probs.items() if random.random() < prob
    ]
    shares = torch.distributions.Dirichlet(torch.ones(len(node_types))).sample()
    return {
        "num_causes": round(sample_tnlu(*num_causes_tnlu)),
        "cause_modes": random.choice(cause_modes),
        "cause_stats": random.random() < 0.5,
        "num_hidden_layers": num_hidden_layers,
        "hidden_dim": max(hidden_dim, math.ceil(2 * num_features / num_hidden_layers)),
        "activation": getattr(torch.nn, random.choice(activations)),
        "noise_std": sample_tnlu(*noise_std_tnlu),
        # Share Noise mean for nodes, True/False
        "shared_noise": random.random() < 0.5,
        "init_std": sample_tnlu(*init_std_tnlu),
        "block_wise": random.random() < block_wise_prob,
        "dropout_prob": max_dropout_prob
        * random.betavariate(
            random.uniform(*dropout_beta_range), random.uniform(*dropout_beta_range)
        ),
        "skip_edges": random.random() < skip_edges_prob,
        "node_type_shares": dict.fromkeys(NODE_TYPES, 0.0)
        | dict(zip(node_types, shares.tolist(), strict=True)),
        "num_trees": round(math.exp(random.uniform(*map(math.log, num_trees_range)))),
        "tree_depth": random.randint(*tree_depth_range),
    }


def sample_scm(settings: dict[str, object]) -> SCM:
    """Sample an SCM with the given settings: its noise std and type per node, its weights and which edges it drops."""
    hidden_dim = settings["hidden_dim"]
    shape = (settings["num_hidden_layers"], hidden_dim)
    if settings["shared_noise"]:
        noise_std = torch.full(shape, settings["noise_std"])
    else:
        noise_std = torch.randn(shape).abs() * settings["noise_std"]
    node_types = torch.multinomial(
        torch.tensor(list(settings["node_type_shares"].values())),
        shape[0] * shape[1],
        replacement=True,
    ).view(shape)
    layers, in_dim = [], settings["num_causes"]
    for i in range(shape[0]):
        layers.append(
            Layer(
                in_dim=in_dim,
                out_dim=hidden_dim,
                activation=settings["activation"](),
                noise_std=noise_std[i],
                node_types=node_types[i],
                num_trees=settings["num_trees"],
                tree_depth=settings["tree_depth"],
            )
        )
        in_dim = in_dim + hidden_dim if settings["skip_edges"] else hidden_dim
    scm = SCM(layers, settings["skip_edges"])
    _sample_weights(scm, std=settings["init_std"])
    _sparsify(
        scm, block_wise=settings["block_wise"], dropout_prob=settings["dropout_prob"]
    )
    return scm


def sample_feature_and_target_nodes(
    num_nodes: int, num_features: int
) -> tuple[torch.Tensor, int]:
    """Pick distinct nodes of the SCM for the features x_1, ..., x_k and the target y.

    The last node is never a feature. Each of these is true with probability 0.5: the features
    and the target are one contiguous run of nodes (in_clique), the target is the last node
    (y_is_effect), and the features keep the node order (sort_features).
    """
    num_candidates = num_nodes - 1
    if random.random() < 0.5:
        start = random.randint(0, num_candidates - num_features - 1)
        order = start + torch.randperm(num_features + 1)
    else:
        order = torch.randperm(num_candidates)
    feature_nodes = order[1 : num_features + 1]
    target_node = num_nodes - 1 if random.random() < 0.5 else order[0].item()
    if random.random() < 0.5:
        feature_nodes = feature_nodes.sort().values
    return feature_nodes, target_node
