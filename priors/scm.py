import math
import random
from collections.abc import Callable

import torch
from scipy.stats import truncnorm


NUM_CAUSES_TNLU = (1, 12, 1)
NUM_HIDDEN_LAYERS_TNLU = (1, 6, 2)
HIDDEN_DIM_TNLU = (5, 130, 4)
NOISE_STD_TNLU = (0.0001, 0.3, 0.0)
INIT_STD_TNLU = (0.01, 10.0, 0.0)
CAUSE_MODES = ("normal", "uniform", "mixed")
ACTIVATIONS = (torch.nn.Tanh, torch.nn.LeakyReLU, torch.nn.ELU, torch.nn.Identity)
MAX_DROPOUT_PROB = 0.9
DROPOUT_BETA_RANGE = (0.1, 5.0)

class GaussianNoise(torch.nn.Module):
    """Add zero-mean Gaussian noise with one std per node."""
    # Possibly remove - redundant?

    def __init__(self, std: torch.Tensor):
        super().__init__()
        self.register_buffer("std", std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + torch.randn_like(x) * self.std


class MLP(torch.nn.Module):
    """Multi-layer perceptron with Gaussian noise added after each linear layer.

    Each layer also has a neighbor linear map without bias. It is used only when the rows are
    the nodes of a graph, so that a row also depends on the rows of its neighbors.
    """

    def __init__(self, 
        in_dim: int,
        hidden_dim: int,
        num_hidden_layers: int,
        activation: torch.nn.Module,
        noise_std: torch.Tensor,
    ):
        super().__init__()
        self.in_dim = in_dim
        # bias is torch default, not sampled
        self.layers = torch.nn.ModuleList([
            #tabicl drops the first layer when sampling features for rows, so raw "causes" are never there.
            torch.nn.Sequential(torch.nn.Linear(in_dim, hidden_dim), GaussianNoise(noise_std[0]), activation),
            *[torch.nn.Sequential(torch.nn.Linear(hidden_dim, hidden_dim), GaussianNoise(noise_std[i]), activation) for i in range(1, num_hidden_layers)],
        ])
        self.neighbor_linears = torch.nn.ModuleList([
            torch.nn.Linear(in_dim, hidden_dim, bias=False),
            *[torch.nn.Linear(hidden_dim, hidden_dim, bias=False) for _ in range(1, num_hidden_layers)],
        ])

    def forward(
        self,
        x: torch.Tensor,
        aggregate: Callable[[torch.Tensor], torch.Tensor] | None = None,
        neighbor_strength: float = 0.0,
    ) -> torch.Tensor:
        """The values of all nodes: the outputs of all layers, side by side.

        With a positive `neighbor_strength`, the rows are the nodes of a graph, and `aggregate`
        maps values of shape (num_rows, num_columns) to the aggregated values of the neighbors
        of each row, of the same shape. Each layer then adds `neighbor_strength` times its
        neighbor linear map of the aggregated input, before the noise and the activation.
        """
        outputs = []
        for (linear, noise, activation), neighbor_linear in zip(self.layers, self.neighbor_linears, strict=True):
            hidden = linear(x)
            if neighbor_strength > 0:
                hidden = hidden + neighbor_strength * neighbor_linear(aggregate(x))
            x = activation(noise(hidden))
            outputs.append(x)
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


def _sample_weights(mlp: MLP, std: float) -> None:
    """Sample the weights of each linear layer from N(0, std^2). Keep the default biases."""
    for module in mlp.modules():
        if isinstance(module, torch.nn.Linear):
            torch.nn.init.normal_(module.weight, std=std)


def _block_mask(shape: torch.Size) -> torch.Tensor:
    """A mask that keeps a random number of equal blocks on the diagonal of a matrix."""
    n_blocks = random.randint(1, math.ceil(math.sqrt(min(shape))))
    rows, columns = shape[0] // n_blocks, shape[1] // n_blocks
    mask = torch.zeros(shape)
    for block in range(n_blocks):
        mask[block * rows : (block + 1) * rows, block * columns : (block + 1) * columns] = 1
    return mask


@torch.no_grad()
def _sparsify(mlp: MLP, block_wise: bool, dropout_prob: float) -> None:
    """Drop edges of the MLP by setting their weights to zero.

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
    linears = [module for module in mlp.modules() if isinstance(module, torch.nn.Linear)]
    for i, linear in enumerate(linears):
        if block_wise:
            mask = _block_mask(linear.weight.shape)
            keep_prob = mask.mean().item()
        else:
            keep_prob = 1 - dropout_prob if i > 0 else 1.0
            mask = torch.bernoulli(torch.full_like(linear.weight, keep_prob))
        linear.weight *= mask / math.sqrt(keep_prob)


def sample_scm_settings(num_features: int) -> dict[str, object]:
    """Sample the settings of one SCM from the prior constants.

    The MLP has at least 2 * num_features nodes to pick the features and the target from.
    (why 2x redundancy? follow TabICL/PFNv1)
    """
    num_hidden_layers = round(sample_tnlu(*NUM_HIDDEN_LAYERS_TNLU))
    hidden_dim = round(sample_tnlu(*HIDDEN_DIM_TNLU))
    return {
        "num_causes": round(sample_tnlu(*NUM_CAUSES_TNLU)),
        "cause_modes": random.choice(CAUSE_MODES),
        "cause_stats": random.random() < 0.5,
        "num_hidden_layers": num_hidden_layers,
        "hidden_dim": max(hidden_dim, math.ceil(2 * num_features / num_hidden_layers)),
        "activation": random.choice(ACTIVATIONS),
        "noise_std": sample_tnlu(*NOISE_STD_TNLU),
        # Share Noise mean for nodes, True/False
        "shared_noise": random.random() < 0.5,
        "init_std": sample_tnlu(*INIT_STD_TNLU),
        "block_wise": random.random() < 0.5,
        "dropout_prob": MAX_DROPOUT_PROB
        * random.betavariate(random.uniform(*DROPOUT_BETA_RANGE), random.uniform(*DROPOUT_BETA_RANGE)),
    }


def sample_mlp(settings: dict[str, object]) -> MLP:
    """Sample an MLP with the given settings: its noise std per node, its weights and which edges it drops."""
    shape = (settings["num_hidden_layers"], settings["hidden_dim"])
    if settings["shared_noise"]:
        noise_std = torch.full(shape, settings["noise_std"])
    else:
        noise_std = torch.randn(shape).abs() * settings["noise_std"]
    mlp = MLP(
        in_dim=settings["num_causes"],
        hidden_dim=settings["hidden_dim"],
        num_hidden_layers=settings["num_hidden_layers"],
        activation=settings["activation"](),
        noise_std=noise_std,
    )
    _sample_weights(mlp, std=settings["init_std"])
    _sparsify(mlp, block_wise=settings["block_wise"], dropout_prob=settings["dropout_prob"])
    return mlp


def sample_feature_and_target_nodes(num_nodes: int, num_features: int) -> tuple[torch.Tensor, int]:
    """Pick distinct nodes of the MLP for the features x_1, ..., x_k and the target y.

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

