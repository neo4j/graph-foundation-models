import math
import random
from collections.abc import Callable

import numpy as np
import torch

from priors.dag import num_roots, sample_dag, sample_dag_settings
from priors.utils import log_uniform, sample_tnlu


class GaussianNoise(torch.nn.Module):
    """Add zero-mean Gaussian noise with one std per unit."""

    # Possibly remove - redundant?

    def __init__(self, std: torch.Tensor):
        super().__init__()
        self.register_buffer("std", std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + torch.randn_like(x) * self.std


UNIT_TYPES = ("mlp", "tree", "product")


def random_trees(
    x: torch.Tensor, weight: torch.Tensor, num_trees: int, depth: int
) -> torch.Tensor:
    """The values of random tree ensembles on the inputs `x`, one ensemble per row of `weight`, of shape (num_rows, len(weight)).

    Each tree is oblivious: all splits at one depth use the same input and threshold. Unit j
    splits on input i with probability proportional to |weight[j, i]|, so it splits only on its
    inputs with nonzero weights (on any input if it has none). A threshold is the value of a
    random row. The leaf values are N(0, 1), and the sum over the trees is divided by
    sqrt(num_trees), so the values have unit variance.
    """
    num_units = len(weight)
    split_inputs = torch.multinomial(
        weight.abs() + 1e-12, num_trees * depth, replacement=True
    )
    split_inputs = split_inputs.view(num_units, num_trees, depth)
    thresholds = x[torch.randint(len(x), split_inputs.shape), split_inputs]
    leaves = ((x[:, split_inputs] > thresholds) * 2 ** torch.arange(depth)).sum(dim=-1)
    leaf_values = torch.randn(num_units, num_trees, 2**depth)
    values = leaf_values[
        torch.arange(num_units)[:, None], torch.arange(num_trees), leaves
    ]
    return values.sum(dim=-1) / math.sqrt(num_trees)


class Variable(torch.nn.Module):
    """A variable of the SCM: a vector of units, computed from the concatenated values of its
    parents.

    The units share one weight matrix: row j has the weights of the inputs of unit j.
    Unit j is one of the UNIT_TYPES:

    - mlp: activation(w_j x + b_j + noise).
    - tree: trees(x) + noise, with `random_trees` on its inputs and no activation.
    - product: its mlp value times the value of another random unit of the variable, its partner.

    The variable also has a neighbor linear map without bias. It is used only when the rows are the
    nodes of a graph, so that a row also depends on the rows of its neighbors.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        activation: torch.nn.Module,
        noise_std: torch.Tensor,
        unit_types: torch.Tensor,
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
        self.register_buffer("is_tree", unit_types == UNIT_TYPES.index("tree"))
        self.register_buffer("is_product", unit_types == UNIT_TYPES.index("product"))
        self.register_buffer(
            "partners", torch.randint(out_dim, (int(self.is_product.sum()),))
        )

    def forward(
        self,
        x: torch.Tensor,
        aggregate: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """The values of the units, of shape (num_rows, out_dim). See SCM.forward for `aggregate`."""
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


def convert_to_classes(
    values: torch.Tensor, num_classes: int, mode: str, softmax_scale: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """The class of each row from the units `values` (num_rows, width), and the center of its class.

    The class centers are vectors of the same width: the values of `num_classes` random rows. In
    mode "nearest", the class of a row is the index of its nearest class center, so the classes
    are cells around the centers. In mode "softmax", the standardized values times
    `softmax_scale` are the logits of the classes (width = num_classes), and the class is drawn
    from their softmax, with the Gumbel-max trick. A larger scale gives less random classes.
    The classes are labelled 0, 1, ..., without empty classes.
    """
    class_centers = values[torch.randperm(len(values))[:num_classes]]
    if mode == "nearest":
        classes = torch.cdist(values, class_centers).argmin(dim=1)
    else:
        logits = (values - values.mean(dim=0)) / values.std(dim=0).clamp(min=1e-6)
        gumbel = torch.distributions.Gumbel(0.0, 1.0).sample(logits.shape)
        classes = (softmax_scale * logits + gumbel).argmax(dim=1)
    return classes.unique(return_inverse=True)[1], class_centers[classes]


class SCM(torch.nn.Module):
    """A SCM is a DAG of variables (see sample_dag), in topological order with the roots first.

    Each root holds its own columns of the causes. Each other variable is a Variable that reads the
    values of its parents. With a layered DAG without skip edges, the SCM is an MLP.

    Each of the `converters` turns units at ['start', 'start' + 'width') of one variable into the
    classes of the target or the categories of a categorical feature, inside the SCM.
    With `write_back`, these units are then replaced by the center of the class of each row, so that the children of the variable,
    and the features and the target that come from them, depend on the class.
    """

    def __init__(
        self,
        root_dims: list[int],
        variables: list[Variable],
        parents: list[list[int]],
        converters: list[dict[str, object]],
    ):
        super().__init__()
        self.root_dims = root_dims
        self.variables = torch.nn.ModuleList(variables)
        self.parents = parents
        self.converters = converters

    def forward(
        self,
        causes: torch.Tensor,
        aggregate: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """The values of the units of all variables that are not roots, side by side, and the
        classes of each converter.

        `causes` has shape (num_rows, sum(root_dims)). `self.parents` has the parents of each
        variable in `self.variables`, as indices over all variables, roots included.

        With `aggregate`, the rows are the nodes of a graph. It maps values of shape
        (num_rows, num_columns) to the aggregated values of the neighbors of each row, of the
        same shape. Each variable then adds its neighbor linear map of the aggregated input,
        before the noise and the activation.
        """
        values = list(causes.split(self.root_dims, dim=1))
        classes = [None] * len(self.converters)
        for i, (variable, parents) in enumerate(
            zip(self.variables, self.parents, strict=True)
        ):
            value = variable(torch.cat([values[j] for j in parents], dim=1), aggregate)
            for k, converter in enumerate(self.converters):
                if converter["variable"] == i:
                    units = slice(
                        converter["start"], converter["start"] + converter["width"]
                    )
                    classes[k], class_centers = convert_to_classes(
                        value[:, units],
                        converter["num_classes"],
                        converter["mode"],
                        converter["softmax_scale"],
                    )
                    if converter["write_back"]:
                        value[:, units] = class_centers
            values.append(value)
        return torch.cat(values[len(self.root_dims) :], dim=1), classes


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
    """Drop edges between units of the SCM by setting their weights to zero.

    With `block_wise`, each weight matrix keeps only blocks on its diagonal. Otherwise, each
    weight is dropped with `dropout_prob`, except in the variables that read only roots, so that all
    causes are used. The kept weights are divided by sqrt(keep probability), so the std of the
    variable values stays about the same.

    Example masks of a 6x6 weight matrix, where x is a kept weight and . a dropped weight::

        block_wise, 3 blocks     not block_wise, dropout_prob = 0.5
        x x . . . .              x . x x . .
        x x . . . .              . . x . x x
        . . x x . .              x x . . . x
        . . x x . .              . x x . x .
        . . . . x x              x . . x . .
        . . . . x x              . x . x x x
    """
    for variable, parents in zip(scm.variables, scm.parents, strict=True):
        reads_only_roots = max(parents) < len(scm.root_dims)
        for linear in (variable.linear, variable.neighbor_linear):
            if block_wise:
                mask = _block_mask(linear.weight.shape)
                keep_prob = mask.mean().item()
            else:
                keep_prob = 1.0 if reads_only_roots else 1 - dropout_prob
                mask = torch.bernoulli(torch.full_like(linear.weight, keep_prob))
            linear.weight *= mask / math.sqrt(keep_prob)


def _sample_variable_dims(
    parents: list[list[int]],
    num_features: int,
    num_causes_tnlu: list[float],
    variable_dim_tnlu: list[float],
    shared_dim: bool,
) -> list[int]:
    """The number of units of each variable of a DAG with the roots first.

    The roots have TNLU numbers of causes, and the other variables TNLU numbers of units. With
    `shared_dim`, all variables that are not roots have the same number of units.
    """
    num_non_roots = len(parents) - num_roots(parents)
    root_dims = sample_tnlu(*num_causes_tnlu, size=num_roots(parents)).round()
    non_root_dims = sample_tnlu(
        *variable_dim_tnlu, size=1 if shared_dim else num_non_roots
    )
    non_root_dims = non_root_dims.round().repeat(num_non_roots if shared_dim else 1)
    min_units = 2 * num_features
    if non_root_dims.sum() < min_units:
        # Scale up the number of units to at least 2 * num_features. harmless redundancy?
        non_root_dims = np.ceil(non_root_dims * min_units / non_root_dims.sum())
    return root_dims.astype(int).tolist() + non_root_dims.astype(int).tolist()


def _sample_converter(
    num_non_roots: int,
    num_classes: int,
    converter_modes: list[str],
    write_back_prob: float,
    softmax_scale_range: list[float],
) -> dict[str, object]:
    """Sample the settings of a converter on a uniform random variable that is not a root.

    The mode is uniform over `converter_modes`. A softmax converter reads num_classes units, and
    a nearest converter a uniform number of units in [1, num_classes]. The softmax scale is
    log-uniform in `softmax_scale_range`. The converter writes back with `write_back_prob`.
    `variable` counts only the variables that are not roots.
    """
    mode = random.choice(converter_modes)
    return {
        "variable": random.randrange(num_non_roots),
        "width": num_classes if mode == "softmax" else random.randint(1, num_classes),
        "num_classes": num_classes,
        "mode": mode,
        "softmax_scale": log_uniform(*softmax_scale_range),
        "write_back": random.random() < write_back_prob,
    }


def sample_scm_settings(
    num_features: int,
    num_classes: int | None,
    feature_categories: list[int],
    dag: dict[str, object],
    num_causes_tnlu: list[float],
    variable_dim_tnlu: list[float],
    shared_dim_prob: float,
    noise_std_tnlu: list[float],
    init_std_tnlu: list[float],
    cause_modes: list[str],
    activations: list[str],
    block_wise_prob: float,
    max_dropout_prob: float,
    dropout_beta_range: list[float],
    unit_type_table_probs: dict[str, float],
    num_trees_range: list[int],
    tree_depth_range: list[int],
    target_converter_prob: float,
    feature_converter_prob: float,
    converter_modes: list[str],
    write_back_prob: float,
    softmax_scale_range: list[float],
) -> dict[str, object]:
    """Sample the settings of one SCM, from the [data.scm] settings of the config.

    The DAG is sampled from the `dag` settings in [data.scm.dag]. The settings have
    the parents and the number of units of each variable (see _sample_variable_dims), and the number
    of causes over all roots.
    Each unit type other than mlp is in the SCM with its probability in `unit_type_table_probs`.
    The shares of the unit types in the SCM are from a flat Dirichlet. The number of trees is
    log-uniform in `num_trees_range`, and the tree depth is uniform in `tree_depth_range`.

    For classification (`num_classes` is not None), the target comes from a converter with
    `target_converter_prob`, and otherwise from a cut of one unit after the SCM.
    Categorical feature j, with feature_categories[j] categories, comes from a converter with
    `feature_converter_prob`, and otherwise from a cut of one feature unit after the SCM.
    The variable of each converter gets `width` more units for it.
    """
    dag_settings = sample_dag_settings(**dag)
    parents = sample_dag(dag_settings)
    while num_roots(parents) == len(parents):
        parents = sample_dag(dag_settings)
    variable_dims = _sample_variable_dims(
        parents,
        num_features,
        num_causes_tnlu,
        variable_dim_tnlu,
        random.random() < shared_dim_prob,
    )
    num_non_roots = len(variable_dims) - num_roots(parents)
    converter_args = (converter_modes, write_back_prob, softmax_scale_range)
    converters = []
    # target converter first, if any, and then the feature converters.
    if num_classes is not None and random.random() < target_converter_prob:
        converters.append(
            _sample_converter(num_non_roots, num_classes, *converter_args)
            | {"target": True}
        )
    for j, num_categories in enumerate(feature_categories):
        if random.random() < feature_converter_prob:
            converters.append(
                _sample_converter(num_non_roots, num_categories, *converter_args)
                | {"target": False, "feature": j}
            )
    converter_dims = [0] * num_non_roots
    for converter in converters:
        # `start` is the first unit of the converter in its variable, and `first_unit` among the units of all variables that are not roots.
        converter["start"] = converter_dims[converter["variable"]]
        converter_dims[converter["variable"]] += converter["width"]
    for i, width in enumerate(converter_dims):
        variable_dims[num_roots(parents) + i] += width
    non_root_dims = variable_dims[num_roots(parents) :]
    for converter in converters:
        converter["first_unit"] = (
            sum(non_root_dims[: converter["variable"]]) + converter["start"]
        )
    unit_types = ["mlp"] + [
        name for name, prob in unit_type_table_probs.items() if random.random() < prob
    ]
    shares = torch.zeros(len(UNIT_TYPES))
    shares[[UNIT_TYPES.index(name) for name in unit_types]] = (
        torch.distributions.Dirichlet(torch.ones(len(unit_types))).sample()
    )
    return {
        "dag": dag_settings,
        "parents": parents,
        "variable_dims": variable_dims,
        "num_causes": sum(variable_dims[: num_roots(parents)]),
        "converters": converters,
        "cause_modes": random.choice(cause_modes),
        "cause_stats": random.random() < 0.5,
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
        "unit_type_shares": shares,
        "num_trees": round(log_uniform(*num_trees_range)),
        "tree_depth": random.randint(*tree_depth_range),
    }


def sample_scm(settings: dict[str, object]) -> SCM:
    """Sample an SCM with the given settings: its noise std and type per unit, its weights and which edges it drops."""
    parents, variable_dims = settings["parents"], settings["variable_dims"]
    root_dims, non_root_dims = (
        variable_dims[: num_roots(parents)],
        variable_dims[num_roots(parents) :],
    )
    num_units = sum(non_root_dims)
    if settings["shared_noise"]:
        noise_std = torch.full((num_units,), settings["noise_std"])
    else:
        noise_std = torch.randn(num_units).abs() * settings["noise_std"]
    unit_types = torch.multinomial(
        settings["unit_type_shares"],
        num_units,
        replacement=True,
    )
    variables = [
        Variable(
            in_dim=sum(variable_dims[parent] for parent in variable_parents),
            out_dim=out_dim,
            activation=settings["activation"](),
            noise_std=variable_noise_std,
            unit_types=variable_unit_types,
            num_trees=settings["num_trees"],
            tree_depth=settings["tree_depth"],
        )
        for variable_parents, out_dim, variable_noise_std, variable_unit_types in zip(
            parents[len(root_dims) :],
            non_root_dims,
            noise_std.split(non_root_dims),
            unit_types.split(non_root_dims),
            strict=True,
        )
    ]
    scm = SCM(root_dims, variables, parents[len(root_dims) :], settings["converters"])
    _sample_weights(scm, std=settings["init_std"])
    _sparsify(
        scm, block_wise=settings["block_wise"], dropout_prob=settings["dropout_prob"]
    )
    return scm


def sample_feature_and_target_units(
    candidates: torch.Tensor, num_features: int
) -> tuple[torch.Tensor, int]:
    """Pick distinct units among `candidates` for the features x_1, ..., x_k and the target y.

    The last candidate is never a feature. Each of these is true with probability 0.5: the
    features and the target are one contiguous run of candidates (in_clique), the target is the
    last candidate (y_is_effect), and the features keep the unit order (sort_features).
    """
    num_candidates = len(candidates) - 1
    if random.random() < 0.5:
        start = random.randint(0, num_candidates - num_features - 1)
        order = start + torch.randperm(num_features + 1)
    else:
        order = torch.randperm(num_candidates)
    feature_units = order[1 : num_features + 1]
    target_unit = num_candidates if random.random() < 0.5 else order[0].item()
    if random.random() < 0.5:
        feature_units = feature_units.sort().values
    return candidates[feature_units], candidates[target_unit].item()


def sample_feature_units(candidates: torch.Tensor, num_features: int) -> torch.Tensor:
    """Pick distinct units among `candidates` for the features x_1, ..., x_k.

    Each of these is true with probability 0.5: the features are one contiguous run of the
    candidates, and they keep the unit order.
    """
    if random.random() < 0.5:
        start = random.randint(0, len(candidates) - num_features)
        feature_units = candidates[start + torch.randperm(num_features)]
    else:
        feature_units = candidates[torch.randperm(len(candidates))[:num_features]]
    if random.random() < 0.5:
        feature_units = feature_units.sort().values
    return feature_units
