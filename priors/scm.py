import itertools
import math
import random
from collections.abc import Callable

import numpy as np
import torch

from priors.dag import num_roots, sample_dag, sample_dag_settings
from priors.utils import log_uniform, log_uniform_int, sample_tnlu, standardize


UNIT_TYPES = ("mlp", "tree", "product", "linear", "quadratic", "gp", "discretize", "em")
PARENT_COMBINES = {
    "sum": torch.sum,
    "product": torch.prod,
    "max": torch.amax,
    "logsumexp": torch.logsumexp,
}
MAX_QUADRATIC_INPUTS = 20
NUM_GP_FREQUENCIES = 256
ACTIVATIONS = {
    "sin": torch.sin,
    "abs": torch.abs,
    "square": torch.square,
    "step": lambda x: (x > 0).float(),
    "rbf": lambda x: torch.exp(-x.square()),
}


def make_activation(name: str) -> Callable[[torch.Tensor], torch.Tensor]:
    """The activation `name`: one of ACTIVATIONS, or a torch.nn module such as LeakyReLU."""
    return ACTIVATIONS[name] if name in ACTIVATIONS else getattr(torch.nn, name)()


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


def random_quadratic(x: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
    """The linear `values` (num_rows, num_units) of the units plus a random quadratic term of the
    inputs `x`, of the same shape. For unit j and row r::

        values[r, j] + sum over i, k of A[j, i, k] * x[r, i] * x[r, k]

    The term reads at most MAX_QUADRATIC_INPUTS random inputs. The coefficients A are
    N(0, 1 / m^2) with m inputs, so the term has about unit variance for standardized inputs.
    """
    x = x[:, torch.randperm(x.shape[1])[:MAX_QUADRATIC_INPUTS]]
    m = x.shape[1]
    coefficients = torch.randn(values.shape[1], m, m) / m
    return values + ((x @ coefficients) * x).sum(dim=-1).T


def random_gp(x: torch.Tensor, num_units: int, lengthscale: float) -> torch.Tensor:
    """`num_units` random functions of the inputs `x` from a Gaussian process with a RBF kernel, of shape (num_rows, num_units).

    The functions are sums of NUM_GP_FREQUENCIES random Fourier features. The kernel lengthscale
    is `lengthscale` times sqrt(num_inputs), so it is relative to the distance between rows with
    standardized inputs. A small lengthscale gives rough functions, a large one almost linear
    functions. The values have unit variance.
    """
    frequencies = torch.randn(x.shape[1], NUM_GP_FREQUENCIES)
    frequencies /= lengthscale * math.sqrt(x.shape[1])
    phases = 2 * math.pi * torch.rand(NUM_GP_FREQUENCIES)
    weights = torch.randn(NUM_GP_FREQUENCIES, num_units) * math.sqrt(
        2 / NUM_GP_FREQUENCIES
    )
    return torch.cos(x @ frequencies + phases) @ weights


def nearest_center_values(
    x: torch.Tensor, values: torch.Tensor, num_centers: int
) -> torch.Tensor:
    """The `values` (num_rows, num_units) of each row's nearest center, of the same shape.

    The centers are `num_centers` random rows. So the units are piecewise constant over the cells
    around the centers in the input space `x`.
    """
    centers = torch.randperm(len(x))[:num_centers]
    return values[centers][torch.cdist(x, x[centers]).argmin(dim=1)]


def soft_center_values(
    x: torch.Tensor, num_units: int, num_centers: int
) -> torch.Tensor:
    """The mean of random N(0, 1) values at `num_centers` random centers, weighted by the soft
    assignment of each row to the centers, of shape (num_rows, num_units).

    The assignment is the posterior of a Gaussian mixture, as in the E step of the EM
    algorithm. Each center has its own width, relative to the mean squared distance of the rows
    to their nearest center in the input space `x`. So the units are smooth bumps around the
    centers, as in a radial basis function network.
    """
    centers = torch.randperm(len(x))[:num_centers]
    widths = torch.exp(torch.randn(len(centers)) * random.random())
    squared_distances = torch.cdist(x, x[centers]).square()
    cell_size = squared_distances.amin(dim=1).mean().clamp(min=1e-6)
    logits = -squared_distances / (2 * widths**2 * cell_size)
    return torch.softmax(logits, dim=1) @ torch.randn(len(centers), num_units)


class Variable(torch.nn.Module):
    """A variable of the SCM: a vector of units, computed from the values of its parents.

    The units share one weight matrix: row j has the weights of the inputs of unit j, and
    h_j = w_j x + b_j is its linear value. Unit j is one of the UNIT_TYPES:

    - mlp: activation(h_j + noise), with Gaussian noise of std `noise_std[j]`.
    - linear: h_j + noise.
    - tree: trees(x) + noise, with `random_trees` on its inputs.
    - product: its mlp value times the value of another random unit of the variable, its partner.
    - quadratic: h_j plus a random quadratic term of the inputs (see `random_quadratic`) + noise.
    - gp: a random function from a Gaussian process (see `random_gp`) + noise.
    - discretize: h_j at the nearest of random centers (see `nearest_center_values`) + noise.
    - em: random values at random centers, weighted by a soft assignment (see
      `soft_center_values`) + noise.

    The quadratic, gp, discretize and em units read standardized inputs.

    With `combine` "concat", x is the concatenation of the values of all parents. Otherwise,
    the units are computed from each parent alone, with the weights of its inputs, and then
    combined over the parents with one of PARENT_COMBINES.

    The variable also has a neighbor linear map without bias. It is used only when the rows are the
    nodes of a graph, so that a row also depends on the rows of its neighbors.
    """

    def __init__(
        self,
        parent_dims: list[int],
        out_dim: int,
        activation: Callable[[torch.Tensor], torch.Tensor],
        noise_std: torch.Tensor,
        unit_types: torch.Tensor,
        combine: str,
        num_trees: int,
        tree_depth: int,
        num_centers: int,
        gp_lengthscale: float,
    ):
        super().__init__()
        self.linear = torch.nn.Linear(sum(parent_dims), out_dim)
        self.neighbor_linear = torch.nn.Linear(sum(parent_dims), out_dim, bias=False)
        self.register_buffer("noise_std", noise_std)
        self.activation = activation
        self.parent_dims = parent_dims
        self.combine = combine
        self.num_trees = num_trees
        self.tree_depth = tree_depth
        self.num_centers = num_centers
        self.gp_lengthscale = gp_lengthscale
        self.register_buffer("unit_types", unit_types)
        self.register_buffer(
            "partners", torch.randint(out_dim, (int(self.is_type("product").sum()),))
        )

    def is_type(self, name: str) -> torch.Tensor:
        """Whether each unit is of the unit type `name`."""
        return self.unit_types == UNIT_TYPES.index(name)

    def forward(
        self,
        x: torch.Tensor,
        aggregate: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """The values of the units, of shape (num_rows, out_dim). See SCM.forward for `aggregate`."""
        neighbor_x = None if aggregate is None else aggregate(x)
        weight, neighbor_weight = self.linear.weight, self.neighbor_linear.weight
        if self.combine == "concat":
            return self._unit_values(x, neighbor_x, weight, neighbor_weight)
        dims = self.parent_dims
        neighbor_xs = (
            [None] * len(dims) if neighbor_x is None else neighbor_x.split(dims, dim=1)
        )
        values = [
            self._unit_values(*parent)
            for parent in zip(
                x.split(dims, dim=1),
                neighbor_xs,
                weight.split(dims, dim=1),
                neighbor_weight.split(dims, dim=1),
                strict=True,
            )
        ]
        return PARENT_COMBINES[self.combine](torch.stack(values), dim=0)

    def _unit_values(
        self,
        x: torch.Tensor,
        neighbor_x: torch.Tensor | None,
        weight: torch.Tensor,
        neighbor_weight: torch.Tensor,
    ) -> torch.Tensor:
        """The values of the units computed from the inputs `x` with their `weight` columns."""
        hidden = torch.nn.functional.linear(x, weight, self.linear.bias)
        is_tree = self.is_type("tree")
        hidden[:, is_tree] = random_trees(
            x, weight[is_tree], self.num_trees, self.tree_depth
        )
        standardized = standardize(x)
        functions = {
            "quadratic": lambda h: random_quadratic(standardized, h),
            "gp": lambda h: random_gp(standardized, h.shape[1], self.gp_lengthscale),
            "discretize": lambda h: nearest_center_values(
                standardized, h, self.num_centers
            ),
            "em": lambda h: soft_center_values(
                standardized, h.shape[1], self.num_centers
            ),
        }
        for name, function in functions.items():
            is_type = self.is_type(name)
            if is_type.any():
                hidden[:, is_type] = function(hidden[:, is_type])
        if neighbor_x is not None:
            hidden = hidden + torch.nn.functional.linear(neighbor_x, neighbor_weight)
        hidden = hidden + torch.randn_like(hidden) * self.noise_std
        is_activated = self.is_type("mlp") | self.is_type("product")
        values = torch.where(is_activated, self.activation(hidden), hidden)
        values[:, self.is_type("product")] *= values[:, self.partners]
        return values


def convert_to_groups(
    values: torch.Tensor, shares: torch.Tensor, mode: str, softmax_scale: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """The group of each row from the units `values` (num_rows, width), and the center of its group.

    In mode "threshold" (width 1), the groups are the bands between thresholds at the quantiles
    of the cumulative `shares`, so group k has about shares[k] of the rows and the groups are
    ordered. The center of a band is its median. In the other modes, the group centers are the
    values of len(`shares`) random rows. In mode "nearest", the group of a row is the index of
    its nearest group center, so the groups are cells around the centers. In mode "softmax",
    the standardized values times `softmax_scale` plus the log `shares` are the logits of the
    groups (width = number of groups), and the group is drawn from their softmax, with the
    Gumbel-max trick. A larger scale gives less random groups.
    """
    if mode == "threshold":
        cumulative = shares.cumsum(dim=0)
        thresholds = values.flatten().quantile(cumulative[:-1])
        groups = (values > thresholds).sum(dim=1)
        centers = values.flatten().quantile(cumulative - shares / 2)[:, None]
        return groups, centers[groups]
    centers = values[torch.randperm(len(values))[: len(shares)]]
    if mode == "nearest":
        groups = torch.cdist(values, centers).argmin(dim=1)
    else:
        logits = (values - values.mean(dim=0)) / values.std(dim=0).clamp(min=1e-6)
        gumbel = torch.distributions.Gumbel(0.0, 1.0).sample(logits.shape)
        groups = (softmax_scale * logits + shares.log() + gumbel).argmax(dim=1)
    return groups, centers[groups]


class SCM(torch.nn.Module):
    """A SCM is a DAG of variables (see sample_dag), in topological order with the roots first.

    Each root holds its own columns of the causes. Each other variable is a Variable that reads the
    values of its parents. With a layered DAG without skip edges, the SCM is an MLP.

    Each of the `converters` reads the units at ['start', 'start' + 'width') of one variable,
    `variable` over all variables, roots first. On a root, the units are causes. In mode
    "regression", it outputs the value of its one unit as the target. In the other modes,
    it turns the units into groups (see convert_to_groups), and the groups into the classes of
    the target or the categories of a categorical feature, inside the SCM. With `write_back`,
    these units are then replaced by the center of the group of each row, so that the children
    of the variable, and the features and the target that come from them, depend on the group.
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

    def variable_dims(self) -> list[int]:
        """The number of units of each variable, roots first."""
        return self.root_dims + [v.linear.out_features for v in self.variables]

    def converter_slices(self) -> list[torch.Tensor]:
        """The units of each converter, as indices over the units of all variables, roots first."""
        offsets = [0, *itertools.accumulate(self.variable_dims())]
        return [
            offsets[c["variable"]] + c["start"] + torch.arange(c["width"])
            for c in self.converters
        ]

    def converter_units(self) -> torch.Tensor:
        """Whether each unit of all variables, roots first, is a unit of a converter."""
        is_converter = torch.zeros(sum(self.variable_dims()), dtype=torch.bool)
        is_converter[torch.cat(self.converter_slices())] = True
        return is_converter

    def _convert(
        self, converter: dict[str, object], value: torch.Tensor
    ) -> torch.Tensor:
        """The output of `converter` on the units `value` (num_rows, units of its variable): the
        target values, or the classes of the groups. With write-back, the group centers replace
        the units of the converter in `value`, in place.
        """
        units = slice(converter["start"], converter["start"] + converter["width"])
        if converter["mode"] == "regression":
            return value[:, converter["start"]]
        groups, centers = convert_to_groups(
            value[:, units],
            converter["shares"],
            converter["mode"],
            converter["softmax_scale"],
        )
        if converter["write_back"]:
            value[:, units] = centers
        return converter["classes"][groups]

    def forward(
        self,
        causes: torch.Tensor,
        aggregate: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """The values of the units of all variables, roots first, side by side, and the output
        of each converter: the target values, the classes or the categories of each row.

        `causes` has shape (num_rows, sum(root_dims)). `self.parents` has the parents of each
        variable in `self.variables`, as indices over all variables, roots included.

        With `aggregate`, the rows are the nodes of a graph. It maps values of shape
        (num_rows, num_columns) to the aggregated values of the neighbors of each row, of the
        same shape. Each variable then adds its neighbor linear map of the aggregated input,
        before the noise and the activation.
        """
        num_roots = len(self.root_dims)
        values = list(causes.clone().split(self.root_dims, dim=1))
        outputs = [None] * len(self.converters)
        for k, converter in enumerate(self.converters):
            if converter["variable"] < num_roots:
                outputs[k] = self._convert(converter, values[converter["variable"]])
        for i, (variable, parents) in enumerate(
            zip(self.variables, self.parents, strict=True)
        ):
            value = variable(torch.cat([values[j] for j in parents], dim=1), aggregate)
            for k, converter in enumerate(self.converters):
                if converter["variable"] == num_roots + i:
                    outputs[k] = self._convert(converter, value)
            values.append(value)
        return torch.cat(values, dim=1), outputs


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
    num_roots: int,
    num_non_roots: int,
    root_prob: float,
    groups: tuple[torch.Tensor, torch.Tensor] | None,
    mode: str,
    write_back_prob: float,
    softmax_scale_range: list[float],
) -> dict[str, object]:
    """Sample the settings of a converter on a uniform random variable: with `root_prob` a
    root, and otherwise a variable that is not a root.

    A regression converter (`groups` is None) reads one unit. Otherwise, `groups` has the shares
    of the groups and the class of each group (see sample_class_groups). A threshold converter
    reads one unit, a softmax converter one unit per group, and a nearest converter a uniform
    number of units in [1, number of groups]. The softmax scale is log-uniform in
    `softmax_scale_range`. The converter writes back with `write_back_prob`. `variable` counts
    all variables, roots first.
    """
    if random.random() < root_prob:
        variable = random.randrange(num_roots)
    else:
        variable = num_roots + random.randrange(num_non_roots)
    if mode == "regression":
        return {"variable": variable, "width": 1, "mode": mode}
    shares, classes = groups
    num_groups = len(shares)
    return {
        "variable": variable,
        "width": {"threshold": 1, "softmax": num_groups}.get(
            mode, random.randint(1, num_groups)
        ),
        "shares": shares,
        "classes": classes,
        "mode": mode,
        "softmax_scale": log_uniform(*softmax_scale_range),
        "write_back": random.random() < write_back_prob,
    }


def sample_scm_settings(
    num_features: int,
    target_groups: tuple[torch.Tensor, torch.Tensor] | None,
    feature_groups: list[tuple[torch.Tensor, torch.Tensor]],
    dag: dict[str, object],
    num_causes_tnlu: list[float],
    variable_dim_tnlu: list[float],
    shared_dim_prob: float,
    noise_std_tnlu: list[float],
    shared_noise_prob: float,
    init_std_tnlu: list[float],
    cause_modes: list[str],
    cause_types: list[str],
    cause_stats_prob: float,
    anchor_rows_prob: float,
    num_anchor_rows_range: list[int],
    anchor_noise_range: list[float],
    activations: list[str],
    block_wise_prob: float,
    max_dropout_prob: float,
    dropout_beta_range: list[float],
    unit_type_table_probs: dict[str, float],
    num_trees_range: list[int],
    tree_depth_range: list[int],
    one_type_variable_prob: float,
    num_centers_range: list[int],
    gp_lengthscale_range: list[float],
    combine_parents_prob: float,
    parent_combines: list[str],
    target_modes: list[str],
    category_modes: list[str],
    root_converter_prob: float,
    write_back_prob: float,
    softmax_scale_range: list[float],
) -> dict[str, object]:
    """Sample the settings of one SCM, from the [data.scm] settings of the config.

    The DAG is sampled from the `dag` settings in [data.scm.dag] (see sample_dag). The settings have
    the parents and the number of units of each variable (see _sample_variable_dims), and the number
    of causes over all roots.
    Each unit type other than mlp is in the SCM with its probability in `unit_type_table_probs`.
    The shares of the unit types in the SCM are from a Dirichlet. Each variable that is not
    a root has units of one type only with `one_type_variable_prob`, and otherwise a mix of types.
    The number of trees is log-uniform in `num_trees_range`, the tree depth is uniform in
    `tree_depth_range`, the number of centers of the discretize and em units is log-uniform in
    `num_centers_range`, and the gp lengthscale is log-uniform in `gp_lengthscale_range`.
    Each variable combines its parents with a uniform choice of `parent_combines` with
    `combine_parents_prob`, and otherwise concatenates them (see Variable).
    The activation is a uniform choice of `activations` (see make_activation).

    The cause mode is a uniform choice of `cause_modes`: all causes are normal, all are uniform,
    or, in mode "mixed", each cause has a type from `cause_types` with shares from a Dirichlet
    (see sample_causes). With `anchor_rows_prob`, the rows of the causes are noisy copies of a
    log-uniform number of anchor rows in `num_anchor_rows_range`, with a log-uniform noise in
    `anchor_noise_range`.

    The target comes from a converter on a random variable, a root with `root_converter_prob`
    (see _sample_converter): for regression (`target_groups` is None) the value of one unit,
    and for classification the classes from a uniform choice of `target_modes` (see
    convert_to_groups). Categorical feature j, with the groups feature_groups[j], comes from a
    converter with a uniform choice of `category_modes` in the same way. The variable of each
    converter gets `width` more units for it. A class on a root that writes back is a cause of
    all variables after it. The causes have their own means and stds with `cause_stats_prob`, and all units
    have the same noise std with `shared_noise_prob`.
    """
    dags = sample_dag_settings(**dag)
    parents = sample_dag(dags)
    while num_roots(parents) == len(parents):
        parents = sample_dag(dags)
    variable_dims = _sample_variable_dims(
        parents,
        num_features,
        num_causes_tnlu,
        variable_dim_tnlu,
        random.random() < shared_dim_prob,
    )
    num_non_roots = len(variable_dims) - num_roots(parents)
    converter_args = (
        num_roots(parents),
        num_non_roots,
        root_converter_prob,
    )
    converter_kwargs = (write_back_prob, softmax_scale_range)
    converters = []
    # target converter first, and then the feature converters.
    mode = "regression" if target_groups is None else random.choice(target_modes)
    converters.append(
        _sample_converter(*converter_args, target_groups, mode, *converter_kwargs)
        | {"target": True}
    )
    for j, groups in enumerate(feature_groups):
        mode = random.choice(category_modes)
        converters.append(
            _sample_converter(*converter_args, groups, mode, *converter_kwargs)
            | {"target": False, "feature": j}
        )
    converter_dims = [0] * len(variable_dims)
    for converter in converters:
        converter["start"] = converter_dims[converter["variable"]]
        converter_dims[converter["variable"]] += converter["width"]
    for i, width in enumerate(converter_dims):
        variable_dims[i] += width
    non_root_dims = variable_dims[num_roots(parents) :]
    unit_types = ["mlp"] + [
        name for name, prob in unit_type_table_probs.items() if random.random() < prob
    ]
    shares = torch.zeros(len(UNIT_TYPES))
    shares[[UNIT_TYPES.index(name) for name in unit_types]] = (
        torch.distributions.Dirichlet(torch.ones(len(unit_types))).sample()
    )
    num_causes = sum(variable_dims[: num_roots(parents)])
    cause_mode = random.choice(cause_modes)
    if cause_mode == "mixed":
        cause_shares = torch.distributions.Dirichlet(
            torch.ones(len(cause_types))
        ).sample()
        cause_types = [
            cause_types[i]
            for i in torch.multinomial(cause_shares, num_causes, replacement=True)
        ]
    else:
        cause_types = [cause_mode] * num_causes
    return {
        "dags": dags,
        "parents": parents,
        "variable_dims": variable_dims,
        "num_causes": num_causes,
        "converters": converters,
        "cause_modes": cause_mode,
        "cause_types": cause_types,
        "cause_stats": random.random() < cause_stats_prob,
        "num_anchor_rows": log_uniform_int(*num_anchor_rows_range)
        if random.random() < anchor_rows_prob
        else 0,
        "anchor_noise": log_uniform(*anchor_noise_range),
        "activation": random.choice(activations),
        "noise_std": sample_tnlu(*noise_std_tnlu),
        "shared_noise": random.random() < shared_noise_prob,
        "init_std": sample_tnlu(*init_std_tnlu),
        "block_wise": random.random() < block_wise_prob,
        "dropout_prob": max_dropout_prob
        * random.betavariate(
            random.uniform(*dropout_beta_range), random.uniform(*dropout_beta_range)
        ),
        "unit_type_shares": shares,
        "num_trees": round(log_uniform(*num_trees_range)),
        "tree_depth": random.randint(*tree_depth_range),
        "one_type": [random.random() < one_type_variable_prob for _ in non_root_dims],
        "combines": [
            random.choice(parent_combines)
            if random.random() < combine_parents_prob
            else "concat"
            for _ in non_root_dims
        ],
        "num_centers": log_uniform_int(*num_centers_range),
        "gp_lengthscale": log_uniform(*gp_lengthscale_range),
    }


def sample_scm(settings: dict[str, object]) -> SCM:
    """Sample an SCM with the given settings: its noise std and type per unit, its weights and which edges it drops.

    A variable with units of one type only takes the type of its first unit.
    """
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
    for variable_unit_types, one_type in zip(
        unit_types.split(non_root_dims), settings["one_type"], strict=True
    ):
        if one_type:
            variable_unit_types.fill_(variable_unit_types[0])
    variables = [
        Variable(
            parent_dims=[variable_dims[parent] for parent in variable_parents],
            out_dim=out_dim,
            activation=make_activation(settings["activation"]),
            noise_std=variable_noise_std,
            unit_types=variable_unit_types,
            combine=combine,
            num_trees=settings["num_trees"],
            tree_depth=settings["tree_depth"],
            num_centers=settings["num_centers"],
            gp_lengthscale=settings["gp_lengthscale"],
        )
        for variable_parents, out_dim, variable_noise_std, variable_unit_types, combine in zip(
            parents[len(root_dims) :],
            non_root_dims,
            noise_std.split(non_root_dims),
            unit_types.split(non_root_dims),
            settings["combines"],
            strict=True,
        )
    ]
    scm = SCM(root_dims, variables, parents[len(root_dims) :], settings["converters"])
    _sample_weights(scm, std=settings["init_std"])
    _sparsify(
        scm, block_wise=settings["block_wise"], dropout_prob=settings["dropout_prob"]
    )
    return scm


def pick_parent_units(
    feature_units: torch.Tensor, scm: SCM, allowed: torch.Tensor, share: float
) -> torch.Tensor:
    """Replace a `share` of the `feature_units` by units of the parent variables of other
    features, so that features have observed inputs.

    Each replaced feature takes a uniform random unit, among the `allowed` units (a mask over
    all units), of a uniform random parent variable of the variable of a uniform random kept
    feature. The feature stays if that variable is a root, or if the parent has no allowed unit.
    """
    dims = scm.variable_dims()
    offsets = [0, *itertools.accumulate(dims)]
    variable_of = torch.repeat_interleave(torch.arange(len(dims)), torch.tensor(dims))
    num_roots = len(scm.root_dims)
    replaced = torch.rand(len(feature_units)) < share
    kept = feature_units[~replaced]
    if len(kept) == 0:
        return feature_units
    feature_units = feature_units.clone()
    for i in replaced.nonzero().flatten().tolist():
        variable = variable_of[kept[random.randrange(len(kept))]].item()
        if variable < num_roots:
            continue
        parent = random.choice(scm.parents[variable - num_roots])
        units = torch.arange(offsets[parent], offsets[parent + 1])
        units = units[allowed[units]]
        if len(units) > 0:
            feature_units[i] = units[random.randrange(len(units))]
    return feature_units


def sample_feature_units(
    candidates: torch.Tensor,
    num_features: int,
    contiguous_prob: float,
    sorted_prob: float,
) -> torch.Tensor:
    """Pick distinct units among `candidates` for the features x_1, ..., x_k.

    The features are one contiguous run of the candidates with `contiguous_prob`, and keep the
    unit order with `sorted_prob`.
    """
    if random.random() < contiguous_prob:
        start = random.randint(0, len(candidates) - num_features)
        feature_units = candidates[start + torch.randperm(num_features)]
    else:
        feature_units = candidates[torch.randperm(len(candidates))[:num_features]]
    if random.random() < sorted_prob:
        feature_units = feature_units.sort().values
    return feature_units
