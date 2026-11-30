import math
import random
import tomllib
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch

from priors.scm import (
    SCM,
    pick_parent_units,
    sample_feature_units,
    sample_scm,
    sample_scm_settings,
)
from priors.utils import log_uniform, sample_class_groups, standardize


BASE_CONFIG_PATH = Path(__file__).parents[1] / "configs" / "base.toml"
Sources = dict[str, tuple[torch.Tensor, torch.Tensor]]
CATEGORY_EMBED_DIM = 2


def load_data_config(path: Path = BASE_CONFIG_PATH) -> dict[str, dict[str, object]]:
    """The [data] section of a TOML config, with its [data.nodes], [data.scm] and [data.graph] settings."""
    with open(path, "rb") as f:
        return tomllib.load(f)["data"]


class NodeGenerator:
    """Generates the node features and targets of a graph from a random SCM.

    It samples an SCM and the causes of each node, runs the SCM, and turns its units into
    features and a target with post-processing. Invalid results are rejected and
    sampled again.
    """

    def __init__(
        self,
        min_nodes: int,
        max_nodes: int,
        min_features: int,
        max_features: int,
        max_classes: int,
        regression_prob: float,
        train_share_range: list[float],
        root_features_prob: float,
        parent_features_prob: float,
        contiguous_features_prob: float,
        sorted_features_prob: float,
        duplicate_features_prob: float,
        two_classes_prob: float,
        transform_features_prob: float,
        feature_transforms: list[str],
        missing_values_prob: float,
        max_missing_rate: float,
        label_noise_prob: float,
        max_label_noise: float,
        categorical_features_prob: float,
        categorical_share_concentration: float,
        num_categories_gamma: list[float],
        category_ordered_prob: float,
        category_covariate_prob: float,
        class_concentration_range: list[float],
        merge_groups_prob: float,
        scm_config: dict[str, object],
    ):
        self.min_nodes = min_nodes
        self.max_nodes = max_nodes
        self.min_features = min_features
        self.max_features = max_features
        self.max_classes = max_classes
        self.regression_prob = regression_prob
        self.train_share_range = train_share_range
        self.root_features_prob = root_features_prob
        self.parent_features_prob = parent_features_prob
        self.contiguous_features_prob = contiguous_features_prob
        self.sorted_features_prob = sorted_features_prob
        self.duplicate_features_prob = duplicate_features_prob
        self.two_classes_prob = two_classes_prob
        self.transform_features_prob = transform_features_prob
        self.feature_transforms = feature_transforms
        self.missing_values_prob = missing_values_prob
        self.max_missing_rate = max_missing_rate
        self.label_noise_prob = label_noise_prob
        self.max_label_noise = max_label_noise
        self.categorical_features_prob = categorical_features_prob
        self.categorical_share_concentration = categorical_share_concentration
        self.num_categories_gamma = num_categories_gamma
        self.category_ordered_prob = category_ordered_prob
        self.category_covariate_prob = category_covariate_prob
        self.class_concentration_range = class_concentration_range
        self.merge_groups_prob = merge_groups_prob
        self.scm_config = scm_config

    @classmethod
    def from_config(cls, data_config: dict[str, dict[str, object]]) -> "NodeGenerator":
        """A node generator with the [data.nodes] and [data.scm] settings of a config."""
        return cls(**data_config["nodes"], scm_config=data_config["scm"])

    def sample_num_nodes(self) -> int:
        """A number of nodes, log-uniform in [min_nodes, max_nodes]."""
        return round(
            math.exp(random.uniform(math.log(self.min_nodes), math.log(self.max_nodes)))
        )

    def generate(
        self,
        aggregate: Callable[[torch.Tensor, bool], torch.Tensor] | None = None,
        num_nodes: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, Sources, int, dict[str, object]]:
        """Generate the nodes of one graph from one new SCM: features (num_nodes, num_features), targets (num_nodes,),
        latent sources (see _latent_sources), num_train and the settings of the SCM.

        The first `num_train` nodes are the train nodes, and the others are the test nodes.
        Without `num_nodes`, the number of nodes is sampled with `sample_num_nodes`. The train
        share is log-uniform in `train_share_range`. A new SCM is sampled (see sample_model)
        until it gives valid nodes (see make_nodes). With `aggregate`, the values of the SCM
        aggregate over the edges of the graph (see SCM.forward).
        """
        if num_nodes is None:
            num_nodes = self.sample_num_nodes()
        num_train = round(num_nodes * log_uniform(*self.train_share_range))
        while True:
            nodes = self.make_nodes(*self.sample_model(num_nodes), num_train, aggregate)
            if nodes is not None:
                return nodes

    @torch.no_grad()
    def sample_model(
        self, num_nodes: int
    ) -> tuple[SCM, torch.Tensor, dict[str, object]]:
        """Sample one SCM, its causes (num_nodes, num_causes) and its settings (see sample_scm_settings).

        The number of features is uniform in [min_features, max_features], and is in the
        settings as "num_features". The target is a regression target with `regression_prob`,
        and classes otherwise. For classification, the number of classes (2 with
        `two_classes_prob`) and the groups that form them are sampled first, and the target
        converter of the SCM gives the classes (see convert_to_groups): thresholds on one unit,
        the nearest of random centers, or a softmax of several units. The categorical features
        (see _sample_feature_categories) and their groups are also sampled first, and each comes
        from a converter in the same way.
        """
        num_features = random.randint(self.min_features, self.max_features)
        group_args = (self.class_concentration_range, self.merge_groups_prob)
        target_groups = (
            None
            if random.random() < self.regression_prob
            else sample_class_groups(
                _sample_num_classes(self.max_classes, num_nodes, self.two_classes_prob),
                *group_args,
            )
        )
        feature_groups = [
            sample_class_groups(
                num_categories,
                *group_args,
                ordered=random.random() < self.category_ordered_prob,
            )
            for num_categories in _sample_feature_categories(
                num_features,
                num_nodes,
                self.categorical_features_prob,
                self.categorical_share_concentration,
                self.num_categories_gamma,
            )
        ]
        settings = sample_scm_settings(
            num_features, target_groups, feature_groups, **self.scm_config
        )
        scm = sample_scm(settings)
        causes = sample_causes(
            num_nodes,
            settings["cause_types"],
            settings["cause_stats"],
            settings["num_anchor_nodes"],
            settings["anchor_noise"],
        )
        return scm, causes, settings | {"num_features": num_features}

    @torch.no_grad()
    def make_nodes(
        self,
        scm: SCM,
        causes: torch.Tensor,
        settings: dict[str, object],
        num_train: int,
        aggregate: Callable[[torch.Tensor, bool], torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, Sources, int, dict[str, object]] | None:
        """The nodes of the `scm` on the `causes` (see sample_model): features (num_nodes, num_features), targets (num_nodes,),
        latent sources, num_train and the `settings`, or None if the nodes are not valid.

        The nodes are not valid if the SCM has values that are not finite, before or after the
        features and hidden values are clipped and standardized, if only constant features are
        left, if a regression target is constant up to rounding (its standardized std is far
        below 1), or, for classification, if there is no node order where the first `num_train`
        nodes and the test nodes have the same classes.
        The features are units of the SCM, with `root_features_prob` from the roots/causes
        (see sample_feature_units). With `parent_features_prob`, a uniform random share of the
        features are units, causes included, of parents of the variables of other features
        (see pick_parent_units). All features have their outliers clipped, are standardized
        and are shuffled, and constant features are dropped. With `duplicate_features_prob`, a
        random share of the features are copies of other features (see _duplicate_features),
        with `transform_features_prob` a random share of the features get a random monotone
        transform of `feature_transforms` (see _transform_features), and with
        `missing_values_prob` a uniform rate in [0, `max_missing_rate`] of the values are
        missing (NaN). The target comes from a converter inside the SCM (see SCM). For
        regression, it is the value of one unit, standardized, with a transform with
        `transform_features_prob`. For classification, with `label_noise_prob` a uniform share
        in [0, `max_label_noise`] of the nodes get a random class. The categories of a feature are its codes 0, 1, ... The classes of the
        target are permuted at random, so their codes carry no order.
        The features and the target are never inputs of a converter to avoid leakage in terms of trivial correlation.

        With `aggregate`, the SCM replaces the values of each node by a mix with those of its
        neighbors (see SCM.forward). The node order must then stay the same, so the nodes are
        valid only if the first `num_train` nodes and the test nodes have the same classes as
        they are. Otherwise, the nodes are shuffled until they are.

        The latent sources are the SCM values behind the nodes, before the feature transforms,
        the missing values and the codes: the units of the features, of the target and the
        hidden units, causes included. They are not part of the features. With
        `category_covariate_prob`, a categorical feature or the class target enters the
        sources as a random embedding of its category instead of its converter units (see
        _category_embedding), so that a topology can depend on the category itself.
        """
        num_features = settings["num_features"]
        regression = settings["converters"][0]["mode"] == "regression"
        values, outputs = scm(causes, aggregate)
        is_root = torch.arange(values.shape[1]) < settings["num_causes"]
        is_converter = scm.converter_units()
        is_hidden = ~is_converter
        root_features = random.random() < self.root_features_prob
        allowed = is_hidden & (~is_root | root_features)
        feature_converters = [
            k for k, c in enumerate(settings["converters"]) if not c["target"]
        ]
        feature_units = sample_feature_units(
            allowed.nonzero().flatten(),
            num_features - len(feature_converters),
            self.contiguous_features_prob,
            self.sorted_features_prob,
        )
        if random.random() < self.parent_features_prob:
            feature_units = pick_parent_units(
                feature_units, scm, ~is_converter, random.random()
            )
        y = outputs[0]
        if not values.isfinite().all():
            return None
        is_hidden[feature_units] = False
        x = torch.cat(
            [values[:, feature_units]]
            + [outputs[k][:, None].float() for k in feature_converters],
            dim=1,
        )
        slices = scm.converter_slices()
        categorical = [
            _category_embedding(outputs[k])
            if random.random() < self.category_covariate_prob
            else values[:, slices[k]]
            for k in feature_converters
        ]
        if regression:
            target = y[:, None]
        elif random.random() < self.category_covariate_prob:
            target = _category_embedding(y)
        else:
            target = values[:, slices[0]]
        sources = _latent_sources(values, feature_units, categorical, target, is_hidden)
        x = standardize(_clip_outliers(x))
        if random.random() < self.duplicate_features_prob:
            x = _duplicate_features(x)
        if random.random() < self.transform_features_prob:
            x = _transform_features(x, self.feature_transforms)
        x = x[:, torch.randperm(num_features)]
        # drop constant features
        x = x[:, (x != x[0]).any(dim=0)]
        if x.shape[1] == 0 or not (
            x.isfinite().all() and all(v.isfinite().all() for v, _ in sources.values())
        ):
            return None
        if random.random() < self.missing_values_prob:
            x = _add_missing(x, random.uniform(0, self.max_missing_rate))
        if regression:
            y = standardize(y)
            if random.random() < self.transform_features_prob:
                y = _transform_column(y, random.choice(self.feature_transforms))
            if y.std() < 0.5:
                return None
            return x, y, sources, num_train, settings
        y = y.unique(return_inverse=True)[1]
        y = torch.randperm(int(y.max()) + 1)[y]
        if random.random() < self.label_noise_prob:
            y = _add_label_noise(y, random.uniform(0, self.max_label_noise))
        order = _valid_node_order(
            y, num_train, num_attempts=0 if aggregate is not None else 10
        )
        if order is None:
            return None
        sources = {k: (v[order], f) for k, (v, f) in sources.items()}
        return x[order], y[order], sources, num_train, settings


def _category_embedding(codes: torch.Tensor) -> torch.Tensor:
    """A random N(0, 1) vector of CATEGORY_EMBED_DIM per category, for each node's category `codes` (num_nodes,).

    Nodes of one category get the same vector, and the distances between the categories are random.
    """
    return torch.randn(int(codes.max()) + 1, CATEGORY_EMBED_DIM)[codes]


def _latent_sources(
    values: torch.Tensor,
    feature_units: torch.Tensor,
    categorical: list[torch.Tensor],
    target: torch.Tensor,
    is_hidden: torch.Tensor,
) -> Sources:
    """The latent sources of the nodes, from the unit `values` (num_nodes, num_units) of their SCM.

    "x" has the units of the numeric features, then the columns (num_nodes, width) of each
    `categorical` feature: its converter units or a category embedding; "y" has the `target`
    columns (num_nodes, width) in the same way; "z" has the hidden units, causes included.
    Each source is clipped and standardized, and comes with the feature of each of its columns, as a
    categorical feature or the target can span several columns.
    """
    x = torch.cat([values[:, feature_units], *categorical], dim=1)
    x_features = torch.cat(
        [
            torch.arange(len(feature_units)),
            *[
                torch.full((c.shape[1],), len(feature_units) + i)
                for i, c in enumerate(categorical)
            ],
        ]
    )
    z = values[:, is_hidden]
    return {
        "x": (standardize(_clip_outliers(x)), x_features),
        "y": (standardize(_clip_outliers(target)), torch.zeros(target.shape[1]).long()),
        "z": (standardize(_clip_outliers(z)), torch.arange(z.shape[1])),
    }


def _categorical_column(num_nodes: int) -> torch.Tensor:
    """A standardized column of 2 to 20 categories with random frequencies."""
    probs = torch.rand(random.randint(2, 20))
    column = torch.multinomial(probs, num_nodes, replacement=True).float()
    return (column - column.mean()) / column.std()


def _zipf_column(num_nodes: int) -> torch.Tensor:
    """A zero-mean column of Zipf values with exponent in [2, 4), clipped at 10."""
    column = np.random.zipf(2 + 2 * random.random(), num_nodes).clip(max=10)
    column = torch.from_numpy(column).float()
    return column - column.mean()


def _beta_column(num_nodes: int) -> torch.Tensor:
    """A column of Beta(a, b) values in [0, 1], with a and b log-uniform in [0.3, 5]."""
    distribution = torch.distributions.Beta(log_uniform(0.3, 5), log_uniform(0.3, 5))
    return distribution.sample((num_nodes,))


def _lognormal_column(num_nodes: int) -> torch.Tensor:
    """A zero-mean column of log-normal values exp(N(0, s^2)), with s log-uniform in [0.2, 1]."""
    column = torch.exp(torch.randn(num_nodes) * log_uniform(0.2, 1.0))
    return column - column.mean()


CAUSE_COLUMNS = {
    "uniform": torch.rand,
    "categorical": _categorical_column,
    "zipf": _zipf_column,
    "beta": _beta_column,
    "lognormal": _lognormal_column,
}


def _cause_columns(
    num_nodes: int, cause_types: list[str], mean: torch.Tensor, std: torch.Tensor
) -> torch.Tensor:
    """Independent causes of each node, of shape (num_nodes, len(cause_types)). See sample_causes."""
    columns = [
        torch.randn(num_nodes) * std[i] + mean[i]
        if cause_type == "normal"
        else CAUSE_COLUMNS[cause_type](num_nodes)
        for i, cause_type in enumerate(cause_types)
    ]
    return torch.stack(columns, dim=1)


def sample_causes(
    num_nodes: int,
    cause_types: list[str],
    cause_stats: bool,
    num_anchor_nodes: int,
    anchor_noise: float,
) -> torch.Tensor:
    """Sample the input causes of the SCM, of shape (num_nodes, len(cause_types)).

    Column i is of the type cause_types[i]: "normal", "uniform" in [0, 1), or one of
    CAUSE_COLUMNS. Normal columns are standard, or with `cause_stats` have their own mean and
    std that are sampled first.

    With `num_anchor_nodes` > 0, the nodes are not independent: the causes of each node are
    those of a uniform random anchor node plus Gaussian noise with std `anchor_noise` times
    the std of the column. So the nodes form clusters around the anchor nodes, as with
    repeated entities or near duplicates.
    """
    num_causes = len(cause_types)
    if cause_stats:
        mean = torch.randn(num_causes)
        # large mean has large std - could remove
        std = (torch.randn(num_causes) * mean).abs()
    else:
        mean, std = torch.zeros(num_causes), torch.ones(num_causes)
    if num_anchor_nodes == 0:
        return _cause_columns(num_nodes, cause_types, mean, std)
    anchors = _cause_columns(min(num_anchor_nodes, num_nodes), cause_types, mean, std)
    causes = anchors[torch.randint(len(anchors), (num_nodes,))]
    return causes + torch.randn_like(causes) * anchor_noise * anchors.std(dim=0)


def _exp_transform(column: torch.Tensor) -> torch.Tensor:
    """exp(scale * column), with the scale log-uniform in [0.3, 1]: a right-skewed column."""
    return torch.exp(column * log_uniform(0.3, 1.0))


def _log_transform(column: torch.Tensor) -> torch.Tensor:
    """log(column - min + offset), with the offset log-uniform in [0.01, 1]: a left-skewed column."""
    return torch.log(column - column.min() + log_uniform(0.01, 1.0))


def _power_transform(column: torch.Tensor) -> torch.Tensor:
    """sign(column) |column|^p, with p log-uniform in [0.5, 3]: lighter or heavier tails."""
    return column.sign() * column.abs() ** log_uniform(0.5, 3.0)


def _sigmoid_transform(column: torch.Tensor) -> torch.Tensor:
    """sigmoid(scale * column), with the scale log-uniform in [0.5, 5]: a bounded, saturated column."""
    return torch.sigmoid(column * log_uniform(0.5, 5.0))


def _count_transform(column: torch.Tensor) -> torch.Tensor:
    """A Poisson count with rate exp(column), a count that grows with the value."""
    return torch.poisson(column.exp())


FEATURE_TRANSFORMS = {
    "exp": _exp_transform,
    "log": _log_transform,
    "power": _power_transform,
    "sigmoid": _sigmoid_transform,
    "count": _count_transform,
}


def _transform_column(column: torch.Tensor, transform: str) -> torch.Tensor:
    """The standardized `column`, with its outliers clipped, after the monotone `transform` of FEATURE_TRANSFORMS, clipped and standardized again."""
    transformed = FEATURE_TRANSFORMS[transform](_clip_outliers(column[:, None]))
    return standardize(_clip_outliers(transformed))[:, 0]


def _transform_features(x: torch.Tensor, transforms: list[str]) -> torch.Tensor:
    """The standardized features `x`, where each feature, with a uniform random share of them, gets a uniform random transform of `transforms` (see _transform_column)."""
    column_prob = random.random()
    columns = [
        _transform_column(column, random.choice(transforms))
        if random.random() < column_prob
        else column
        for column in x.T
    ]
    return torch.stack(columns, dim=1)


def _duplicate_features(x: torch.Tensor) -> torch.Tensor:
    """The features `x` where each feature, with a uniform random share of them, is replaced by a copy of a uniform random feature."""
    num_columns = x.shape[1]
    duplicate = torch.rand(num_columns) < random.random()
    return torch.where(duplicate, x[:, torch.randint(num_columns, (num_columns,))], x)


def _add_missing(x: torch.Tensor, rate: float) -> torch.Tensor:
    """The features `x` with each value missing (NaN) with probability `rate`, independently."""
    return x.masked_fill(torch.rand_like(x) < rate, torch.nan)


def _add_label_noise(y: torch.Tensor, rate: float) -> torch.Tensor:
    """The classes `y`, where each node gets a uniform random class with probability `rate`."""
    noisy = torch.rand(len(y)) < rate
    return torch.where(noisy, torch.randint_like(y, y.max() + 1), y)


def _sample_feature_categories(
    num_features: int,
    num_nodes: int,
    categorical_features_prob: float,
    categorical_share_concentration: float,
    num_categories_gamma: list[float],
) -> list[int]:
    """The number of categories of each categorical feature.

    With probability `categorical_features_prob`, each of the `num_features` features is
    categorical with a probability from Beta(c, c), c = `categorical_share_concentration`,
    so a concentration below 1 favors graphs with few or with all categorical features, and has
    max(2, round(Gamma(*num_categories_gamma))) categories, at most half of `num_nodes`, so
    that a converter has at most `num_nodes` groups (see sample_class_groups), as a real
    feature has at most one category per node. Otherwise, no feature is categorical.
    """
    if random.random() >= categorical_features_prob:
        return []
    column_prob = random.betavariate(
        categorical_share_concentration, categorical_share_concentration
    )
    return [
        min(num_nodes // 2, max(2, round(random.gammavariate(*num_categories_gamma))))
        for _ in range(num_features)
        if random.random() < column_prob
    ]


def _sample_num_classes(
    max_classes: int, num_nodes: int, two_classes_prob: float
) -> int:
    """A number of classes: 2 with `two_classes_prob`, and otherwise uniform in [2, `max_classes`].

    At most half of `num_nodes`, so that the target converter has at most `num_nodes` groups
    (see sample_class_groups).
    """
    max_classes = min(max_classes, num_nodes // 2)
    return 2 if random.random() < two_classes_prob else random.randint(2, max_classes)


def _clip_outliers(x: torch.Tensor, threshold: float = 4.0) -> torch.Tensor:
    """Clip each column to `threshold` stds around its mean.

    The mean and std are computed a second time without the values outside the first
    cut-off, so that the outliers do not make the cut-off wider. The first std is at least 1e-6,
    so that the rounding error of the mean does not put all values of a constant column outside.
    """
    # clamp minimal std to not possibly make a constant column all outside. but columns with all tiny values can be clamped "up"?
    # nearly constant columsn remain
    inside = (x - x.mean(dim=0)).abs() <= threshold * x.std(dim=0).clamp(min=1e-6)
    kept = torch.where(inside, x, torch.nan)
    mean = kept.nanmean(dim=0)
    std = (kept - mean).square().nanmean(dim=0).sqrt()
    return x.clamp(mean - threshold * std, mean + threshold * std)


def _valid_node_order(
    y: torch.Tensor, num_train: int, num_attempts: int = 10
) -> torch.Tensor | None:
    """A node order where the first `num_train` nodes and the remaining test nodes have the same classes."""
    order = torch.arange(len(y))
    for _ in range(num_attempts + 1):
        train_classes, test_classes = (
            y[order[:num_train]].unique(),
            y[order[num_train:]].unique(),
        )
        if len(train_classes) >= 2 and torch.equal(train_classes, test_classes):
            return order
        order = torch.randperm(len(y))
    return None


if __name__ == "__main__":
    x, y, sources, num_train, settings = NodeGenerator.from_config(
        load_data_config()
    ).generate()
    print(x.shape, y.shape, {k: v.shape for k, (v, _) in sources.items()}, num_train)
