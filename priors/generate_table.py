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
    """The [data] section of a TOML config, with its [data.table] and [data.scm] settings."""
    with open(path, "rb") as f:
        return tomllib.load(f)["data"]


class TableGenerator:
    """
    First it will generate a SCM, then it will use it to generate a table (many rows)
    That includes initialising the input, propagate through SCM,
    post-processing of features and targets, and additional filtering, or rejecting bad rows/table.
    """

    def __init__(
        self,
        min_rows: int,
        max_rows: int,
        min_features: int,
        max_features: int,
        max_classes: int,
        regression_prob: float,
        train_share_range: list[float],
        root_features_prob: float,
        parent_features_prob: float,
        contiguous_features_prob: float,
        sorted_features_prob: float,
        duplicate_table_prob: float,
        two_classes_prob: float,
        transform_table_prob: float,
        column_transforms: list[str],
        missing_table_prob: float,
        max_missing_rate: float,
        label_noise_table_prob: float,
        max_label_noise: float,
        categorical_table_prob: float,
        num_categories_gamma: list[float],
        category_ordered_prob: float,
        category_covariate_prob: float,
        class_concentration_range: list[float],
        merge_groups_prob: float,
        scm_config: dict[str, object],
    ):
        self.min_rows = min_rows
        self.max_rows = max_rows
        self.min_features = min_features
        self.max_features = max_features
        self.max_classes = max_classes
        self.regression_prob = regression_prob
        self.train_share_range = train_share_range
        self.root_features_prob = root_features_prob
        self.parent_features_prob = parent_features_prob
        self.contiguous_features_prob = contiguous_features_prob
        self.sorted_features_prob = sorted_features_prob
        self.duplicate_table_prob = duplicate_table_prob
        self.two_classes_prob = two_classes_prob
        self.transform_table_prob = transform_table_prob
        self.column_transforms = column_transforms
        self.missing_table_prob = missing_table_prob
        self.max_missing_rate = max_missing_rate
        self.label_noise_table_prob = label_noise_table_prob
        self.max_label_noise = max_label_noise
        self.categorical_table_prob = categorical_table_prob
        self.num_categories_gamma = num_categories_gamma
        self.category_ordered_prob = category_ordered_prob
        self.category_covariate_prob = category_covariate_prob
        self.class_concentration_range = class_concentration_range
        self.merge_groups_prob = merge_groups_prob
        self.scm_config = scm_config

    @classmethod
    def from_config(cls, data_config: dict[str, dict[str, object]]) -> "TableGenerator":
        """A table generator with the [data.table] and [data.scm] settings of a config."""
        return cls(**data_config["table"], scm_config=data_config["scm"])

    def sample_num_rows(self) -> int:
        """A number of rows, log-uniform in [min_rows, max_rows]."""
        return round(
            math.exp(random.uniform(math.log(self.min_rows), math.log(self.max_rows)))
        )

    def generate(
        self,
        aggregate: Callable[[torch.Tensor], torch.Tensor] | None = None,
        num_rows: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, Sources, int, dict[str, object]]:
        """Generate one table from one new SCM: features (num_rows, num_features), targets (num_rows,),
        latent sources (see _latent_sources), num_train and the settings of the SCM.

        The first `num_train` rows (or sampled with `sample_num_rows`)are the train rows, and the others are the test rows.
        The train share is log-uniform in `train_share_range`. A new SCM is sampled (see sample_model) until it
        gives a valid table (see make_table). With `aggregate`, the rows are the nodes of a
        graph (see SCM.forward).
        """
        if num_rows is None:
            num_rows = self.sample_num_rows()
        num_train = round(num_rows * log_uniform(*self.train_share_range))
        while True:
            table = self.make_table(*self.sample_model(num_rows), num_train, aggregate)
            if table is not None:
                return table

    @torch.no_grad()
    def sample_model(
        self, num_rows: int
    ) -> tuple[SCM, torch.Tensor, dict[str, object]]:
        """Sample one SCM, its causes (num_rows, num_causes) and its settings (see sample_scm_settings).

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
                _sample_num_classes(self.max_classes, num_rows, self.two_classes_prob),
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
                num_rows,
                self.categorical_table_prob,
                self.num_categories_gamma,
            )
        ]
        settings = sample_scm_settings(
            num_features, target_groups, feature_groups, **self.scm_config
        )
        scm = sample_scm(settings)
        causes = sample_causes(
            num_rows,
            settings["cause_types"],
            settings["cause_stats"],
            settings["num_anchor_rows"],
            settings["anchor_noise"],
        )
        return scm, causes, settings | {"num_features": num_features}

    @torch.no_grad()
    def make_table(
        self,
        scm: SCM,
        causes: torch.Tensor,
        settings: dict[str, object],
        num_train: int,
        aggregate: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, Sources, int, dict[str, object]] | None:
        """The table of the `scm` on the `causes` (see sample_model), as returned by `generate`, or None if it is not valid.

        A table is not valid if it has values that are not finite, before or after the features
        and hidden values are clipped and standardized, only constant features, a regression
        target that is constant up to rounding (its standardized std is far below 1), or, for
        classification, no row order where the first `num_train` rows and the test rows have
        the same classes.
        The features are units of the SCM, with `root_features_prob` from the roots/causes
        (see sample_feature_units). With `parent_features_prob`, a uniform random share of the
        features are units, causes included, of parents of the variables of other features
        (see pick_parent_units). All features have their outliers clipped, are standardized
        and are shuffled, and constant features are dropped. With `duplicate_table_prob`, a
        random share of the columns are copies of other columns (see _duplicate_columns), with
        `transform_table_prob` a random share of the columns get a random monotone transform
        of `column_transforms` (see _transform_columns), and with `missing_table_prob` a
        uniform rate in [0, `max_missing_rate`] of the cells are missing (NaN). The target comes from a
        converter inside the SCM (see SCM). For regression, it is the value of one unit,
        standardized, with a transform with `transform_table_prob`. For classification, with
        `label_noise_table_prob` a uniform share in [0, `max_label_noise`] of the rows get a
        random class. The categories of a feature are its codes 0, 1, ... The classes of the
        target are permuted at random, so their codes carry no order.
        The features and the target are never inputs of a converter to avoid leakage in terms of trivial correlation.

        With `aggregate`, the rows are the nodes of a graph, and `aggregate` replaces the values
        of each row by a mix with those of its neighbors in the SCM (see SCM.forward). The row
        order must then stay the same, so the table is valid only if the first `num_train` rows and the test rows
        have the same classes as they are. Otherwise, the rows are shuffled until they are.

        The latent sources are the SCM values behind the table, before the column transforms,
        the missing cells and the codes: the units of the features, of the target and the
        hidden units, causes included. They are not part of the table. With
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
        if random.random() < self.duplicate_table_prob:
            x = _duplicate_columns(x)
        if random.random() < self.transform_table_prob:
            x = _transform_columns(x, self.column_transforms)
        x = x[:, torch.randperm(num_features)]
        # drop constant features
        x = x[:, (x != x[0]).any(dim=0)]
        if x.shape[1] == 0 or not (
            x.isfinite().all() and all(v.isfinite().all() for v, _ in sources.values())
        ):
            return None
        if random.random() < self.missing_table_prob:
            x = _add_missing(x, random.uniform(0, self.max_missing_rate))
        if regression:
            y = standardize(y)
            if random.random() < self.transform_table_prob:
                y = _transform_column(y, random.choice(self.column_transforms))
            if y.std() < 0.5:
                return None
            return x, y, sources, num_train, settings
        y = y.unique(return_inverse=True)[1]
        y = torch.randperm(int(y.max()) + 1)[y]
        if random.random() < self.label_noise_table_prob:
            y = _add_label_noise(y, random.uniform(0, self.max_label_noise))
        order = _valid_row_order(
            y, num_train, num_attempts=0 if aggregate is not None else 10
        )
        if order is None:
            return None
        sources = {k: (v[order], f) for k, (v, f) in sources.items()}
        return x[order], y[order], sources, num_train, settings


def _category_embedding(codes: torch.Tensor) -> torch.Tensor:
    """A random N(0, 1) vector of CATEGORY_EMBED_DIM per category, for each row's category `codes` (num_rows,).

    Rows of one category get the same vector, and the distances between the categories are random.
    """
    return torch.randn(int(codes.max()) + 1, CATEGORY_EMBED_DIM)[codes]


def _latent_sources(
    values: torch.Tensor,
    feature_units: torch.Tensor,
    categorical: list[torch.Tensor],
    target: torch.Tensor,
    is_hidden: torch.Tensor,
) -> Sources:
    """The latent sources of a table, from the unit `values` (num_rows, num_units) of its SCM.

    "x" has the units of the numeric features, then the columns (num_rows, width) of each
    `categorical` feature: its converter units or a category embedding; "y" has the `target`
    columns (num_rows, width) in the same way; "z" has the hidden units, causes included.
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


def _categorical_column(num_rows: int) -> torch.Tensor:
    """A standardized column of 2 to 20 categories with random frequencies."""
    probs = torch.rand(random.randint(2, 20))
    column = torch.multinomial(probs, num_rows, replacement=True).float()
    return (column - column.mean()) / column.std()


def _zipf_column(num_rows: int) -> torch.Tensor:
    """A zero-mean column of Zipf values with exponent in [2, 4), clipped at 10."""
    column = np.random.zipf(2 + 2 * random.random(), num_rows).clip(max=10)
    column = torch.from_numpy(column).float()
    return column - column.mean()


def _beta_column(num_rows: int) -> torch.Tensor:
    """A column of Beta(a, b) values in [0, 1], with a and b log-uniform in [0.3, 5]."""
    distribution = torch.distributions.Beta(log_uniform(0.3, 5), log_uniform(0.3, 5))
    return distribution.sample((num_rows,))


def _lognormal_column(num_rows: int) -> torch.Tensor:
    """A zero-mean column of log-normal values exp(N(0, s^2)), with s log-uniform in [0.2, 1]."""
    column = torch.exp(torch.randn(num_rows) * log_uniform(0.2, 1.0))
    return column - column.mean()


CAUSE_COLUMNS = {
    "uniform": torch.rand,
    "categorical": _categorical_column,
    "zipf": _zipf_column,
    "beta": _beta_column,
    "lognormal": _lognormal_column,
}


def _cause_columns(
    num_rows: int, cause_types: list[str], mean: torch.Tensor, std: torch.Tensor
) -> torch.Tensor:
    """Independent rows of causes, of shape (num_rows, len(cause_types)). See sample_causes."""
    columns = [
        torch.randn(num_rows) * std[i] + mean[i]
        if cause_type == "normal"
        else CAUSE_COLUMNS[cause_type](num_rows)
        for i, cause_type in enumerate(cause_types)
    ]
    return torch.stack(columns, dim=1)


def sample_causes(
    num_rows: int,
    cause_types: list[str],
    cause_stats: bool,
    num_anchor_rows: int,
    anchor_noise: float,
) -> torch.Tensor:
    """Sample the input causes of the SCM, of shape (num_rows, len(cause_types)).

    Column i is of the type cause_types[i]: "normal", "uniform" in [0, 1), or one of
    CAUSE_COLUMNS. Normal columns are standard, or with `cause_stats` have their own mean and
    std that are sampled first.

    With `num_anchor_rows` > 0, the rows are not independent: each row is a uniform random
    anchor row plus Gaussian noise with std `anchor_noise` times the std of the column. So the
    rows form clusters around the anchor rows, as with repeated entities or near duplicates.
    """
    num_causes = len(cause_types)
    if cause_stats:
        mean = torch.randn(num_causes)
        # large mean has large std - could remove
        std = (torch.randn(num_causes) * mean).abs()
    else:
        mean, std = torch.zeros(num_causes), torch.ones(num_causes)
    if num_anchor_rows == 0:
        return _cause_columns(num_rows, cause_types, mean, std)
    anchors = _cause_columns(min(num_anchor_rows, num_rows), cause_types, mean, std)
    causes = anchors[torch.randint(len(anchors), (num_rows,))]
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


COLUMN_TRANSFORMS = {
    "exp": _exp_transform,
    "log": _log_transform,
    "power": _power_transform,
    "sigmoid": _sigmoid_transform,
}


def _transform_column(column: torch.Tensor, transform: str) -> torch.Tensor:
    """The standardized `column`, with its outliers clipped, after the monotone `transform` of COLUMN_TRANSFORMS, clipped and standardized again."""
    transformed = COLUMN_TRANSFORMS[transform](_clip_outliers(column[:, None]))
    return standardize(_clip_outliers(transformed))[:, 0]


def _transform_columns(x: torch.Tensor, transforms: list[str]) -> torch.Tensor:
    """The standardized columns of `x`, where each column, with a uniform random share of them, gets a uniform random transform of `transforms` (see _transform_column)."""
    column_prob = random.random()
    columns = [
        _transform_column(column, random.choice(transforms))
        if random.random() < column_prob
        else column
        for column in x.T
    ]
    return torch.stack(columns, dim=1)


def _duplicate_columns(x: torch.Tensor) -> torch.Tensor:
    """`x` where each column, with a uniform random share of them, is replaced by a copy of a uniform random column."""
    num_columns = x.shape[1]
    duplicate = torch.rand(num_columns) < random.random()
    return torch.where(duplicate, x[:, torch.randint(num_columns, (num_columns,))], x)


def _add_missing(x: torch.Tensor, rate: float) -> torch.Tensor:
    """`x` with each cell missing (NaN) with probability `rate`, independently."""
    return x.masked_fill(torch.rand_like(x) < rate, torch.nan)


def _add_label_noise(y: torch.Tensor, rate: float) -> torch.Tensor:
    """The classes `y`, where each row gets a uniform random class with probability `rate`."""
    noisy = torch.rand(len(y)) < rate
    return torch.where(noisy, torch.randint_like(y, y.max() + 1), y)


def _sample_feature_categories(
    num_features: int,
    num_rows: int,
    categorical_table_prob: float,
    num_categories_gamma: list[float],
) -> list[int]:
    """The number of categories of each categorical feature.

    With probability `categorical_table_prob`, each of the `num_features` features is
    categorical with a probability that is uniform in [0, 1], and has
    max(2, round(Gamma(*num_categories_gamma))) categories, at most half of `num_rows`, so
    that a converter has at most `num_rows` groups (see sample_class_groups), as a real table
    has at most one category per row. Otherwise, no feature is categorical.
    """
    if random.random() >= categorical_table_prob:
        return []
    column_prob = random.random()
    return [
        min(num_rows // 2, max(2, round(random.gammavariate(*num_categories_gamma))))
        for _ in range(num_features)
        if random.random() < column_prob
    ]


def _sample_num_classes(
    max_classes: int, num_rows: int, two_classes_prob: float
) -> int:
    """A number of classes: 2 with `two_classes_prob`, and otherwise uniform in [2, `max_classes`].

    At most half of `num_rows`, so that the target converter has at most `num_rows` groups
    (see sample_class_groups).
    """
    max_classes = min(max_classes, num_rows // 2)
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


def _valid_row_order(
    y: torch.Tensor, num_train: int, num_attempts: int = 10
) -> torch.Tensor | None:
    """A row order where the first `num_train` rows and the remaining test rows have the same classes."""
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
    x, y, sources, num_train, settings = TableGenerator.from_config(
        load_data_config()
    ).generate()
    print(x.shape, y.shape, {k: v.shape for k, (v, _) in sources.items()}, num_train)
