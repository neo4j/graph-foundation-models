import math
import random
import tomllib
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch

from priors.scm import (
    sample_feature_and_target_units,
    sample_feature_units,
    sample_scm,
    sample_scm_settings,
)


BASE_CONFIG_PATH = Path(__file__).parents[1] / "configs" / "base.toml"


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
        regression: bool,
        train_share_range: list[float],
        max_mixed_skip_prob: float,
        categorical_table_prob: float,
        num_categories_gamma: list[float],
        category_ordered_prob: float,
        class_ordered_prob: float,
        scm_config: dict[str, object],
    ):
        self.min_rows = min_rows
        self.max_rows = max_rows
        self.min_features = min_features
        self.max_features = max_features
        self.max_classes = max_classes
        self.regression = regression
        self.train_share_range = train_share_range
        self.max_mixed_skip_prob = max_mixed_skip_prob
        self.categorical_table_prob = categorical_table_prob
        self.num_categories_gamma = num_categories_gamma
        self.category_ordered_prob = category_ordered_prob
        self.class_ordered_prob = class_ordered_prob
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

    @torch.no_grad()
    def generate(
        self,
        aggregate: Callable[[torch.Tensor], torch.Tensor] | None = None,
        num_rows: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, dict[str, object]]:
        """Generate one table from one new SCM: features (num_rows, num_features), targets (num_rows,),
        hidden values (num_rows, num_hidden), num_train and the settings of the SCM.

        The first `num_train` rows are the train rows, and the others are the test rows. Without
        `num_rows`, the number of rows is sampled with `sample_num_rows`. The number of features is
        uniform in [min_features, max_features], and the train share is uniform in
        `train_share_range`. A new SCM is sampled until the table is valid.

        A table is not valid if it has values that are not finite, before or after the features
        and hidden values are clipped and standardized, only constant features, or,
        for classification, no row order where the train and test rows have the same classes.
        Some features become categorical. Then all features have their outliers clipped, are
        standardized and are shuffled, and constant features are dropped. The target becomes
        class labels, or is standardized for regression.
        For classification, the number of classes is sampled first, and the target comes from a
        cut of one unit after the SCM, or from a converter inside the SCM. The categorical
        features and their numbers of categories are also sampled first. Each comes from a
        converter inside the SCM, or from a cut of one feature unit after the SCM.
        The features and the target are never inputs of a converter to avoid leakage in terms of trivial correlation.

        With `aggregate`, the rows are the nodes of a graph, and `aggregate` gives the
        aggregated values of the neighbors of each row.
        Each row depends on its neighbors in the SCM (see Variable).
        The row order must then stay the same, so the table is valid only if the first `num_train`
        rows and the test rows have the same classes.

        The hidden values are the SCM units that are neither features nor the target. They are
        not part of the table. They are supposed to be used to generate
        a graph topology that is "intertwined" with the node features (through the SCM).
        """
        if num_rows is None:
            num_rows = self.sample_num_rows()
        num_features = random.randint(self.min_features, self.max_features)
        num_train = round(num_rows * random.uniform(*self.train_share_range))
        num_classes = None if self.regression else _sample_num_classes(self.max_classes)
        feature_categories = _sample_feature_categories(
            num_features, self.categorical_table_prob, self.num_categories_gamma
        )
        while True:
            settings = sample_scm_settings(
                num_features, num_classes, feature_categories, **self.scm_config
            )
            scm = sample_scm(settings)
            causes = sample_causes(
                num_rows,
                settings["num_causes"],
                settings["cause_modes"],
                settings["cause_stats"],
                self.max_mixed_skip_prob,
            )
            units, classes = scm(causes, aggregate)
            converters = settings["converters"]
            is_hidden = torch.ones(units.shape[1], dtype=torch.bool)
            for converter in converters:
                start = converter["first_unit"]
                is_hidden[start : start + converter["width"]] = False
            candidates = is_hidden.nonzero().flatten()
            feature_converters = [
                k for k, c in enumerate(converters) if not c["target"]
            ]
            num_unit_features = num_features - len(feature_converters)
            has_target_converter = bool(converters) and converters[0]["target"]
            if has_target_converter:
                feature_units = sample_feature_units(candidates, num_unit_features)
                y = classes[0]
            else:
                feature_units, target_unit = sample_feature_and_target_units(
                    candidates, num_unit_features
                )
                y = units[:, target_unit]
                is_hidden[target_unit] = False
            if not units.isfinite().all():
                continue
            is_hidden[feature_units] = False
            x = torch.cat(
                [units[:, feature_units]]
                + [classes[k][:, None].float() for k in feature_converters],
                dim=1,
            )
            z = _standardize(_clip_outliers(units[:, is_hidden]))
            column_categories = _column_categories(
                feature_categories,
                {converters[k]["feature"] for k in feature_converters},
                num_unit_features,
                num_features,
            )
            _categorize_features(x, column_categories, self.category_ordered_prob)
            x = _standardize(_clip_outliers(x))
            x = x[:, torch.randperm(num_features)]
            # drop constant features
            x = x[:, (x != x[0]).any(dim=0)]
            if x.shape[1] == 0 or not (x.isfinite().all() and z.isfinite().all()):
                continue
            if self.regression:
                return x, _standardize(y), z, num_train, settings
            if not has_target_converter:
                y = _targets_to_classes(y, num_classes, self.class_ordered_prob)
            # for graphs, if the row order is invalid (i.e some class missing in test), simple drop everything and try again from scratch
            order = _valid_row_order(
                y, num_train, num_attempts=0 if aggregate is not None else 10
            )
            if order is not None:
                return x[order], y[order], z[order], num_train, settings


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


def _mixed_column(
    num_rows: int, mean: float, std: float, skip_probs: tuple[float, float, float]
) -> torch.Tensor:
    """A normal, categorical, Zipf or uniform column."""
    if random.random() > skip_probs[0]:
        return torch.randn(num_rows) * std + mean
    if random.random() > skip_probs[1]:
        return _categorical_column(num_rows)
    if random.random() > skip_probs[2]:
        return _zipf_column(num_rows)
    return torch.rand(num_rows)


def sample_causes(
    num_rows: int,
    num_causes: int,
    mode: str,
    cause_stats: bool,
    max_mixed_skip_prob: float,
) -> torch.Tensor:
    """Sample the input causes of the SCM, of shape (num_rows, num_causes).

    In mode "normal", all columns are normal (skip_probs (0, 0, 0)). In mode "uniform", all are
    uniform in [0, 1) (skip_probs (1, 1, 1)). In mode "mixed", each column is of a mixed type,
    with skip probabilities uniform in [0, `max_mixed_skip_prob`].
    Normal columns are standard, or with `cause_stats` have their own mean and std that are
    sampled first.
    """
    if cause_stats:
        mean = torch.randn(num_causes)
        # large mean has large std - could remove
        std = (torch.randn(num_causes) * mean).abs()
    else:
        mean, std = torch.zeros(num_causes), torch.ones(num_causes)
    mixed_skip_probs = tuple(random.uniform(0, max_mixed_skip_prob) for _ in range(3))
    # all columns Normal, all columns Uniform, or mixed
    skip_probs = {
        "normal": (0.0, 0.0, 0.0),
        "uniform": (1.0, 1.0, 1.0),
        "mixed": mixed_skip_probs,
    }[mode]
    columns = [
        _mixed_column(num_rows, mean[i], std[i], skip_probs) for i in range(num_causes)
    ]
    return torch.stack(columns, dim=1)


def _to_classes(
    values: torch.Tensor, num_classes: int, by_rank: bool, ordered_prob: float
) -> torch.Tensor:
    """Cut a column of values into at most `num_classes` classes, labelled 0, 1, ...

    The cut points are the values of random rows (`by_rank`), or N(0, 1) draws on the
    standardized values. With probability `ordered_prob`, the labels follow the order of the
    values, or its reverse with probability 0.5. Otherwise, the labels are shuffled.
    """
    if by_rank:
        cuts = values[torch.randint(len(values), (num_classes - 1,))]
    else:
        values = (values - values.mean()) / values.std()
        cuts = torch.randn(num_classes - 1)
    labels = (values[:, None] > cuts).sum(dim=1).unique(return_inverse=True)[1]
    num_labels = labels.max().item() + 1
    if random.random() < ordered_prob:
        return labels if random.random() < 0.5 else num_labels - 1 - labels
    return torch.randperm(num_labels)[labels]


def _sample_feature_categories(
    num_features: int, categorical_table_prob: float, num_categories_gamma: list[float]
) -> list[int]:
    """The number of categories of each categorical feature.

    With probability `categorical_table_prob`, each of the `num_features` features is
    categorical with a probability that is uniform in [0, 1], and has
    max(2, round(Gamma(*num_categories_gamma))) categories. Otherwise, no feature is categorical.
    """
    if random.random() >= categorical_table_prob:
        return []
    column_prob = random.random()
    return [
        max(2, round(random.gammavariate(*num_categories_gamma)))
        for _ in range(num_features)
        if random.random() < column_prob
    ]


def _column_categories(
    feature_categories: list[int],
    converted: set[int],
    num_unit_features: int,
    num_features: int,
) -> list[int]:
    """The number of categories of each feature column for the cuts after the SCM, 0 if no cut.

    The categorical features that are not `converted` get random columns among the first
    `num_unit_features`, which are units. The other columns come from converters, so they are
    already categories.
    """
    cut_categories = [n for j, n in enumerate(feature_categories) if j not in converted]
    column_categories = [0] * num_features
    for j, n in zip(
        torch.randperm(num_unit_features).tolist(), cut_categories, strict=False
    ):
        column_categories[j] = n
    return column_categories


def _categorize_features(
    x: torch.Tensor, num_categories: list[int], category_ordered_prob: float
) -> None:
    """Cut each feature column j with num_categories[j] > 0 into that many categories, by rank, in place."""
    for j, n in enumerate(num_categories):
        if n > 0:
            x[:, j] = _to_classes(
                x[:, j], n, by_rank=True, ordered_prob=category_ordered_prob
            )


def _sample_num_classes(max_classes: int) -> int:
    """A number of classes: 2, or uniform in [2, `max_classes`], each with probability 0.5."""
    return 2 if random.random() < 0.5 else random.randint(2, max_classes)


def _targets_to_classes(
    y: torch.Tensor, num_classes: int, class_ordered_prob: float
) -> torch.Tensor:
    """Cut the target into at most `num_classes` class labels, by rank or by N(0, 1) cuts with probability 0.5 each."""
    return _to_classes(
        y, num_classes, by_rank=random.random() < 0.5, ordered_prob=class_ordered_prob
    )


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


def _standardize(x: torch.Tensor) -> torch.Tensor:
    """Scale each column to mean 0 and std 1, and clip the result to [-100, 100]."""
    return ((x - x.mean(dim=0)) / x.std(dim=0).clamp(min=1e-6)).clamp(-100, 100)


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
    x, y, z, num_train, settings = TableGenerator.from_config(
        load_data_config()
    ).generate()
    print(x.shape, y.shape, z.shape, num_train, settings)
