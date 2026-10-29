import random

import numpy as np
import torch
from scm import sample_mlp, sample_feature_and_target_nodes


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
    """A normal, categorical, Zipf or uniform column.
    """
    if random.random() > skip_probs[0]:
        return torch.randn(num_rows) * std + mean
    if random.random() > skip_probs[1]:
        return _categorical_column(num_rows)
    if random.random() > skip_probs[2]:
        return _zipf_column(num_rows)
    return torch.rand(num_rows)


def sample_causes(num_rows: int, num_causes: int) -> torch.Tensor:
    """Sample the input causes of the SCM, of shape (num_rows, num_causes).

    All columns are normal (skip_probs (0, 0, 0)), all are uniform in [0, 1) (skip_probs
    (1, 1, 1)), or each is of a mixed type. Normal columns are standard, or have their own mean
    and std that are sampled first.
    """
    if random.random() < 0.5:
        mean = torch.randn(num_causes)
        # large mean has large std - could remove
        std = (torch.randn(num_causes) * mean).abs()
    else:
        mean, std = torch.zeros(num_causes), torch.ones(num_causes)
    mixed_skip_probs = (random.uniform(0, 0.66), random.uniform(0, 0.66), random.uniform(0, 0.66))
    # all columns Normal, all columns Uniform, or mixed
    skip_probs = random.choice([(0.0, 0.0, 0.0), (1.0, 1.0, 1.0), mixed_skip_probs])
    columns = [_mixed_column(num_rows, mean[i], std[i], skip_probs) for i in range(num_causes)]
    return torch.stack(columns, dim=1)


class TableGenerator:
    """
    First it will generate a SCM, then it will use it to generate a table (many rows)
    That includes initialising the input, propagate through SCM,
    post-processing of features and targets, and additional filtering, or rejecting bad rows/table.
    """

    def __init__(self, num_rows: int = 1024, min_features: int = 2, max_features: int = 100):
        self.num_rows = num_rows
        self.min_features = min_features
        self.max_features = max_features

    @torch.no_grad()
    def generate(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Generate one table: features (num_rows, num_features) and targets (num_rows,).

        The number of features is uniform in [min_features, max_features]. A new SCM is sampled
        until all values of the table are finite.
        """
        num_features = random.randint(self.min_features, self.max_features)
        while True:
            mlp = sample_mlp(num_features)
            nodes = mlp(sample_causes(self.num_rows, mlp.in_dim))
            feature_nodes, target_node = sample_feature_and_target_nodes(nodes.shape[1], num_features)
            x, y = nodes[:, feature_nodes], nodes[:, target_node]
            if x.isfinite().all() and y.isfinite().all():
                return x, y


if __name__ == "__main__":

    x, y = TableGenerator().generate()
    print(x.shape, y.shape)
    breakpoint()
