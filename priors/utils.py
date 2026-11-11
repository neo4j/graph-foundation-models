import math
import random

import numpy as np
import torch
from scipy.stats import truncnorm


def log_uniform(low: float, high: float) -> float:
    """Sample a value from a log-uniform distribution on [low, high]."""
    return math.exp(random.uniform(math.log(low), math.log(high)))


def log_uniform_int(low: int, high: int) -> int:
    """Sample an integer in [low, high], with a log-uniform distribution."""
    return min(math.floor(log_uniform(low, high + 1)), high)


def _log_uniform_mean_std(
    min_mean: float, max_mean: float, min_std: float = 0.01, max_std: float = 1.0
) -> tuple[float, float]:
    """Sample a mean and a std from log-uniform distributions. The std is relative to the mean."""
    mean = log_uniform(min_mean, max_mean)
    std = mean * log_uniform(min_std, max_std)
    return mean, std


def trunc_norm_log_uniform(min_mean: float, max_mean: float):
    """A TNLU distribution: a normal truncated at 0, with a log-uniform mean and std."""
    mean, std = _log_uniform_mean_std(min_mean, max_mean)
    return truncnorm(-mean / std, math.inf, loc=mean, scale=std)


def sample_tnlu(
    min_mean: float, max_mean: float, lower_bound: float, size: int | None = None
) -> float | np.ndarray:
    """Sample a value, or `size` values, from one TNLU(min_mean, max_mean), shifted by `lower_bound`."""
    return lower_bound + trunc_norm_log_uniform(min_mean, max_mean).rvs(size)


def sample_class_groups(
    num_classes: int,
    concentration_range: list[float],
    merge_groups_prob: float,
    ordered: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The shares of the groups that form `num_classes` classes, and the class of each group.

    A converter first makes groups, and a class is the union of its groups. With
    `merge_groups_prob`, there are num_classes + uniform in [1, num_classes] groups, assigned to
    the classes at random so that no class is empty. Otherwise, group k is class k if
    `ordered`, and a random class if not, so that the codes of a categorical feature do or do
    not follow the order of its groups. The group shares are from a symmetric Dirichlet with a
    log-uniform concentration in `concentration_range`: a small concentration gives skewed
    shares, a large one balanced shares.
    """
    num_groups = num_classes
    classes = torch.arange(num_classes) if ordered else torch.randperm(num_classes)
    if random.random() < merge_groups_prob:
        num_groups += random.randint(1, num_classes)
        extra = torch.randint(num_classes, (num_groups - num_classes,))
        classes = torch.cat([torch.randperm(num_classes), extra])[
            torch.randperm(num_groups)
        ]
    concentration = torch.full((num_groups,), log_uniform(*concentration_range))
    return torch.distributions.Dirichlet(concentration).sample(), classes


def standardize(x: torch.Tensor) -> torch.Tensor:
    """Scale each column to mean 0 and std 1, and clip the result to [-100, 100]."""
    return ((x - x.mean(dim=0)) / x.std(dim=0).clamp(min=1e-6)).clamp(-100, 100)
