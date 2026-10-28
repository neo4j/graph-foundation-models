import math
import random

import torch
from scipy.stats import truncnorm


class MLP(torch.nn.Module):
    """Multi-layer perceptron."""

    def __init__(self, 
        in_dim: int = 2,
        hidden_dim: int = 100,
        num_hidden_layers: int = 4,
        activation: torch.nn.Module = torch.nn.ReLU()
    ):
        super().__init__()
        self.layers = torch.nn.Sequential(
            torch.nn.Linear(in_dim, hidden_dim), activation,
            *[torch.nn.Sequential(torch.nn.Linear(hidden_dim, hidden_dim), activation) for _ in range(num_hidden_layers - 1)],
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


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


def sample_mlp() -> MLP:
    """Sample an MLP, this will be used to create the features (and labels)"""
    return MLP(
        in_dim=1 + round(trunc_norm_log_uniform(1, 12).rvs()),
        hidden_dim=4 + round(trunc_norm_log_uniform(5, 130).rvs()),
        num_hidden_layers=2 + round(trunc_norm_log_uniform(1, 6).rvs()),
        activation=random.choice([torch.nn.Tanh, torch.nn.LeakyReLU, torch.nn.ELU, torch.nn.Identity])(),
    )


if __name__ == "__main__":

    mlp1 = sample_mlp()
    mlp2 = sample_mlp()
    print(mlp1)
    print(mlp2)