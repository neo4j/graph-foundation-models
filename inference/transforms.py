import warnings

import numpy as np
import torch
from sklearn.preprocessing import PowerTransformer


def _masked_mean_std(
    x: torch.Tensor, mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Column-wise mean and sample standard deviation of `x` over entries where `mask` is True."""
    counts = mask.sum(dim=0)
    mean = x.masked_fill(~mask, 0.0).sum(dim=0) / counts.clamp(min=1)
    var = ((x - mean).masked_fill(~mask, 0.0) ** 2).sum(dim=0) / (counts - 1).clamp(
        min=1
    )
    return mean, var.sqrt()


def standardize_f64(
    x: torch.Tensor, num_fit: int, clip_limit: float = 100.0
) -> torch.Tensor:
    """Drop features constant on the first `num_fit` rows, z-score in float64 using finite fit values, and clamp to [-clip_limit, clip_limit]."""
    x64 = x.double()
    x_fit = x64[:num_fit]
    mean, std = _masked_mean_std(x_fit, x_fit.isfinite())
    keep = std > 0
    return ((x64[:, keep] - mean[keep]) / std[keep]).clamp(-clip_limit, clip_limit)


def log_squash_outliers(
    x: torch.Tensor, num_fit: int, threshold: float = 4.0
) -> torch.Tensor:
    """Two-pass train-fit log-squashing of outliers beyond `threshold` standard deviations."""
    x_fit = x[:num_fit]
    finite = x_fit.isfinite()
    mean, std = _masked_mean_std(x_fit, finite)
    std = std.clamp(min=1e-6)
    keep = (
        finite & (x_fit >= mean - threshold * std) & (x_fit <= mean + threshold * std)
    )
    kept_mean, kept_std = _masked_mean_std(x_fit, keep)
    has_kept = keep.sum(dim=0) > 0
    mean = torch.where(has_kept, kept_mean, mean)
    std = torch.where(has_kept, kept_std.clamp(min=1e-6), std)
    lower = mean - threshold * std
    upper = mean + threshold * std
    log_abs = x.abs().log1p()
    out = torch.minimum(upper + log_abs, torch.maximum(lower - log_abs, x))
    return torch.where(x.isnan(), x, out)


def active_columns(x: torch.Tensor, num_fit: int, min_unique: int) -> list[int]:
    """Column indices with strictly more than `min_unique` distinct finite values in the first `num_fit` rows."""
    if min_unique <= 0:
        return list(range(x.shape[1]))
    x_fit = x[:num_fit]
    return [
        j
        for j in range(x_fit.shape[1])
        if x_fit[:, j][x_fit[:, j].isfinite()].unique().numel() > min_unique
    ]


def apply_yeo_johnson(x: torch.Tensor, num_fit: int, cols: list[int]) -> torch.Tensor:
    """Apply overflow-safe train-fit Yeo-Johnson power transform to selected columns of float64 tensor `x`."""
    if not cols:
        return x
    out = x.clone()
    arr = x[:, cols].numpy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        transformer = PowerTransformer(method="yeo-johnson", standardize=True)
        transformer.fit(arr[:num_fit])
        transformed = transformer.transform(arr)
    safe = np.where(np.isfinite(transformed), np.clip(transformed, -100.0, 100.0), arr)
    out[:, cols] = torch.from_numpy(safe).double()
    return out


def apply_transform(
    base_x: torch.Tensor,
    num_fit: int,
    name: str,
    active_cols: list[int],
    outlier_threshold: float = 4.0,
) -> torch.Tensor:
    """Apply one deterministic feature transform and optional log-squashing, returning a float32 tensor."""
    x = (
        apply_yeo_johnson(base_x, num_fit, active_cols)
        if name == "yeo_johnson"
        else base_x
    )
    if outlier_threshold > 0:
        x = log_squash_outliers(x, num_fit, threshold=outlier_threshold)
    return x.float()


def apply_flip_sign(x: torch.Tensor, active_cols: list[int], seed: int) -> torch.Tensor:
    """Negate each column in `active_cols` independently with probability 0.5 using `seed`."""
    if not active_cols:
        return x
    generator = torch.Generator().manual_seed(seed + 100_003)
    signs = (torch.randint(0, 2, (len(active_cols),), generator=generator) * 2 - 1).to(
        x.dtype
    )
    out = x.clone()
    out[:, active_cols] = out[:, active_cols] * signs
    return out
