import math
import warnings

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.preprocessing import PowerTransformer


MAX_FEATURES = 200
MAX_RAW_FEATURES = 500
PCA_DIMS = 64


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


def pca_features(x: torch.Tensor, num_fit: int) -> torch.Tensor:
    """The PCA_DIMS principal components of the features `x` (num_rows, num_features), with the randomized PCA fit on the first `num_fit` rows so that no statistic of the other rows enters the features.

    If the extreme low context case, with fewer than PCA_DIMS fit rows, keep the `num_fit - 1` components that the centered fit rows can span.
    """
    num_components = PCA_DIMS if num_fit >= PCA_DIMS else num_fit - 1
    pca = PCA(num_components, svd_solver="randomized", random_state=0)
    pca.fit(x[:num_fit].numpy())
    return torch.from_numpy(pca.transform(x.numpy())).float()


def reduce_features(x: torch.Tensor, num_train: int) -> torch.Tensor:
    """The node features `x` (num_nodes, num_features) reduced to PCA_DIMS principal components fit on the first `num_train` nodes when there are more than MAX_FEATURES, twice as many as the prior has at most."""
    return x if x.shape[1] <= MAX_FEATURES else pca_features(x, num_train)


def load_features(x: torch.Tensor, num_train: int) -> torch.Tensor:
    """The node features `x` (num_nodes, num_features) for inference: reduced (reduce_features) and standardized over the first `num_train` nodes, except that more than MAX_FEATURES and at most MAX_RAW_FEATURES features are passed as loaded, for ensemble.predict to reduce and standardize per member."""
    if MAX_FEATURES < x.shape[1] <= MAX_RAW_FEATURES:
        return x
    return standardize_f64(reduce_features(x, num_train), num_train).float()


CODEBOOK_DRAWS = 50


def min_columns(num_classes: int, alphabet: int) -> int:
    """The fewest codebook columns for `num_classes` classes with `alphabet` symbols: enough symbols to tell the classes apart, and enough focus columns for every class to be alone once."""
    return max(
        math.ceil(math.log(num_classes, alphabet)),
        math.ceil(num_classes / (alphabet - 1)),
    )


def draw_codebook(
    num_classes: int, num_columns: int, alphabet: int, generator: torch.Generator
) -> torch.Tensor:
    """One random codebook (num_classes, num_columns) of symbols in [0, alphabet).

    The first min(num_classes, num_columns) columns are focus columns: column c gives
    class c symbol 0 alone and splits the other classes at random into `alphabet - 1`
    equal groups. The remaining columns split all classes at random into `alphabet`
    equal groups.
    """
    codebook = torch.zeros(num_classes, num_columns, dtype=torch.long)
    classes = torch.arange(num_classes)
    for column in range(num_columns):
        if column < num_classes:
            others = classes[classes != column]
            members = others[torch.randperm(len(others), generator=generator)]
            groups = torch.tensor_split(members, alphabet - 1)
            first_symbol = 1
        else:
            members = classes[torch.randperm(num_classes, generator=generator)]
            groups = torch.tensor_split(members, alphabet)
            first_symbol = 0
        for symbol, group in enumerate(groups, start=first_symbol):
            codebook[group, column] = symbol
    return codebook


def separation(codebook: torch.Tensor) -> tuple[float, float]:
    """The minimum and the mean, over pairs of classes, of the number of columns in which the two classes differ."""
    differences = (codebook[:, None] != codebook[None]).sum(-1).float()
    off_diagonal = differences[~torch.eye(len(codebook), dtype=torch.bool)]
    return off_diagonal.min().item(), off_diagonal.mean().item()


def codebook(
    num_classes: int, num_columns: int, alphabet: int, seed: int
) -> torch.Tensor:
    """The best separated of CODEBOOK_DRAWS random codebooks drawn from `seed`: the largest minimum, then mean, number of columns in which two classes differ."""
    generator = torch.Generator().manual_seed(seed)
    draws = [
        draw_codebook(num_classes, num_columns, alphabet, generator)
        for _ in range(CODEBOOK_DRAWS)
    ]
    return max(draws, key=separation)
