import torch
import torch.nn as nn

from inference.transforms import (
    active_columns,
    apply_flip_sign,
    apply_transform,
    standardize_f64,
)
from training import distributed


TRANSFORMS = ("identity", "yeo_johnson")
OUTLIER_THRESHOLD = 4.0
MIN_UNIQUE = 4


@torch.no_grad()
def predict(
    model: nn.Module,
    x: torch.Tensor,
    y_train: torch.Tensor,
    edge_index: torch.Tensor,
    pairs: torch.Tensor | None,
    num_test: int,
    device: torch.device,
    num_estimators: int = 8,
    seed: int = 0,
) -> torch.Tensor:
    """Run sequential inference on one graph with O(1) memory in `num_estimators`.

    With `num_estimators == 1`, runs one forward pass on the supplied features unchanged.
    With `num_estimators > 1`, cycles over TRANSFORMS (cached once per graph before sign
    flips on columns with > MIN_UNIQUE finite train values) with OUTLIER_THRESHOLD log
    squashing, fresh feature IDs via `seed + m`, cyclic class-code shifts on node
    classification only (`pairs is None`), and target sign flips on regression. Returns
    the mean test logits on CPU of shape `(num_test, num_outputs)`.
    """
    if num_estimators < 1:
        raise ValueError(f"num_estimators must be positive, got {num_estimators}")
    is_regression = y_train.is_floating_point()
    n_classes = 0 if is_regression else int(y_train.max()) + 1
    edge_dev = edge_index.to(device)
    pairs_dev = None if pairs is None else pairs.to(device)

    if num_estimators == 1:
        with distributed.fork_rng():
            torch.manual_seed(seed)
            raw_logits = model(x.to(device), y_train.to(device), edge_dev, pairs_dev)
        raw_logits = raw_logits[:num_test].float().cpu()
        return raw_logits if is_regression else raw_logits[:, :n_classes]

    num_fit = len(x) if pairs is not None else len(y_train)
    base_x = standardize_f64(x.cpu(), num_fit)
    active_cols = active_columns(base_x, num_fit, MIN_UNIQUE)
    y_train_cpu = y_train.cpu()
    num_transforms = len(TRANSFORMS)

    transform_cache: dict[str, torch.Tensor] = {}
    running_sum: torch.Tensor | None = None

    for m in range(num_estimators):
        t_name = TRANSFORMS[m % num_transforms]
        if t_name not in transform_cache:
            transform_cache[t_name] = apply_transform(
                base_x, num_fit, t_name, active_cols, OUTLIER_THRESHOLD
            )
        x_est = apply_flip_sign(transform_cache[t_name], active_cols, seed + m)

        shift_index = m // num_transforms + m % num_transforms
        flip_y = is_regression and (shift_index % 2 == 1)
        if not is_regression and pairs is None:
            perm = (torch.arange(n_classes) + shift_index) % n_classes
            y_in = perm[y_train_cpu]
        else:
            perm = None
            y_in = -y_train_cpu if flip_y else y_train_cpu

        with distributed.fork_rng():
            torch.manual_seed(seed + m)
            raw_logits = model(x_est.to(device), y_in.to(device), edge_dev, pairs_dev)

        raw_logits = raw_logits[:num_test].float().cpu()
        if is_regression:
            logits_m = raw_logits.flip(-1) if flip_y else raw_logits
        elif perm is not None:
            logits_m = raw_logits[:, perm]
        else:
            logits_m = raw_logits[:, :n_classes]

        running_sum = logits_m if running_sum is None else running_sum + logits_m

    return running_sum / num_estimators
