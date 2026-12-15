import torch
import torch.nn as nn

from neogfm.graph_fm import GraphFM
from neogfm.transforms import (
    MAX_FEATURES,
    active_columns,
    apply_flip_sign,
    apply_transform,
    codebook,
    min_columns,
    pca_features,
    standardize_f64,
)


TRANSFORMS = ("identity", "yeo_johnson")
OUTLIER_THRESHOLD = 4.0
MIN_UNIQUE = 4


def fork_rng():
    """A context that restores the random state of the CPU, and of the current GPU if there is one, on exit.

    torch.random.fork_rng alone would initialize and fork every GPU of the machine.
    """
    devices = [torch.cuda.current_device()] if torch.cuda.is_available() else []
    return torch.random.fork_rng(devices=devices)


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

    Features of more than MAX_FEATURES columns, passed as loaded, have two
    representations: their PCA_DIMS principal components, fit on the train nodes, or on
    all nodes for link tasks, and the columns as loaded. With `num_estimators == 1`,
    runs one forward pass on the supplied features, the standardized principal
    components for wide features. With `num_estimators > 1`, cycles over TRANSFORMS
    (cached once per graph and representation before sign flips on columns with
    > MIN_UNIQUE finite train values) with OUTLIER_THRESHOLD log squashing and, in
    step with them, over the representations, so the principal components get the
    identity and the raw columns the Yeo-Johnson transform, with fresh feature IDs via
    `seed + m`, cyclic class-code shifts on node classification only (`pairs is None`),
    and target sign flips on regression. Returns the mean test logits on CPU of shape
    `(num_test, num_outputs)`.

    Node classification with more classes than the model has class embeddings uses an
    error-correcting output code: the members solve the columns of a codebook with
    `num_estimators` columns, or the minimum number of columns if that is more, with
    the ensemble pipeline above on the symbols. The returned logits are the sum over
    the columns of the log-probability of the symbol of each class.
    """
    is_regression = y_train.is_floating_point()
    n_classes = 0 if is_regression else int(y_train.max()) + 1
    alphabet = model.in_context_learner.max_classes
    codes = None
    if not is_regression and pairs is None and n_classes > alphabet:
        num_columns = max(num_estimators, min_columns(n_classes, alphabet))
        codes = codebook(n_classes, num_columns, alphabet, seed)
        num_estimators = num_columns
    edge_dev = edge_index.to(device)
    pairs_dev = None if pairs is None else pairs.to(device)
    num_fit = len(x) if pairs is not None else len(y_train)
    x = x.cpu()
    representations = [x]
    if x.shape[1] > MAX_FEATURES:
        representations = [pca_features(x, num_fit), x]

    if num_estimators == 1 and codes is None:
        x_in = representations[0]
        if len(representations) > 1:
            x_in = standardize_f64(x_in, num_fit).float()
        with fork_rng():
            torch.manual_seed(seed)
            raw_logits = model(x_in.to(device), y_train.to(device), edge_dev, pairs_dev)
        raw_logits = raw_logits[:num_test].float().cpu()
        return raw_logits if is_regression else raw_logits[:, :n_classes]

    base_xs = [standardize_f64(r, num_fit) for r in representations]
    active_cols = [active_columns(b, num_fit, MIN_UNIQUE) for b in base_xs]
    y_train_cpu = y_train.cpu()
    num_transforms = len(TRANSFORMS)

    transform_cache: dict[tuple[int, int], torch.Tensor] = {}
    running_sum: torch.Tensor | None = None

    for m in range(num_estimators):
        t_index = m % num_transforms
        r_index = m % len(base_xs)
        if (r_index, t_index) not in transform_cache:
            transform_cache[r_index, t_index] = apply_transform(
                base_xs[r_index],
                num_fit,
                TRANSFORMS[t_index],
                active_cols[r_index],
                OUTLIER_THRESHOLD,
            )
        x_est = apply_flip_sign(
            transform_cache[r_index, t_index], active_cols[r_index], seed + m
        )

        shift_index = m // num_transforms + m % num_transforms
        flip_y = is_regression and (shift_index % 2 == 1)
        if codes is not None:
            perm = (torch.arange(alphabet) + shift_index) % alphabet
            y_in = perm[codes[y_train_cpu, m]]
        elif not is_regression and pairs is None:
            perm = (torch.arange(n_classes) + shift_index) % n_classes
            y_in = perm[y_train_cpu]
        else:
            perm = None
            y_in = -y_train_cpu if flip_y else y_train_cpu

        with fork_rng():
            torch.manual_seed(seed + m)
            raw_logits = model(x_est.to(device), y_in.to(device), edge_dev, pairs_dev)

        raw_logits = raw_logits[:num_test].float().cpu()
        if is_regression:
            logits_m = raw_logits.flip(-1) if flip_y else raw_logits
        elif codes is not None:
            logits_m = raw_logits[:, perm].log_softmax(1)[:, codes[:, m]]
        elif perm is not None:
            logits_m = raw_logits[:, perm]
        else:
            logits_m = raw_logits[:, :n_classes]

        running_sum = logits_m if running_sum is None else running_sum + logits_m

    return running_sum if codes is not None else running_sum / num_estimators


@torch.no_grad()
def embed(
    model: GraphFM,
    x: torch.Tensor,
    edge_index: torch.Tensor,
    device: torch.device,
    y_train: torch.Tensor | None = None,
    folds: int = 1,
    seed: int = 0,
) -> torch.Tensor:
    """Embed all nodes of one graph without the InContextLearner.

    Features with more than MAX_FEATURES columns are reduced to their standardized
    PCA_DIMS principal components, fit on the train nodes, or on all nodes when no
    targets are given.

    With `y_train` None or empty, or with `folds == 1`, runs one forward pass with
    feature IDs drawn from `seed`. Train nodes keep their target embeddings when
    `y_train` is given.

    With `y_train` given and `folds > 1`, splits the train nodes into `folds`
    hold-out folds drawn from `seed`. Each fold labels all train nodes except the
    held-out chunk and runs with the same feature IDs drawn from `seed`. Each train
    node gets its embedding from the fold where it was held out, and each remaining
    node gets the mean of its embeddings across all folds.

    When integer `y_train` has more classes than the model has class embeddings,
    encodes the classes with a codebook of `min_columns` columns and averages the
    embeddings across the columns.

    Returns a float32 tensor on CPU of shape `(num_nodes, embed_dim)`.
    """
    if y_train is not None and len(y_train) == 0:
        y_train = None
    num_nodes = len(x)
    num_fit = num_nodes if y_train is None else len(y_train)
    x_in = x.cpu()
    if x_in.shape[1] > MAX_FEATURES:
        x_in = standardize_f64(pca_features(x_in, num_fit), num_fit).float()
    edge_dev = edge_index.to(device)

    if y_train is not None and not y_train.is_floating_point():
        n_classes = int(y_train.max()) + 1
        alphabet = model.in_context_learner.max_classes
        if n_classes > alphabet:
            codes = codebook(
                n_classes, min_columns(n_classes, alphabet), alphabet, seed
            )
            y_cpu = y_train.cpu()
            return torch.stack(
                [
                    embed(model, x_in, edge_dev, device, codes[y_cpu, c], folds, seed)
                    for c in range(codes.shape[1])
                ]
            ).mean(0)

    x_dev = x_in.to(device)

    if y_train is None or folds == 1:
        targets = None if y_train is None else y_train[None].to(device)
        with fork_rng():
            torch.manual_seed(seed)
            embeddings = model.embed_nodes(x_dev[None], edge_dev, targets)[0]
        return embeddings.float().cpu()

    num_train = len(y_train)
    if folds > num_train:
        raise ValueError(f"{folds} folds, more than {num_train} train nodes")

    generator = torch.Generator().manual_seed(seed)
    chunks = torch.tensor_split(torch.randperm(num_train, generator=generator), folds)
    test_nodes = torch.arange(num_train, num_nodes)
    y_train_dev = y_train.to(device)
    embeddings = torch.zeros(num_nodes, model.node_encoder.cls_tokens.numel())

    for m, held_out in enumerate(chunks):
        labeled = torch.cat([c for i, c in enumerate(chunks) if i != m])
        num_labeled = len(labeled)
        perm_dev = torch.cat([labeled, held_out, test_nodes]).to(device)
        inv_perm = torch.empty_like(perm_dev)
        inv_perm[perm_dev] = torch.arange(num_nodes, device=device)
        with fork_rng():
            torch.manual_seed(seed)
            fold_emb = model.embed_nodes(
                x_dev[perm_dev][None],
                inv_perm[edge_dev],
                y_train_dev[perm_dev[:num_labeled]][None],
            )[0]
        fold_emb = fold_emb.float().cpu()
        embeddings[held_out] = fold_emb[num_labeled:num_train]
        embeddings[num_train:] += fold_emb[num_train:]

    embeddings[num_train:] /= folds
    return embeddings
