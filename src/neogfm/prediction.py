import torch

from neogfm.ensemble import embed, predict
from neogfm.graph_fm import GraphFM
from neogfm.transforms import load_features


@torch.no_grad()
def predict_nodes(
    model: GraphFM,
    x: torch.Tensor,
    edge_index: torch.Tensor,
    y_train: torch.Tensor,
    train_index: torch.Tensor,
    test_index: torch.Tensor,
    num_estimators: int = 8,
    seed: int = 0,
) -> torch.Tensor:
    """Predict the targets of the test nodes of one graph from the train nodes in context, on the device of `model`.

    Args:
        model: the pretrained model.
        x: node features (num_nodes, num_features), NaN for a missing value.
        edge_index: edges (2, num_edges), used as given. The model was trained on
            undirected graphs, so give both directions of each edge.
        y_train: targets of the train nodes (num_train,): integer classes, or float
            values for regression.
        train_index: indices of the train nodes (num_train,).
        test_index: indices of the test nodes (num_test,). The other nodes stay in the
            graph without a target.
        num_estimators: members of the ensemble (see ensemble.predict), 1 for one
            forward pass.
        seed: seed of the feature IDs and of the ensemble.

    Returns:
        For classes, the probabilities (num_test, num_classes) of the classes of
        `y_train` in sorted order, as in `y_train.unique()`. For regression, the mean of
        the predicted distribution of each test node (num_test,), in the units of
        `y_train`.
    """
    num_nodes, num_train = len(x), len(train_index)
    other = torch.ones(num_nodes, dtype=torch.bool)
    other[train_index] = False
    other[test_index] = False
    order = torch.cat([train_index, test_index, other.nonzero().flatten()])
    node_ids = torch.empty_like(order)
    node_ids[order] = torch.arange(num_nodes)
    x = load_features(x[order].float(), num_train)
    is_regression = y_train.is_floating_point()
    if is_regression:
        mean, std = y_train.float().mean(), y_train.float().std()
        y = (y_train.float() - mean) / std
    else:
        y = y_train.unique(return_inverse=True)[1]
    device = next(model.parameters()).device
    logits = predict(
        model,
        x,
        y,
        node_ids[edge_index],
        None,
        len(test_index),
        device,
        num_estimators,
        seed,
    )
    if is_regression:
        return model.bins.mean(logits.to(device).softmax(dim=1)).cpu() * std + mean
    return logits.softmax(dim=1)


@torch.no_grad()
def predict_links(
    model: GraphFM,
    x: torch.Tensor,
    edge_index: torch.Tensor,
    context_pairs: torch.Tensor,
    context_labels: torch.Tensor,
    query_pairs: torch.Tensor,
    num_estimators: int = 8,
    seed: int = 0,
) -> torch.Tensor:
    """Predict whether the query node pairs of one graph are edges from the labeled context pairs, on the device of `model`.

    Args:
        model: the pretrained model.
        x: node features (num_nodes, num_features), NaN for a missing value.
        edge_index: observed edges (2, num_edges), used as given. Give both directions
            of each edge, and leave out the edges of the context and query pairs.
        context_pairs: context node pairs (2, num_context), edges and non-edges.
        context_labels: labels of the context pairs (num_context,), 1 for an edge and 0
            for a non-edge.
        query_pairs: node pairs to predict (2, num_queries).
        num_estimators: members of the ensemble (see ensemble.predict), 1 for one
            forward pass.
        seed: seed of the feature IDs and of the ensemble.

    Returns:
        The probability that each query pair is an edge (num_queries,).
    """
    logits = predict(
        model,
        load_features(x.float(), len(x)),
        context_labels.long(),
        edge_index,
        torch.cat([context_pairs, query_pairs], dim=1),
        query_pairs.shape[1],
        next(model.parameters()).device,
        num_estimators,
        seed,
    )
    return logits.softmax(dim=1)[:, 1]


@torch.no_grad()
def embed_nodes(
    model: GraphFM, x: torch.Tensor, edge_index: torch.Tensor, seed: int = 0
) -> torch.Tensor:
    """Embed all nodes of one graph without targets, on the device of `model`, for use in any downstream model.

    Args:
        model: the pretrained model.
        x: node features (num_nodes, num_features), NaN for a missing value.
        edge_index: edges (2, num_edges), used as given. Give both directions of each
            edge.
        seed: seed of the feature IDs.

    Returns:
        The node embeddings (num_nodes, num_cls_tokens * embed_dim), from one forward
        pass of the node encoder and the neighbor blocks (see ensemble.embed).
    """
    device = next(model.parameters()).device
    return embed(model, load_features(x.float(), len(x)), edge_index, device, seed=seed)
