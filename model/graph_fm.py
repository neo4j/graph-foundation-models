import math
from collections.abc import Callable

import torch
import torch.nn as nn
from torch_geometric.utils import scatter, softmax


NODE_CHUNK = 4096


def map_node_chunks(
    function: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor, dim: int = 0
) -> torch.Tensor:
    """Apply `function` to chunks of at most NODE_CHUNK nodes of `x` along `dim`, and concatenate the results along `dim`.

    The nodes must be independent in `function`. The results are the same as with one chunk,
    but only one chunk of activations is in memory at a time.
    """
    return torch.cat([function(chunk) for chunk in x.split(NODE_CHUNK, dim)], dim)


class TargetEmbedding(nn.Module):
    """Embed the train targets: a lookup table for classes (int targets), a linear layer for regression values (float targets)."""

    def __init__(self, embed_dim: int, max_classes: int):
        super().__init__()
        self.class_embedding = nn.Embedding(max_classes, embed_dim)
        self.value_embedding = nn.Linear(1, embed_dim)

    def forward(self, y_train: torch.Tensor) -> torch.Tensor:
        """Embed the targets `y_train` (num_train,) into (num_train, embed_dim)."""
        if y_train.is_floating_point():
            return self.value_embedding(y_train[:, None])
        return self.class_embedding(y_train)


class RegressionBins(nn.Module):
    """Bins of a standardized regression target, with equal mass under the standard normal.

    The borders are the quantiles. The center of a bin is the mean of the standard normal inside it.
    The model predicts a regression target as a distribution over the bins.
    """

    def __init__(self, num_bins: int):
        super().__init__()
        normal = torch.distributions.Normal(0.0, 1.0)
        borders = normal.icdf(torch.arange(1, num_bins) / num_bins)
        densities = torch.cat(
            [torch.zeros(1), normal.log_prob(borders).exp(), torch.zeros(1)]
        )
        self.register_buffer("borders", borders)
        self.register_buffer("centers", num_bins * (densities[:-1] - densities[1:]))

    def index(self, y: torch.Tensor) -> torch.Tensor:
        """The bin of each target value."""
        return torch.bucketize(y, self.borders)

    def mean(self, probs: torch.Tensor) -> torch.Tensor:
        """The mean of the bin probabilities (num_test, num_bins), as a point prediction."""
        return probs @ self.centers


class CellEmbedding(nn.Module):
    """Embed each cell, one feature value of one node, into a vector.

    Each value gets a linear encoder, shared by all features. A missing value (NaN) gets a
    learned missing embedding. The cells of a train node all get the target embedding of
    the node.
    """

    def __init__(self, embed_dim: int, max_classes: int):
        super().__init__()
        self.value_embedding = nn.Linear(1, embed_dim)
        self.missing_embedding = nn.Parameter(torch.zeros(embed_dim))
        self.target_embedding = TargetEmbedding(embed_dim, max_classes)

    def forward(self, x: torch.Tensor, y_train: torch.Tensor) -> torch.Tensor:
        """Embed the cells of the node features `x` (num_nodes, num_features), where the first nodes are the train nodes with targets `y_train` (num_train,).

        Return the cell embeddings, of shape (num_nodes, num_features, embed_dim).
        """
        embeddings = self.value_embedding(x.nan_to_num()[..., None])
        embeddings = torch.where(
            x.isnan()[..., None], self.missing_embedding, embeddings
        )
        num_train = len(y_train)
        embeddings[:num_train] += self.target_embedding(y_train)[:, None]
        return embeddings


class AttentionBlock(nn.Module):
    """Pre-norm transformer block: queries attend to a context, then pass through a FFN.

    Both steps add their output to their input. As in TabICL, the last linear layers of
    both steps start at zero, so the block starts as the identity.
    """

    def __init__(self, embed_dim: int, num_heads: int):
        super().__init__()
        self.attention_norm = nn.LayerNorm(embed_dim)
        self.attention = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.feedforward_norm = nn.LayerNorm(embed_dim)
        self.feedforward = nn.Sequential(
            nn.Linear(embed_dim, 2 * embed_dim),
            nn.GELU(),
            nn.Linear(2 * embed_dim, embed_dim),
        )
        for linear in (self.attention.out_proj, self.feedforward[-1]):
            nn.init.zeros_(linear.weight)
            nn.init.zeros_(linear.bias)

    def forward(self, queries: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """Update `queries` (batch, num_queries, embed_dim) by attention to `context` (batch, num_context, embed_dim).

        Return the updated queries, of the same shape.
        """
        # same layer norm is applied to the queries and the context as in TabICLv2.
        normed_queries = self.attention_norm(queries)
        normed_context = self.attention_norm(context)
        attended, _ = self.attention(
            normed_queries, normed_context, normed_context, need_weights=False
        )
        queries = queries + attended
        return queries + self.feedforward(self.feedforward_norm(queries))


class InducedSelfAttentionBlock(nn.Module):
    """ISAB in Set Transformer.

    Learnable inducing vectors first attend to the train items of each set, which gives a
    summary of the set. Then all items attend to this summary, in chunks of items. O(num_items) time.
    """

    def __init__(self, embed_dim: int, num_heads: int, num_inducing: int):
        super().__init__()
        self.inducing_vectors = nn.Parameter(
            0.02 * torch.randn(num_inducing, embed_dim)
        )
        self.summarize = AttentionBlock(embed_dim, num_heads)
        self.broadcast = AttentionBlock(embed_dim, num_heads)

    def forward(self, x: torch.Tensor, num_train: int) -> torch.Tensor:
        """Update the sets `x` (num_sets, num_items, embed_dim), whose first `num_train` items are train items.

        Return the updated items, of the same shape.
        """
        inducing_vectors = self.inducing_vectors.expand(len(x), -1, -1)
        summary = self.summarize(inducing_vectors, x[:, :num_train])
        return map_node_chunks(lambda chunk: self.broadcast(chunk, summary), x, dim=1)


class FeatureEncoder(nn.Module):
    """Each feature is a set of cells, one per node, and ISABs run over the nodes of each feature. So each cell embedding depends on the train cells of its feature."""

    def __init__(
        self, embed_dim: int, num_heads: int, num_inducing: int, num_blocks: int
    ):
        super().__init__()
        self.blocks = nn.ModuleList(
            InducedSelfAttentionBlock(embed_dim, num_heads, num_inducing)
            for _ in range(num_blocks)
        )

    def forward(self, embeddings: torch.Tensor, num_train: int) -> torch.Tensor:
        """Update the cell embeddings (num_nodes, num_features, embed_dim), whose first `num_train` nodes are train nodes.

        Return the updated cell embeddings, of the same shape.
        """
        features = embeddings.transpose(0, 1)
        for block in self.blocks:
            features = block(features, num_train)
        return features.transpose(0, 1)


class NodeEncoder(nn.Module):
    """Learnable [CLS] tokens are put before the cells of each node, and transformer blocks run over the cells of each node.

    Each feature gets a random ID to avoid feature collapse.
    The outputs of the [CLS] tokens are normalized and concatenated into one embedding per node.
    The nodes are encoded in chunks.
    """

    def __init__(
        self, embed_dim: int, num_heads: int, num_cls_tokens: int, num_blocks: int
    ):
        super().__init__()
        self.feature_id_projection = nn.Linear(embed_dim // 4, embed_dim)
        self.cls_tokens = nn.Parameter(
            nn.init.trunc_normal_(
                torch.empty(num_cls_tokens, embed_dim), std=0.02
            )  # aligned with tabiclv2
        )
        self.blocks = nn.ModuleList(
            AttentionBlock(embed_dim, num_heads) for _ in range(num_blocks)
        )
        self.norm = nn.LayerNorm(embed_dim)

    def add_feature_ids(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Add a feature ID to all cell embeddings (num_nodes, num_features, embed_dim) of each feature.

        The IDs are drawn again at each forward pass, no feature order dependency.
        A learnable projection maps them into the embedding space.
        """
        # possibly reuse at batch-level?
        feature_ids = torch.randn(
            embeddings.shape[1],
            self.feature_id_projection.in_features,
            device=embeddings.device,
        )
        return embeddings + self.feature_id_projection(feature_ids)

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Turn the cell embeddings (num_nodes, num_features, embed_dim) into node embeddings.

        Return the node embeddings, of shape (num_nodes, num_cls_tokens * embed_dim).
        """
        return map_node_chunks(self.encode_nodes, self.add_feature_ids(embeddings))

    def encode_nodes(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Turn the cell embeddings with feature IDs (num_nodes, num_features, embed_dim) into node embeddings (num_nodes, num_cls_tokens * embed_dim)."""
        cls_tokens = self.cls_tokens.expand(len(embeddings), -1, -1)
        tokens = torch.cat([cls_tokens, embeddings], dim=1)
        for block in self.blocks:
            tokens = block(tokens, tokens)
        return self.norm(tokens[:, : len(self.cls_tokens)]).flatten(1)


class InContextLearner(nn.Module):
    """Train items get the embedding of their target, then transformer blocks run over all items, the nodes or the node pairs of a graph.

    All items attend only to the train items, so test items do not affect each other.
    An MLP maps the normalized test items to logits over the classes and over the
    regression bins, and the task selects one of the two.
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        max_classes: int,
        num_bins: int,
        num_blocks: int,
    ):
        super().__init__()
        self.max_classes = max_classes
        self.target_embedding = TargetEmbedding(embed_dim, max_classes)
        self.blocks = nn.ModuleList(
            AttentionBlock(embed_dim, num_heads) for _ in range(num_blocks)
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Sequential(
            nn.Linear(embed_dim, 2 * embed_dim),
            nn.GELU(),
            nn.Linear(2 * embed_dim, max_classes + num_bins),
        )

    def forward(self, items: torch.Tensor, y_train: torch.Tensor) -> torch.Tensor:
        """Predict the test items from the item embeddings (num_items, embed_dim), where the first items are the train items with targets `y_train` (num_train,).

        Return the logits of the test items over the classes (num_test, max_classes), or
        over the bins (num_test, num_bins) for a regression target.
        """
        num_train = len(y_train)
        items = torch.cat(
            [items[:num_train] + self.target_embedding(y_train), items[num_train:]]
        )[None]
        for block in self.blocks:
            items = block(items, items[:, :num_train])
        logits = self.head(self.norm(items[0, num_train:]))
        if y_train.is_floating_point():
            return logits[:, self.max_classes :]
        return logits[:, : self.max_classes]


class NeighborAttentionBlock(nn.Module):
    """Pre-norm graph transformer block: each node attends to its neighbors, then passes through a FFN.

    Both steps add their output to their input. As in AttentionBlock, the last linear layers of
    both steps start at zero, so the block starts as the identity. A node without neighbors
    gets no attention output.
    """

    def __init__(self, embed_dim: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.attention_norm = nn.LayerNorm(embed_dim)
        self.qkv_projection = nn.Linear(embed_dim, 3 * embed_dim)
        self.out_projection = nn.Linear(embed_dim, embed_dim)
        self.feedforward_norm = nn.LayerNorm(embed_dim)
        self.feedforward = nn.Sequential(
            nn.Linear(embed_dim, 2 * embed_dim),
            nn.GELU(),
            nn.Linear(2 * embed_dim, embed_dim),
        )
        for linear in (self.out_projection, self.feedforward[-1]):
            nn.init.zeros_(linear.weight)
            nn.init.zeros_(linear.bias)

    def forward(self, nodes: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Update the node embeddings (num_nodes, embed_dim) by attention of each target node to its source nodes in `edge_index` (2, num_edges).

        Return the updated node embeddings, of the same shape.
        """
        source, target = edge_index
        num_nodes, embed_dim = nodes.shape
        head_dim = embed_dim // self.num_heads
        qkv = self.qkv_projection(self.attention_norm(nodes))
        queries, keys, values = qkv.view(num_nodes, 3, self.num_heads, head_dim).unbind(
            1
        )
        scores = (queries[target] * keys[source]).sum(dim=-1) / math.sqrt(head_dim)
        weights = softmax(scores, target, num_nodes=num_nodes)
        messages = weights[..., None] * values[source]
        attended = scatter(messages, target, dim=0, dim_size=num_nodes, reduce="sum")
        nodes = nodes + self.out_projection(attended.flatten(1))
        return nodes + self.feedforward(self.feedforward_norm(nodes))


class NeighborEncoder(nn.Module):
    """Blocks of neighbor attention over the node embeddings (see NeighborAttentionBlock)."""

    def __init__(self, embed_dim: int, num_heads: int, num_blocks: int):
        super().__init__()
        self.blocks = nn.ModuleList(
            NeighborAttentionBlock(embed_dim, num_heads) for _ in range(num_blocks)
        )

    def forward(self, nodes: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Update the node embeddings (num_nodes, embed_dim) with the edges `edge_index` (2, num_edges).

        Return the updated node embeddings, of the same shape.
        """
        for block in self.blocks:
            nodes = block(nodes, edge_index)
        return nodes


class PairEncoder(nn.Module):
    """One embedding per node pair, from the node embeddings and the edges, symmetric in the two nodes.

    The embedding is a linear map of the product and the sum of the two node embeddings, the
    sum of the embeddings of their common neighbors, the log degrees of the two nodes (their
    sum and their absolute difference) and the log count of the common neighbors.
    """

    def __init__(self, embed_dim: int):
        super().__init__()
        self.projection = nn.Linear(3 * embed_dim + 3, embed_dim)

    def forward(
        self, nodes: torch.Tensor, edge_index: torch.Tensor, pairs: torch.Tensor
    ) -> torch.Tensor:
        """Embed the `pairs` (2, num_pairs) of nodes with embeddings `nodes` (num_nodes, embed_dim) and edges `edge_index` (2, num_edges).

        Return the pair embeddings (num_pairs, embed_dim).
        """
        adjacency = nodes.new_zeros(len(nodes), len(nodes))
        adjacency[edge_index[0], edge_index[1]] = 1
        log_degrees = adjacency.sum(dim=1).log1p()
        u, v = pairs
        common = adjacency[u] * adjacency[v]
        counts = torch.stack(
            [
                log_degrees[u] + log_degrees[v],
                (log_degrees[u] - log_degrees[v]).abs(),
                common.sum(dim=1).log1p(),
            ],
            dim=1,
        )
        return self.projection(
            torch.cat(
                [nodes[u] * nodes[v], nodes[u] + nodes[v], common @ nodes, counts],
                dim=1,
            )
        )


class GraphFM(nn.Module):
    """Graph foundation model that predicts the targets of the test nodes, or of the test node pairs, from the train ones in context.

    The cells of the node features are embedded (CellEmbedding), encoded over the nodes of
    each feature (FeatureEncoder) and over the cells of each node (NodeEncoder), then over
    the edges (NeighborEncoder). For a link task, a PairEncoder turns the node embeddings
    into pair embeddings. An InContextLearner predicts the targets, which are classes or a
    standardized regression target predicted over `bins`.
    """

    def __init__(
        self,
        embed_dim: int = 128,
        max_classes: int = 10,
        num_bins: int = 1000,
        num_heads: int = 8,
        num_inducing: int = 128,
        num_feature_blocks: int = 3,
        num_cls_tokens: int = 4,
        num_node_blocks: int = 3,
        num_neighbor_blocks: int = 2,
        num_icl_blocks: int = 12,
    ):
        super().__init__()
        self.bins = RegressionBins(num_bins)
        self.cell_embedding = CellEmbedding(embed_dim, max_classes)
        self.feature_encoder = FeatureEncoder(
            embed_dim, num_heads, num_inducing, num_feature_blocks
        )
        self.node_encoder = NodeEncoder(
            embed_dim, num_heads, num_cls_tokens, num_node_blocks
        )
        self.neighbor_encoder = NeighborEncoder(
            num_cls_tokens * embed_dim, num_heads, num_neighbor_blocks
        )
        self.pair_encoder = PairEncoder(num_cls_tokens * embed_dim)
        self.in_context_learner = InContextLearner(
            num_cls_tokens * embed_dim,
            num_heads,
            max_classes,
            num_bins,
            num_icl_blocks,
        )

    def forward(
        self,
        x: torch.Tensor,
        y_train: torch.Tensor,
        edge_index: torch.Tensor,
        pairs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run the model on a graph with node features `x` (num_nodes, num_features) and edges `edge_index` (2, num_edges).

        For a node task, the first nodes are the train nodes, with targets `y_train`
        (num_train,), and the logits of the test nodes are returned, over the classes or over
        the regression bins (see InContextLearner). For a link task, `pairs` (2, num_pairs)
        are node pairs, the first of which are the context pairs with labels `y_train`
        (num_train,), 1 for an edge. No node has a target, all nodes are observed, and the
        logits of the other pairs over the classes are returned.
        """
        if pairs is None:
            node_targets, num_observed = y_train, len(y_train)
        else:
            node_targets, num_observed = y_train[:0], len(x)
        embeddings = self.cell_embedding(x, node_targets)
        embeddings = self.feature_encoder(embeddings, num_observed)
        nodes = self.node_encoder(embeddings)
        nodes = self.neighbor_encoder(nodes, edge_index)
        items = nodes if pairs is None else self.pair_encoder(nodes, edge_index, pairs)
        return self.in_context_learner(items, y_train)
