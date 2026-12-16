import math
from collections.abc import Callable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import PyTorchModelHubMixin
from torch.utils.checkpoint import checkpoint
from torch_geometric.utils import softmax


NODE_CHUNK = 4096
EDGE_CHUNK = 2**20
PAIR_CHUNK = 65_536


def map_chunks(
    function: Callable[[torch.Tensor], torch.Tensor],
    x: torch.Tensor,
    dim: int,
    size: int,
) -> torch.Tensor:
    """Apply `function` to chunks of at most `size` slices of `x` along `dim`, and concatenate the results along `dim`.

    The slices must be independent in `function`. The results are the same as with one
    chunk, but only one chunk of activations is in memory at a time.
    """
    return torch.cat([function(chunk) for chunk in x.split(size, dim)], dim)


def map_node_chunks(
    function: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor, dim: int = 0
) -> torch.Tensor:
    """Apply `function` to chunks of at most NODE_CHUNK nodes of `x` along `dim` (see map_chunks)."""
    return map_chunks(function, x, dim, NODE_CHUNK)


class TargetEmbedding(nn.Module):
    """Embed the train targets: a lookup table for classes (int targets), a linear layer for regression values (float targets)."""

    def __init__(self, embed_dim: int, max_classes: int):
        super().__init__()
        self.class_embedding = nn.Embedding(max_classes, embed_dim)
        self.value_embedding = nn.Linear(1, embed_dim)

    def forward(self, y_train: torch.Tensor) -> torch.Tensor:
        """Embed the targets `y_train` (...) into (..., embed_dim)."""
        if y_train.is_floating_point():
            return self.value_embedding(y_train[..., None])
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
        """Embed the cells of the node features `x` (num_graphs, num_nodes, num_features), where the first nodes of each graph are its train nodes with targets `y_train` (num_graphs, num_train).

        Return the cell embeddings, of shape (num_graphs, num_nodes, num_features, embed_dim).
        """
        embeddings = self.value_embedding(x.nan_to_num()[..., None])
        embeddings = torch.where(
            x.isnan()[..., None], self.missing_embedding, embeddings
        )
        num_train = y_train.shape[1]
        embeddings[:, :num_train] += self.target_embedding(y_train)[:, :, None]
        return embeddings


class LengthScale(nn.Module):
    """Scale the queries of each head by a learned coefficient times the log of the number of keys, so attention stays sharp over long contexts (Scalable-Softmax)."""

    def __init__(self, num_heads: int):
        super().__init__()
        self.coefficients = nn.Parameter(torch.rand(num_heads))

    def forward(self, queries: torch.Tensor, num_keys: torch.Tensor) -> torch.Tensor:
        """Scale the `queries` (..., num_heads, head_dim) by their number of keys `num_keys`, a tensor that broadcasts to (...)."""
        scale = self.coefficients * num_keys.clamp(min=1).log()[..., None]
        return queries * scale[..., None]


class AttentionBlock(nn.Module):
    """Pre-norm transformer block: queries attend to a context, then pass through a FFN.

    The same norm is applied to the queries and the context, as in TabICLv2. With
    `length_scaling`, the queries are scaled by the context length (see LengthScale). Both
    steps add their output to their input. As in TabICL, the last linear layers of both
    steps start at zero, so the block starts as the identity.
    """

    def __init__(self, embed_dim: int, num_heads: int, length_scaling: bool = False):
        super().__init__()
        self.num_heads = num_heads
        self.attention_norm = nn.RMSNorm(embed_dim)
        self.query_projection = nn.Linear(embed_dim, embed_dim)
        self.key_value_projection = nn.Linear(embed_dim, 2 * embed_dim)
        self.length_scale = LengthScale(num_heads) if length_scaling else None
        self.out_projection = nn.Linear(embed_dim, embed_dim)
        self.feedforward_norm = nn.RMSNorm(embed_dim)
        self.feedforward = nn.Sequential(
            nn.Linear(embed_dim, 2 * embed_dim),
            nn.GELU(),
            nn.Linear(2 * embed_dim, embed_dim),
        )
        for linear in (self.out_projection, self.feedforward[-1]):
            nn.init.zeros_(linear.weight)
            nn.init.zeros_(linear.bias)

    def forward(self, queries: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """Update `queries` (batch, num_queries, embed_dim) by attention to `context` (batch, num_context, embed_dim).

        Return the updated queries, of the same shape.
        """
        batch, num_queries, embed_dim = queries.shape
        head_dim = embed_dim // self.num_heads
        q = self.query_projection(self.attention_norm(queries)).view(
            batch, num_queries, self.num_heads, head_dim
        )
        if self.length_scale is not None:
            q = self.length_scale(q, q.new_tensor(context.shape[1]))
        k, v = (
            self.key_value_projection(self.attention_norm(context))
            .view(batch, -1, 2, self.num_heads, head_dim)
            .unbind(2)
        )
        attended = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        )
        queries = queries + self.out_projection(attended.transpose(1, 2).flatten(2))
        return queries + self.feedforward(self.feedforward_norm(queries))


class InducedSelfAttentionBlock(nn.Module):
    """ISAB in Set Transformer.

    Learnable inducing vectors first attend to the train items of each set, with length
    scaling, which gives a summary of the set. Then all items attend to this summary, in
    chunks of items. O(num_items) time.
    """

    def __init__(self, embed_dim: int, num_heads: int, num_inducing: int):
        super().__init__()
        self.inducing_vectors = nn.Parameter(
            0.02 * torch.randn(num_inducing, embed_dim)
        )
        self.summarize = AttentionBlock(embed_dim, num_heads, length_scaling=True)
        self.broadcast = AttentionBlock(embed_dim, num_heads)

    def forward(self, x: torch.Tensor, num_train: int) -> torch.Tensor:
        """Update the sets `x` (num_sets, num_items, embed_dim), whose first `num_train` items are train items.

        Return the updated items, of the same shape.
        """
        inducing_vectors = self.inducing_vectors.expand(len(x), -1, -1)
        summary = self.summarize(inducing_vectors, x[:, :num_train])
        return map_node_chunks(lambda chunk: self.broadcast(chunk, summary), x, dim=1)


class FeatureBlock(nn.Module):
    """ISAB over the nodes of each feature: the cells of a feature are one set, whose train cells are summarized. The [CLS] tokens are not used."""

    def __init__(
        self, embed_dim: int, num_heads: int, num_inducing: int, num_cls_tokens: int
    ):
        super().__init__()
        self.num_cls_tokens = num_cls_tokens
        self.block = InducedSelfAttentionBlock(embed_dim, num_heads, num_inducing)

    def forward(
        self, tokens: torch.Tensor, num_train: int, edge_index: torch.Tensor
    ) -> torch.Tensor:
        """Update the cells of the node tokens (num_graphs, num_nodes, num_cls_tokens + num_features, embed_dim), whose first `num_train` nodes of each graph are train nodes."""
        cls_tokens, cells = tokens.tensor_split([self.num_cls_tokens], dim=2)
        num_graphs, num_nodes, num_features, embed_dim = cells.shape
        sets = cells.transpose(1, 2).reshape(-1, num_nodes, embed_dim)
        cells = self.block(sets, num_train).view(
            num_graphs, num_features, num_nodes, embed_dim
        )
        return torch.cat([cls_tokens, cells.transpose(1, 2)], dim=2)


class NodeBlock(nn.Module):
    """Self-attention over the tokens of each node, with length scaling, in chunks of nodes."""

    def __init__(self, embed_dim: int, num_heads: int):
        super().__init__()
        self.block = AttentionBlock(embed_dim, num_heads, length_scaling=True)

    def forward(
        self, tokens: torch.Tensor, num_train: int, edge_index: torch.Tensor
    ) -> torch.Tensor:
        """Update the node tokens (num_graphs, num_nodes, num_tokens, embed_dim)."""
        nodes = tokens.flatten(0, 1)
        return map_node_chunks(lambda chunk: self.block(chunk, chunk), nodes).view(
            tokens.shape
        )


class NeighborAttentionBlock(nn.Module):
    """Pre-norm graph transformer block: each node attends to its neighbors, then passes through a FFN.

    A node has one or more tokens, the first `num_cls_tokens` of which are its summary. The
    attention weights of a node pair come from the summaries of the two nodes, and all
    tokens of the source node are passed with these weights, or only its summary with
    `cls_only`, so the memory is linear in the edges and in the tokens. The attention
    scores run in chunks of edges and the FFN in chunks of nodes, so the activations of
    one chunk are in memory at a time. The queries are scaled by the degree of their node
    (see LengthScale). Both steps add their output to their input. As in AttentionBlock, the last linear layers of both steps start at zero,
    so the block starts as the identity. A node without neighbors gets no attention output.
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        num_cls_tokens: int = 1,
        cls_only: bool = False,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.num_cls_tokens = num_cls_tokens
        self.cls_only = cls_only
        self.attention_norm = nn.RMSNorm(embed_dim)
        self.qk_projection = nn.Linear(num_cls_tokens * embed_dim, 2 * embed_dim)
        self.length_scale = LengthScale(num_heads)
        self.value_projection = nn.Linear(embed_dim, embed_dim)
        self.out_projection = nn.Linear(embed_dim, embed_dim)
        self.feedforward_norm = nn.RMSNorm(embed_dim)
        self.feedforward = nn.Sequential(
            nn.Linear(embed_dim, 2 * embed_dim),
            nn.GELU(),
            nn.Linear(2 * embed_dim, embed_dim),
        )
        for linear in (self.out_projection, self.feedforward[-1]):
            nn.init.zeros_(linear.weight)
            nn.init.zeros_(linear.bias)

    def forward(
        self, tokens: torch.Tensor, num_train: int, edge_index: torch.Tensor
    ) -> torch.Tensor:
        """Update the node tokens (num_graphs, num_nodes, num_tokens, embed_dim) by attention of each target node to its source nodes in `edge_index` (2, num_edges), which numbers the nodes of all graphs in order.

        Return the updated node tokens, of the same shape.
        """
        nodes = tokens.flatten(0, 1)
        if self.cls_only:
            cls_tokens, cells = nodes.tensor_split([self.num_cls_tokens], dim=1)
            nodes = torch.cat([self.attend(cls_tokens, edge_index), cells], dim=1)
        else:
            nodes = self.attend(nodes, edge_index)
        return nodes.view(tokens.shape)

    def attend(self, tokens: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Update all the node tokens (num_nodes, num_tokens, embed_dim) over the edges `edge_index` (2, num_edges)."""
        source, target = edge_index
        num_nodes, num_tokens, embed_dim = tokens.shape
        head_dim = embed_dim // self.num_heads
        normed = self.attention_norm(tokens)
        queries, keys = (
            self.qk_projection(normed[:, : self.num_cls_tokens].flatten(1))
            .view(num_nodes, 2, self.num_heads, head_dim)
            .unbind(1)
        )
        degrees = torch.bincount(target, minlength=num_nodes).to(queries.dtype)
        queries = self.length_scale(queries, degrees)
        values = self.value_projection(normed).view(
            num_nodes, num_tokens, self.num_heads, head_dim
        )
        scores = map_chunks(
            lambda edges: (queries[edges[:, 1]] * keys[edges[:, 0]]).sum(dim=-1),
            edge_index.T,
            0,
            EDGE_CHUNK,
        ) / math.sqrt(head_dim)
        weights = softmax(scores, target, num_nodes=num_nodes)
        attended = torch.cat(
            [
                torch.sparse.mm(
                    torch.sparse_coo_tensor(
                        edge_index.flip(0), weights[:, head], (num_nodes, num_nodes)
                    ),
                    values[:, :, head].flatten(1),
                ).view(num_nodes, num_tokens, head_dim)
                for head in range(self.num_heads)
            ],
            dim=-1,
        )
        tokens = tokens + self.out_projection(attended)
        return map_node_chunks(
            lambda chunk: chunk + self.feedforward(self.feedforward_norm(chunk)), tokens
        )


ENCODER_ROUND = ("feature", "node", "cls_neighbor")


class NodeEncoder(nn.Module):
    """Turn the cell embeddings into node embeddings with `num_rounds` rounds of the blocks of ENCODER_ROUND, in order.

    Each node gets learnable [CLS] tokens before its cells, and each feature gets a random
    ID to avoid feature collapse. A FeatureBlock runs over the nodes of each feature, a
    NodeBlock over the tokens of each node, a NeighborAttentionBlock over the edges and a
    "cls_neighbor" block over the edges with the [CLS] tokens only. The [CLS] tokens stay
    through all blocks. Their outputs are normalized and concatenated into one embedding
    per node.
    With `checkpoint_blocks`, the blocks recompute their activations in the backward pass,
    which saves memory on large graphs in exchange for compute.
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        num_inducing: int,
        num_cls_tokens: int,
        num_rounds: int,
    ):
        super().__init__()
        self.feature_id_projection = nn.Linear(embed_dim // 4, embed_dim)
        self.cls_tokens = nn.Parameter(
            nn.init.trunc_normal_(torch.empty(num_cls_tokens, embed_dim), std=0.02)
        )
        self.blocks = nn.ModuleList(
            self.build_block(name, embed_dim, num_heads, num_inducing, num_cls_tokens)
            for name in num_rounds * ENCODER_ROUND
        )
        self.norm = nn.RMSNorm(embed_dim)
        self.checkpoint_blocks = False

    @staticmethod
    def build_block(
        name: str,
        embed_dim: int,
        num_heads: int,
        num_inducing: int,
        num_cls_tokens: int,
    ) -> nn.Module:
        """The block of ENCODER_ROUND named `name`."""
        if name == "feature":
            return FeatureBlock(embed_dim, num_heads, num_inducing, num_cls_tokens)
        if name == "node":
            return NodeBlock(embed_dim, num_heads)
        return NeighborAttentionBlock(
            embed_dim, num_heads, num_cls_tokens, cls_only=name == "cls_neighbor"
        )

    def add_feature_ids(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Add a feature ID to all cell embeddings (num_graphs, num_nodes, num_features, embed_dim) of each feature of each graph.

        The IDs are drawn again at each forward pass, no feature order dependency.
        A learnable projection maps them into the embedding space.
        """
        feature_ids = torch.randn(
            embeddings.shape[0],
            embeddings.shape[2],
            self.feature_id_projection.in_features,
            device=embeddings.device,
        )
        return embeddings + self.feature_id_projection(feature_ids)[:, None]

    def forward(
        self, embeddings: torch.Tensor, num_train: int, edge_index: torch.Tensor
    ) -> torch.Tensor:
        """Turn the cell embeddings (num_graphs, num_nodes, num_features, embed_dim), whose first `num_train` nodes of each graph are train nodes, into node embeddings with the edges `edge_index` (2, num_edges) over the nodes of all graphs in order.

        Return the node embeddings, of shape (num_graphs, num_nodes, num_cls_tokens * embed_dim).
        """
        cls_tokens = self.cls_tokens.expand(*embeddings.shape[:2], -1, -1)
        tokens = torch.cat([cls_tokens, self.add_feature_ids(embeddings)], dim=2)
        for block in self.blocks:
            if self.checkpoint_blocks and torch.is_grad_enabled():
                tokens = checkpoint(
                    block, tokens, num_train, edge_index, use_reentrant=False
                )
            else:
                tokens = block(tokens, num_train, edge_index)
        return self.norm(tokens[:, :, : len(self.cls_tokens)]).flatten(2)


class InContextLearner(nn.Module):
    """Train items get the embedding of their target, then transformer blocks run over all items, the nodes or the node pairs of a graph.

    All items attend only to the train items, with length scaling, so test items do not
    affect each other through the transformer blocks. Neighbor attention blocks can run
    between the transformer blocks when the items are nodes (see forward). An MLP maps the
    normalized test items to logits over the classes and over the regression bins, and
    the task selects one of the two.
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
            AttentionBlock(embed_dim, num_heads, length_scaling=True)
            for _ in range(num_blocks)
        )
        self.norm = nn.RMSNorm(embed_dim)
        self.head = nn.Sequential(
            nn.Linear(embed_dim, 2 * embed_dim),
            nn.GELU(),
            nn.Linear(2 * embed_dim, max_classes + num_bins),
        )

    def forward(
        self,
        items: torch.Tensor,
        y_train: torch.Tensor,
        edge_index: torch.Tensor | None = None,
        neighbor_blocks: Sequence[nn.Module] = (),
    ) -> torch.Tensor:
        """Predict the test items from the item embeddings (num_graphs, num_items, embed_dim), where the first items of each graph are its train items with targets `y_train` (num_graphs, num_train).

        When the items are nodes with edges `edge_index` (2, num_edges) over the nodes of all
        graphs in order, the `neighbor_blocks` (NeighborAttentionBlock) update the items over
        the edges, spaced evenly between the transformer blocks. Return the logits of the test
        items over the classes (num_graphs, num_test, max_classes), or over the bins
        (num_graphs, num_test, num_bins) for a regression target.
        """
        num_train = y_train.shape[1]
        items = torch.cat(
            [
                items[:, :num_train] + self.target_embedding(y_train),
                items[:, num_train:],
            ],
            dim=1,
        )
        spacing = len(self.blocks) // (len(neighbor_blocks) + 1)
        positions = {
            spacing * (i + 1): block for i, block in enumerate(neighbor_blocks)
        }
        for i, block in enumerate(self.blocks, 1):
            items = block(items, items[:, :num_train])
            if i in positions:
                items = positions[i](items[:, :, None], num_train, edge_index)[:, :, 0]
        logits = self.head(self.norm(items[:, num_train:]))
        if y_train.is_floating_point():
            return logits[..., self.max_classes :]
        return logits[..., : self.max_classes]


class PairEncoder(nn.Module):
    """One embedding per node pair, a linear map of the product and the sum of the two node embeddings, so it is symmetric in the two nodes.

    The product and the sum lose no information but the order: coordinate by
    coordinate, they are the two roots of t^2 - (a + b) t + ab = 0, so the unordered pair
    {a, b} is determined.
    """

    def __init__(self, embed_dim: int):
        super().__init__()
        self.projection = nn.Linear(2 * embed_dim, embed_dim)

    def forward(self, nodes: torch.Tensor, pairs: torch.Tensor) -> torch.Tensor:
        """Embed the `pairs` (num_graphs, 2, num_pairs) of nodes of each graph with embeddings `nodes` (num_graphs, num_nodes, embed_dim).

        Return the pair embeddings (num_graphs, num_pairs, embed_dim).
        """
        graphs = torch.arange(len(nodes), device=nodes.device)[:, None]
        u, v = nodes[graphs, pairs[:, 0]], nodes[graphs, pairs[:, 1]]
        return self.projection(torch.cat([u * v, u + v], dim=-1))


class GraphFM(
    nn.Module,
    PyTorchModelHubMixin,
    library_name="neogfm",
    repo_url="https://github.com/neo4j/graph-foundation-models",
    pipeline_tag="graph-ml",
    license="apache-2.0",
):
    """Graph foundation model that predicts the targets of the test nodes, or of the test node pairs, from the train ones in context.

    The cells of the node features are embedded (CellEmbedding) and encoded into node
    embeddings (NodeEncoder). An InContextLearner predicts the targets, which are classes
    or a standardized regression target predicted over `bins`. Neighbor attention blocks
    update the node embeddings over the edges: for a node task inside the
    InContextLearner, between its transformer blocks, and for a link task before a
    PairEncoder turns the node embeddings into pair embeddings, which the same
    InContextLearner predicts.
    The Hub mixin adds `from_pretrained`, `save_pretrained` and `push_to_hub`, which store
    the weights as safetensors and the arguments of `__init__` as config.json.
    """

    def __init__(
        self,
        embed_dim: int = 128,
        max_classes: int = 10,
        num_bins: int = 1000,
        num_heads: int = 8,
        num_encoder_heads: int = 4,
        num_inducing: int = 128,
        num_cls_tokens: int = 4,
        num_encoder_rounds: int = 3,
        num_neighbor_blocks: int = 2,
        num_icl_blocks: int = 12,
    ):
        super().__init__()
        self.bins = RegressionBins(num_bins)
        self.cell_embedding = CellEmbedding(embed_dim, max_classes)
        self.node_encoder = NodeEncoder(
            embed_dim,
            num_encoder_heads,
            num_inducing,
            num_cls_tokens,
            num_encoder_rounds,
        )
        self.neighbor_blocks = nn.ModuleList(
            NeighborAttentionBlock(num_cls_tokens * embed_dim, num_heads)
            for _ in range(num_neighbor_blocks)
        )
        self.pair_encoder = PairEncoder(num_cls_tokens * embed_dim)
        self.in_context_learner = InContextLearner(
            num_cls_tokens * embed_dim,
            num_heads,
            max_classes,
            num_bins,
            num_icl_blocks,
        )

    def encode_nodes(
        self, x: torch.Tensor, node_targets: torch.Tensor, edge_index: torch.Tensor
    ) -> torch.Tensor:
        """The node embeddings (num_graphs, num_nodes, embed_dim) of the graphs with node features `x` (num_graphs, num_nodes, num_features) and edges `edge_index` (2, num_edges), before the neighbor blocks.

        The first nodes of each graph are its train nodes, with `node_targets`
        (num_graphs, num_train). With no targets, all nodes are observed.
        """
        num_observed = node_targets.shape[1] or x.shape[1]
        embeddings = self.cell_embedding(x, node_targets)
        return self.node_encoder(embeddings, num_observed, edge_index)

    def aggregate(
        self, nodes: torch.Tensor, num_observed: int, edge_index: torch.Tensor
    ) -> torch.Tensor:
        """Update the node embeddings `nodes` (num_graphs, num_nodes, embed_dim) over the edges `edge_index` (2, num_edges) with the neighbor blocks."""
        for block in self.neighbor_blocks:
            nodes = block(nodes[:, :, None], num_observed, edge_index)[:, :, 0]
        return nodes

    def embed_nodes(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        node_targets: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """The node embeddings (num_graphs, num_nodes, embed_dim) of the graphs with node features `x` (num_graphs, num_nodes, num_features) and edges `edge_index` (2, num_edges), after the encoder and neighbor blocks.

        When `node_targets` (num_graphs, num_train) is given, the first nodes of each
        graph are its train nodes and keep their target embeddings. With no targets,
        all nodes are observed.
        """
        if node_targets is None:
            node_targets = torch.empty(x.shape[0], 0, dtype=torch.long, device=x.device)
        nodes = self.encode_nodes(x, node_targets, edge_index)
        num_observed = (
            x.shape[1] if node_targets.shape[1] == 0 else node_targets.shape[1]
        )
        return self.aggregate(nodes, num_observed, edge_index)

    def pair_logits(
        self, nodes: torch.Tensor, y_train: torch.Tensor, pairs: torch.Tensor
    ) -> torch.Tensor:
        """The logits over the two classes of the `pairs` (num_graphs, 2, num_pairs) of nodes with embeddings `nodes` (num_graphs, num_nodes, embed_dim), after the first context pairs of each graph with labels `y_train` (num_graphs, num_train), 1 for an edge.

        The pairs after the context are scored in chunks of PAIR_CHUNK, each with the context.
        """
        num_train = y_train.shape[1]
        context = self.pair_encoder(nodes, pairs[:, :, :num_train])
        return torch.cat(
            [
                self.in_context_learner(
                    torch.cat([context, self.pair_encoder(nodes, chunk)], dim=1),
                    y_train,
                ).contiguous()
                for chunk in pairs[:, :, num_train:].split(PAIR_CHUNK, dim=2)
            ],
            dim=1,
        )

    def forward(
        self,
        x: torch.Tensor,
        y_train: torch.Tensor,
        edge_index: torch.Tensor,
        pairs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run the model on graphs of the same numbers of nodes and features, with node features `x` (num_graphs, num_nodes, num_features) and edges `edge_index` (2, num_edges) that number the nodes of all graphs in order.

        For a node task, the first nodes of each graph are its train nodes, with targets
        `y_train` (num_graphs, num_train), and the logits of the test nodes are returned, over
        the classes or over the regression bins (see InContextLearner). For a link task,
        `pairs` (num_graphs, 2, num_pairs) are node pairs of each graph, the first of which
        are the context pairs with labels `y_train` (num_graphs, num_train), 1 for an edge. No
        node has a target, all nodes are observed, and the logits of the other pairs over the
        classes are returned.
        One graph can be given without the graph dimension, and its logits come without it.
        """
        if x.dim() == 2:
            pairs = None if pairs is None else pairs[None]
            return self(x[None], y_train[None], edge_index, pairs)[0]
        if pairs is None:
            nodes = self.encode_nodes(x, y_train, edge_index)
            return self.in_context_learner(
                nodes, y_train, edge_index, self.neighbor_blocks
            )
        nodes = self.embed_nodes(x, edge_index)
        return self.pair_logits(nodes, y_train, pairs)
