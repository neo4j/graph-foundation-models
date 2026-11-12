import math

import torch
import torch.nn as nn
from torch_geometric.utils import scatter, softmax

from model.tabular_fm import (
    CellEmbedding,
    ColumnEncoder,
    InContextLearner,
    RegressionBins,
    RowEncoder,
)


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
    """TF_graph."""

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


class GraphFM(nn.Module):
    """TabularFM with a NeighborEncoder between TF_row and TF_icl."""

    def __init__(
        self,
        embed_dim: int = 128,
        max_classes: int = 10,
        num_bins: int = 1000,
        num_heads: int = 8,
        num_inducing: int = 128,
        num_column_blocks: int = 3,
        num_cls_tokens: int = 4,
        num_row_blocks: int = 3,
        num_neighbor_blocks: int = 2,
        num_icl_blocks: int = 12,
    ):
        super().__init__()
        self.bins = RegressionBins(num_bins)
        self.cell_embedding = CellEmbedding(embed_dim, max_classes)
        self.column_encoder = ColumnEncoder(
            embed_dim, num_heads, num_inducing, num_column_blocks
        )
        self.row_encoder = RowEncoder(
            embed_dim, num_heads, num_cls_tokens, num_row_blocks
        )
        self.neighbor_encoder = NeighborEncoder(
            num_cls_tokens * embed_dim, num_heads, num_neighbor_blocks
        )
        self.in_context_learner = InContextLearner(
            num_cls_tokens * embed_dim,
            num_heads,
            max_classes,
            num_bins,
            num_icl_blocks,
        )

    def forward(
        self, x: torch.Tensor, y_train: torch.Tensor, edge_index: torch.Tensor
    ) -> torch.Tensor:
        """Run the model on a graph with node features `x` (num_nodes, num_features) and edges `edge_index` (2, num_edges).

        The first nodes are the train nodes, with targets `y_train` (num_train,).
        Return the logits of the test nodes over the classes or over the regression bins
        (see InContextLearner).
        """
        embeddings = self.cell_embedding(x, y_train)
        embeddings = self.column_encoder(embeddings, len(y_train))
        nodes = self.row_encoder(embeddings)
        nodes = self.neighbor_encoder(nodes, edge_index)
        return self.in_context_learner(nodes, y_train)
