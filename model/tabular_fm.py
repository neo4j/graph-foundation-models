from collections.abc import Callable

import torch
import torch.nn as nn


ROW_CHUNK = 4096


def map_row_chunks(
    function: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor, dim: int = 0
) -> torch.Tensor:
    """Apply `function` to chunks of at most ROW_CHUNK rows of `x` along `dim`, and concatenate the results along `dim`.

    The rows must be independent in `function`. The results are the same as with one chunk,
    but only one chunk of activations is in memory at a time.
    """
    return torch.cat([function(chunk) for chunk in x.split(ROW_CHUNK, dim)], dim)


class TargetEmbedding(nn.Module):
    """Embed the targets of the train rows: a lookup table for classes (int targets), a linear layer for regression values (float targets)."""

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
        """The mean of the bin probabilities (num_rows, num_bins), as a point prediction."""
        return probs @ self.centers


class CellEmbedding(nn.Module):
    """Embed each cell of a table into a vector.

    Each value gets a linear encoder, shared by all columns. A missing cell (NaN) gets a
    learned missing embedding. The cells of a train row all get the target embedding
    of the row.
    """

    def __init__(self, embed_dim: int, max_classes: int):
        super().__init__()
        self.value_embedding = nn.Linear(1, embed_dim)
        self.missing_embedding = nn.Parameter(torch.zeros(embed_dim))
        self.target_embedding = TargetEmbedding(embed_dim, max_classes)

    def forward(self, x: torch.Tensor, y_train: torch.Tensor) -> torch.Tensor:
        """Embed the cells of the table `x` (num_rows, num_columns), where the first rows are the train rows with targets `y_train` (num_train,).

        Return the cell embeddings, of shape (num_rows, num_columns, embed_dim).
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
        return map_row_chunks(lambda chunk: self.broadcast(chunk, summary), x, dim=1)


class ColumnEncoder(nn.Module):
    """TF_col. Each column is a set of cells, and ISABs run over the rows of each column. So each cell embedding depends on the train cells of its column."""

    def __init__(
        self, embed_dim: int, num_heads: int, num_inducing: int, num_blocks: int
    ):
        super().__init__()
        self.blocks = nn.ModuleList(
            InducedSelfAttentionBlock(embed_dim, num_heads, num_inducing)
            for _ in range(num_blocks)
        )

    def forward(self, embeddings: torch.Tensor, num_train: int) -> torch.Tensor:
        """Update the cell embeddings (num_rows, num_columns, embed_dim), whose first `num_train` rows are train rows.

        Return the updated cell embeddings, of the same shape.
        """
        columns = embeddings.transpose(0, 1)
        for block in self.blocks:
            columns = block(columns, num_train)
        return columns.transpose(0, 1)


class RowEncoder(nn.Module):
    """TF_row. Learnable [CLS] tokens are put before the cells of each row, and transformer blocks run over the cells of each row.

    Each column gets a random ID to avoid feature collapse.
    The outputs of the [CLS] tokens are normalized and concatenated into one embedding per row.
    The rows are encoded in chunks.
    """

    def __init__(
        self, embed_dim: int, num_heads: int, num_cls_tokens: int, num_blocks: int
    ):
        super().__init__()
        self.column_id_projection = nn.Linear(embed_dim // 4, embed_dim)
        self.cls_tokens = nn.Parameter(
            nn.init.trunc_normal_(
                torch.empty(num_cls_tokens, embed_dim), std=0.02
            )  # aligned with tabiclv2
        )
        self.blocks = nn.ModuleList(
            AttentionBlock(embed_dim, num_heads) for _ in range(num_blocks)
        )
        self.norm = nn.LayerNorm(embed_dim)

    def add_column_ids(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Add a column ID to all cell embeddings (num_rows, num_columns, embed_dim) of each column.

        The IDs are drawn again at each forward pass, no column order dependency.
        A learnable projection maps them into the embedding space.
        """
        # possibly reuse at batch-level?
        column_ids = torch.randn(
            embeddings.shape[1],
            self.column_id_projection.in_features,
            device=embeddings.device,
        )
        return embeddings + self.column_id_projection(column_ids)

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Turn the cell embeddings (num_rows, num_columns, embed_dim) into row embeddings.

        Return the row embeddings, of shape (num_rows, num_cls_tokens * embed_dim).
        """
        return map_row_chunks(self.encode_rows, self.add_column_ids(embeddings))

    def encode_rows(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Turn the cell embeddings with column IDs (num_rows, num_columns, embed_dim) into row embeddings (num_rows, num_cls_tokens * embed_dim)."""
        cls_tokens = self.cls_tokens.expand(len(embeddings), -1, -1)
        tokens = torch.cat([cls_tokens, embeddings], dim=1)
        for block in self.blocks:
            tokens = block(tokens, tokens)
        return self.norm(tokens[:, : len(self.cls_tokens)]).flatten(1)


class InContextLearner(nn.Module):
    """TF_icl. Train rows get the embedding of their target, then transformer blocks run over the rows of the table.

    All rows attend only to the train rows, so test rows do not affect each other.
    An MLP maps the normalized test rows to logits over the classes and over the
    regression bins, and the task of the table selects one of the two.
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

    def forward(self, rows: torch.Tensor, y_train: torch.Tensor) -> torch.Tensor:
        """Predict the test rows from the row embeddings (num_rows, embed_dim), where the first rows are the train rows with targets `y_train` (num_train,).

        Return the logits of the test rows over the classes (num_test, max_classes), or
        over the bins (num_test, num_bins) for a regression target.
        """
        num_train = len(y_train)
        rows = torch.cat(
            [rows[:num_train] + self.target_embedding(y_train), rows[num_train:]]
        )[None]
        for block in self.blocks:
            rows = block(rows, rows[:, :num_train])
        logits = self.head(self.norm(rows[0, num_train:]))
        if y_train.is_floating_point():
            return logits[:, self.max_classes :]
        return logits[:, : self.max_classes]


class TabularFM(nn.Module):
    """Tabular foundation model that predicts the targets of test rows from the train rows of a table.

    The targets are classes, or a standardized regression target predicted over `bins`.
    """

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
        self.in_context_learner = InContextLearner(
            num_cls_tokens * embed_dim,
            num_heads,
            max_classes,
            num_bins,
            num_icl_blocks,
        )

    def forward(self, x: torch.Tensor, y_train: torch.Tensor) -> torch.Tensor:
        """Run the model on the table `x` (num_rows, num_columns) whose first rows are the train rows with targets `y_train` (num_train,).

        Return the logits of the test rows over the classes or over the regression bins
        (see InContextLearner).
        """
        embeddings = self.cell_embedding(x, y_train)
        embeddings = self.column_encoder(embeddings, len(y_train))
        rows = self.row_encoder(embeddings)
        return self.in_context_learner(rows, y_train)
