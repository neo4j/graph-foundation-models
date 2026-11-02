import torch
import torch.nn as nn

from priors.generate_table import TableGenerator


NUM_ROWS = 100
MAX_CLASSES = 10
EMBED_DIM = 128
NUM_HEADS = 8
NUM_INDUCING = 128
NUM_COLUMN_BLOCKS = 3
NUM_CLS_TOKENS = 4
NUM_ROW_BLOCKS = 3
ROPE_BASE = 100_000.0


class CellEmbedding(nn.Module):
    """Embed each cell of a table into a vector.

    Each value gets a linear encoder, shared by all columns.
    The cells of a train row all get the target embedding of the row.
    """

    def __init__(self, embed_dim: int, max_classes: int):
        super().__init__()
        self.value_embedding = nn.Linear(1, embed_dim)
        self.target_embedding = nn.Embedding(max_classes, embed_dim)

    def forward(self, x: torch.Tensor, y_train: torch.Tensor) -> torch.Tensor:
        """Embed the cells of the table `x` (num_rows, num_columns), where the first rows are the train rows with classes `y_train` (num_train,).

        Return the cell embeddings, of shape (num_rows, num_columns, embed_dim).
        """
        embeddings = self.value_embedding(x[..., None])
        num_train = len(y_train)
        embeddings[:num_train] += self.target_embedding(y_train)[:, None]
        return embeddings


def apply_rope(x: torch.Tensor, base: float) -> torch.Tensor:
    """Rotary position embedding (RoPE) of `x` (..., num_tokens, head_dim), as in TabICL.

    Neighboring features (0, 1), (2, 3), ... form pairs. At token position p, pair i is
    rotated by the angle p * base^(-i / (head_dim / 2)). So the dot product of two rotated
    vectors depends on their relative position.
    """
    half = x.shape[-1] // 2
    frequencies = base ** (-torch.arange(half, device=x.device) / half)
    angles = torch.arange(x.shape[-2], device=x.device)[:, None] * frequencies
    sin, cos = angles.sin(), angles.cos()
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)


class MultiheadAttention(nn.Module):
    """MHA of queries to a context, with RoPE on the queries and keys if `rope_base` is given."""

    def __init__(self, embed_dim: int, num_heads: int, rope_base: float | None):
        super().__init__()
        self.num_heads = num_heads
        self.rope_base = rope_base
        self.query_projection = nn.Linear(embed_dim, embed_dim)
        self.key_value_projection = nn.Linear(embed_dim, 2 * embed_dim)
        self.output_projection = nn.Linear(embed_dim, embed_dim)

    def forward(self, queries: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """Attend from `queries` (batch, num_queries, embed_dim) to `context` (batch, num_context, embed_dim).

        Return the attention output, of shape (batch, num_queries, embed_dim).
        """
        q = self.query_projection(queries)
        k, v = self.key_value_projection(context).chunk(2, dim=-1)
        q, k, v = (
            t.unflatten(-1, (self.num_heads, -1)).transpose(1, 2) for t in (q, k, v)
        )
        if self.rope_base is not None:
            q, k = apply_rope(q, self.rope_base), apply_rope(k, self.rope_base)
        output = nn.functional.scaled_dot_product_attention(q, k, v)
        return self.output_projection(output.transpose(1, 2).flatten(2))


class AttentionBlock(nn.Module):
    """Pre-norm transformer block: queries attend to a context, then pass through a FFN.

    Both steps add their output to their input. As in TabICL, the last linear layers of
    both steps start at zero, so the block starts as the identity.
    """

    def __init__(self, embed_dim: int, num_heads: int, rope_base: float | None = None):
        super().__init__()
        self.attention_norm = nn.LayerNorm(embed_dim)
        self.attention = MultiheadAttention(embed_dim, num_heads, rope_base)
        self.feedforward_norm = nn.LayerNorm(embed_dim)
        self.feedforward = nn.Sequential(
            nn.Linear(embed_dim, 2 * embed_dim),
            nn.GELU(),
            nn.Linear(2 * embed_dim, embed_dim),
        )
        for linear in (self.attention.output_projection, self.feedforward[-1]):
            nn.init.zeros_(linear.weight)
            nn.init.zeros_(linear.bias)

    def forward(self, queries: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """Update `queries` (batch, num_queries, embed_dim) by attention to `context` (batch, num_context, embed_dim).

        Return the updated queries, of the same shape.
        """
        # same layer norm is applied to the queries and the context as in TabICLv2.
        normed_queries = self.attention_norm(queries)
        normed_context = self.attention_norm(context)
        queries = queries + self.attention(normed_queries, normed_context)
        return queries + self.feedforward(self.feedforward_norm(queries))


class InducedSelfAttentionBlock(nn.Module):
    """ISAB in Set Transformer.

    Learnable inducing vectors first attend to the train items of each set, which gives a
    summary of the set. Then all items attend to this summary. O(num_items) time.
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
        return self.broadcast(x, summary)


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

    The attention uses RoPE over the token positions, so that columns with similar cell embeddings can still be told apart.
    The outputs of the [CLS] tokens are normalized and concatenated into one embedding per row.
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        num_cls_tokens: int,
        num_blocks: int,
        rope_base: float,
    ):
        super().__init__()
        self.cls_tokens = nn.Parameter(
            nn.init.trunc_normal_(torch.empty(num_cls_tokens, embed_dim), std=0.02) # aligned with tabiclv2
        )
        self.blocks = nn.ModuleList(
            AttentionBlock(embed_dim, num_heads, rope_base) for _ in range(num_blocks)
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Turn the cell embeddings (num_rows, num_columns, embed_dim) into row embeddings.

        Return the row embeddings, of shape (num_rows, num_cls_tokens * embed_dim).
        """
        cls_tokens = self.cls_tokens.expand(len(embeddings), -1, -1)
        tokens = torch.cat([cls_tokens, embeddings], dim=1)
        for block in self.blocks:
            tokens = block(tokens, tokens)
        return self.norm(tokens[:, : len(self.cls_tokens)]).flatten(1)


class TabularFM(nn.Module):
    """Tabular foundation model that predicts the classes of test rows from the train rows of a table, following TabICLv2."""

    def __init__(
        self,
        embed_dim: int = 128,
        max_classes: int = 10,
        num_heads: int = 8,
        num_inducing: int = 128,
        num_column_blocks: int = 3,
        num_cls_tokens: int = 4,
        num_row_blocks: int = 3,
        rope_base: float = 100_000.0,
    ):
        super().__init__()
        self.cell_embedding = CellEmbedding(embed_dim, max_classes)
        self.column_encoder = ColumnEncoder(
            embed_dim, num_heads, num_inducing, num_column_blocks
        )
        self.row_encoder = RowEncoder(
            embed_dim, num_heads, num_cls_tokens, num_row_blocks, rope_base
        )

    def forward(self, x: torch.Tensor, y_train: torch.Tensor) -> torch.Tensor:
        """Run the model on the table `x` (num_rows, num_columns) whose first rows are the train rows with classes `y_train` (num_train,).

        Return the row embeddings, of shape (num_rows, num_cls_tokens * embed_dim).
        """
        embeddings = self.cell_embedding(x, y_train)
        embeddings = self.column_encoder(embeddings, len(y_train))
        return self.row_encoder(embeddings)


if __name__ == "__main__":
    table_generator = TableGenerator(num_rows=NUM_ROWS, max_classes=MAX_CLASSES)
    x, y, _, num_train, _ = table_generator.generate()
    tabular_fm = TabularFM(
        embed_dim=EMBED_DIM,
        max_classes=MAX_CLASSES,
        num_heads=NUM_HEADS,
        num_inducing=NUM_INDUCING,
        num_column_blocks=NUM_COLUMN_BLOCKS,
        num_cls_tokens=NUM_CLS_TOKENS,
        num_row_blocks=NUM_ROW_BLOCKS,
        rope_base=ROPE_BASE,
    )
    output = tabular_fm(x, y[:num_train])
    print(x.shape, num_train, output.shape)
    print(output)
