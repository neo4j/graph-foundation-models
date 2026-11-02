import torch
import torch.nn as nn

from priors.generate_table import TableGenerator


NUM_ROWS = 100
MAX_CLASSES = 10
EMBED_DIM = 128
NUM_HEADS = 8
NUM_INDUCING = 128
NUM_COLUMN_BLOCKS = 3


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


class AttentionBlock(nn.Module):
    """Pre-norm transformer block: queries attend to a context, then pass through a FFN.

    Both steps add their output to their input. 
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

    def forward(self, queries: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """Update `queries` (batch, num_queries, embed_dim) by attention to `context` (batch, num_context, embed_dim).

        Return the updated queries, of the same shape.
        """
        # same layer norm is applied to the queries and the context as in TabICLv2.
        normed_queries = self.attention_norm(queries)
        normed_context = self.attention_norm(context)
        queries = (
            queries
            + self.attention(
                normed_queries, normed_context, normed_context, need_weights=False
            )[0]
        )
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


class TabularFM(nn.Module):
    """Tabular foundation model that predicts the classes of test rows from the train rows of a table, following TabICLv2."""

    def __init__(
        self,
        embed_dim: int = 128,
        max_classes: int = 10,
        num_heads: int = 8,
        num_inducing: int = 128,
        num_column_blocks: int = 3,
    ):
        super().__init__()
        self.cell_embedding = CellEmbedding(embed_dim, max_classes)
        self.column_encoder = ColumnEncoder(
            embed_dim, num_heads, num_inducing, num_column_blocks
        )

    def forward(self, x: torch.Tensor, y_train: torch.Tensor) -> torch.Tensor:
        """Run the model on the table `x` (num_rows, num_columns) whose first rows are the train rows with classes `y_train` (num_train,).

        Return the cell embeddings, of shape (num_rows, num_columns, embed_dim).
        """
        embeddings = self.cell_embedding(x, y_train)
        return self.column_encoder(embeddings, len(y_train))


if __name__ == "__main__":
    table_generator = TableGenerator(num_rows=NUM_ROWS, max_classes=MAX_CLASSES)
    x, y, _, num_train, _ = table_generator.generate()
    tabular_fm = TabularFM(
        embed_dim=EMBED_DIM,
        max_classes=MAX_CLASSES,
        num_heads=NUM_HEADS,
        num_inducing=NUM_INDUCING,
        num_column_blocks=NUM_COLUMN_BLOCKS,
    )
    output = tabular_fm(x, y[:num_train])
    print(x.shape, num_train, output.shape)
    print(output)
