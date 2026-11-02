import torch
import torch.nn as nn

from priors.generate_table import TableGenerator

NUM_ROWS = 100
MAX_CLASSES = 10
EMBED_DIM = 128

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


class TabularFM(nn.Module):
    """Tabular foundation model that predicts the classes of test rows from the train rows of a table, following TabICLv2."""

    def __init__(self, embed_dim: int = 128, max_classes: int = 10):
        super().__init__()
        self.cell_embedding = CellEmbedding(embed_dim, max_classes)

    def forward(self, x: torch.Tensor, y_train: torch.Tensor) -> torch.Tensor:
        """Run the model on the table `x` (num_rows, num_columns) whose first rows are the train rows with classes `y_train` (num_train,).

        Return the cell embeddings, of shape (num_rows, num_columns, embed_dim).
        """
        return self.cell_embedding(x, y_train)


if __name__ == "__main__":
    table_generator = TableGenerator(num_rows=NUM_ROWS, max_classes=MAX_CLASSES)
    x, y, _, num_train, _ = table_generator.generate()
    tabular_fm = TabularFM(embed_dim=EMBED_DIM, max_classes=MAX_CLASSES)
    output = tabular_fm(x, y[:num_train])
    print(x.shape, num_train, output.shape)
    print(output)
