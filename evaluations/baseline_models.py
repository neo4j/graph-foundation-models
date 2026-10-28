"""Baseline models: a linear model, a two-layer MLP and a two-layer GraphSAGE.

The linear model reads full tensors of rows. MLP and GraphSAGE read their data from a
function `batches(split, rng)`. A batch is the model inputs and the targets of the rows (or
nodes) the model outputs, and `rng` shuffles the train batches. `row_batches` makes
mini-batches of rows, and `full_batches` makes one batch per split, such as a whole graph.

Each model selects one hyperparameter with `score(val_prediction)`, which must be higher for
better predictions: the inverse regularization strength of the linear model, the learning
rate of MLP and GraphSAGE. Predictions are class probabilities for classification and values
for regression.

- LinearModel: ridge regression in closed form, or multinomial logistic regression with
  L-BFGS on the full batch. The objectives are the scikit-learn ones:
  0.5 * ||w||² + C * sum of losses.
- Model, the base of MLP and GraphSAGE: AdamW on mini-batches with early stopping on the
  val score. Classification uses cross-entropy. Regression uses the squared error on targets
  standardized with train statistics.
"""

import copy
from collections.abc import Callable, Iterable

import numpy as np
import torch
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer
from torch import Tensor, nn
from torch.nn.functional import cross_entropy, mse_loss
from torch_geometric.nn import SAGEConv
from torch_geometric.utils import to_torch_csr_tensor


INVERSE_REGULARIZATIONS = (1e-3, 1e-2, 1e-1, 1.0, 10.0)
LEARNING_RATES = (1e-3, 1e-4)
HIDDEN = 512
DROPOUT = 0.2
WEIGHT_DECAY = 1e-5
BATCH_ROWS = 4096
PREDICT_ROWS = 65536
MLP_EPOCHS, MLP_PATIENCE = 200, 20
SAGE_EPOCHS, SAGE_PATIENCE = 500, 50

Batch = tuple[tuple[Tensor, ...], np.ndarray]
Batches = Callable[[str, np.random.Generator | None], Iterable[Batch]]
Score = Callable[[np.ndarray], float]


def raw_feature_preprocessor(categorical: np.ndarray) -> ColumnTransformer:
    """Map numerical features to a normal distribution. One-hot encode categorical features.

    Many numerical features have a heavy tail. Linear models fail on them as they are. A
    missing numerical value gets the median and a missing indicator; a missing category is
    its own category.
    """
    return ColumnTransformer(
        [
            (
                "numerical",
                make_pipeline(
                    SimpleImputer(strategy="median", add_indicator=True),
                    QuantileTransformer(output_distribution="normal", random_state=0),
                ),
                np.flatnonzero(~categorical),
            ),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                np.flatnonzero(categorical),
            ),
        ],
        sparse_threshold=0,
    )


def output_dim(regression: bool, y_train: np.ndarray) -> int:
    return 1 if regression else len(np.unique(y_train))


def adjacency(edge_index: Tensor, n_nodes: int) -> Tensor:
    """A whole graph as a sparse matrix for GraphSAGE, so no per-edge message is stored."""
    return to_torch_csr_tensor(edge_index.flip(0), size=(n_nodes, n_nodes))


def preprocessed(preprocessor, X: np.ndarray, device: str) -> Tensor:
    """The rows after a fitted preprocessor, as a float tensor on the device."""
    return torch.from_numpy(preprocessor.transform(X).astype(np.float32)).to(device)


def row_batches(x: dict[str, Tensor], y: dict[str, np.ndarray]) -> Batches:
    """Mini-batches of the rows of each split."""

    def batches(split: str, rng: np.random.Generator | None = None) -> Iterable[Batch]:
        order = (
            rng.permutation(len(y[split]))
            if rng is not None
            else np.arange(len(y[split]))
        )
        for start in range(0, len(order), BATCH_ROWS):
            rows = order[start : start + BATCH_ROWS]
            yield (x[split][rows],), y[split][rows]

    return batches


def full_batches(
    inputs: dict[str, tuple[Tensor, ...]], y: dict[str, np.ndarray]
) -> Batches:
    """One batch per split with all its inputs, such as a whole graph."""

    def batches(split: str, rng: np.random.Generator | None = None) -> Iterable[Batch]:
        yield inputs[split], y[split]

    return batches


class LinearModel:
    """Ridge regression or multinomial logistic regression on full-batch rows."""

    def __init__(self, regression: bool):
        self.regression = regression

    def fit(
        self, x_train: Tensor, y_train: np.ndarray, x_val: Tensor, score: Score
    ) -> "LinearModel":
        if not self.regression:
            self.classes_, y_train = np.unique(y_train, return_inverse=True)
        best = -np.inf
        for C in INVERSE_REGULARIZATIONS:
            fit = self._fit_ridge if self.regression else self._fit_logistic
            self.weight, self.bias = fit(x_train, y_train, C)
            value = score(self.predict(x_val))
            if value > best:
                best, weights = value, (self.weight, self.bias)
        self.weight, self.bias = weights
        return self

    def _fit_ridge(self, x: Tensor, y: np.ndarray, C: float) -> tuple[Tensor, Tensor]:
        y = torch.as_tensor(y, dtype=torch.float32, device=x.device)
        x_mean, y_mean = x.mean(dim=0), y.mean()
        x = x - x_mean
        penalty = torch.eye(x.shape[1], device=x.device) / C
        weight = torch.linalg.solve(x.T @ x + penalty, x.T @ (y - y_mean))
        return weight, y_mean - x_mean @ weight

    def _fit_logistic(
        self, x: Tensor, codes: np.ndarray, C: float
    ) -> tuple[Tensor, Tensor]:
        y = torch.as_tensor(codes, device=x.device)
        n_rows, n_features = x.shape
        weight = torch.zeros(
            n_features, len(self.classes_), device=x.device, requires_grad=True
        )
        bias = torch.zeros(len(self.classes_), device=x.device, requires_grad=True)
        optimizer = torch.optim.LBFGS(
            [weight, bias],
            max_iter=1000,
            tolerance_grad=1e-6,
            line_search_fn="strong_wolfe",
        )
        penalty = 0.5 / (C * n_rows)

        def closure() -> Tensor:
            optimizer.zero_grad()
            loss = cross_entropy(x @ weight + bias, y) + penalty * weight.square().sum()
            loss.backward()
            return loss

        optimizer.step(closure)
        return weight.detach(), bias.detach()

    @torch.no_grad()
    def predict(self, x: Tensor) -> np.ndarray:
        outputs = []
        for start in range(0, len(x), PREDICT_ROWS):
            logits = x[start : start + PREDICT_ROWS] @ self.weight + self.bias
            outputs.append(logits if self.regression else torch.softmax(logits, dim=1))
        return torch.cat(outputs).cpu().numpy()


class Model(nn.Module):
    """The base of MLP and GraphSAGE: training with early stopping, and prediction."""

    def fit(
        self,
        batches: Batches,
        y_train: np.ndarray,
        regression: bool,
        score: Score,
        seed: int,
        max_epochs: int,
        patience: int,
    ) -> "Model":
        self.regression = regression
        if regression:
            self.y_mean, self.y_std = float(y_train.mean()), float(y_train.std())
        else:
            self.classes_ = np.unique(y_train)
        best = -np.inf
        for learning_rate in LEARNING_RATES:
            value, state = self._fit_learning_rate(
                batches, learning_rate, score, seed, max_epochs, patience
            )
            if value > best:
                best, best_state = value, state
        self.load_state_dict(best_state)
        return self

    def _fit_learning_rate(
        self,
        batches: Batches,
        learning_rate: float,
        score: Score,
        seed: int,
        max_epochs: int,
        patience: int,
    ) -> tuple[float, dict]:
        torch.manual_seed(seed)
        for module in self.modules():
            if module is not self and hasattr(module, "reset_parameters"):
                module.reset_parameters()
        optimizer = torch.optim.AdamW(
            self.parameters(), lr=learning_rate, weight_decay=WEIGHT_DECAY
        )
        rng = np.random.default_rng(seed)
        best, bad_epochs = -np.inf, 0
        for _ in range(max_epochs):
            self.train()
            for inputs, y in batches("train", rng):
                optimizer.zero_grad()
                self._loss(self(*inputs), y).backward()
                optimizer.step()
            value = score(self.predict(batches, "val"))
            if value > best:
                best, bad_epochs, state = value, 0, copy.deepcopy(self.state_dict())
            else:
                bad_epochs += 1
                if bad_epochs == patience:
                    break
        return best, state

    def _loss(self, outputs: Tensor, y: np.ndarray) -> Tensor:
        device = outputs.device
        if self.regression:
            target = torch.as_tensor(
                (y - self.y_mean) / self.y_std, dtype=torch.float32
            )
            return mse_loss(outputs.squeeze(1), target.to(device))
        return cross_entropy(
            outputs, torch.as_tensor(np.searchsorted(self.classes_, y), device=device)
        )

    @torch.no_grad()
    def predict(self, batches: Batches, split: str) -> np.ndarray:
        self.eval()
        outputs = []
        for inputs, _ in batches(split, None):
            output = self(*inputs)
            if self.regression:
                output = output.squeeze(1) * self.y_std + self.y_mean
            else:
                output = torch.softmax(output, dim=1)
            outputs.append(output.cpu())
        return torch.cat(outputs).numpy()


class MLP(Model):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(in_dim, HIDDEN),
            nn.ReLU(),
            nn.Dropout(DROPOUT),
            nn.Linear(HIDDEN, out_dim),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.layers(x)


class GraphSAGE(Model):
    """
    With `entity_dim`, the first nodes get an input vector of their own (an entity embedding)
    instead of their raw features.
    """

    def __init__(self, in_dim: int, out_dim: int, entity_dim: int | None = None):
        super().__init__()
        self.input = nn.Linear(in_dim, HIDDEN)
        self.entity_input = nn.Linear(entity_dim, HIDDEN) if entity_dim else None
        self.convs = nn.ModuleList([SAGEConv(HIDDEN, HIDDEN), SAGEConv(HIDDEN, HIDDEN)])
        self.head = nn.Linear(HIDDEN, out_dim)
        self.dropout = nn.Dropout(DROPOUT)

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        nodes: Tensor,
        entity_x: Tensor | None = None,
    ) -> Tensor:
        h = self.dropout(torch.relu(self.input(x)))
        if entity_x is not None:
            entity_h = self.dropout(torch.relu(self.entity_input(entity_x)))
            h = torch.cat([entity_h, h[len(entity_x) :]])
        for conv in self.convs:
            h = self.dropout(torch.relu(conv(h, edge_index)))
        return self.head(h[nodes])
