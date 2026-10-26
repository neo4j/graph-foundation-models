"""Neural baselines: a two-layer MLP on rows and a two-layer GraphSAGE on nodes.

Both train with AdamW on mini-batches and stop early on the val score. Classification uses
cross-entropy and returns class probabilities. Regression uses the squared error on targets
standardized with train statistics and returns values on the original scale. As for the
linear models, the learning rate is selected on val.

A batch is a tuple of model inputs and the targets of the rows (or nodes) the model outputs.
A GraphSAGE batch names the output nodes, and can give the first nodes a vector of their own,
for an entity whose embedding replaces its raw features.
"""

import copy
from collections.abc import Callable, Iterable

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn.functional import cross_entropy, mse_loss
from torch_geometric.nn import SAGEConv

HIDDEN = 512
DROPOUT = 0.2
WEIGHT_DECAY = 1e-5
LEARNING_RATES = (1e-3, 1e-4)
BATCH_ROWS = 4096
MLP_EPOCHS, MLP_PATIENCE = 200, 20
SAGE_EPOCHS, SAGE_PATIENCE = 500, 50

Batch = tuple[tuple[Tensor, ...], np.ndarray]
Batches = Callable[[], Iterable[Batch]]


class MLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(in_dim, HIDDEN), nn.ReLU(), nn.Dropout(DROPOUT), nn.Linear(HIDDEN, out_dim)
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.layers(x)


class GraphSAGE(nn.Module):
    """Mean aggregation over two hops, then a linear head on the output nodes."""

    def __init__(self, in_dim: int, out_dim: int, entity_dim: int | None = None):
        super().__init__()
        self.input = nn.Linear(in_dim, HIDDEN)
        self.entity_input = nn.Linear(entity_dim, HIDDEN) if entity_dim else None
        self.convs = nn.ModuleList([SAGEConv(HIDDEN, HIDDEN), SAGEConv(HIDDEN, HIDDEN)])
        self.head = nn.Linear(HIDDEN, out_dim)
        self.dropout = nn.Dropout(DROPOUT)

    def forward(
        self, x: Tensor, edge_index: Tensor, nodes: Tensor, entity_x: Tensor | None = None
    ) -> Tensor:
        h = self.dropout(torch.relu(self.input(x)))
        if entity_x is not None:
            entity_h = self.dropout(torch.relu(self.entity_input(entity_x)))
            h = torch.cat([entity_h, h[len(entity_x) :]])
        for conv in self.convs:
            h = self.dropout(torch.relu(conv(h, edge_index)))
        return self.head(h[nodes])


class NeuralModel:
    def __init__(
        self,
        make_model: Callable[[int], nn.Module],
        regression: bool,
        learning_rate: float,
        device: str,
        seed: int,
    ):
        self.make_model = make_model
        self.regression = regression
        self.learning_rate = learning_rate
        self.device = torch.device(device)
        self.seed = seed

    def targets(self, y: np.ndarray) -> Tensor:
        if self.regression:
            values = (y - self.y_mean) / self.y_std
            return torch.as_tensor(values, dtype=torch.float32, device=self.device)
        return torch.as_tensor(np.searchsorted(self.classes_, y), device=self.device)

    def loss(self, outputs: Tensor, y: np.ndarray) -> Tensor:
        if self.regression:
            return mse_loss(outputs.squeeze(1), self.targets(y))
        return cross_entropy(outputs, self.targets(y))

    def fit(
        self,
        train: Batches,
        val: Batches,
        y_train: np.ndarray,
        y_val: np.ndarray,
        score: Callable,
        max_epochs: int,
        patience: int,
    ) -> "NeuralModel":
        if self.regression:
            self.y_mean, self.y_std = float(y_train.mean()), float(y_train.std())
            out_dim = 1
        else:
            self.classes_ = np.unique(y_train)
            out_dim = len(self.classes_)
        torch.manual_seed(self.seed)
        self.model = self.make_model(out_dim).to(self.device)
        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=self.learning_rate, weight_decay=WEIGHT_DECAY
        )
        best, bad_epochs = -np.inf, 0
        for _ in range(max_epochs):
            self.model.train()
            for inputs, y in train():
                optimizer.zero_grad()
                self.loss(self.model(*inputs), y).backward()
                optimizer.step()
            value = score(self, y_val, self.predict(val))
            if value > best:
                best, bad_epochs = value, 0
                state = copy.deepcopy(self.model.state_dict())
            else:
                bad_epochs += 1
                if bad_epochs == patience:
                    break
        self.model.load_state_dict(state)
        self.val_score = best
        return self

    @torch.no_grad()
    def predict(self, batches: Batches) -> np.ndarray:
        self.model.eval()
        outputs = []
        for inputs, _ in batches():
            output = self.model(*inputs)
            if self.regression:
                output = output.squeeze(1) * self.y_std + self.y_mean
            else:
                output = torch.softmax(output, dim=1)
            outputs.append(output.cpu())
        return torch.cat(outputs).numpy()


def fit_neural(
    make_model: Callable[[int], nn.Module],
    regression: bool,
    train: Batches,
    val: Batches,
    y_train: np.ndarray,
    y_val: np.ndarray,
    score: Callable,
    device: str,
    seed: int,
    max_epochs: int,
    patience: int,
) -> NeuralModel:
    """Train one model per learning rate. Keep the best on val."""
    models = [
        NeuralModel(make_model, regression, learning_rate, device, seed).fit(
            train, val, y_train, y_val, score, max_epochs, patience
        )
        for learning_rate in LEARNING_RATES
    ]
    return max(models, key=lambda model: model.val_score)


def row_batches(x: Tensor, y: np.ndarray, shuffle: bool = False, seed: int = 0) -> Batches:
    def batches() -> Iterable[Batch]:
        order = np.random.default_rng(seed).permutation(len(y)) if shuffle else np.arange(len(y))
        for start in range(0, len(y), BATCH_ROWS):
            rows = order[start : start + BATCH_ROWS]
            yield (x[rows],), y[rows]

    return batches


class MLPModel:
    """A two-layer MLP after a scikit-learn preprocessor. `predict` mirrors `LinearModel`."""

    def __init__(self, preprocessor, regression: bool, device: str, seed: int):
        self.preprocessor = preprocessor
        self.regression = regression
        self.device = device
        self.seed = seed

    def features(self, X: np.ndarray) -> Tensor:
        features = self.preprocessor.transform(X).astype(np.float32)
        return torch.from_numpy(features).to(self.device)

    def fit(
        self,
        train: tuple[np.ndarray, np.ndarray],
        val: tuple[np.ndarray, np.ndarray],
        score: Callable,
    ) -> "MLPModel":
        self.preprocessor.fit(train[0])
        x_train, x_val = self.features(train[0]), self.features(val[0])
        self.network = fit_neural(
            lambda out_dim: MLP(x_train.shape[1], out_dim),
            self.regression,
            row_batches(x_train, train[1], shuffle=True, seed=self.seed),
            row_batches(x_val, val[1]),
            train[1],
            val[1],
            score,
            self.device,
            self.seed,
            MLP_EPOCHS,
            MLP_PATIENCE,
        )
        self.classes_ = getattr(self.network, "classes_", None)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.network.predict(row_batches(self.features(X), np.empty(len(X))))


def fit_mlp(
    preprocessor,
    regression: bool,
    train: tuple[np.ndarray, np.ndarray],
    val: tuple[np.ndarray, np.ndarray],
    score: Callable,
    device: str = "cuda",
    seed: int = 0,
) -> MLPModel:
    return MLPModel(preprocessor, regression, device, seed).fit(train, val, score)


class NodeGraphs:
    """Full-batch GraphSAGE on a node task: one graph per part; transductive parts share one.

    `features[part]` holds every node of the part's snapshot, `nodes[part]` the nodes that
    the part scores, and `y[part]` their targets.
    """

    def __init__(
        self,
        features: dict[str, np.ndarray],
        edge_index: dict[str, Tensor],
        nodes: dict[str, np.ndarray],
        y: dict[str, np.ndarray],
        device: str,
    ):
        self.device = torch.device(device)
        tensors = {}
        self.inputs = {}
        for part in features:
            if id(features[part]) not in tensors:
                x = torch.from_numpy(features[part]).to(self.device)
                edges = edge_index[part].to(self.device)
                tensors[id(features[part])] = x, edges
            x, edges = tensors[id(features[part])]
            self.inputs[part] = (x, edges, torch.as_tensor(nodes[part], device=self.device))
        self.y = y

    def batches(self, part: str) -> Batches:
        return lambda: [(self.inputs[part], self.y[part])]

    def fit(self, regression: bool, score: Callable, seed: int) -> NeuralModel:
        in_dim = self.inputs["train"][0].shape[1]
        return fit_neural(
            lambda out_dim: GraphSAGE(in_dim, out_dim),
            regression,
            self.batches("train"),
            self.batches("val"),
            self.y["train"],
            self.y["val"],
            score,
            self.device,
            seed,
            SAGE_EPOCHS,
            SAGE_PATIENCE,
        )
