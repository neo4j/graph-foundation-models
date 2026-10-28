"""Run GraphPFN on one graph and read node embeddings from its target token.

GraphPFN gives each node one token per feature pair and one target token. The target token
of a query node is the input of the prediction head, so it is the analog of the TabICL
decoder input that `embedding.use_tabicl` reads. Each ensemble member gives a 192-wide
vector; the members are concatenated.

A relational database becomes one graph of per-example neighborhoods, with the features of
all tables padded into one matrix (see `embedding.relational_data`).

GraphPFN needs DGL, so this module runs in the environment in `envs/graphpfn`.
"""

import argparse

import dgl
import numpy as np
import torch
from graphpfn.inference.preprocessing import prepare_graph
from graphpfn.model.ensemble import get_min_ensemble_members
from graphpfn.model.graphpfn import GraphPFN, resolve_checkpoint
from graphpfn.model.light import GraphPFNLight
from sklearn.preprocessing import OrdinalEncoder, QuantileTransformer
from torch import Tensor
from torch_geometric.data import Data

from embedding.graph_data import GraphTask
from embedding.label_free import (
    fold_splits,
    pseudo_target_values,
    select_pseudo_targets,
)
from embedding.relational_data import PaddedFeatures, RelationalTask, TemporalSampler


CHECKPOINT = "hf://eremeev-d/graphpfn-1.3/graphpfn-adapters-1_3.pt"
D_MODEL = 192
MAX_NATIVE_CLASSES = 10
QUERY_BATCH = 1000


class FeaturePreprocessor:
    """The feature preprocessing of the GraphPFN package, with fit and transform apart.

    Numerical features get a quantile transform to a normal distribution, fraction features
    to a uniform distribution, and categorical features become ordinal codes. Features that
    are constant on the train nodes are dropped.
    """

    def __init__(
        self, numerical: np.ndarray, fraction: np.ndarray, categorical: np.ndarray
    ):
        self.groups = {"normal": numerical, "uniform": fraction, "ordinal": categorical}

    def fit(self, X: np.ndarray, train_mask: np.ndarray) -> "FeaturePreprocessor":
        n_quantiles = max(min(len(X) // 30, 1000), 10)
        noise = np.random.RandomState(0).normal(0.0, 1e-5, X.shape).astype(np.float32)
        self.transforms = {}
        for name, mask in self.groups.items():
            if not mask.any():
                continue
            if name == "ordinal":
                transform = OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                    dtype=np.float32,
                ).fit(X[:, mask])
            else:
                transform = QuantileTransformer(
                    n_quantiles=n_quantiles,
                    output_distribution=name,
                    subsample=1_000_000_000,
                    random_state=0,
                ).fit(X[:, mask] + noise[:, mask])
            self.transforms[name] = transform
        self.columns = np.array(
            [len(np.unique(X[train_mask, column])) > 1 for column in range(X.shape[1])]
        )
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = X.copy()
        for name, transform in self.transforms.items():
            mask = self.groups[name]
            X[:, mask] = transform.transform(X[:, mask])
        return X[:, self.columns].astype(np.float32)


def _task_type(n_classes: int | None) -> str:
    if n_classes is None:
        return "regression"
    return "binclass" if n_classes == 2 else "multiclass"


def _make_graph(edge_index: Tensor, n_nodes: int, device: torch.device) -> dgl.DGLGraph:
    graph = dgl.graph(
        (edge_index[0], edge_index[1]), num_nodes=n_nodes, idtype=torch.int32
    )
    return prepare_graph(graph).to(device)


class GraphPFNEmbedder:
    """The pretrained GraphPFN backbone, with a hook on the target token of every node."""

    def __init__(self, device: torch.device, checkpoint: str = CHECKPOINT):
        self.device = device
        self.base = GraphPFNLight()
        path = resolve_checkpoint(checkpoint)
        state = torch.load(path, map_location="cpu", weights_only=True)["state_dict"]
        self.base.load_state_dict(state, strict=False)
        self.base.eval().to(device)
        self.base.tfm.module.encoder_out_norm.register_forward_hook(self._capture)
        self.captured = []

    def _capture(self, _module, _inputs, output: Tensor) -> None:
        self.captured.append(output[0, :, -1, :].float().cpu())

    @torch.no_grad()
    def run(
        self,
        graph: dgl.DGLGraph,
        features: Tensor,
        y_context: np.ndarray,
        context: np.ndarray,
        n_classes: int | None,
        n_members: int,
        seed: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Predict all nodes with the context nodes as labeled context.

        `y_context` holds the targets of the context nodes, in node order. Return the
        predictions (class probabilities or regression values; zeros for the context nodes)
        and the embeddings of shape (n_nodes, n_members * D_MODEL).
        """
        torch.manual_seed(seed)
        model = GraphPFN(
            self.base,
            n_members,
            n_features=features.shape[1],
            n_classes=n_classes,
            device=self.device,
            verbose=False,
        )
        context_mask = torch.from_numpy(context).to(self.device)
        y_context = torch.from_numpy(y_context.astype(np.float32)).to(self.device)
        if n_classes is None:
            mean, std = y_context.mean(), y_context.std()
            y_context = (y_context - mean) / std

        self.captured = []
        with torch.autocast(self.device.type, dtype=torch.bfloat16):
            prediction = model(
                graph=graph,
                features=features,
                y_train=y_context,
                train_mask=context_mask,
                task_type=_task_type(n_classes),
            )
        if n_classes is None:
            prediction = prediction * std + mean
        else:
            prediction = torch.softmax(prediction[:, :n_classes], dim=1)

        inverse = torch.argsort(
            torch.argsort((~context_mask).float(), stable=True), stable=True
        )
        embeddings = torch.cat(
            [captured[inverse.cpu()] for captured in self.captured], dim=1
        )
        return prediction.float().cpu().numpy(), embeddings.numpy()

    def out_of_fold_embeddings(
        self,
        graph: dgl.DGLGraph,
        features: Tensor,
        y: np.ndarray,
        nodes: np.ndarray,
        n_classes: int | None,
        n_folds: int,
        n_members: int,
        seed: int,
    ) -> np.ndarray:
        """Embed the given nodes without their own target in the context.

        The other given nodes are the context. Nodes outside `nodes` stay in the graph as
        query nodes. The result has one row per given node, in their order.
        """
        embeddings = np.empty((len(nodes), n_members * D_MODEL), dtype=np.float32)
        for context, query in fold_splits(n_classes is not None, n_folds, y[nodes]):
            context_mask = np.zeros(features.shape[0], dtype=bool)
            context_mask[nodes[context]] = True
            _, fold_embeddings = self.run(
                graph,
                features,
                y[context_mask],
                context_mask,
                n_classes,
                n_members,
                seed,
            )
            embeddings[query] = fold_embeddings[nodes[query]]
        return embeddings

    def label_free_embeddings(
        self,
        graph: dgl.DGLGraph,
        features: Tensor,
        X: np.ndarray,
        categorical: np.ndarray,
        n_targets: int,
        n_members: int,
        n_folds: int,
        seed: int,
    ) -> np.ndarray:
        """Embed every node without a task target, with feature columns as pseudo-targets.

        `X` holds the raw values of the columns of `features`, in the same order. Each
        pseudo-target column is removed from the features and predicted from the rest.
        """
        nodes = np.arange(features.shape[0])
        embeddings = []
        for target in select_pseudo_targets(
            X, categorical, n_targets, np.random.default_rng(seed)
        ):
            y, n_classes = pseudo_target_values(X, target)
            inputs = torch.cat(
                [features[:, : target.column], features[:, target.column + 1 :]], 1
            )
            embeddings.append(
                self.out_of_fold_embeddings(
                    graph, inputs, y, nodes, n_classes, n_folds, n_members, seed
                )
            )
        return np.concatenate(embeddings, axis=1)


class Runner:
    """GraphPFN on the graphs of a GraphLand dataset.

    More than MAX_NATIVE_CLASSES classes need error-correcting output codes, which need a
    minimum number of ensemble members.
    """

    def __init__(self, data: GraphTask, args: argparse.Namespace, seed: int):
        self.n_classes = data.n_classes
        self.args = args
        self.seed = seed
        self.device = torch.device(args.device)
        min_members = 1
        if data.n_classes is not None:
            min_members = get_min_ensemble_members(data.n_classes, MAX_NATIVE_CLASSES)
        self.n_members = max(args.n_estimators, min_members)
        self.embedding_members = max(args.embedding_estimators, min_members)
        self.embedder = GraphPFNEmbedder(self.device)
        train = data.graphs["train"]
        self.categorical = train.x_categorical_mask.numpy()
        self.preprocessor = FeaturePreprocessor(
            train.x_numerical_mask.numpy(),
            train.x_fraction_mask.numpy(),
            self.categorical,
        ).fit(train.x.numpy(), train.train_mask.numpy())
        self.prepared = {}

    def _prepare(self, graph: Data) -> tuple[dgl.DGLGraph, Tensor]:
        if id(graph) not in self.prepared:
            dgl_graph = _make_graph(graph.edge_index, graph.num_nodes, self.device)
            features = self.preprocessor.transform(graph.x.numpy())
            self.prepared[id(graph)] = (
                dgl_graph,
                torch.from_numpy(features).to(self.device),
            )
        return self.prepared[id(graph)]

    def _run(self, graph: Data, n_members: int) -> tuple[np.ndarray, np.ndarray]:
        dgl_graph, features = self._prepare(graph)
        context = graph.train_mask.numpy()
        return self.embedder.run(
            dgl_graph,
            features,
            graph.y.numpy()[context],
            context,
            self.n_classes,
            n_members,
            self.seed,
        )

    def predict(
        self, graph: Data, nodes: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray | None]:
        prediction = self._run(graph, self.n_members)[0][nodes]
        classes = None if self.n_classes is None else np.arange(self.n_classes)
        return prediction, classes

    def embed(self, graph: Data) -> np.ndarray:
        return self._run(graph, self.embedding_members)[1]

    def out_of_fold(self, graph: Data, nodes: np.ndarray) -> np.ndarray:
        dgl_graph, features = self._prepare(graph)
        return self.embedder.out_of_fold_embeddings(
            dgl_graph,
            features,
            graph.y.numpy(),
            nodes,
            self.n_classes,
            self.args.n_folds,
            self.embedding_members,
            self.seed,
        )

    def label_free(self, graph: Data) -> np.ndarray:
        dgl_graph, features = self._prepare(graph)
        columns = self.preprocessor.columns
        return self.embedder.label_free_embeddings(
            dgl_graph,
            features,
            graph.x.numpy()[:, columns],
            self.categorical[columns],
            self.args.pseudo_targets,
            self.embedding_members,
            self.args.n_folds,
            self.seed,
        )


class RelBenchRunner:
    """GraphPFN on a RelBench task, as one graph of per-example neighborhoods.

    Each forward pass holds the context examples and one batch of query examples. The
    feature transforms are fit on the nodes of the pass.
    """

    def __init__(self, data: RelationalTask, args: argparse.Namespace, seed: int):
        self.data = data
        self.args = args
        self.seed = seed
        self.device = torch.device(args.device)
        self.embedder = GraphPFNEmbedder(self.device)
        self.sampler = TemporalSampler(data.tables)
        self.padded = PaddedFeatures(data.tables)
        examples, self.rows = data.stacked()
        self.entity, self.times, self.y = examples.entity, examples.time, examples.y
        self.rng = np.random.default_rng(seed)

    def _context(self, rows: np.ndarray) -> np.ndarray:
        if len(rows) > self.args.context_size:
            return np.sort(self.rng.choice(rows, self.args.context_size, replace=False))
        return rows

    def _run(
        self,
        context: np.ndarray,
        query: np.ndarray,
        y: np.ndarray,
        n_classes: int | None,
        n_members: int,
        drop: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """One pass over the neighborhoods of the context and query examples.

        Return the predictions and the embeddings of the query examples. `drop` removes one
        padded feature column, for a pseudo-target.
        """
        rows = np.concatenate([context, query])
        subgraph = self.sampler.sample(
            self.data.entity_table,
            self.entity[rows],
            self.times[rows],
            self.args.num_neighbors,
        )
        X = self.padded.features(subgraph, self.times[rows])
        categorical = self.padded.categorical
        if drop is not None:
            keep = np.arange(X.shape[1]) != drop
            X, categorical = X[:, keep], categorical[keep]
        numerical = ~categorical
        preprocessor = FeaturePreprocessor(
            numerical, np.zeros_like(numerical), categorical
        )
        features = preprocessor.fit(X, np.ones(len(X), dtype=bool)).transform(X)
        graph = _make_graph(torch.from_numpy(subgraph.edge_index), len(X), self.device)
        context_mask = np.zeros(len(X), dtype=bool)
        context_mask[: len(context)] = True
        prediction, embeddings = self.embedder.run(
            graph,
            torch.from_numpy(features).to(self.device),
            y[context],
            context_mask,
            n_classes,
            n_members,
            self.seed,
        )
        query_nodes = np.arange(len(context), len(rows))
        return prediction[query_nodes], embeddings[query_nodes]

    def _batches(
        self,
        context: np.ndarray,
        query: np.ndarray,
        y: np.ndarray,
        n_classes: int | None,
        n_members: int,
        drop: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        outputs = [
            self._run(context, batch, y, n_classes, n_members, drop)
            for batch in np.array_split(query, max(1, len(query) // QUERY_BATCH))
        ]
        return tuple(np.concatenate(values) for values in zip(*outputs, strict=True))

    def predict(self, split: str) -> np.ndarray:
        context = self._context(self.rows["train"])
        query = self.rows[split]
        return self._batches(
            context, query, self.y, self.data.n_classes, self.args.n_estimators
        )[0]

    def embed(self, split: str) -> np.ndarray:
        context = self._context(self.rows["train"])
        query = self.rows[split]
        members = self.args.embedding_estimators
        return self._batches(context, query, self.y, self.data.n_classes, members)[1]

    def _out_of_fold(
        self,
        rows: np.ndarray,
        y: np.ndarray,
        n_classes: int | None,
        drop: int | None = None,
    ) -> np.ndarray:
        """Embed the given examples with the other given examples as context, by entity."""
        groups = self.entity[rows]
        embeddings = np.empty(
            (len(rows), self.args.embedding_estimators * D_MODEL), np.float32
        )
        for context, query in fold_splits(
            n_classes is not None, self.args.n_folds, y[rows], groups
        ):
            embeddings[query] = self._batches(
                self._context(rows[context]),
                rows[query],
                y,
                n_classes,
                self.args.embedding_estimators,
                drop,
            )[1]
        return embeddings

    def out_of_fold_train(self) -> np.ndarray:
        return self._out_of_fold(self.rows["train"], self.y, self.data.n_classes)

    def label_free(self) -> dict[str, np.ndarray]:
        """Embed every example with entity columns as pseudo-targets, out of fold by entity."""
        rows = np.arange(len(self.y))
        X, categorical = self.data.X, self.data.categorical
        offset = self.padded.columns[self.data.entity_table][1].start
        embeddings = []
        for target in select_pseudo_targets(
            X, categorical, self.args.pseudo_targets, self.rng
        ):
            y, n_classes = pseudo_target_values(X[self.entity], target)
            embeddings.append(
                self._out_of_fold(rows, y, n_classes, offset + target.column)
            )
        embeddings = np.concatenate(embeddings, axis=1)
        return {split: embeddings[rows] for split, rows in self.rows.items()}
