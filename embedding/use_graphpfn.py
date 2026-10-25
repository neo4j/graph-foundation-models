"""Run GraphPFN on one graph and read node embeddings from its target token.

GraphPFN gives each node one token per feature pair and one target token. The target token
of a query node is the input of the prediction head, so it is the analog of the TabICL
decoder input that `embedding.use_tabicl` reads. Each ensemble member gives a 192-wide
vector; the members are concatenated.

A relational database becomes one graph of per-example neighborhoods (`TemporalSampler`),
with the features of all tables padded into one matrix (`PaddedFeatures`).

GraphPFN needs DGL, so this module runs in the environment in `envs/graphpfn`.
"""

import argparse
from dataclasses import dataclass

import dgl
import numpy as np
import pandas as pd
import torch
from graphpfn.inference.preprocessing import prepare_graph
from graphpfn.model.ensemble import get_min_ensemble_members
from graphpfn.model.graphpfn import GraphPFN, resolve_checkpoint
from graphpfn.model.light import GraphPFNLight
from sklearn.preprocessing import OrdinalEncoder, QuantileTransformer
from torch import Tensor

from embedding.graph_data import GraphData, Snapshot
from embedding.label_free import fold_splits, pseudo_target_values, select_pseudo_targets
from embedding.relational_data import DAY, RelationalTask, Table, typed_columns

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

    def __init__(self, numerical: np.ndarray, fraction: np.ndarray, categorical: np.ndarray):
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
                    handle_unknown="use_encoded_value", unknown_value=-1, dtype=np.float32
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


def task_type(n_classes: int | None) -> str:
    if n_classes is None:
        return "regression"
    return "binclass" if n_classes == 2 else "multiclass"


def make_graph(edge_index: Tensor, n_nodes: int, device: torch.device) -> dgl.DGLGraph:
    graph = dgl.graph((edge_index[0], edge_index[1]), num_nodes=n_nodes, idtype=torch.int32)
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
        self.base.tfm.module.encoder_out_norm.register_forward_hook(self.capture)
        self.captured = []

    def capture(self, _module, _inputs, output: Tensor) -> None:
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
                task_type=task_type(n_classes),
            )
        if n_classes is None:
            prediction = prediction * std + mean
        else:
            prediction = torch.softmax(prediction[:, :n_classes], dim=1)

        inverse = torch.argsort(torch.argsort((~context_mask).float(), stable=True), stable=True)
        embeddings = torch.cat([captured[inverse.cpu()] for captured in self.captured], dim=1)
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
                graph, features, y[context_mask], context_mask, n_classes, n_members, seed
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
        for target in select_pseudo_targets(X, categorical, n_targets, np.random.default_rng(seed)):
            y, n_classes = pseudo_target_values(X, target)
            inputs = torch.cat([features[:, : target.column], features[:, target.column + 1 :]], 1)
            embeddings.append(
                self.out_of_fold_embeddings(
                    graph, inputs, y, nodes, n_classes, n_folds, n_members, seed
                )
            )
        return np.concatenate(embeddings, axis=1)


class Runner:
    """GraphPFN on the snapshots of a GraphLand dataset.

    More than MAX_NATIVE_CLASSES classes need error-correcting output codes, which need a
    minimum number of ensemble members.
    """

    def __init__(self, data: GraphData, args: argparse.Namespace, seed: int):
        self.data = data
        self.args = args
        self.seed = seed
        self.device = torch.device(args.device)
        min_members = 1
        if data.n_classes is not None:
            min_members = get_min_ensemble_members(data.n_classes, MAX_NATIVE_CLASSES)
        self.n_members = max(args.n_estimators, min_members)
        self.embedding_members = max(args.embedding_estimators, min_members)
        self.embedder = GraphPFNEmbedder(self.device)
        train = data.snapshots["train"]
        self.preprocessor = FeaturePreprocessor(
            data.numerical, data.fraction, data.categorical
        ).fit(train.x, train.context)
        self.prepared = {}

    def prepare(self, snapshot: Snapshot) -> tuple[dgl.DGLGraph, Tensor]:
        if id(snapshot.x) not in self.prepared:
            graph = make_graph(snapshot.edge_index, len(snapshot.x), self.device)
            features = torch.from_numpy(self.preprocessor.transform(snapshot.x)).to(self.device)
            self.prepared[id(snapshot.x)] = graph, features
        return self.prepared[id(snapshot.x)]

    def run(self, snapshot: Snapshot, n_members: int) -> tuple[np.ndarray, np.ndarray]:
        graph, features = self.prepare(snapshot)
        return self.embedder.run(
            graph,
            features,
            snapshot.y[snapshot.context],
            snapshot.context,
            self.data.n_classes,
            n_members,
            self.seed,
        )

    def predict(self, snapshot: Snapshot) -> tuple[np.ndarray, np.ndarray | None]:
        prediction = self.run(snapshot, self.n_members)[0][snapshot.part]
        classes = None if self.data.n_classes is None else np.arange(self.data.n_classes)
        return prediction, classes

    def embed(self, snapshot: Snapshot) -> np.ndarray:
        return self.run(snapshot, self.embedding_members)[1]

    def out_of_fold(self, snapshot: Snapshot, nodes: np.ndarray) -> np.ndarray:
        graph, features = self.prepare(snapshot)
        return self.embedder.out_of_fold_embeddings(
            graph,
            features,
            snapshot.y,
            nodes,
            self.data.n_classes,
            self.args.n_folds,
            self.embedding_members,
            self.seed,
        )

    def label_free(self, snapshot: Snapshot) -> np.ndarray:
        graph, features = self.prepare(snapshot)
        columns = self.preprocessor.columns
        return self.embedder.label_free_embeddings(
            graph,
            features,
            snapshot.x[:, columns],
            self.data.categorical[columns],
            self.args.pseudo_targets,
            self.embedding_members,
            self.args.n_folds,
            self.seed,
        )


@dataclass
class Link:
    """A foreign key: each child row's parent row, and each parent's children by time.

    `children` are the child rows sorted by parent row and then by time rank; `key` is
    parent row * ranks + rank, so a binary search finds the children of a parent dated at
    or before a time.
    """

    child: str
    parent: str
    parent_row: np.ndarray
    children: np.ndarray
    pointer: np.ndarray
    key: np.ndarray
    ranks: int
    times: np.ndarray | None


@dataclass
class Subgraph:
    """Nodes are (example, table, row) triples. The first nodes are the entity rows."""

    example: np.ndarray
    table: np.ndarray
    row: np.ndarray
    edge_index: np.ndarray


class TemporalSampler:
    """One copy of its neighborhood per example, from rows dated at or before its timestamp.

    The entity row first, then for each hop the rows linked by a foreign key: at most
    `num_neighbors` per hop and foreign key, the most recent ones. The copies of all examples
    form one graph, so no example sees rows after its own timestamp.
    """

    def __init__(self, tables: dict[str, Table]):
        self.names = list(tables)
        self.stride = max(len(table.df) for table in tables.values())
        self.times = {
            name: table.df[table.time].to_numpy(dtype="datetime64[ns]") if table.time else None
            for name, table in tables.items()
        }
        self.links = []
        for child, table in tables.items():
            for column, parent in table.foreign_keys.items():
                parent_df = tables[parent].df
                parent_row = pd.Index(parent_df[tables[parent].key]).get_indexer(table.df[column])
                if self.times[child] is None:
                    times, rank = None, np.zeros(len(parent_row), dtype=np.int64)
                else:
                    times, rank = np.unique(self.times[child], return_inverse=True)
                ranks = len(rank) and int(rank.max()) + 2
                valid = np.flatnonzero(parent_row >= 0)
                key = parent_row[valid] * ranks + rank[valid]
                order = np.argsort(key, kind="stable")
                children, key = valid[order], key[order]
                pointer = np.searchsorted(parent_row[children], np.arange(len(parent_df) + 1))
                self.links.append(
                    Link(child, parent, parent_row, children, pointer, key, ranks, times)
                )

    def allowed(self, table: str, rows: np.ndarray, times: np.ndarray) -> np.ndarray:
        if self.times[table] is None:
            return np.ones(len(rows), dtype=bool)
        return self.times[table][rows] <= times

    def recent_children(
        self, link: Link, parents: np.ndarray, times: np.ndarray, k: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Up to k most recent children of each parent dated at or before its time."""
        start = link.pointer[parents]
        if link.times is None:
            end = link.pointer[parents + 1]
        else:
            rank = np.searchsorted(link.times, times, side="right")
            end = np.searchsorted(link.key, parents * link.ranks + rank)
        start = np.maximum(start, end - k)
        counts = end - start
        source = np.repeat(np.arange(len(parents)), counts)
        offsets = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
        return link.children[np.repeat(start, counts) + offsets], source

    def node_key(self, example: np.ndarray, table: np.ndarray, row: np.ndarray) -> np.ndarray:
        return (example * len(self.names) + table) * self.stride + row

    def sample(
        self, entity: str, entity_rows: np.ndarray, times: np.ndarray, num_neighbors: list[int]
    ) -> Subgraph:
        example = np.arange(len(entity_rows))
        table = np.full(len(entity_rows), self.names.index(entity))
        row = entity_rows.copy()
        edges = []
        frontier = np.arange(len(entity_rows))
        for k in num_neighbors:
            found, origin = [], []
            for link in self.links:
                child, parent = self.names.index(link.child), self.names.index(link.parent)
                at_child = frontier[table[frontier] == child]
                parents = link.parent_row[row[at_child]]
                keep = parents >= 0
                keep[keep] = self.allowed(
                    link.parent, parents[keep], times[example[at_child][keep]]
                )
                found.append((example[at_child][keep], np.full(keep.sum(), parent), parents[keep]))
                origin.append(at_child[keep])
                at_parent = frontier[table[frontier] == parent]
                children, source = self.recent_children(
                    link, row[at_parent], times[example[at_parent]], k
                )
                found.append((example[at_parent][source], np.full(len(children), child), children))
                origin.append(at_parent[source])
            parts = zip(*found, strict=True)
            new_example, new_table, new_row = (np.concatenate(part) for part in parts)
            origin = np.concatenate(origin)
            keys = self.node_key(example, table, row)
            new_keys = self.node_key(new_example, new_table, new_row)
            fresh_keys, first = np.unique(new_keys, return_index=True)
            fresh = first[~np.isin(fresh_keys, keys)]
            start = len(example)
            example = np.concatenate([example, new_example[fresh]])
            table = np.concatenate([table, new_table[fresh]])
            row = np.concatenate([row, new_row[fresh]])
            keys = self.node_key(example, table, row)
            order = np.argsort(keys)
            target = order[np.searchsorted(keys[order], new_keys)]
            edges.append(np.stack([origin, target]))
            frontier = np.arange(start, len(example))
            if len(frontier) == 0:
                break
        edge_index = np.concatenate(edges, axis=1) if edges else np.empty((2, 0), dtype=np.int64)
        return Subgraph(example, table, row, edge_index)


class PaddedFeatures:
    """The typed columns of all tables side by side, plus a table column and a relative time."""

    def __init__(self, tables: dict[str, Table]):
        self.names = list(tables)
        self.columns = {}
        categorical = [True]
        width = 1
        for name, table in tables.items():
            keys = {table.key, *table.foreign_keys, table.time}
            X, is_categorical, _ = typed_columns(table.df, keys)
            self.columns[name] = (X, slice(width, width + X.shape[1]))
            categorical.extend(is_categorical)
            width += X.shape[1]
        self.categorical = np.array([*categorical, False])
        self.width = width + 1
        self.times = {
            name: table.df[table.time].to_numpy(dtype="datetime64[ns]") if table.time else None
            for name, table in tables.items()
        }

    def features(self, subgraph: Subgraph, times: np.ndarray) -> np.ndarray:
        X = np.full((len(subgraph.row), self.width), np.nan, dtype=np.float32)
        X[:, 0] = subgraph.table
        for index, name in enumerate(self.names):
            nodes = np.flatnonzero(subgraph.table == index)
            values, columns = self.columns[name]
            X[nodes, columns] = values[subgraph.row[nodes]]
            if self.times[name] is not None:
                age = times[subgraph.example[nodes]] - self.times[name][subgraph.row[nodes]]
                X[nodes, -1] = age / DAY
        return X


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
        self.entity = np.concatenate([part.entity for part in data.examples.values()])
        self.times = np.concatenate([part.time for part in data.examples.values()])
        self.y = np.concatenate([part.y for part in data.examples.values()])
        sizes = np.cumsum([0, *(len(part.y) for part in data.examples.values())])
        self.rows = {
            part: np.arange(sizes[i], sizes[i + 1]) for i, part in enumerate(data.examples)
        }
        self.rng = np.random.default_rng(seed)

    def context(self, rows: np.ndarray) -> np.ndarray:
        if len(rows) > self.args.context_size:
            return np.sort(self.rng.choice(rows, self.args.context_size, replace=False))
        return rows

    def run(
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
            self.data.entity_table, self.entity[rows], self.times[rows], self.args.num_neighbors
        )
        X = self.padded.features(subgraph, self.times[rows])
        categorical = self.padded.categorical
        if drop is not None:
            keep = np.arange(X.shape[1]) != drop
            X, categorical = X[:, keep], categorical[keep]
        numerical = ~categorical
        preprocessor = FeaturePreprocessor(numerical, np.zeros_like(numerical), categorical)
        features = preprocessor.fit(X, np.ones(len(X), dtype=bool)).transform(X)
        graph = make_graph(torch.from_numpy(subgraph.edge_index), len(X), self.device)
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

    def batches(
        self,
        context: np.ndarray,
        query: np.ndarray,
        y: np.ndarray,
        n_classes: int | None,
        n_members: int,
        drop: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        outputs = [
            self.run(context, batch, y, n_classes, n_members, drop)
            for batch in np.array_split(query, max(1, len(query) // QUERY_BATCH))
        ]
        return tuple(np.concatenate(values) for values in zip(*outputs, strict=True))

    def predict(self, part: str) -> np.ndarray:
        context = self.context(self.rows["train"])
        query = self.rows[part]
        return self.batches(context, query, self.y, self.data.n_classes, self.args.n_estimators)[0]

    def embed(self, part: str) -> np.ndarray:
        context = self.context(self.rows["train"])
        query = self.rows[part]
        members = self.args.embedding_estimators
        return self.batches(context, query, self.y, self.data.n_classes, members)[1]

    def out_of_fold(
        self, rows: np.ndarray, y: np.ndarray, n_classes: int | None, drop: int | None = None
    ) -> np.ndarray:
        """Embed the given examples with the other given examples as context, by entity."""
        groups = self.entity[rows]
        embeddings = np.empty((len(rows), self.args.embedding_estimators * D_MODEL), np.float32)
        for context, query in fold_splits(
            n_classes is not None, self.args.n_folds, y[rows], groups
        ):
            embeddings[query] = self.batches(
                self.context(rows[context]),
                rows[query],
                y,
                n_classes,
                self.args.embedding_estimators,
                drop,
            )[1]
        return embeddings

    def out_of_fold_train(self) -> np.ndarray:
        return self.out_of_fold(self.rows["train"], self.y, self.data.n_classes)

    def label_free(self) -> dict[str, np.ndarray]:
        """Embed every example with entity columns as pseudo-targets, out of fold by entity."""
        rows = np.arange(len(self.y))
        X, categorical = self.data.X, self.data.categorical
        offset = self.padded.columns[self.data.entity_table][1].start
        embeddings = []
        for target in select_pseudo_targets(X, categorical, self.args.pseudo_targets, self.rng):
            y, n_classes = pseudo_target_values(X[self.entity], target)
            embeddings.append(self.out_of_fold(rows, y, n_classes, offset + target.column))
        embeddings = np.concatenate(embeddings, axis=1)
        return {part: embeddings[rows] for part, rows in self.rows.items()}
