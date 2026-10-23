"""Run Kumo Relational on a relational database and read entity embeddings from its head.

Kumo Relational embeds the rows of every table that is sampled around an entity, with the
context targets injected, passes messages over the foreign keys, and runs an in-context
learning block over the entity examples. The input of the prediction head for a query entity
is a 512-wide vector: it is the analog of the TabICL decoder input and the GraphPFN target
token. Each estimator gives one vector; the estimators are concatenated.

The context is at most `context_size` entities, sampled at random, as in the authors'
benchmarks. A GraphLand graph becomes a nodes table with the node features and an edges
table with two foreign keys to the nodes table; the edges table has no features.
Needs the environment in envs/kumo. The subgraph sampler runs on the CPU.
"""

import argparse
from dataclasses import dataclass

import numpy as np
import pandas as pd
import sdm
import torch
from sklearn.model_selection import KFold, StratifiedKFold
from torch import Tensor

from embedding.graph_data import GraphData, Snapshot
from embedding.pseudo_targets import select_pseudo_targets

D_MODEL = 512
TARGET = "__target__"
NODE_ID = "node_id"


@dataclass
class EntityTask:
    """The rows of one table of a relational database, identified by an id column."""

    data: sdm.RelationalData
    table: str
    key: str

    def __post_init__(self) -> None:
        self.sampler = self.data.sampler()
        self.link = {"task_column": self.key, "table": self.table, "table_column": self.key}

    @property
    def entities(self) -> sdm.TableTensor:
        return self.data.tables[self.table][self.key]

    def with_table(self, table: sdm.TableTensor) -> "EntityTask":
        tables = {**self.data.tables, self.table: table}
        data = sdm.RelationalData(tables, self.data.relationships)
        return EntityTask(data, self.table, self.key)

    def features(self) -> tuple[np.ndarray, np.ndarray, list[str]]:
        """Raw feature columns of the entity table: values, categorical mask, names."""
        table = self.data.tables[self.table]
        numerical = table.columns[sdm.Stype.numerical]
        categorical = table.columns[sdm.Stype.categorical]
        X = np.concatenate(
            [table.numerical.numpy(), table.categorical.code.numpy().astype(np.float32)], axis=1
        )
        mask = np.array([False] * len(numerical) + [True] * len(categorical))
        return X, mask, [*numerical, *categorical]


class KumoEmbedder:
    """The pretrained Kumo Relational model, with a hook on the input of its heads."""

    def __init__(
        self,
        device: torch.device,
        num_neighbors: tuple[int, ...] = (16, 16),
        context_size: int = 10_000,
        batch_size: int = 2048,
    ):
        self.device = device
        self.num_neighbors = list(num_neighbors)
        self.context_size = context_size
        self.batch_size = batch_size
        self.model = sdm.models.KumoRelational(device=device)
        self.recipe = self.model.default_recipe()
        for model in self.model.models.values():
            model.icl_block.head.register_forward_pre_hook(self.capture)
        self.captured = []

    def capture(self, _module, args: tuple[Tensor, ...]) -> None:
        self.captured.append(args[0].detach().float().cpu())

    @torch.no_grad()
    def run(
        self,
        task: EntityTask,
        y: np.ndarray,
        context: np.ndarray,
        n_classes: int | None,
        n_estimators: int,
        seed: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Predict the entities outside the context, with the context entities as examples.

        `y` holds a target for every entity; only the context entries are used. Return the
        predictions (class probabilities or regression values; zeros for the context) and
        the embeddings of shape (n_entities, n_estimators * D_MODEL).
        """
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        context_rows = np.flatnonzero(context)
        if len(context_rows) > self.context_size:
            context_rows = np.sort(rng.choice(context_rows, self.context_size, replace=False))
        query_rows = np.flatnonzero(~context)

        y_context = torch.from_numpy(y[context_rows]).unsqueeze(-1)
        x_context = torch.cat(
            [
                task.entities[torch.from_numpy(context_rows)],
                sdm.TableTensor.from_tensor(y_context, [TARGET]),
            ],
            dim=-1,
        )
        x_context, related = task.sampler(x_context, task.link, self.num_neighbors).to(self.device)
        with torch.autocast(self.device.type, torch.float16):
            self.model.fit(
                x=x_context.drop_columns(TARGET),
                y=x_context[TARGET],
                related_tables=related,
                num_estimators=n_estimators,
                recipe=self.recipe,
            )

        shape = (len(y),) if n_classes is None else (len(y), n_classes)
        prediction = np.zeros(shape, dtype=np.float32)
        embeddings = np.zeros((len(y), n_estimators * D_MODEL), dtype=np.float32)
        for rows in np.array_split(query_rows, max(1, len(query_rows) // self.batch_size)):
            x_query, related = task.sampler(
                task.entities[torch.from_numpy(rows)], task.link, self.num_neighbors
            ).to(self.device)
            self.captured = []
            with torch.autocast(self.device.type, torch.float16):
                out = self.model.predict(x_query, related)
            values = out.numerical.float().cpu().numpy()
            if n_classes is None:
                prediction[rows] = values.mean(axis=1)
            else:
                classes = [int(name) for name in out.columns[sdm.Stype.numerical]]
                prediction[np.ix_(rows, classes)] = values
            captured = [c.reshape(-1, len(rows), D_MODEL) for c in self.captured]
            embeddings[rows] = torch.cat(captured).movedim(0, 1).flatten(1).numpy()
        self.model.clear()
        return prediction, embeddings

    def out_of_fold_embeddings(
        self,
        task: EntityTask,
        y: np.ndarray,
        nodes: np.ndarray,
        n_classes: int | None,
        n_folds: int,
        n_estimators: int,
        seed: int,
    ) -> np.ndarray:
        """Embed the given entities without their own target in the context.

        The other given entities are the context. The result has one row per given entity,
        in their order.
        """
        folds = (
            KFold(n_folds, shuffle=True, random_state=0)
            if n_classes is None
            else StratifiedKFold(n_folds, shuffle=True, random_state=0)
        )
        embeddings = np.empty((len(nodes), n_estimators * D_MODEL), dtype=np.float32)
        for context, query in folds.split(nodes, y[nodes]):
            context_mask = np.zeros(len(y), dtype=bool)
            context_mask[nodes[context]] = True
            _, fold_embeddings = self.run(task, y, context_mask, n_classes, n_estimators, seed)
            embeddings[query] = fold_embeddings[nodes[query]]
        return embeddings

    def label_free_embeddings(
        self, task: EntityTask, n_targets: int, n_estimators: int, n_folds: int, seed: int
    ) -> np.ndarray:
        """Embed every entity without a task target, with its own columns as pseudo-targets.

        Each pseudo-target column is removed from the entity table and predicted from the
        other columns and the sampled related rows.
        """
        X, categorical, names = task.features()
        nodes = np.arange(len(X))
        embeddings = []
        for target in select_pseudo_targets(X, categorical, n_targets, np.random.default_rng(seed)):
            y = X[:, target.column]
            n_classes = None
            if target.classification:
                y = np.unique(y, return_inverse=True)[1]
                n_classes = int(y.max()) + 1
            table = task.data.tables[task.table].drop_columns(names[target.column])
            embeddings.append(
                self.out_of_fold_embeddings(
                    task.with_table(table), y, nodes, n_classes, n_folds, n_estimators, seed
                )
            )
        return np.concatenate(embeddings, axis=1)


def graph_task(snapshot: Snapshot, categorical: np.ndarray) -> EntityTask:
    """A GraphLand snapshot as a nodes table and an edges table."""
    columns = {NODE_ID: np.arange(len(snapshot.x))}
    stypes = {NODE_ID: "id"}
    for column, is_categorical in enumerate(categorical):
        name = f"feature_{column}"
        dtype = np.int64 if is_categorical else np.float32
        columns[name] = snapshot.x[:, column].astype(dtype)
        stypes[name] = "categorical" if is_categorical else "numerical"
    nodes = sdm.TableTensor.from_pandas(pd.DataFrame(columns), stypes=stypes)
    src, dst = snapshot.edge_index.numpy()
    once = src < dst
    edges = sdm.TableTensor.from_pandas(
        pd.DataFrame({"src": src[once], "dst": dst[once]}), stypes={"src": "id", "dst": "id"}
    )
    data = sdm.RelationalData(
        tables={"nodes": nodes, "edges": edges},
        relationships=[
            {
                "left_table": "edges",
                "left_column": key,
                "right_table": "nodes",
                "right_column": NODE_ID,
            }
            for key in ("src", "dst")
        ],
    )
    return EntityTask(data, "nodes", NODE_ID)


class Runner:
    """Kumo Relational on the snapshots of a GraphLand dataset."""

    def __init__(self, data: GraphData, args: argparse.Namespace, seed: int):
        self.data = data
        self.args = args
        self.seed = seed
        self.embedder = KumoEmbedder(
            torch.device(args.device), tuple(args.num_neighbors), args.context_size
        )
        self.tasks = {}

    def task(self, snapshot: Snapshot) -> EntityTask:
        if id(snapshot.x) not in self.tasks:
            self.tasks[id(snapshot.x)] = graph_task(snapshot, self.data.categorical)
        return self.tasks[id(snapshot.x)]

    def run(self, snapshot: Snapshot, n_estimators: int) -> tuple[np.ndarray, np.ndarray]:
        return self.embedder.run(
            self.task(snapshot),
            snapshot.y,
            snapshot.context,
            self.data.n_classes,
            n_estimators,
            self.seed,
        )

    def predict(self, snapshot: Snapshot) -> tuple[np.ndarray, np.ndarray | None]:
        prediction = self.run(snapshot, self.args.n_estimators)[0][snapshot.part]
        classes = None if self.data.n_classes is None else np.arange(self.data.n_classes)
        return prediction, classes

    def embed(self, snapshot: Snapshot) -> np.ndarray:
        return self.run(snapshot, self.args.embedding_estimators)[1]

    def out_of_fold(self, snapshot: Snapshot, nodes: np.ndarray) -> np.ndarray:
        return self.embedder.out_of_fold_embeddings(
            self.task(snapshot),
            snapshot.y,
            nodes,
            self.data.n_classes,
            self.args.n_folds,
            self.args.embedding_estimators,
            self.seed,
        )

    def label_free(self, snapshot: Snapshot) -> np.ndarray:
        return self.embedder.label_free_embeddings(
            self.task(snapshot),
            self.args.pseudo_targets,
            self.args.embedding_estimators,
            self.args.n_folds,
            self.seed,
        )
