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
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import sdm
import torch
from torch import Tensor
from torch_geometric.data import Data

from embedding.graph_data import GraphTask
from embedding.label_free import (
    fold_splits,
    pseudo_target_values,
    select_pseudo_targets,
)
from embedding.relational_data import RelationalTask


D_MODEL = 512
TARGET = "__target__"
NODE_ID = "node_id"


@dataclass
class EntityTask:
    """Examples that point to rows of one table of a relational database.

    `examples` holds the key of each example's entity row, and its timestamp when the
    database is temporal. `entity_rows` maps each example to its row in the entity table.
    """

    data: sdm.RelationalData
    table: str
    key: str
    examples: sdm.TableTensor
    entity_rows: np.ndarray
    time_column: str | None = None
    time_columns: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.sampler = self.data.sampler(self.time_columns)
        self.link = {
            "task_column": self.key,
            "table": self.table,
            "table_column": self.key,
        }

    @property
    def groups(self) -> np.ndarray | None:
        """Examples of one entity share a fold when examples have timestamps."""
        return None if self.time_column is None else self.entity_rows

    def with_table(self, table: sdm.TableTensor) -> "EntityTask":
        tables = {**self.data.tables, self.table: table}
        data = sdm.RelationalData(tables, self.data.relationships)
        return EntityTask(
            data,
            self.table,
            self.key,
            self.examples,
            self.entity_rows,
            self.time_column,
            self.time_columns,
        )

    def features(self) -> tuple[np.ndarray, np.ndarray, list[str]]:
        """Raw feature columns of the entity table: values, categorical mask, names."""
        table = self.data.tables[self.table]
        numerical = table.columns[sdm.Stype.numerical]
        categorical = table.columns[sdm.Stype.categorical]
        X = np.concatenate(
            [
                table.numerical.numpy(),
                table.categorical.code.numpy().astype(np.float32),
            ],
            axis=1,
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
            model.icl_block.head.register_forward_pre_hook(self._capture)
        self.captured = []

    def _capture(self, _module, args: tuple[Tensor, ...]) -> None:
        self.captured.append(args[0].detach().float().cpu())

    @torch.no_grad()
    def run(
        self,
        task: EntityTask,
        y: np.ndarray,
        context: np.ndarray,
        query: np.ndarray,
        n_classes: int | None,
        n_estimators: int,
        seed: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Predict the query examples, with the context examples as labeled examples.

        `y` holds a target for every example; only the context entries are used. Return the
        predictions (class probabilities or regression values; zeros outside the query) and
        the embeddings of shape (n_examples, n_estimators * D_MODEL), zeros outside the query.
        With more than ten classes, the model runs one error-correcting code per group of
        classes, and the embedding concatenates the vectors of all codes.
        """
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        context_rows = np.flatnonzero(context)
        if len(context_rows) > self.context_size:
            context_rows = np.sort(
                rng.choice(context_rows, self.context_size, replace=False)
            )
        query_rows = np.flatnonzero(query)

        y_context = y[context_rows].astype(
            np.float32 if n_classes is None else np.int64
        )
        y_context = torch.from_numpy(y_context).unsqueeze(-1)
        x_context = torch.cat(
            [
                task.examples[torch.from_numpy(context_rows)],
                sdm.TableTensor.from_tensor(y_context, [TARGET]),
            ],
            dim=-1,
        )
        x_context, related = task.sampler(
            x_context, task.link, self.num_neighbors, task.time_column
        ).to(self.device)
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
        embeddings = None
        for rows in np.array_split(
            query_rows, max(1, len(query_rows) // self.batch_size)
        ):
            x_query, related = task.sampler(
                task.examples[torch.from_numpy(rows)],
                task.link,
                self.num_neighbors,
                task.time_column,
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
            captured = torch.cat(
                [c.reshape(-1, len(rows), D_MODEL) for c in self.captured]
            )
            if embeddings is None:
                embeddings = np.zeros(
                    (len(y), captured.shape[0] * D_MODEL), dtype=np.float32
                )
            embeddings[rows] = captured.movedim(0, 1).flatten(1).numpy()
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
        """Embed the given examples without their own target in the context.

        The other given examples are the context. The result has one row per given example,
        in their order.
        """
        groups = None if task.groups is None else task.groups[nodes]
        embeddings = None
        for context, query in fold_splits(
            n_classes is not None, n_folds, y[nodes], groups
        ):
            context_mask = np.zeros(len(y), dtype=bool)
            context_mask[nodes[context]] = True
            query_mask = np.zeros(len(y), dtype=bool)
            query_mask[nodes[query]] = True
            _, fold_embeddings = self.run(
                task, y, context_mask, query_mask, n_classes, n_estimators, seed
            )
            if embeddings is None:
                embeddings = np.empty(
                    (len(nodes), fold_embeddings.shape[1]), dtype=np.float32
                )
            embeddings[query] = fold_embeddings[nodes[query]]
        return embeddings

    def label_free_embeddings(
        self,
        task: EntityTask,
        X: np.ndarray,
        categorical: np.ndarray,
        names: list[str],
        n_targets: int,
        n_estimators: int,
        n_folds: int,
        seed: int,
    ) -> np.ndarray:
        """Embed every example without a task target, with entity columns as pseudo-targets.

        `X` holds the raw values of the entity rows in the columns `names` of the entity
        table. Each pseudo-target column is removed from the entity table and predicted from
        the other columns and the sampled related rows.
        """
        nodes = np.arange(len(task.entity_rows))
        embeddings = []
        for target in select_pseudo_targets(
            X, categorical, n_targets, np.random.default_rng(seed)
        ):
            y, n_classes = pseudo_target_values(X[task.entity_rows], target)
            table = task.data.tables[task.table].drop_columns(names[target.column])
            embeddings.append(
                self.out_of_fold_embeddings(
                    task.with_table(table),
                    y,
                    nodes,
                    n_classes,
                    n_folds,
                    n_estimators,
                    seed,
                )
            )
        return np.concatenate(embeddings, axis=1)


def _graph_task(graph: Data) -> EntityTask:
    """A GraphLand graph as a nodes table and an edges table."""
    x = graph.x.numpy()
    columns = {NODE_ID: np.arange(graph.num_nodes)}
    stypes = {NODE_ID: "id"}
    for column, is_categorical in enumerate(graph.x_categorical_mask.numpy()):
        name = f"feature_{column}"
        dtype = np.int64 if is_categorical else np.float32
        columns[name] = x[:, column].astype(dtype)
        stypes[name] = "categorical" if is_categorical else "numerical"
    nodes = sdm.TableTensor.from_pandas(pd.DataFrame(columns), stypes=stypes)
    src, dst = graph.edge_index.numpy()
    once = src < dst
    edges = sdm.TableTensor.from_pandas(
        pd.DataFrame({"src": src[once], "dst": dst[once]}),
        stypes={"src": "id", "dst": "id"},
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
    return EntityTask(
        data, "nodes", NODE_ID, nodes[NODE_ID], np.arange(graph.num_nodes)
    )


class Runner:
    """Kumo Relational on the graphs of a GraphLand dataset."""

    def __init__(self, data: GraphTask, args: argparse.Namespace, seed: int):
        self.n_classes = data.n_classes
        self.args = args
        self.seed = seed
        self.embedder = KumoEmbedder(
            torch.device(args.device), tuple(args.num_neighbors), args.context_size
        )
        self.tasks = {}

    def _task(self, graph: Data) -> EntityTask:
        if id(graph) not in self.tasks:
            self.tasks[id(graph)] = _graph_task(graph)
        return self.tasks[id(graph)]

    def _run(self, graph: Data, n_estimators: int) -> tuple[np.ndarray, np.ndarray]:
        context = graph.train_mask.numpy()
        return self.embedder.run(
            self._task(graph),
            graph.y.numpy(),
            context,
            ~context,
            self.n_classes,
            n_estimators,
            self.seed,
        )

    def predict(
        self, graph: Data, nodes: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray | None]:
        prediction = self._run(graph, self.args.n_estimators)[0][nodes]
        classes = None if self.n_classes is None else np.arange(self.n_classes)
        return prediction, classes

    def embed(self, graph: Data) -> np.ndarray:
        return self._run(graph, self.args.embedding_estimators)[1]

    def out_of_fold(self, graph: Data, nodes: np.ndarray) -> np.ndarray:
        return self.embedder.out_of_fold_embeddings(
            self._task(graph),
            graph.y.numpy(),
            nodes,
            self.n_classes,
            self.args.n_folds,
            self.args.embedding_estimators,
            self.seed,
        )

    def label_free(self, graph: Data) -> np.ndarray:
        task = self._task(graph)
        return self.embedder.label_free_embeddings(
            task,
            *task.features(),
            self.args.pseudo_targets,
            self.args.embedding_estimators,
            self.args.n_folds,
            self.seed,
        )


def _relational_task(data: RelationalTask) -> EntityTask:
    """A RelBench database as Kumo tables, with all examples of all splits as task rows."""
    tables = {}
    for name, table in data.tables.items():
        keys = {table.key: "id", **dict.fromkeys(table.foreign_keys, "id")}
        stypes = sdm.infer_stypes(
            table.df.head(10_000), keys, text="drop", unsupported="drop"
        )
        tables[name] = sdm.TableTensor.from_pandas(table.df, stypes=stypes)
    relationships = [
        {
            "left_table": name,
            "left_column": column,
            "right_table": parent,
            "right_column": data.tables[parent].key,
        }
        for name, table in data.tables.items()
        for column, parent in table.foreign_keys.items()
    ]
    time_columns = {
        name: table.time for name, table in data.tables.items() if table.time
    }
    entity = data.tables[data.entity_table]
    entity_rows = np.concatenate(
        [examples.entity for examples in data.examples.values()]
    )
    times = np.concatenate([examples.time for examples in data.examples.values()])
    examples = sdm.TableTensor.from_pandas(
        pd.DataFrame(
            {entity.key: entity.df[entity.key].to_numpy()[entity_rows], "time": times}
        ),
        stypes={entity.key: "id", "time": "datetime"},
    )
    return EntityTask(
        sdm.RelationalData(tables, relationships),
        data.entity_table,
        entity.key,
        examples,
        entity_rows,
        "time",
        time_columns,
    )


class RelBenchRunner:
    """Kumo Relational on a RelBench task. Examples are rows of one table of all splits."""

    def __init__(self, data: RelationalTask, args: argparse.Namespace, seed: int):
        self.data = data
        self.args = args
        self.seed = seed
        self.embedder = KumoEmbedder(
            torch.device(args.device), tuple(args.num_neighbors), args.context_size
        )
        self.task = _relational_task(data)
        self.y = np.concatenate([examples.y for examples in data.examples.values()])
        sizes = np.cumsum(
            [0, *(len(examples.y) for examples in data.examples.values())]
        )
        self.rows = {
            split: np.arange(sizes[i], sizes[i + 1])
            for i, split in enumerate(data.examples)
        }

    def _mask(self, split: str) -> np.ndarray:
        mask = np.zeros(len(self.y), dtype=bool)
        mask[self.rows[split]] = True
        return mask

    def _run(self, split: str, n_estimators: int) -> tuple[np.ndarray, np.ndarray]:
        prediction, embeddings = self.embedder.run(
            self.task,
            self.y,
            self._mask("train"),
            self._mask(split),
            self.data.n_classes,
            n_estimators,
            self.seed,
        )
        return prediction[self.rows[split]], embeddings[self.rows[split]]

    def predict(self, split: str) -> np.ndarray:
        return self._run(split, self.args.n_estimators)[0]

    def embed(self, split: str) -> np.ndarray:
        return self._run(split, self.args.embedding_estimators)[1]

    def out_of_fold_train(self) -> np.ndarray:
        return self.embedder.out_of_fold_embeddings(
            self.task,
            self.y,
            self.rows["train"],
            self.data.n_classes,
            self.args.n_folds,
            self.args.embedding_estimators,
            self.seed,
        )

    def label_free(self) -> dict[str, np.ndarray]:
        embeddings = self.embedder.label_free_embeddings(
            self.task,
            self.data.X,
            self.data.categorical,
            self.data.columns,
            self.args.pseudo_targets,
            self.args.embedding_estimators,
            self.args.n_folds,
            self.seed,
        )
        return {split: embeddings[rows] for split, rows in self.rows.items()}
