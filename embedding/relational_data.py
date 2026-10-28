"""A relational database with one entity-level prediction task, as raw arrays.

An example is an entity row at a timestamp with a target. Only database rows dated at or
before the timestamp may be used to predict it. `TemporalSampler` turns examples into one
graph of per-example neighborhoods that respect the timestamps, and `PaddedFeatures` puts
the typed columns of all tables into one feature matrix for its nodes.
"""

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd


MAX_CATEGORIES = 200
DAY = np.timedelta64(1, "D")


@dataclass
class Table:
    df: pd.DataFrame
    key: str
    foreign_keys: dict[str, str]
    time: str | None


@dataclass
class Examples:
    """Entity row indices, timestamps and targets of the examples of one split."""

    entity: np.ndarray
    time: np.ndarray
    y: np.ndarray


@dataclass
class RelationalTask:
    tables: dict[str, Table]
    entity_table: str
    task: str
    n_classes: int | None
    y_std: float
    examples: dict[str, Examples]
    X: np.ndarray
    categorical: np.ndarray
    columns: list[str]

    def entity_rows(self) -> np.ndarray:
        """The distinct entity rows of all examples, sorted."""
        return np.unique(
            np.concatenate([examples.entity for examples in self.examples.values()])
        )

    def stacked(self) -> tuple[Examples, dict[str, np.ndarray]]:
        """All examples in split order, and the indices of each split in them."""
        splits = list(self.examples.values())
        fields = ("entity", "time", "y")
        examples = Examples(
            *(np.concatenate([getattr(p, f) for p in splits]) for f in fields)
        )
        sizes = np.cumsum([0, *(len(p.y) for p in splits)])
        rows = {
            split: np.arange(sizes[i], sizes[i + 1])
            for i, split in enumerate(self.examples)
        }
        return examples, rows


def _is_identifier(name: str) -> bool:
    words = re.sub(r"([a-z])([A-Z])", r"\1_\2", name).split("_")
    return name.endswith("ID") or any(word.lower() == "id" for word in words)


def typed_columns(
    df: pd.DataFrame, drop: set[str | None]
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Return the usable columns as floats, with a categorical mask and the column names.

    Numbers stay numbers, dates become days, booleans and strings with at most
    MAX_CATEGORIES distinct values become categorical codes. Other columns are dropped: free
    text, lists, and columns named like identifiers (user_id, userId, AccountId, UserAgentID).
    """
    columns, categorical, names = [], [], []
    for name in df.columns:
        if name in drop or _is_identifier(name):
            continue
        series = df[name]
        if pd.api.types.is_datetime64_any_dtype(series):
            values = (
                series.to_numpy(dtype="datetime64[ns]") - np.datetime64(0, "ns")
            ) / DAY
            is_categorical = False
        elif pd.api.types.is_bool_dtype(series):
            values = series.astype("float64").to_numpy()
            is_categorical = True
        elif pd.api.types.is_numeric_dtype(series):
            values = series.astype("float64").to_numpy()
            is_categorical = False
        elif (
            series.dropna().map(type).eq(str).all()
            and series.nunique() <= MAX_CATEGORIES
        ):
            values = series.astype("category").cat.codes.to_numpy().astype(np.float64)
            values[values < 0] = np.nan
            is_categorical = True
        else:
            continue
        columns.append(values)
        categorical.append(is_categorical)
        names.append(name)
    X = np.stack(columns, axis=1) if columns else np.zeros((len(df), 0))
    return X.astype(np.float32), np.array(categorical, dtype=bool), names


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
            name: table.df[table.time].to_numpy(dtype="datetime64[ns]")
            if table.time
            else None
            for name, table in tables.items()
        }
        self.links = []
        for child, table in tables.items():
            for column, parent in table.foreign_keys.items():
                parent_df = tables[parent].df
                parent_row = pd.Index(parent_df[tables[parent].key]).get_indexer(
                    table.df[column]
                )
                if self.times[child] is None:
                    times, rank = None, np.zeros(len(parent_row), dtype=np.int64)
                else:
                    times, rank = np.unique(self.times[child], return_inverse=True)
                ranks = len(rank) and int(rank.max()) + 2
                valid = np.flatnonzero(parent_row >= 0)
                key = parent_row[valid] * ranks + rank[valid]
                order = np.argsort(key, kind="stable")
                children, key = valid[order], key[order]
                pointer = np.searchsorted(
                    parent_row[children], np.arange(len(parent_df) + 1)
                )
                self.links.append(
                    Link(
                        child, parent, parent_row, children, pointer, key, ranks, times
                    )
                )

    def _allowed(self, table: str, rows: np.ndarray, times: np.ndarray) -> np.ndarray:
        if self.times[table] is None:
            return np.ones(len(rows), dtype=bool)
        return self.times[table][rows] <= times

    def _recent_children(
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
        offsets = np.arange(counts.sum()) - np.repeat(
            np.cumsum(counts) - counts, counts
        )
        return link.children[np.repeat(start, counts) + offsets], source

    def _node_key(
        self, example: np.ndarray, table: np.ndarray, row: np.ndarray
    ) -> np.ndarray:
        return (example * len(self.names) + table) * self.stride + row

    def sample(
        self,
        entity: str,
        entity_rows: np.ndarray,
        times: np.ndarray,
        num_neighbors: list[int],
    ) -> Subgraph:
        example = np.arange(len(entity_rows))
        table = np.full(len(entity_rows), self.names.index(entity))
        row = entity_rows.copy()
        edges = []
        frontier = np.arange(len(entity_rows))
        for k in num_neighbors:
            found, origin = [], []
            for link in self.links:
                child, parent = (
                    self.names.index(link.child),
                    self.names.index(link.parent),
                )
                at_child = frontier[table[frontier] == child]
                parents = link.parent_row[row[at_child]]
                keep = parents >= 0
                keep[keep] = self._allowed(
                    link.parent, parents[keep], times[example[at_child][keep]]
                )
                found.append(
                    (
                        example[at_child][keep],
                        np.full(keep.sum(), parent),
                        parents[keep],
                    )
                )
                origin.append(at_child[keep])
                at_parent = frontier[table[frontier] == parent]
                children, source = self._recent_children(
                    link, row[at_parent], times[example[at_parent]], k
                )
                found.append(
                    (
                        example[at_parent][source],
                        np.full(len(children), child),
                        children,
                    )
                )
                origin.append(at_parent[source])
            pieces = zip(*found, strict=True)
            new_example, new_table, new_row = (
                np.concatenate(piece) for piece in pieces
            )
            origin = np.concatenate(origin)
            keys = self._node_key(example, table, row)
            new_keys = self._node_key(new_example, new_table, new_row)
            fresh_keys, first = np.unique(new_keys, return_index=True)
            fresh = first[~np.isin(fresh_keys, keys)]
            start = len(example)
            example = np.concatenate([example, new_example[fresh]])
            table = np.concatenate([table, new_table[fresh]])
            row = np.concatenate([row, new_row[fresh]])
            keys = self._node_key(example, table, row)
            order = np.argsort(keys)
            target = order[np.searchsorted(keys[order], new_keys)]
            edges.append(np.stack([origin, target]))
            frontier = np.arange(start, len(example))
            if len(frontier) == 0:
                break
        edge_index = (
            np.concatenate(edges, axis=1) if edges else np.empty((2, 0), dtype=np.int64)
        )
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
            name: table.df[table.time].to_numpy(dtype="datetime64[ns]")
            if table.time
            else None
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
                age = (
                    times[subgraph.example[nodes]]
                    - self.times[name][subgraph.row[nodes]]
                )
                X[nodes, -1] = age / DAY
        return X
