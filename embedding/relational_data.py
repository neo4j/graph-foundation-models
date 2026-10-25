"""A relational database with one entity-level prediction task, as raw arrays.

An example is an entity row at a timestamp with a target. Only database rows dated at or
before the timestamp may be used to predict it.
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
    """Entity row indices, timestamps and targets of the examples of one part."""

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
        return np.unique(np.concatenate([part.entity for part in self.examples.values()]))


def is_identifier(name: str) -> bool:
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
        if name in drop or is_identifier(name):
            continue
        series = df[name]
        if pd.api.types.is_datetime64_any_dtype(series):
            values = (series.to_numpy(dtype="datetime64[ns]") - np.datetime64(0, "ns")) / DAY
            is_categorical = False
        elif pd.api.types.is_bool_dtype(series):
            values = series.astype("float64").to_numpy()
            is_categorical = True
        elif pd.api.types.is_numeric_dtype(series):
            values = series.astype("float64").to_numpy()
            is_categorical = False
        elif series.dropna().map(type).eq(str).all() and series.nunique() <= MAX_CATEGORIES:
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
