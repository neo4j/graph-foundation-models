from collections.abc import Callable
from dataclasses import dataclass

from torch_geometric.data import Data


@dataclass
class GraphTask:
    """A task on the PyG graphs of a GraphLand dataset, one graph per split.

    The splits of a transductive split type share one graph. Every graph has the GraphLand
    feature-type masks, a `train_mask` for its context nodes (the labeled train nodes in it)
    and a mask of the nodes of its own split, such as `val_mask` for the val graph.
    """

    task: str
    n_classes: int | None
    graphs: dict[str, Data]


def apply_per_graph[V, T](
    function: Callable[[V], T], values: dict[str, V]
) -> dict[str, T]:
    """Return `function(values[split])` for each split, with one call per distinct value.

    Splits that share one graph share its values, such as its features, and so share one
    result.
    """
    results = {}
    for value in values.values():
        if id(value) not in results:
            results[id(value)] = function(value)
    return {split: results[id(value)] for split, value in values.items()}
