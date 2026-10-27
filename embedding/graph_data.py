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


def apply_per_graph[T](function: Callable[[Data], T], graphs: dict[str, Data]) -> dict[str, T]:
    """Return `function(graphs[split])` for each split, with one call per distinct graph.

    Splits that share one graph share one result.
    """
    results = {}
    for graph in graphs.values():
        if id(graph) not in results:
            results[id(graph)] = function(graph)
    return {split: results[id(graph)] for split, graph in graphs.items()}
