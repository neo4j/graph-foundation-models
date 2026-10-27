from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class Snapshot:
    """One graph with raw node features.

    The context nodes are the labeled train nodes in it. The split nodes are the nodes
    that this snapshot serves: the train, val or test nodes.
    """

    x: np.ndarray
    y: np.ndarray
    edge_index: torch.Tensor
    context: np.ndarray
    split_mask: np.ndarray


@dataclass
class GraphData:
    """A node-level task. Transductive split types share one snapshot for the three splits."""

    task: str
    n_classes: int | None
    numerical: np.ndarray
    fraction: np.ndarray
    categorical: np.ndarray
    snapshots: dict[str, Snapshot]
