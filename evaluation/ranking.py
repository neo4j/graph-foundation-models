"""Link prediction as ranking: for each source node of a test edge, all nodes are ranked and the test targets are looked for in the top TOP_K.

A dataset is a directory of RANKING_DIR with pickled scipy matrices `trn_mat.pkl`,
`val_mat.pkl` and `tst_mat.pkl` and the node features `feats.pkl`, reduced with
reduce_features on all nodes, which are all observed.
Imported splits are on directed graphs, so a test entry often has its reverse in the train or
validation matrix. The graph is made undirected and the test entries whose edge is a train
or validation edge are dropped. Recall@K and NDCG@K are averaged over the source nodes of the test
entries that are left. The context pairs are at most MAX_LINK_PAIRS // 2 validation edges
with as many uniform non-edges.
"""

import logging
import math
import pickle
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch_geometric.utils import negative_sampling, to_undirected

from evaluation.graphs import MAX_LINK_PAIRS, Graph, graph_record, reduce_features
from evaluation.metrics import standardize
from training import distributed


logger = logging.getLogger(__name__)

RANKING_DIR = Path(__file__).parents[1] / "data" / "ranking"
RANKING_DATASETS = (
    "cora",
    "citeseer",
    "pubmed",
    "CS",
    "products_home",
)  # AnyGraph datasets
TOP_K = 20
PAIR_CHUNK = 65_536
SOURCE_CHUNK = 256


def _read_edges(path: Path) -> torch.Tensor:
    """The edges (2, num_edges) of a pickled scipy sparse matrix, as stored."""
    with open(path, "rb") as f:
        matrix = pickle.load(f).tocoo()
    return torch.from_numpy(np.stack([matrix.row, matrix.col])).long()


def _read_features(path: Path) -> torch.Tensor:
    """The node features (num_nodes, num_features) of a pickled array."""
    with open(path, "rb") as f:
        return torch.from_numpy(pickle.load(f)).float()


def load_ranking_graphs(
    names: tuple[str, ...] = RANKING_DATASETS, seed: int = 0
) -> list[Graph]:
    """The datasets `names` as link tasks: the context pairs first, then the test entries that are not train or validation edges (see the module docstring)."""
    graphs = []
    for name in names:
        directory = RANKING_DIR / name
        x = _read_features(directory / "feats.pkl")
        x = reduce_features(x, len(x))
        edge_index = to_undirected(
            _read_edges(directory / "trn_mat.pkl"), num_nodes=len(x)
        )
        valid = to_undirected(_read_edges(directory / "val_mat.pkl"), num_nodes=len(x))
        test = _read_edges(directory / "tst_mat.pkl")
        known = torch.cat([edge_index, valid], dim=1)
        leaked = torch.isin(test[0] * len(x) + test[1], known[0] * len(x) + known[1])
        test = test[:, ~leaked]
        valid = valid[:, valid[0] < valid[1]]
        with distributed.fork_rng():
            torch.manual_seed(seed)
            positives = valid[:, torch.randperm(valid.shape[1])[: MAX_LINK_PAIRS // 2]]
            negatives = negative_sampling(
                torch.cat([edge_index, valid], dim=1), len(x), positives.shape[1]
            )
        context = torch.stack([positives, negatives], dim=2).flatten(1)
        pairs = torch.cat([context, test], dim=1)
        y = torch.cat(
            [torch.tensor([1, 0]).repeat(positives.shape[1]), torch.ones(test.shape[1])]
        )
        graphs.append(
            (
                name,
                standardize(x, len(x)),
                y.long(),
                edge_index,
                pairs,
                context.shape[1],
                test.shape[1],
            )
        )
    return graphs


def pair_scores(
    model: nn.Module,
    nodes: torch.Tensor,
    y_context: torch.Tensor,
    context: torch.Tensor,
    pairs: torch.Tensor,
) -> torch.Tensor:
    """The link scores (num_pairs,) of the `pairs` (2, num_pairs) of the one graph with node embeddings `nodes` (1, num_nodes, embed_dim), the log-odds of an edge given the `context` pairs (2, num_context) with labels `y_context`, in chunks of PAIR_CHUNK pairs."""
    scores = []
    for chunk in pairs.split(PAIR_CHUNK, dim=1):
        chunk_pairs = torch.cat([context, chunk], dim=1)[None]
        logits = model.pair_logits(nodes, y_context[None], chunk_pairs)[0]
        scores.append(logits[:, 1] - logits[:, 0])
    return torch.cat(scores)


def _rows(edge_index: torch.Tensor, rows: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """The dense boolean rows `rows` (num_rows, num_nodes) of the adjacency matrix of `edge_index`."""
    adjacency = torch.sparse_coo_tensor(
        edge_index,
        torch.ones(edge_index.shape[1], device=edge_index.device),
        (num_nodes, num_nodes),
    )
    return adjacency.index_select(0, rows).to_dense() > 0


def ranking_metrics(
    top: torch.Tensor, targets: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Recall@K and NDCG@K (num_sources,) of the ranked candidates `top` (num_sources, K) given the boolean test `targets` (num_sources, num_nodes).

    Recall@K is the share of the targets of a source in its top K. NDCG@K has binary gains
    and an ideal ranking of min(num_targets, K) targets.
    """
    hits = targets.gather(1, top).float()
    num_targets = targets.sum(dim=1)
    gains = 1 / torch.log2(torch.arange(top.shape[1], device=top.device) + 2)
    ideal = gains.cumsum(dim=0)[num_targets.clamp(max=top.shape[1]) - 1]
    return hits.sum(dim=1) / num_targets, (hits * gains).sum(dim=1) / ideal


def evaluate(
    model: nn.Module,
    graphs: list[Graph],
    device: torch.device,
    seed: int | None = 0,
    *,
    timing: bool = False,
) -> list[dict[str, object]]:
    """The record of the model on each ranking graph, with the index of the graph as "split" and its "seed": Recall@K and NDCG@K (TOP_K) over the source nodes of the test edges.

    The node embeddings are computed once per graph, with the feature IDs drawn with
    `seed`, or with the index of the graph for None, as in evaluation.graphs.evaluate.
    Each source node is scored against all nodes in chunks of SOURCE_CHUNK sources, with
    its train edges removed from the ranking. With `timing`, the record has the seconds
    of the whole ranking of the graph, logged.
    """
    model.eval()
    records = []
    with distributed.fork_rng(), torch.no_grad():
        for index, graph in enumerate(graphs):
            graph_seed = index if seed is None else seed
            torch.manual_seed(graph_seed)
            start = time.perf_counter()
            group, x, y, edge_index, pairs, num_train, num_test = graph
            x, y, edge_index, pairs = (t.to(device) for t in (x, y, edge_index, pairs))
            num_nodes = len(x)
            y_context, context, test = (
                y[:num_train],
                pairs[:, :num_train],
                pairs[:, num_train:],
            )
            nodes = model.aggregate(
                model.encode_nodes(x[None], y_context[None, :0], edge_index),
                num_nodes,
                edge_index,
            )
            recalls, ndcgs = [], []
            for sources in test[0].unique().split(SOURCE_CHUNK):
                candidates = torch.stack(
                    [
                        sources.repeat_interleave(num_nodes),
                        torch.arange(num_nodes, device=device).repeat(len(sources)),
                    ]
                )
                scores = pair_scores(model, nodes, y_context, context, candidates).view(
                    len(sources), num_nodes
                )
                scores[_rows(edge_index, sources, num_nodes)] = -math.inf
                top = scores.topk(TOP_K, dim=1).indices
                recall, ndcg = ranking_metrics(top, _rows(test, sources, num_nodes))
                recalls.append(recall)
                ndcgs.append(ndcg)
            metrics = {
                f"recall@{TOP_K}": torch.cat(recalls).mean().item(),
                f"ndcg@{TOP_K}": torch.cat(ndcgs).mean().item(),
            }
            record = graph_record(graph, metrics) | {
                "split": index,
                "seed": graph_seed,
                "num_sources": sum(len(r) for r in recalls),
            }
            if timing:
                torch.cuda.synchronize(device)
                record["timing"] = {"ranking": time.perf_counter() - start}
                logger.info(
                    f"  {group} split {index}: {record['timing']['ranking']:.3f} s"
                )
            records.append(record)
    return records
