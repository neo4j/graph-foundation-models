"""Link prediction: one score per candidate node pair, on random edge splits of twelve graphs and on the temporal split of ogbl-collab.

A random split holds out HOLDOUT_SHARE of the unique undirected edges of a graph without
self-loops, CONTEXT_SHARE of them as labeled context pairs and the rest as test pairs,
each with as many non-edges of the full graph drawn uniformly without replacement, and
keeps the other edges as the observed graph. The four structural graphs have no features: the model gets one standard normal feature drawn with
STRUCTURAL_FEATURE_SEED, which carries no information, as it drops constant features. The
temporal split of ogbl-collab observes the
collaborations through 2017, takes the 2018 collaborations as context pairs and the 2019
ones as test pairs, with as many negatives, drawn from the official candidate pools as
far as they allow.

The pairs of a split are the context pairs, the balanced test pairs, which give ROC-AUC,
and the candidate pairs of the ranking metrics (see candidate_pairs): at most
RANKING_EDGES test edges, drawn uniformly, in both orientations as queries, and for each
query source NUM_NEGATIVES nodes drawn
uniformly without replacement from the nodes that are not the source and not its
neighbors in the full graph, all of them when there are fewer. The rank of a query is one
plus the number of negatives of its source with a higher score, ties counting one half,
which gives MRR and Hits@HITS_K; Recall@TOP_K of a source is the share of its query
targets with rank at most TOP_K among its negatives and its other query targets (see
ranking_metrics).
"""

import json
import logging
import math
import sys
import time
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd
import scipy.io
import torch
import torch.nn as nn
from torch_geometric.data import Data
from torch_geometric.utils import to_undirected

from evaluation.graphs import (
    MAX_LINK_PAIRS,
    PYG_DATASETS,
    Graph,
    _graphland_data,
    _pyg_data,
    graph_record,
)
from evaluation.metrics import (
    class_probabilities,
    classification_metrics,
    format_metrics,
)
from neo4j_gfm.ensemble import predict
from neo4j_gfm.transforms import load_features


logger = logging.getLogger(__name__)


DATA_DIR = Path(__file__).parents[1] / "data"
STRUCTURAL_URL = "https://github.com/muhanzhang/SEAL/raw/master/MATLAB/data/{}.mat"
STRUCTURAL_FILES = {"c.ele": "Celegans", "usair": "USAir", "pb": "PB", "ns": "NS"}
MUSAE_URL = "https://github.com/benedekrozemberczki/MUSAE/raw/master/input/{}"
MUSAE_FILES = {
    "facebook_edges.csv": "edges/facebook_edges.csv",
    "facebook_features.json": "features/facebook.json",
}
COLLAB_URL = "http://snap.stanford.edu/ogb/data/linkproppred/collab.zip"
ATTRIBUTED_DATASETS = (
    "cora",
    "citeseer",
    "pubmed",
    "amazon photo",
    "coauthor cs",
    "wiki-cs",
    "facebook",
    "city-roads-M",
)
LINK_PREDICTION_DATASETS = (
    ATTRIBUTED_DATASETS + tuple(STRUCTURAL_FILES) + ("ogbl-collab",)
)
HOLDOUT_SHARE = 0.15
CONTEXT_SHARE = 1 / 3
NUM_SPLITS = 10
COLLAB_SEED = 0
CONTEXT_CAP_SEED = 0
STRUCTURAL_FEATURE_SEED = 0
RANKING_EDGES = 1024
NUM_NEGATIVES = 1000
HITS_K = 10
TOP_K = 20
SOURCE_CHUNK = 4096
QUERY_CHUNK = 8192


def unique_edges(edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """The unique undirected edges (2, num_edges) of `edge_index`, with the smaller node first, without self-loops."""
    u, v = edge_index[:, edge_index[0] != edge_index[1]]
    codes = torch.unique(torch.minimum(u, v) * num_nodes + torch.maximum(u, v))
    return torch.stack([codes // num_nodes, codes % num_nodes])


def sample_non_edges(
    edges: torch.Tensor, num_nodes: int, num_samples: int, generator: torch.Generator
) -> torch.Tensor:
    """`num_samples` unordered node pairs (2, num_samples) that are not self-pairs and not among the unique `edges` (2, num_edges), drawn uniformly without replacement by rejection."""
    edge_codes = edges[0] * num_nodes + edges[1]
    codes = torch.empty(0, dtype=torch.long)
    while len(codes) < num_samples:
        u = torch.randint(num_nodes, (2 * num_samples,), generator=generator)
        v = torch.randint(num_nodes, (2 * num_samples,), generator=generator)
        u, v = u[u != v], v[u != v]
        drawn = torch.minimum(u, v) * num_nodes + torch.maximum(u, v)
        drawn = drawn[~torch.isin(drawn, edge_codes) & ~torch.isin(drawn, codes)]
        codes = torch.cat([codes, torch.unique(drawn)])
    codes = codes[torch.randperm(len(codes), generator=generator)[:num_samples]]
    return torch.stack([codes // num_nodes, codes % num_nodes])


def candidate_negatives(
    edges: torch.Tensor,
    sources: torch.Tensor,
    num_nodes: int,
    generator: torch.Generator,
) -> torch.Tensor:
    """NUM_NEGATIVES nodes (num_sources, NUM_NEGATIVES) per source of `sources`, drawn uniformly without replacement from the nodes that are not the source and not its neighbors in the unique `edges` (2, num_edges), in chunks of SOURCE_CHUNK sources. A source with fewer such nodes gets all of them, padded with the source itself.

    Each chunk draws twice NUM_NEGATIVES nodes per source, drops the source, its
    neighbors and the repeated draws, and keeps the first NUM_NEGATIVES in draw order.
    A source left short, which happens when the graph has few more nodes than
    NUM_NEGATIVES, takes a random permutation of its eligible nodes instead.
    """
    edge_codes = torch.cat(
        [edges[0] * num_nodes + edges[1], edges[1] * num_nodes + edges[0]]
    )
    negatives = sources[:, None].repeat(1, NUM_NEGATIVES)
    for rows in torch.arange(len(sources)).split(SOURCE_CHUNK):
        draws = torch.randint(
            num_nodes, (len(rows), 2 * NUM_NEGATIVES), generator=generator
        )
        source = sources[rows][:, None]
        ordered, order = draws.sort(dim=1)
        repeated = torch.zeros_like(draws, dtype=torch.bool)
        repeated.scatter_(1, order[:, 1:], ordered[:, 1:] == ordered[:, :-1])
        valid = (
            (draws != source)
            & ~torch.isin(source * num_nodes + draws, edge_codes)
            & ~repeated
        )
        full = valid.sum(dim=1) >= NUM_NEGATIVES
        kept = valid[full] & (valid[full].cumsum(dim=1) <= NUM_NEGATIVES)
        negatives[rows[full]] = draws[full][kept].view(-1, NUM_NEGATIVES)
        for row in rows[~full].tolist():
            eligible = torch.ones(num_nodes, dtype=torch.bool)
            eligible[sources[row]] = False
            eligible[edges[1, edges[0] == sources[row]]] = False
            eligible[edges[0, edges[1] == sources[row]]] = False
            nodes = eligible.nonzero().flatten()
            nodes = nodes[torch.randperm(len(nodes), generator=generator)]
            negatives[row, : min(len(nodes), NUM_NEGATIVES)] = nodes[:NUM_NEGATIVES]
    return negatives


def candidate_pairs(
    edges: torch.Tensor,
    test_edges: torch.Tensor,
    num_nodes: int,
    generator: torch.Generator,
) -> torch.Tensor:
    """The candidate pairs (2, num_candidates) of the ranking metrics for the `test_edges` (2, num_test_edges) of a split of the graph with unique `edges` (2, num_edges): the queries, at most RANKING_EDGES of the test edges drawn uniformly with `generator` in both orientations, then the NUM_NEGATIVES negatives of each query source (see candidate_negatives), the sources in ascending order."""
    if test_edges.shape[1] > RANKING_EDGES:
        chosen = torch.randperm(test_edges.shape[1], generator=generator)
        test_edges = test_edges[:, chosen[:RANKING_EDGES]]
    queries = torch.cat([test_edges, test_edges.flip(0)], dim=1)
    sources = queries[0].unique()
    negatives = candidate_negatives(edges, sources, num_nodes, generator)
    return torch.cat(
        [
            queries,
            torch.stack(
                [sources.repeat_interleave(NUM_NEGATIVES), negatives.flatten()]
            ),
        ],
        dim=1,
    )


def num_queries(num_test_edges: int) -> int:
    """The number of queries among the candidate pairs of a split with `num_test_edges` test edges."""
    return 2 * min(num_test_edges, RANKING_EDGES)


def edge_split(
    edge_index: torch.Tensor, num_nodes: int, seed: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """The random split `seed` of the graph `edge_index`: the observed edges (2, num_observed) in both directions, the pairs (2, num_pairs) with the context pairs first, then the test pairs, then the candidate pairs (see candidate_pairs), the labels (num_context + num_test,) of the context and test pairs with 1 for an edge, and the number of context pairs."""
    edges = unique_edges(edge_index, num_nodes)
    num_held = round(HOLDOUT_SHARE * edges.shape[1])
    num_context = round(CONTEXT_SHARE * num_held)
    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(edges.shape[1], generator=generator)
    held = edges[:, order[:num_held]]
    negatives = sample_non_edges(edges, num_nodes, num_held, generator)
    pairs = torch.cat(
        [
            held[:, :num_context],
            negatives[:, :num_context],
            held[:, num_context:],
            negatives[:, num_context:],
        ],
        dim=1,
    )
    y = torch.cat(
        [
            torch.ones(num_context),
            torch.zeros(num_context),
            torch.ones(num_held - num_context),
            torch.zeros(num_held - num_context),
        ]
    ).long()
    candidates = candidate_pairs(edges, held[:, num_context:], num_nodes, generator)
    observed = to_undirected(edges[:, order[num_held:]], num_nodes=num_nodes)
    return observed, torch.cat([pairs, candidates], dim=1), y, 2 * num_context


def _structural_data(name: str) -> Data:
    """The structural graph `name`, downloaded from the SEAL repository when missing, with one standard normal feature of STRUCTURAL_FEATURE_SEED."""
    path = DATA_DIR / "seal" / f"{STRUCTURAL_FILES[name]}.mat"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urlretrieve(STRUCTURAL_URL.format(STRUCTURAL_FILES[name]), path)
    adjacency = scipy.io.loadmat(path)["net"].tocoo()
    edge_index = torch.from_numpy(np.stack([adjacency.row, adjacency.col])).long()
    num_nodes = adjacency.shape[0]
    generator = torch.Generator().manual_seed(STRUCTURAL_FEATURE_SEED)
    return Data(
        x=torch.randn(num_nodes, 1, generator=generator),
        edge_index=to_undirected(edge_index, num_nodes=num_nodes),
    )


def _facebook_data() -> Data:
    """The Facebook Page-Page graph, downloaded from the MUSAE repository when missing, with its binary page description features."""
    directory = DATA_DIR / "musae"
    for file, remote in MUSAE_FILES.items():
        if not (directory / file).exists():
            directory.mkdir(parents=True, exist_ok=True)
            urlretrieve(MUSAE_URL.format(remote), directory / file)
    edges = torch.from_numpy(pd.read_csv(directory / "facebook_edges.csv").to_numpy())
    with open(directory / "facebook_features.json") as f:
        features = {int(node): ids for node, ids in json.load(f).items()}
    x = torch.zeros(len(features), 1 + max(max(ids) for ids in features.values()))
    for node, ids in features.items():
        x[node, ids] = 1
    return Data(x=x, edge_index=to_undirected(edges.T, num_nodes=len(x)))


def link_prediction_data(name: str) -> Data:
    """The graph `name` of LINK_PREDICTION_DATASETS, except ogbl-collab, with undirected edges and its released features."""
    if name in PYG_DATASETS:
        return _pyg_data(name)
    if name in STRUCTURAL_FILES:
        return _structural_data(name)
    if name == "facebook":
        return _facebook_data()
    return _graphland_data(name)


def _pair_codes(pairs: np.ndarray, num_nodes: int) -> np.ndarray:
    """One integer code per ordered pair of `pairs` (num_pairs, 2)."""
    return pairs[:, 0] * num_nodes + pairs[:, 1]


def _ordered_pool(
    candidates: torch.Tensor, edges: torch.Tensor, num_nodes: int
) -> np.ndarray:
    """The official negative candidates (num_candidates, 2) with the smaller node first, without self-pairs, duplicates and the unique `edges` (2, num_edges) of the full graph, in lexicographic order."""
    pairs = np.sort(candidates.numpy(), axis=1)
    pairs = np.unique(pairs[pairs[:, 0] != pairs[:, 1]], axis=0)
    codes = _pair_codes(pairs, num_nodes)
    return pairs[~np.isin(codes, _pair_codes(edges.T.numpy(), num_nodes))]


def collab_split() -> tuple[Data, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """ogbl-collab, downloaded from OGB when missing, with its temporal split: the data with the author features, the observed collaborations through 2017 in both directions, the pairs with the 2018 context pairs first, then the 2019 test pairs, then the candidate pairs of the 2019 collaborations (see candidate_pairs), the labels of the context and test pairs, and the number of context pairs.

    The official split files are pickles of NumPy arrays. The two official negative
    candidate pools of 100,000 pairs each are almost the same set of pairs, so they
    cannot give the 46,329 test and 60,084 context negatives without overlap. The test
    negatives are drawn from the official test pool uniformly without replacement with a
    NumPy PCG64 generator of COLLAB_SEED, then as many context negatives as the pool
    allows from the official validation pool without the test negatives, and the
    remaining context negatives uniformly from the other non-edges of the full graph
    with a torch generator of COLLAB_SEED, which then draws the candidate negatives.
    """
    directory = DATA_DIR / "ogb" / "collab"
    if not directory.exists():
        directory.parent.mkdir(parents=True, exist_ok=True)
        urlretrieve(COLLAB_URL, directory.parent / "collab.zip")
        with zipfile.ZipFile(directory.parent / "collab.zip") as archive:
            archive.extractall(directory.parent)
    split = {
        part: {
            key: torch.from_numpy(value)
            for key, value in torch.load(
                directory / "split" / "time" / f"{part}.pt", weights_only=False
            ).items()
        }
        for part in ("train", "valid", "test")
    }
    x = torch.from_numpy(
        pd.read_csv(directory / "raw" / "node-feat.csv.gz", header=None).to_numpy()
    ).float()
    data = Data(x=x)
    num_nodes = len(x)
    context_positives = split["valid"]["edge"]
    test_positives = split["test"]["edge"]
    observed = to_undirected(
        unique_edges(split["train"]["edge"].T, num_nodes), num_nodes=num_nodes
    )
    edges = unique_edges(
        torch.cat([split[part]["edge"] for part in split]).T, num_nodes
    )
    generator = np.random.Generator(np.random.PCG64(COLLAB_SEED))
    test_pool = _ordered_pool(split["test"]["edge_neg"], edges, num_nodes)
    test_negatives = test_pool[
        generator.choice(len(test_pool), len(test_positives), replace=False)
    ]
    context_pool = _ordered_pool(split["valid"]["edge_neg"], edges, num_nodes)
    context_pool = context_pool[
        ~np.isin(
            _pair_codes(context_pool, num_nodes), _pair_codes(test_negatives, num_nodes)
        )
    ]
    context_negatives = context_pool[
        generator.choice(len(context_pool), len(context_pool), replace=False)
    ]
    known = torch.cat(
        [
            edges,
            torch.from_numpy(test_negatives).T,
            torch.from_numpy(context_negatives).T,
        ],
        dim=1,
    )
    torch_generator = torch.Generator().manual_seed(COLLAB_SEED)
    extra_negatives = sample_non_edges(
        known,
        num_nodes,
        len(context_positives) - len(context_negatives),
        torch_generator,
    )
    context_negatives = torch.cat(
        [torch.from_numpy(context_negatives).T, extra_negatives], dim=1
    ).T
    pairs = torch.cat(
        [
            context_positives,
            context_negatives,
            test_positives,
            torch.from_numpy(test_negatives),
        ]
    ).T.long()
    y = torch.cat(
        [
            torch.ones(len(context_positives)),
            torch.zeros(len(context_positives)),
            torch.ones(len(test_positives)),
            torch.zeros(len(test_positives)),
        ]
    ).long()
    candidates = candidate_pairs(
        edges, unique_edges(test_positives.T, num_nodes), num_nodes, torch_generator
    )
    pairs = torch.cat([pairs, candidates], dim=1)
    return data, observed, pairs, y, 2 * len(context_positives)


def link_prediction_splits(
    name: str, num_splits: int = NUM_SPLITS
) -> tuple[Data, list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]]]:
    """The graph `name` with its released features and its splits (see edge_split and collab_split): the observed edges, the pairs, the labels of the context and test pairs and the number of context pairs of each."""
    if name == "ogbl-collab":
        data, *split = collab_split()
        return data, [tuple(split)]
    data = link_prediction_data(name)
    return data, [
        edge_split(data.edge_index, len(data.x), seed) for seed in range(num_splits)
    ]


def cap_context(
    pairs: torch.Tensor, y: torch.Tensor, num_context: int
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """The `pairs` and labels `y` with at most MAX_LINK_PAIRS context pairs, half of them edges, drawn with CONTEXT_CAP_SEED from the first `num_context` pairs, and the new number of context pairs; unchanged when the context fits. The test and candidate pairs after the context stay."""
    if num_context <= MAX_LINK_PAIRS:
        return pairs, y, num_context
    generator = torch.Generator().manual_seed(CONTEXT_CAP_SEED)
    context = torch.cat(
        [
            torch.nonzero(y[:num_context] == label).flatten()[
                torch.randperm(
                    int((y[:num_context] == label).sum()), generator=generator
                )
            ][: MAX_LINK_PAIRS // 2]
            for label in (1, 0)
        ]
    )
    test = torch.arange(num_context, len(y))
    candidates = torch.arange(len(y), pairs.shape[1])
    kept = torch.cat([context, test])
    return pairs[:, torch.cat([kept, candidates])], y[kept], len(context)


def load_link_prediction_graphs(
    names: tuple[str, ...] = LINK_PREDICTION_DATASETS, num_splits: int = NUM_SPLITS
) -> list[Graph]:
    """The datasets `names` as link tasks, with `num_splits` random splits each, or the one temporal split of ogbl-collab, the features prepared for inference over all nodes, and the context capped at MAX_LINK_PAIRS pairs, which only ogbl-collab exceeds. The pairs of a graph hold the candidate pairs after the test pairs; num_test counts the test pairs."""
    graphs = []
    for name in names:
        data, splits = link_prediction_splits(name, num_splits)
        x = load_features(data.x, len(data.x))
        for observed, pairs, y, num_context in splits:
            pairs, y, num_context = cap_context(pairs, y, num_context)
            graphs.append(
                (name, x, y, observed, pairs, num_context, len(y) - num_context)
            )
    return graphs


def save_splits(
    directory: Path, names: tuple[str, ...] = LINK_PREDICTION_DATASETS
) -> None:
    """Write the datasets `names` for the baselines: the released features as `directory/<name>/x.npy` and each split as `directory/<name>/split<index>.npz` with the observed `edge_index` in both directions, the `pairs` with the candidate pairs after the test pairs, the labels `y` of the context and test pairs, and `num_context`."""
    for name in names:
        data, splits = link_prediction_splits(name)
        (directory / name).mkdir(parents=True, exist_ok=True)
        np.save(directory / name / "x.npy", data.x.numpy())
        for index, (observed, pairs, y, num_context) in enumerate(splits):
            np.savez(
                directory / name / f"split{index}.npz",
                edge_index=observed.numpy(),
                pairs=pairs.numpy(),
                y=y.numpy(),
                num_context=num_context,
            )


def ranking_metrics(
    scores: torch.Tensor, candidates: torch.Tensor, num_queries: int
) -> tuple[dict[str, float], int]:
    """MRR, Hits@HITS_K and Recall@TOP_K of the `scores` (num_candidates,) of the `candidates` (2, num_candidates) of candidate_pairs, the first `num_queries` of which are the queries, and the number of query sources.

    The rank of a query is one plus the number of negatives of its source with a higher
    score, ties counting one half, where a padding negative, the source itself, never
    counts. MRR and Hits@HITS_K are means over the queries. Recall@TOP_K of a source is
    the share of its queries whose rank among its negatives and its other queries is at
    most TOP_K, and the mean over the sources is reported. The queries are scored in
    chunks of QUERY_CHUNK.
    """
    queries, negatives = candidates[:, :num_queries], candidates[:, num_queries:]
    sources, rows = queries[0].unique(return_inverse=True)
    negative_scores = scores[num_queries:].view(len(sources), NUM_NEGATIVES).clone()
    negative_scores[(negatives[0] == negatives[1]).view_as(negative_scores)] = -math.inf
    query_scores = scores[:num_queries]
    counts = torch.bincount(rows, minlength=len(sources))
    order = rows.argsort(stable=True)
    positions = torch.arange(num_queries) - (counts.cumsum(0) - counts)[rows[order]]
    target_scores = torch.full((len(sources), int(counts.max())), -math.inf)
    target_scores[rows[order], positions] = query_scores[order]
    ranks, ranks_all = [], []
    for chunk in torch.arange(num_queries).split(QUERY_CHUNK):
        own = query_scores[chunk][:, None]
        among_negatives = negative_scores[rows[chunk]]
        among_targets = target_scores[rows[chunk]]
        rank = 1 + (among_negatives > own).sum(1) + (among_negatives == own).sum(1) / 2
        ranks.append(rank)
        ranks_all.append(
            rank
            + (among_targets > own).sum(1)
            + ((among_targets == own).sum(1) - 1) / 2
        )
    ranks, ranks_all = torch.cat(ranks), torch.cat(ranks_all)
    recall = torch.zeros(len(sources)).index_add_(0, rows, (ranks_all <= TOP_K).float())
    metrics = {
        "mrr": (1 / ranks).mean().item(),
        f"hits@{HITS_K}": (ranks <= HITS_K).float().mean().item(),
        f"recall@{TOP_K}": (recall / counts).mean().item(),
    }
    return metrics, len(sources)


def evaluate(
    model: nn.Module,
    graphs: list[Graph],
    device: torch.device,
    seed: int | None = 0,
    *,
    num_estimators: int = 1,
    timing: bool = False,
) -> list[dict[str, object]]:
    """The record of the model on each link prediction graph, with the index of the graph as "split" and its "seed": the classification metrics of the test pairs and the ranking metrics of the candidate pairs (see ranking_metrics), with the number of query sources. A graph that runs out of GPU memory is skipped with a warning.

    The logits of all pairs after the context are the mean over the ensemble of
    `num_estimators` with the feature IDs drawn with `seed`, or with the index of the
    graph for None (see neo4j_gfm.ensemble.predict). The score of a candidate pair is
    its log-odds of an edge. With `timing`, the record has the seconds of the prediction
    and of the metrics and the peak GPU memory in GiB, all logged.
    """
    model.eval()
    records = []
    for index, graph in enumerate(graphs):
        graph_seed = index if seed is None else seed
        group, x, y, edge_index, pairs, num_context, num_test = graph
        if timing and device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        try:
            logits = predict(
                model,
                x,
                y[:num_context],
                edge_index,
                pairs,
                pairs.shape[1] - num_context,
                device,
                num_estimators,
                graph_seed,
            )
        except torch.OutOfMemoryError:
            logger.warning(f"{group}: out of GPU memory, skipped")
            torch.cuda.empty_cache()
            continue
        seconds = {"predict": time.perf_counter() - start}
        start = time.perf_counter()
        y_context, y_test = y[:num_context], y[num_context:]
        metrics = classification_metrics(
            class_probabilities(logits[:num_test], y_context), y_context, y_test
        )
        scores = logits[num_test:, 1] - logits[num_test:, 0]
        ranking, num_sources = ranking_metrics(
            scores, pairs[:, num_context + num_test :], num_queries(int(y_test.sum()))
        )
        metrics |= ranking
        seconds["metrics"] = time.perf_counter() - start
        record = graph_record(graph, metrics) | {
            "split": index,
            "seed": graph_seed,
            "num_estimators": num_estimators,
            "num_sources": num_sources,
        }
        if timing:
            record["timing"] = seconds
            if device.type == "cuda":
                record["gpu_gib"] = torch.cuda.max_memory_allocated(device) / 2**30
            logger.info(
                f"  {group} split {index} seed {graph_seed}: {len(x)} nodes, "
                f"{edge_index.shape[1]} edges, {num_context} context, {num_test} test, "
                f"{num_sources} sources, {num_estimators} estimators, "
                f"{format_metrics(seconds)} s, gpu {record.get('gpu_gib', 0.0):.2f} GiB, "
                f"{format_metrics(metrics)}"
            )
        records.append(record)
    return records


if __name__ == "__main__":
    save_splits(Path(sys.argv[1]), tuple(sys.argv[2:]) or LINK_PREDICTION_DATASETS)
