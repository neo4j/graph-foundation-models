"""Link prediction on one graph: ranking metrics, heuristics, and pair scorers.

A case is one positive pair and K negative pairs: the same first node, and random second
nodes that are not adjacent to it in the full graph. The rank of the positive counts a tie as
one half. MRR and Hits@K are means over the cases.

A pair scorer puts the Hadamard product of two node vectors through an MLP. The node
vectors are one linear layer over the input features, or a GraphSAGE encoder over the known
graph. Training uses binary cross-entropy on the train pairs against one random negative
each. The val MRR stops the training early and selects the learning rate.

The heuristic scores need the known graph only.
"""

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import torch
from torch import Tensor, nn
from torch.nn.functional import binary_cross_entropy_with_logits

from evaluations.neural_models import HIDDEN, LEARNING_RATES, MLP, WEIGHT_DECAY, GraphSAGE

HITS = (10, 50)
TRAIN_PAIRS = 65536
SCORE_PAIRS = 1 << 20
HEURISTIC_PAIRS = 65536
LINK_EPOCHS, LINK_PATIENCE = 100, 10


@dataclass
class LinkGraph:
    """The known graph of one part, with its cases, as tensors on the device."""

    x: Tensor
    edge_index: Tensor
    pairs: Tensor
    negatives: Tensor | None


def pair_keys(src: np.ndarray, dst: np.ndarray, n_nodes: int) -> np.ndarray:
    return src.astype(np.int64) * n_nodes + dst


def sample_negatives(
    pairs: np.ndarray, true_keys: np.ndarray, n_nodes: int, k: int, rng: np.random.Generator
) -> np.ndarray:
    """K random second nodes per pair that are not adjacent to its first node."""
    src = np.repeat(pairs[0], k)
    dst = rng.integers(n_nodes, size=len(src))
    while True:
        bad = (dst == src) | np.isin(pair_keys(src, dst, n_nodes), true_keys, kind="sort")
        if not bad.any():
            return dst.reshape(pairs.shape[1], k)
        dst[bad] = rng.integers(n_nodes, size=bad.sum())


def ranks(positive: np.ndarray, negatives: np.ndarray) -> np.ndarray:
    positive = positive[:, None]
    return 1 + (negatives > positive).sum(axis=1) + 0.5 * (negatives == positive).sum(axis=1)


def ranking_metrics(positive: np.ndarray, negatives: np.ndarray) -> dict[str, float]:
    """MRR first, then Hits@K."""
    rank = ranks(positive, negatives)
    hits = {f"hits@{k}": float(np.mean(rank <= k)) for k in HITS}
    return {"mrr": float(np.mean(1 / rank)), **hits}


def case_nodes(pairs: np.ndarray, negatives: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """First and second nodes of all cases: the positives first, then the negatives."""
    k = negatives.shape[1]
    src = np.concatenate([pairs[0], np.repeat(pairs[0], k)])
    dst = np.concatenate([pairs[1], negatives.ravel()])
    return src, dst


def split_scores(scores: np.ndarray, n_pairs: int) -> tuple[np.ndarray, np.ndarray]:
    return scores[:n_pairs], scores[n_pairs:].reshape(n_pairs, -1)


def adjacency(edge_index: Tensor, n_nodes: int) -> sp.csr_matrix:
    src, dst = edge_index.numpy()
    ones = np.ones(len(src), dtype=np.float32)
    return sp.csr_matrix((ones, (src, dst)), shape=(n_nodes, n_nodes))


def heuristic_scores(graph: sp.csr_matrix, src: np.ndarray, dst: np.ndarray) -> dict:
    """Common neighbors, Adamic-Adar and resource allocation of each pair."""
    degree = np.asarray(graph.sum(axis=1)).ravel()
    weights = {
        "common_neighbors": np.ones_like(degree),
        "adamic_adar": np.where(degree > 1, 1 / np.log(np.maximum(degree, 2)), 0.0),
        "resource_allocation": np.where(degree > 0, 1 / np.maximum(degree, 1), 0.0),
    }
    scores = {name: np.empty(len(src), dtype=np.float32) for name in weights}
    for start in range(0, len(src), HEURISTIC_PAIRS):
        rows = slice(start, start + HEURISTIC_PAIRS)
        common = graph[src[rows]].multiply(graph[dst[rows]])
        for name, weight in weights.items():
            scores[name][rows] = common @ weight
    return scores


class PairScorer(nn.Module):
    def __init__(self, in_dim: int, graph: bool):
        super().__init__()
        self.graph = graph
        if graph:
            self.encoder = GraphSAGE(in_dim, HIDDEN)
        else:
            self.encoder = nn.Sequential(nn.Linear(in_dim, HIDDEN), nn.ReLU())
        self.head = MLP(HIDDEN, 1)

    def encode(self, x: Tensor, edge_index: Tensor) -> Tensor:
        if self.graph:
            return self.encoder(x, edge_index, slice(None))
        return self.encoder(x)

    def forward(self, h: Tensor, src: Tensor, dst: Tensor) -> Tensor:
        return self.head(h[src] * h[dst]).squeeze(1)


class LinkPredictor:
    def __init__(self, in_dim: int, graph: bool, learning_rate: float, device: str, seed: int):
        self.in_dim = in_dim
        self.graph = graph
        self.learning_rate = learning_rate
        self.device = torch.device(device)
        self.seed = seed

    def fit(self, train: LinkGraph, val: LinkGraph) -> "LinkPredictor":
        torch.manual_seed(self.seed)
        self.model = PairScorer(self.in_dim, self.graph).to(self.device)
        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=self.learning_rate, weight_decay=WEIGHT_DECAY
        )
        n_nodes, n_pairs = len(train.x), train.pairs.shape[1]
        best, bad_epochs = -np.inf, 0
        for _ in range(LINK_EPOCHS):
            self.model.train()
            order = torch.randperm(n_pairs, device=self.device)
            for start in range(0, n_pairs, TRAIN_PAIRS):
                src, dst = train.pairs[:, order[start : start + TRAIN_PAIRS]]
                negative = torch.randint(n_nodes, (len(src),), device=self.device)
                h = self.model.encode(train.x, train.edge_index)
                logits = torch.cat([self.model(h, src, dst), self.model(h, src, negative)])
                labels = torch.cat([torch.ones(len(src)), torch.zeros(len(src))]).to(self.device)
                optimizer.zero_grad()
                binary_cross_entropy_with_logits(logits, labels).backward()
                optimizer.step()
            value = self.evaluate(val)["mrr"]
            if value > best:
                best, bad_epochs = value, 0
                state = {name: tensor.clone() for name, tensor in self.model.state_dict().items()}
            else:
                bad_epochs += 1
                if bad_epochs == LINK_PATIENCE:
                    break
        self.model.load_state_dict(state)
        self.val_score = best
        return self

    @torch.no_grad()
    def scores(self, graph: LinkGraph, src: Tensor, dst: Tensor) -> np.ndarray:
        self.model.eval()
        h = self.model.encode(graph.x, graph.edge_index)
        scores = [
            self.model(h, src[start : start + SCORE_PAIRS], dst[start : start + SCORE_PAIRS]).cpu()
            for start in range(0, len(src), SCORE_PAIRS)
        ]
        return torch.cat(scores).numpy()

    def evaluate(self, graph: LinkGraph) -> dict[str, float]:
        src, dst = case_nodes(graph.pairs.cpu().numpy(), graph.negatives.cpu().numpy())
        src, dst = (torch.from_numpy(nodes).to(self.device) for nodes in (src, dst))
        return ranking_metrics(*split_scores(self.scores(graph, src, dst), graph.pairs.shape[1]))


def fit_link(
    in_dim: int, graph: bool, train: LinkGraph, val: LinkGraph, device: str, seed: int
) -> LinkPredictor:
    """Train one pair scorer per learning rate. Keep the best on val."""
    models = [
        LinkPredictor(in_dim, graph, learning_rate, device, seed).fit(train, val)
        for learning_rate in LEARNING_RATES
    ]
    return max(models, key=lambda model: model.val_score)
