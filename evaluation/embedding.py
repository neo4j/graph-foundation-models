import argparse
import logging
import math
import sys
import time
import tomllib
import warnings
from collections import defaultdict
from collections.abc import Sequence
from functools import partial
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import roc_auc_score
from torch_geometric.nn import SAGEConv

from evaluation import graphs, regression
from evaluation.benchmark import load_splits
from evaluation.graphs import Graph, graph_record
from evaluation.metrics import (
    BASELINES,
    REGRESSION_BASELINES,
    baseline_metrics,
    classification_metrics,
    format_metrics,
    log_evaluation,
    model_metrics,
    regression_metrics,
    standardize_targets,
)
from neogfm.ensemble import embed, predict
from neogfm.graph_fm import GraphFM
from priors.generate_nodes import BASE_CONFIG_PATH
from training import distributed


SUITES = {
    "graphland": (
        graphs.GRAPHLAND_DATASETS,
        graphs.load_graphland_graphs,
        False,
    ),
    "graphland_rh": (
        graphs.GRAPHLAND_DATASETS,
        partial(graphs.load_graphland_graphs, split="RH"),
        False,
    ),
    "basic": (
        ("cora", *graphs.BASIC_DATASETS),
        partial(graphs.load_pyg_graphs, train_share=0.1, validation_share=0.1),
        False,
    ),
    "heterophilic": (
        graphs.HETEROPHILIC_DATASETS,
        graphs.load_pyg_graphs,
        False,
    ),
    "basic_high": (
        ("pubmed", "wiki-cs"),
        partial(graphs.load_pyg_graphs, train_share=0.5, validation_share=0.25),
        False,
    ),
    "jia_benson": (
        regression.JIA_BENSON_DATASETS,
        regression.load_jia_benson,
        False,
    ),
    "bgnn": (
        regression.BGNN_DATASETS,
        regression.load_bgnn,
        True,
    ),
    "links": (
        graphs.LINK_DATASETS,
        partial(graphs.load_link_graphs, **graphs.BENCHMARK_LINK_SPLIT),
        False,
    ),
}
PAIR_COMPARISON = ("graph_fm", "embed link mlp", "embed link hgbt")
COSINE_COMPARISON = (
    "embed cosine",
    "embed centered cosine",
    "embed diag_pos cosine",
)
LINK_MODELS = PAIR_COMPARISON + COSINE_COMPARISON
NODE_MODELS = ("graph_fm", "graphsage", "embed features", "embed kfold")
TOP_K = 20

logger = logging.getLogger(__name__)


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


def fit_positive_diagonal(
    embeddings: torch.Tensor,
    pairs: torch.Tensor,
    y: torch.Tensor,
    num_train: int,
    seed: int = 0,
    steps: int = 300,
    lr: float = 5e-3,
    weight_decay: float = 1e-2,
) -> torch.Tensor:
    """Fit non-negative per-dimension scaling weights on centered embeddings using train pairs and return scaled embeddings."""
    with torch.enable_grad():
        raw_w = torch.zeros(embeddings.shape[1], requires_grad=True)
        scale = torch.tensor(5.0, requires_grad=True)
        bias = torch.tensor(0.0, requires_grad=True)
        optimizer = torch.optim.AdamW(
            [
                {"params": [raw_w], "weight_decay": weight_decay},
                {"params": [scale, bias], "weight_decay": 0.0},
            ],
            lr=lr,
        )
        perm = torch.randperm(num_train, generator=torch.Generator().manual_seed(seed))
        num_fit = int(0.8 * num_train)
        fit_idx, val_idx = perm[:num_fit], perm[num_fit:]
        u_fit, v_fit = embeddings[pairs[0, fit_idx]], embeddings[pairs[1, fit_idx]]
        y_fit = y[fit_idx].float()
        u_val, v_val = embeddings[pairs[0, val_idx]], embeddings[pairs[1, val_idx]]
        y_val = y[val_idx].cpu().numpy()
        best_auc = -1.0
        best_w = F.softplus(raw_w).detach().clone()
        for step in range(steps):
            w = F.softplus(raw_w)
            logits = F.cosine_similarity(u_fit * w, v_fit * w, dim=1) * scale + bias
            loss = F.binary_cross_entropy_with_logits(logits, y_fit)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if (step + 1) % 20 == 0:
                with torch.no_grad():
                    w_val = F.softplus(raw_w)
                    val_scores = F.cosine_similarity(
                        u_val * w_val, v_val * w_val, dim=1
                    ).numpy()
                    val_auc = roc_auc_score(y_val, val_scores)
                    if val_auc > best_auc:
                        best_auc = val_auc
                        best_w = w_val.detach().clone()
    return embeddings * best_w


def link_retrieval_metrics(
    embeddings: torch.Tensor,
    edge_index: torch.Tensor,
    pairs: torch.Tensor,
    y: torch.Tensor,
    num_train: int,
) -> dict[str, float]:
    """ROC-AUC on test pairs and Recall@TOP_K over all non-train-edge nodes using cosine similarity."""
    z = F.normalize(embeddings, dim=1)
    u, v = pairs[:, num_train:]
    sim = (z[u] * z[v]).sum(dim=1).double().cpu().numpy()
    auc = float(roc_auc_score(y[num_train:].cpu().numpy(), sim))
    pos_test = pairs[:, num_train:][:, y[num_train:] == 1]
    test_edges = torch.cat([pos_test, pos_test.flip(0)], dim=1)
    num_nodes = len(z)
    recalls = []
    for sources in test_edges[0].unique().split(256):
        scores = z[sources] @ z.T
        scores[_rows(edge_index, sources, num_nodes)] = -math.inf
        scores[torch.arange(len(sources)), sources] = -math.inf
        top = scores.topk(TOP_K, dim=1).indices
        recall, _ = ranking_metrics(top, _rows(test_edges, sources, num_nodes))
        recalls.append(recall)
    return {
        "roc_auc": auc,
        f"recall@{TOP_K}": torch.cat(recalls).mean().item(),
    }


def node_metrics(
    embeddings: torch.Tensor,
    y: torch.Tensor,
    num_train: int,
    num_test: int,
) -> dict[str, float]:
    """Score HGBT on the train and test node embeddings."""
    num_scored = num_train + num_test
    baseline = (
        REGRESSION_BASELINES["gradient boosting"]
        if y.is_floating_point()
        else BASELINES["gradient boosting"]
    )
    return baseline_metrics(
        baseline, embeddings[:num_scored], y[:num_scored], num_train
    )


@torch.no_grad()
def evaluate_links(
    model: GraphFM,
    graph_list: list[Graph],
    device: torch.device,
    seed: int | None = 0,
    *,
    num_estimators: int = 8,
) -> dict[str, list[dict[str, object]]]:
    """Evaluate pairwise and cosine-retrieval link methods on each graph.

    Pairwise comparison: full GraphFM (`num_estimators`), and MLP / HGBT on
    `[u * v, |u - v|]`. Cosine retrieval comparison: cosine, centered cosine, and
    non-negative diagonal-scaled cosine, each scored by test ROC-AUC and Recall@TOP_K.
    """
    model.eval()
    records: dict[str, list[dict[str, object]]] = defaultdict(list)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for index, graph in enumerate(graph_list):
            group, x, y, edge_index, pairs, num_train, num_test = graph
            graph_seed = index if seed is None else seed
            start = time.perf_counter()
            try:
                logits = predict(
                    model,
                    x,
                    y[:num_train],
                    edge_index,
                    pairs,
                    num_test,
                    device,
                    num_estimators,
                    graph_seed,
                )
            except torch.OutOfMemoryError:
                logger.warning(f"{group}: out of GPU memory, skipped")
                torch.cuda.empty_cache()
                continue
            gfm_seconds = time.perf_counter() - start
            gfm_metrics = model_metrics(logits, y, num_train, model.bins)
            records["graph_fm"].append(
                graph_record(graph, gfm_metrics)
                | {
                    "split": index,
                    "seed": graph_seed,
                    "num_estimators": num_estimators,
                    "timing": {"predict": gfm_seconds},
                }
            )
            logger.info(
                f"  {group} split {index} seed {graph_seed} (graph_fm): "
                f"{gfm_seconds:.2f}s, {format_metrics(gfm_metrics)}"
            )

            start = time.perf_counter()
            try:
                embeddings = embed(
                    model,
                    x,
                    edge_index,
                    device,
                    y_train=None,
                    seed=graph_seed,
                )
            except torch.OutOfMemoryError:
                logger.warning(f"{group}: out of GPU memory, skipped")
                torch.cuda.empty_cache()
                continue
            embed_seconds = time.perf_counter() - start

            u, v = embeddings[pairs[0]], embeddings[pairs[1]]
            pair_features = torch.cat([u * v, (u - v).abs()], dim=1)
            centered = embeddings - embeddings.mean(dim=0, keepdim=True)
            scaled = fit_positive_diagonal(
                centered, pairs, y, num_train, seed=graph_seed
            )

            method_metrics = {
                "embed link mlp": baseline_metrics(
                    BASELINES["MLP"], pair_features, y, num_train
                ),
                "embed link hgbt": baseline_metrics(
                    BASELINES["gradient boosting"], pair_features, y, num_train
                ),
                "embed cosine": link_retrieval_metrics(
                    embeddings, edge_index, pairs, y, num_train
                ),
                "embed centered cosine": link_retrieval_metrics(
                    centered, edge_index, pairs, y, num_train
                ),
                "embed diag_pos cosine": link_retrieval_metrics(
                    scaled, edge_index, pairs, y, num_train
                ),
            }
            for model_name, metrics in method_metrics.items():
                records[model_name].append(
                    graph_record(graph, metrics)
                    | {
                        "split": index,
                        "seed": graph_seed,
                        "timing": {"embed": embed_seconds},
                    }
                )
                logger.info(
                    f"  {group} split {index} seed {graph_seed} ({model_name}): "
                    f"{format_metrics(metrics)}"
                )
    return records


class GraphSAGE(nn.Module):
    """Two GraphSAGE layers with a linear head, for supervised node classification."""

    def __init__(
        self, num_features: int, num_outputs: int, hidden_dim: int, dropout: float
    ):
        super().__init__()
        self.dropout = dropout
        self.conv1 = SAGEConv(num_features, hidden_dim)
        self.conv2 = SAGEConv(hidden_dim, hidden_dim)
        self.head = nn.Linear(hidden_dim, num_outputs)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Return the logits (num_nodes, num_outputs) of all nodes."""
        hidden = self.conv1(x, edge_index).relu()
        hidden = F.dropout(hidden, self.dropout, self.training)
        return self.head(self.conv2(hidden, edge_index))


def train_graphsage(
    x: torch.Tensor,
    y: torch.Tensor,
    edge_index: torch.Tensor,
    num_train: int,
    num_test: int,
    seed: int,
    *,
    hidden_dim: int = 256,
    dropout: float = 0.5,
    lr: float = 0.01,
    weight_decay: float = 5e-4,
    max_epochs: int = 200,
) -> dict[str, float]:
    """Train a supervised GraphSAGE on the train nodes and return its test metrics at the best validation epoch.

    Classification minimizes cross-entropy and picks the epoch by validation
    accuracy; regression minimizes MSE and picks the epoch by validation RMSE. The
    validation nodes after the test nodes pick the epoch. The model sees the
    features, the edges and the train labels, like the other models of the
    comparison. Missing feature values are 0, as for the HGBT baseline.
    """
    num_scored = num_train + num_test
    is_regression = y.is_floating_point()
    num_outputs = 1 if is_regression else int(y.max()) + 1
    x = x.nan_to_num()
    torch.manual_seed(seed)
    model = GraphSAGE(x.shape[1], num_outputs, hidden_dim, dropout)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    best_score = math.inf if is_regression else -1.0
    best_output = None
    for _ in range(max_epochs):
        model.train()
        logits = model(x, edge_index)[:num_train]
        if is_regression:
            loss = F.mse_loss(logits.squeeze(dim=1), y[:num_train].float())
        else:
            loss = F.cross_entropy(logits, y[:num_train])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            logits = model(x, edge_index)
            if is_regression:
                score = (logits[num_scored:, 0] - y[num_scored:]).pow(2).mean().sqrt()
                improved = score < best_score
                output = logits[num_train:num_scored, 0]
            else:
                score = (
                    (logits[num_scored:].argmax(dim=1) == y[num_scored:]).float().mean()
                )
                improved = score > best_score
                output = logits[num_train:num_scored].softmax(dim=1)
            if improved:
                best_score = score.item()
                best_output = output
    if is_regression:
        return regression_metrics(best_output, y[num_train:num_scored])
    return classification_metrics(best_output, y[:num_train], y[num_train:num_scored])


def evaluate_nodes(
    model: GraphFM,
    graph_list: list[Graph],
    device: torch.device,
    seed: int | None = 0,
    *,
    folds: int = 5,
    num_estimators: int = 1,
    raw_targets: bool = False,
) -> dict[str, list[dict[str, object]]]:
    """Evaluate the node models on each node graph: full GraphFM and supervised GraphSAGE, and HGBT on the embeddings.

    The embeddings come without targets and with hold-out `folds` targets. Feature IDs
    use `seed`, or the graph index when `seed` is None. For raw regression targets,
    standardizes with the train targets and also records RMSE in original units.
    """
    model.eval()
    records: dict[str, list[dict[str, object]]] = defaultdict(list)
    for index, graph in enumerate(graph_list):
        group, x, y, edge_index, _, num_train, num_test = graph
        graph_seed = index if seed is None else seed
        target_std = 1.0
        if raw_targets:
            target_std = y[:num_train].std().item()
            y = standardize_targets(y, num_train)

        start = time.perf_counter()
        try:
            with torch.no_grad():
                logits = predict(
                    model,
                    x,
                    y[:num_train],
                    edge_index,
                    None,
                    num_test,
                    device,
                    num_estimators,
                    graph_seed,
                )
        except torch.OutOfMemoryError:
            logger.warning(f"{group}: out of GPU memory, skipped")
            torch.cuda.empty_cache()
            logits = None
        if logits is not None:
            gfm_metrics = model_metrics(
                logits, y[: num_train + num_test], num_train, model.bins
            )
            if raw_targets:
                gfm_metrics["rmse_raw"] = gfm_metrics["rmse"] * target_std
            records["graph_fm"].append(
                graph_record(graph, gfm_metrics)
                | {
                    "split": index,
                    "seed": graph_seed,
                    "num_estimators": num_estimators,
                    "timing": {"predict": time.perf_counter() - start},
                }
            )
            logger.info(
                f"  {group} split {index} seed {graph_seed} (graph_fm): "
                f"{format_metrics(gfm_metrics)}"
            )
        start = time.perf_counter()
        sage_metrics = train_graphsage(
            x, y, edge_index, num_train, num_test, graph_seed
        )
        if raw_targets:
            sage_metrics["rmse_raw"] = sage_metrics["rmse"] * target_std
        records["graphsage"].append(
            graph_record(graph, sage_metrics)
            | {
                "split": index,
                "seed": graph_seed,
                "timing": {"train": time.perf_counter() - start},
            }
        )
        logger.info(
            f"  {group} split {index} seed {graph_seed} (graphsage): "
            f"{format_metrics(sage_metrics)}"
        )

        for model_name, y_train, num_folds in (
            ("embed features", None, 1),
            ("embed kfold", y[:num_train], folds),
        ):
            start = time.perf_counter()
            try:
                with torch.no_grad():
                    embeddings = embed(
                        model,
                        x,
                        edge_index,
                        device,
                        y_train=y_train,
                        folds=num_folds,
                        seed=graph_seed,
                    )
            except torch.OutOfMemoryError:
                logger.warning(f"{group}: out of GPU memory, skipped")
                torch.cuda.empty_cache()
                continue
            embed_seconds = time.perf_counter() - start
            start = time.perf_counter()
            metrics = node_metrics(embeddings, y, num_train, num_test)
            if raw_targets:
                metrics["rmse_raw"] = metrics["rmse"] * target_std
            downstream_seconds = time.perf_counter() - start
            records[model_name].append(
                graph_record(graph, metrics)
                | {
                    "split": index,
                    "seed": graph_seed,
                    "mode": model_name.removeprefix("embed "),
                    "folds": num_folds,
                    "timing": {
                        "embed": embed_seconds,
                        "downstream": downstream_seconds,
                    },
                }
            )
            logger.info(
                f"  {group} split {index} seed {graph_seed} ({model_name}): "
                f"embed {embed_seconds:.2f}s, downstream {downstream_seconds:.2f}s, "
                f"{format_metrics(metrics)}"
            )
    return records


def benchmark(
    model: GraphFM,
    device: torch.device,
    records_path: Path,
    step: int = 0,
    suites: Sequence[str] = tuple(SUITES),
    datasets: Sequence[str] | None = None,
    folds: int = 5,
    num_estimators: int = 8,
    max_nodes: int | None = None,
    seeds: Sequence[int | None] = (0,),
) -> None:
    """Evaluate the embedding comparisons across `suites` and append records to `records_path`.

    Node suites evaluate full GraphFM and supervised GraphSAGE on classification, and
    HGBT on the embeddings without and with hold-out `folds` targets. The `links` suite
    evaluates PAIR_COMPARISON and COSINE_COMPARISON. Records are appended in the
    benchmark jsonl format.
    """
    for suite in suites:
        all_names, load, raw_targets = SUITES[suite]
        names = [n for n in (datasets or all_names) if n in all_names]
        model_names = LINK_MODELS if suite == "links" else NODE_MODELS
        records_by_model: dict[str, list[dict[str, object]]] = {
            m: [] for m in model_names
        }
        num_splits = 0
        for name in names:
            start = time.perf_counter()
            data = distributed.main_first(partial(load_splits, load, name, max_nodes))
            logger.info(
                f"{suite} {name}: {len(data)} splits, loaded in "
                f"{time.perf_counter() - start:.1f} s"
            )
            sharded = distributed.shard(data, num_splits)
            for seed in seeds:
                graph_records = (
                    evaluate_links(
                        model,
                        sharded,
                        device,
                        seed,
                        num_estimators=num_estimators,
                    )
                    if suite == "links"
                    else evaluate_nodes(
                        model,
                        sharded,
                        device,
                        seed,
                        folds=folds,
                        num_estimators=num_estimators,
                        raw_targets=raw_targets,
                    )
                )
                for model_name, recs in graph_records.items():
                    records_by_model[model_name] += recs
            num_splits += len(data)
        for model_name in model_names:
            gathered = distributed.gather(records_by_model[model_name])
            if gathered and distributed.is_main():
                log_evaluation(suite, model_name, step, gathered, records_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("base.toml"),
        help="TOML config file of the model, as a name in `configs` or a path. Default: base.toml.",
    )
    parser.add_argument(
        "--checkpoint", type=Path, required=True, help="Model state dict (.pt)."
    )
    parser.add_argument(
        "--suites",
        nargs="+",
        default=list(SUITES),
        choices=list(SUITES),
        help="Benchmark suites. Default: all.",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=None,
        help="Dataset names, each taken by the suite it belongs to. Default: all of each suite.",
    )
    parser.add_argument(
        "--folds",
        type=int,
        default=5,
        help="Hold-out folds for kfold embeddings on node suites. Default: 5.",
    )
    parser.add_argument(
        "--num-estimators",
        type=int,
        default=8,
        help="Estimators for full GraphFM. Default: 8.",
    )
    parser.add_argument(
        "--max-nodes",
        type=int,
        default=None,
        help="Skip datasets with more nodes than this. Default: none skipped.",
    )
    parser.add_argument(
        "--step",
        type=int,
        default=0,
        help="Training step of the supplied checkpoint, recorded with the results.",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[0],
        help="Feature-ID seeds, one run of every split per seed. Default: 0.",
    )
    parser.add_argument(
        "--split-seeds",
        action="store_true",
        help="One run per split, with the index of the split as its seed, instead of --seeds.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="JSON lines file to append the records to. Default: embedding_benchmark.jsonl next to the checkpoint.",
    )
    args = parser.parse_args()

    device = distributed.init()
    config_path = (
        args.config
        if args.config.is_absolute() or args.config.exists()
        else BASE_CONFIG_PATH.parent / args.config
    )
    with open(config_path, "rb") as f:
        config = tomllib.load(f)
    logging.basicConfig(
        level=logging.INFO if distributed.is_main() else logging.WARNING,
        format="%(message)s",
        stream=sys.stdout,
    )
    max_classes = config["data"]["nodes"]["max_classes"]
    model = GraphFM(max_classes=max_classes, **config["model"]).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    records_path = args.output or args.checkpoint.with_name("embedding_benchmark.jsonl")
    benchmark(
        model,
        device,
        records_path,
        step=args.step,
        suites=args.suites,
        datasets=args.datasets,
        folds=args.folds,
        num_estimators=args.num_estimators,
        max_nodes=args.max_nodes,
        seeds=[None] if args.split_seeds else args.seeds,
    )
    distributed.destroy()
