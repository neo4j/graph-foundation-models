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
import torch.nn.functional as F
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import roc_auc_score

from evaluation import graphs, regression
from evaluation.benchmark import load_splits
from evaluation.graphs import Graph, graph_record
from evaluation.metrics import (
    BASELINES,
    REGRESSION_BASELINES,
    baseline_metrics,
    format_metrics,
    log_evaluation,
    model_metrics,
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
MODES = ("features", "kfold")
PAIR_COMPARISON = ("graph_fm", "embed link mlp", "embed link hgbt")
COSINE_COMPARISON = (
    "embed cosine",
    "embed centered cosine",
    "embed diag_pos cosine",
)
LINK_MODELS = PAIR_COMPARISON + COSINE_COMPARISON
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


@torch.no_grad()
def evaluate(
    model: GraphFM,
    graph_list: list[Graph],
    device: torch.device,
    seed: int | None = 0,
    *,
    mode: str = "features",
    folds: int = 5,
    raw_targets: bool = False,
) -> list[dict[str, object]]:
    """Extract node embeddings for each node graph and score HGBT on them.

    Mode "features" embeds without targets; mode "kfold" passes train targets with
    hold-out `folds`. Feature IDs use `seed`, or the graph index when `seed` is None.
    For raw regression targets, standardizes with the train targets and also records
    RMSE in original units.
    """
    model.eval()
    records = []
    for index, graph in enumerate(graph_list):
        group, x, y, edge_index, _, num_train, num_test = graph
        graph_seed = index if seed is None else seed
        target_std = 1.0
        if raw_targets:
            target_std = y[:num_train].std().item()
            y = standardize_targets(y, num_train)
        y_train = y[:num_train] if mode == "kfold" else None
        num_folds = folds if mode == "kfold" else 1
        start = time.perf_counter()
        try:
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
        record = graph_record(graph, metrics) | {
            "split": index,
            "seed": graph_seed,
            "mode": mode,
            "folds": num_folds,
            "timing": {"embed": embed_seconds, "downstream": downstream_seconds},
        }
        logger.info(
            f"  {group} split {index} seed {graph_seed} ({mode}): "
            f"embed {embed_seconds:.2f}s, downstream {downstream_seconds:.2f}s, "
            f"{format_metrics(metrics)}"
        )
        records.append(record)
    return records


def benchmark(
    model: GraphFM,
    device: torch.device,
    records_path: Path,
    step: int = 0,
    suites: Sequence[str] = tuple(SUITES),
    datasets: Sequence[str] | None = None,
    modes: Sequence[str] = MODES,
    folds: int = 5,
    num_estimators: int = 8,
    max_nodes: int | None = None,
    seeds: Sequence[int | None] = (0,),
) -> None:
    """Evaluate downstream models on GraphFM embeddings across `suites` and append records to `records_path`.

    Node suites evaluate HGBT on each mode in `modes`. The `links` suite evaluates
    PAIR_COMPARISON and COSINE_COMPARISON. Records are appended in the benchmark jsonl
    format.
    """
    for suite in suites:
        all_names, load, raw_targets = SUITES[suite]
        names = [n for n in (datasets or all_names) if n in all_names]
        if suite == "links":
            records_by_model: dict[str, list[dict[str, object]]] = {
                m: [] for m in LINK_MODELS
            }
            num_splits = 0
            for name in names:
                start = time.perf_counter()
                data = distributed.main_first(
                    partial(load_splits, load, name, max_nodes)
                )
                logger.info(
                    f"{suite} {name}: {len(data)} splits, loaded in "
                    f"{time.perf_counter() - start:.1f} s"
                )
                sharded = distributed.shard(data, num_splits)
                for seed in seeds:
                    link_records = evaluate_links(
                        model,
                        sharded,
                        device,
                        seed,
                        num_estimators=num_estimators,
                    )
                    for model_name, recs in link_records.items():
                        records_by_model[model_name] += recs
                num_splits += len(data)
            for model_name in LINK_MODELS:
                gathered = distributed.gather(records_by_model[model_name])
                if gathered and distributed.is_main():
                    log_evaluation(suite, model_name, step, gathered, records_path)
            continue

        records_by_mode = {mode: [] for mode in modes}
        num_splits = 0
        for name in names:
            start = time.perf_counter()
            data = distributed.main_first(partial(load_splits, load, name, max_nodes))
            logger.info(
                f"{suite} {name}: {len(data)} splits, loaded in "
                f"{time.perf_counter() - start:.1f} s"
            )
            sharded = distributed.shard(data, num_splits)
            for mode in modes:
                for seed in seeds:
                    records_by_mode[mode] += evaluate(
                        model,
                        sharded,
                        device,
                        seed,
                        mode=mode,
                        folds=folds,
                        raw_targets=raw_targets,
                    )
            num_splits += len(data)
        for mode, mode_records in records_by_mode.items():
            gathered = distributed.gather(mode_records)
            if gathered and distributed.is_main():
                log_evaluation(suite, f"embed {mode}", step, gathered, records_path)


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
        "--modes",
        nargs="+",
        default=list(MODES),
        choices=list(MODES),
        help="Embedding modes to evaluate on node suites. Default: features kfold.",
    )
    parser.add_argument(
        "--folds",
        type=int,
        default=5,
        help="Hold-out folds for kfold mode. Default: 5.",
    )
    parser.add_argument(
        "--num-estimators",
        type=int,
        default=8,
        help="Estimators for full GraphFM on links. Default: 8.",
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
        modes=args.modes,
        folds=args.folds,
        num_estimators=args.num_estimators,
        max_nodes=args.max_nodes,
        seeds=[None] if args.split_seeds else args.seeds,
    )
    distributed.destroy()
