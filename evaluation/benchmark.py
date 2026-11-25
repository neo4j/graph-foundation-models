import argparse
import logging
import sys
import tomllib
from functools import partial
from pathlib import Path

import torch
import torch.nn as nn

from evaluation import graphs, ranking
from evaluation.metrics import log_evaluation, num_classes
from model.graph_fm import GraphFM
from priors.generate_nodes import BASE_CONFIG_PATH


SUITES = {
    "graphland": (
        graphs.GRAPHLAND_DATASETS,
        graphs.load_graphland_graphs,
        graphs.evaluate,
    ),
    "basic": (
        graphs.BASIC_DATASETS,
        partial(graphs.load_pyg_graphs, train_share=0.1, validation_share=0.1),
        graphs.evaluate,
    ),
    "heterophilic": (
        graphs.HETEROPHILIC_DATASETS,
        graphs.load_pyg_graphs,
        graphs.evaluate,
    ),
    "links": (
        graphs.LINK_DATASETS,
        partial(graphs.load_link_graphs, **graphs.BENCHMARK_LINK_SPLIT),
        graphs.evaluate,
    ),
    "ranking": (
        ranking.RANKING_DATASETS,
        ranking.load_ranking_graphs,
        ranking.evaluate,
    ),
}

logger = logging.getLogger(__name__)


def benchmark(
    model: nn.Module,
    device: torch.device,
    records_path: Path,
    step: int = 0,
    suites: list[str] = tuple(SUITES),
    datasets: list[str] | None = None,
    max_nodes: int | None = None,
) -> None:
    """Evaluate the model on the real graphs of the benchmark `suites` (see SUITES: the datasets, the loader and the evaluation of each suite) and append the records to `records_path` with the training `step`.

    Each suite takes the `datasets` that belong to it, or all of its datasets. Graphs
    with more classes than the model, or with more nodes than `max_nodes`, are skipped,
    and so is a dataset that runs out of GPU memory, with a warning.
    """
    max_classes = model.in_context_learner.max_classes
    for suite in suites:
        all_names, load, evaluate = SUITES[suite]
        names = [n for n in (datasets or all_names) if n in all_names]
        records = []
        for name in names:
            data = [
                d
                for d in load([name])
                if num_classes(d[2]) <= max_classes
                and (max_nodes is None or len(d[1]) <= max_nodes)
            ]
            logger.info(f"{suite} {name}: {len(data)} splits")
            try:
                records += evaluate(model, data, device)
            except torch.OutOfMemoryError:
                logger.warning(f"{suite} {name}: out of GPU memory, skipped")
                torch.cuda.empty_cache()
        if records:
            log_evaluation(suite, "graph_fm", step, records, records_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("base.toml"),
        help="TOML config file of the model, as a name in `configs` or an absolute path. Default: base.toml.",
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
        "--max-nodes",
        type=int,
        default=None,
        help="Skip the datasets with more nodes than this. Default: none skipped.",
    )
    args = parser.parse_args()

    with open(BASE_CONFIG_PATH.parent / args.config, "rb") as f:
        config = tomllib.load(f)
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    max_classes = config["data"]["nodes"]["max_classes"]
    model = GraphFM(max_classes=max_classes, **config["model"]).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    benchmark(
        model,
        device,
        args.checkpoint.with_name("benchmark.jsonl"),
        suites=args.suites,
        datasets=args.datasets,
        max_nodes=args.max_nodes,
    )
