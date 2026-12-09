import argparse
import logging
import sys
import tomllib
from collections.abc import Callable
from functools import partial
from pathlib import Path

import torch
import torch.nn as nn

from evaluation import graphs, ranking
from evaluation.metrics import log_evaluation, num_classes
from model.graph_fm import GraphFM
from priors.generate_nodes import BASE_CONFIG_PATH
from training import distributed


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


def load_splits(
    load: Callable[[list[str]], list],
    name: str,
    max_classes: int,
    max_nodes: int | None,
) -> list:
    """The splits of the dataset `name` from its loader `load` that the model can take: at most `max_classes` classes and `max_nodes` nodes.

    A dataset whose files are missing, such as a ranking dataset that is not in place,
    gives no splits, with a warning from the main process.
    """
    try:
        data = load([name])
    except FileNotFoundError as error:
        if distributed.is_main():
            logger.warning(f"{name}: {error}, skipped")
        return []
    return [
        d
        for d in data
        if num_classes(d[2]) <= max_classes
        and (max_nodes is None or len(d[1]) <= max_nodes)
    ]


def benchmark(
    model: nn.Module,
    device: torch.device,
    records_path: Path,
    step: int = 0,
    suites: list[str] = tuple(SUITES),
    datasets: list[str] | None = None,
    max_nodes: int | None = None,
    num_estimators: int = 1,
) -> None:
    """Evaluate the model on the real graphs of the benchmark `suites` (see SUITES: the datasets, the loader and the evaluation of each suite) and append the records to `records_path` with the training `step`.

    Each suite takes the `datasets` that belong to it, or all of its datasets. Graphs
    with more classes than the model, or with more nodes than `max_nodes`, are skipped
    (see load_splits), and so is a dataset that runs out of GPU memory, with a warning.
    In a distributed run, the splits are shared over the processes, and the records are
    gathered and logged on the main process. Every record logs `num_estimators`.
    """
    max_classes = model.in_context_learner.max_classes
    for suite in suites:
        all_names, load, evaluate = SUITES[suite]
        names = [n for n in (datasets or all_names) if n in all_names]
        records, num_splits = [], 0
        uses_ensemble = evaluate is graphs.evaluate
        eval_kwargs = {"num_estimators": num_estimators} if uses_ensemble else {}
        for name in names:
            data = distributed.main_first(
                partial(load_splits, load, name, max_classes, max_nodes)
            )
            logger.info(f"{suite} {name}: {len(data)} splits")
            try:
                records += evaluate(
                    model, distributed.shard(data, num_splits), device, **eval_kwargs
                )
            except torch.OutOfMemoryError:
                logger.warning(f"{suite} {name}: out of GPU memory, skipped")
                torch.cuda.empty_cache()
            num_splits += len(data)
        records = distributed.gather(records)
        if records and distributed.is_main():
            suite_estimators = num_estimators if uses_ensemble else 1
            log_evaluation(
                suite,
                "graph_fm",
                step,
                records,
                records_path,
                metadata={"num_estimators": suite_estimators},
            )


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
    parser.add_argument(
        "--num-estimators",
        type=int,
        default=None,
        help="Number of estimators (1 for single-pass baseline). Default: [inference].num_estimators from config, or 1.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="JSONL path for benchmark records. Default: benchmark.jsonl next to --checkpoint.",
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
    num_estimators = (
        args.num_estimators
        if args.num_estimators is not None
        else config.get("inference", {}).get("num_estimators", 1)
    )
    max_classes = config["data"]["nodes"]["max_classes"]
    model = GraphFM(max_classes=max_classes, **config["model"]).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    records_path = args.output or args.checkpoint.with_name("benchmark.jsonl")
    benchmark(
        model,
        device,
        records_path,
        suites=args.suites,
        datasets=args.datasets,
        max_nodes=args.max_nodes,
        num_estimators=num_estimators,
    )
    distributed.destroy()
