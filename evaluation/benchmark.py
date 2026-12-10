import argparse
import logging
import sys
import time
import tomllib
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path

import torch
import torch.nn as nn

from evaluation import graphs, ranking, regression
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
    "graphland_rh": (
        graphs.GRAPHLAND_DATASETS,
        partial(graphs.load_graphland_graphs, split="RH"),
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
    "basic_high": (
        ("pubmed", "wiki-cs"),
        partial(graphs.load_pyg_graphs, train_share=0.5, validation_share=0.25),
        graphs.evaluate,
    ),
    "jia_benson": (
        regression.JIA_BENSON_DATASETS,
        regression.load_jia_benson,
        graphs.evaluate,
    ),
    "bgnn": (
        regression.BGNN_DATASETS,
        regression.load_bgnn,
        partial(graphs.evaluate, raw_targets=True),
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
    if name == "roman-empire" and max_classes < 18:
        logger.info(
            f"{name}: 18 classes exceed the model limit of {max_classes}, skipped"
        )
        return []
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
    seeds: Sequence[int | None] = (0,),
    num_estimators: int = 1,
) -> None:
    """Evaluate the model on the real graphs of the benchmark `suites` (see SUITES: the datasets, the loader and the evaluation of each suite) and append the records to `records_path` with the training `step`.

    Each suite takes the `datasets` that belong to it, or all of its datasets. The splits
    of each dataset are evaluated once per seed of `seeds`, the feature-ID seed, or with
    the index of the split as the seed for None (see graphs.evaluate), with the ensemble
    of `num_estimators` on the node and link tasks (see inference.ensemble.predict; the
    ranking suite runs one pass), and the records have the time of each prediction.
    Graphs with more classes than the model, or with more nodes than `max_nodes`, are
    skipped (see load_splits), and so is a dataset that runs out of GPU memory, with a
    warning. In a distributed run, the splits are shared over the processes, and the
    records are gathered and logged on the main process.
    """
    max_classes = model.in_context_learner.max_classes
    for suite in suites:
        all_names, load, evaluate = SUITES[suite]
        names = [n for n in (datasets or all_names) if n in all_names]
        records, num_splits = [], 0
        kwargs = (
            {} if evaluate is ranking.evaluate else {"num_estimators": num_estimators}
        )
        for name in names:
            start = time.perf_counter()
            data = distributed.main_first(
                partial(load_splits, load, name, max_classes, max_nodes)
            )
            logger.info(
                f"{suite} {name}: {len(data)} splits, loaded in "
                f"{time.perf_counter() - start:.1f} s"
            )
            for seed in seeds:
                try:
                    records += evaluate(
                        model,
                        distributed.shard(data, num_splits),
                        device,
                        seed,
                        timing=True,
                        **kwargs,
                    )
                except torch.OutOfMemoryError:
                    logger.warning(f"{suite} {name}: out of GPU memory, skipped")
                    torch.cuda.empty_cache()
            num_splits += len(data)
        records = distributed.gather(records)
        if records and distributed.is_main():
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
        "--num-estimators",
        type=int,
        default=None,
        help="Estimators of the ensemble, 1 for one forward pass. Default: [inference].num_estimators of the config, or 1.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="JSON lines file to append the records to. Default: benchmark.jsonl next to the checkpoint.",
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
        step=args.step,
        suites=args.suites,
        datasets=args.datasets,
        max_nodes=args.max_nodes,
        seeds=[None] if args.split_seeds else args.seeds,
        num_estimators=num_estimators,
    )
    distributed.destroy()
