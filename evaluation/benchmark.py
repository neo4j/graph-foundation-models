import argparse
import logging
import sys
import tomllib
from functools import partial
from pathlib import Path

import torch

from evaluation import graphs
from evaluation.metrics import log_evaluation, num_classes
from model.graph_fm import GraphFM
from priors.generate_nodes import BASE_CONFIG_PATH


SUITES = {
    "graphland": (graphs.GRAPHLAND_DATASETS, graphs.load_graphland_graphs),
    "basic": (
        graphs.BASIC_DATASETS,
        partial(graphs.load_pyg_graphs, train_share=0.1, validation_share=0.1),
    ),
    "heterophilic": (graphs.HETEROPHILIC_DATASETS, graphs.load_pyg_graphs),
}

logger = logging.getLogger(__name__)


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
    records_path = args.checkpoint.with_name("benchmark.jsonl")
    for suite in args.suites:
        all_names, load = SUITES[suite]
        names = [n for n in (args.datasets or all_names) if n in all_names]
        data = [
            d
            for d in load(names)
            if num_classes(d[2]) <= max_classes
            and (args.max_nodes is None or len(d[1]) <= args.max_nodes)
        ]
        logger.info(f"{suite}: {len(data)} splits")
        if data:
            records = graphs.evaluate(model, data, device)
            log_evaluation(suite, "graph_fm", 0, records, records_path)
