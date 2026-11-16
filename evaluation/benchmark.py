import argparse
import logging
import sys
import tomllib
from functools import partial
from pathlib import Path

import torch

from evaluation import graphs, tables
from evaluation.tables import log_evaluation, num_classes
from model.graph_fm import GraphFM
from model.tabular_fm import TabularFM
from priors.generate_table import BASE_CONFIG_PATH


SUITES = {
    "talent": (tables.TALENT_DATASETS, tables.load_talent_tables, tables.evaluate),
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
}

logger = logging.getLogger(__name__)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("base.toml"),
        help="TOML config file of the model, as a name in `configs` or an absolute path; a config with a [data.graph] section gives a GraphFM. Default: base.toml.",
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
        "--max-rows",
        type=int,
        default=None,
        help="Skip the datasets with more rows or nodes than this. Default: none skipped.",
    )
    args = parser.parse_args()

    with open(BASE_CONFIG_PATH.parent / args.config, "rb") as f:
        config = tomllib.load(f)
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    max_classes = config["data"]["table"]["max_classes"]
    model_name = "graph_fm" if "graph" in config["data"] else "tabular_fm"
    model_class = GraphFM if model_name == "graph_fm" else TabularFM
    model = model_class(max_classes=max_classes, **config["model"]).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    records_path = args.checkpoint.with_name("benchmark.jsonl")
    for suite in args.suites:
        all_names, load, evaluate = SUITES[suite]
        names = [n for n in (args.datasets or all_names) if n in all_names]
        data = [
            d
            for d in load(names)
            if num_classes(d[2]) <= max_classes
            and (args.max_rows is None or len(d[1]) <= args.max_rows)
        ]
        logger.info(f"{suite}: {len(data)} splits")
        if data:
            records = evaluate(model, data, device)
            log_evaluation(suite, model_name, 0, records, records_path)
