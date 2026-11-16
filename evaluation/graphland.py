import argparse
import logging
import sys
import tomllib
from pathlib import Path

import torch

from evaluation.graphs import GRAPHLAND_DATASETS, evaluate, load_graphland_graphs
from evaluation.tables import log_evaluation
from model.graph_fm import GraphFM
from priors.generate_table import BASE_CONFIG_PATH


logger = logging.getLogger(__name__)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate a trained GraphFM on the GraphLand datasets with their official RL split. The records go to graphland.jsonl next to the checkpoint. The reference results of other models are in graphland_reference.json."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("graph_base.toml"),
        help="TOML config file of the model, as a name in `configs` or an absolute path. Default: graph_base.toml.",
    )
    parser.add_argument(
        "--checkpoint", type=Path, required=True, help="Model state dict (.pt)."
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=GRAPHLAND_DATASETS,
        help="Dataset names. Default: all of GRAPHLAND_DATASETS.",
    )
    args = parser.parse_args()

    with open(BASE_CONFIG_PATH.parent / args.config, "rb") as f:
        config = tomllib.load(f)
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GraphFM(
        max_classes=config["data"]["table"]["max_classes"], **config["model"]
    ).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    records_path = args.checkpoint.with_name("graphland.jsonl")
    for name in args.datasets:
        records = evaluate(model, load_graphland_graphs([name]), device)
        log_evaluation("graphland", "graph_fm", 0, records, records_path)
