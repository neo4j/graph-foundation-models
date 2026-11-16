import argparse
import logging
import sys
import tomllib
from pathlib import Path

import torch

from evaluation.tables import (
    baseline_records,
    evaluate,
    load_talent_tables,
    log_evaluation,
)
from model.graph_fm import GraphFM
from model.tabular_fm import TabularFM
from priors.generate_table import BASE_CONFIG_PATH


logger = logging.getLogger(__name__)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate a trained TabularFM, or a GraphFM on the tables as graphs without edges, and the baselines on the TALENT datasets with at most `max_classes` classes. The records go to talent.jsonl next to the checkpoint."
    )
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
        "--max-rows",
        type=int,
        default=None,
        help="Only the datasets with at most this many train plus test rows. Default: all.",
    )
    args = parser.parse_args()

    with open(BASE_CONFIG_PATH.parent / args.config, "rb") as f:
        config = tomllib.load(f)
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    max_classes = config["data"]["table"]["max_classes"]
    tables = load_talent_tables(max_classes, args.max_rows)
    logger.info(f"{len(tables)} TALENT datasets with at most {max_classes} classes")
    records_path = args.checkpoint.with_name("talent.jsonl")
    for model_name, records in baseline_records(tables).items():
        logger.info(f"baseline {model_name}")
        log_evaluation("talent", model_name, 0, records, records_path)

    model_name = "graph_fm" if "graph" in config["data"] else "tabular_fm"
    model_class = GraphFM if model_name == "graph_fm" else TabularFM
    model = model_class(max_classes=max_classes, **config["model"]).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    logger.info(model_name)
    records = evaluate(model, tables, device)
    log_evaluation("talent", model_name, 0, records, records_path)
