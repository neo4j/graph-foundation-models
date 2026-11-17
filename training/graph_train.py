import argparse
import logging
import shutil
import sys
import time
import tomllib
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn

from evaluation.graphs import (
    VALIDATION_DATASETS,
    baseline_records,
    evaluate,
    load_graphland_graphs,
    load_prior_graphs,
    load_pyg_graphs,
    load_pyg_link_graphs,
)
from evaluation.tables import (
    format_metrics,
    log_evaluation,
    mean_metrics,
    model_metrics,
    standardize_targets,
)
from model.graph_fm import GraphFM
from priors.generate_graph import generate_graph
from priors.generate_table import TableGenerator
from training.train import (
    CONFIGS_DIR,
    RUNS_DIR,
    build_scheduler,
    flat_gradient,
    gradient_noise,
    prediction_loss,
    submodule_gradient_norms,
    summarize_gradients,
)


logger = logging.getLogger(__name__)


def graph_task(y: torch.Tensor, pairs: torch.Tensor | None) -> str:
    """The task of a graph: links, regression or classification."""
    if pairs is not None:
        return "links"
    return "regression" if y.is_floating_point() else "classification"


def train_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    table_generator: TableGenerator,
    graph_config: dict[str, object],
    batch_size: int,
    max_grad_norm: float,
    device: torch.device,
) -> tuple[list[dict[str, float]], dict[str, float], list[float], float]:
    """Do one optimizer step on `batch_size` new graphs from the prior.

    The model sees one graph at a time. The gradients of the graphs add up, and the loss of
    each graph is the cross-entropy over its test nodes, or over its test pairs for a link
    task (see prediction_loss). Regression targets are standardized with the train nodes, as
    at inference.
    A graph whose loss is not finite is logged and skipped.
    Return the metrics of the graphs of each task, the gradient norms before clipping, the
    gradient norm of each graph, and the seconds spent to generate the graphs.
    """
    model.train()
    optimizer.zero_grad()
    metrics, graph_grad_norms = defaultdict(list), []
    previous_gradient = 0
    generation_seconds = 0.0
    for _ in range(batch_size):
        start = time.perf_counter()
        x, y, edge_index, pairs, num_train, settings = generate_graph(
            table_generator, graph_config
        )
        generation_seconds += time.perf_counter() - start
        y = standardize_targets(y, num_train).to(device)
        if pairs is not None:
            pairs = pairs.to(device)
        logits = model(x.to(device), y[:num_train], edge_index.to(device), pairs)
        loss = prediction_loss(logits, y[num_train:], model.bins)
        if not loss.isfinite():
            logger.warning(f"skipped a graph with loss {loss.item()}: {settings}")
            continue
        (loss / batch_size).backward()
        metrics[graph_task(y, pairs)].append(
            model_metrics(logits.detach(), y, num_train, model.bins)
        )
        gradient = flat_gradient(model)
        graph_grad_norms.append(
            (batch_size * (gradient - previous_gradient)).norm().item()
        )
        previous_gradient = gradient
    grad_norms = submodule_gradient_norms(model)
    grad_norms["grad_norm"] = nn.utils.clip_grad_norm_(
        model.parameters(), max_grad_norm
    ).item()
    optimizer.step()
    return metrics, grad_norms, graph_grad_norms, generation_seconds


def format_task_metrics(metrics: dict[str, list[dict[str, float]]]) -> str:
    """One line with the mean metrics of each task."""
    return "  ".join(
        f"{task}: {format_metrics(mean_metrics(task_metrics))}"
        for task, task_metrics in metrics.items()
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("graph_base.toml"),
        help="TOML config file, as a name in `configs` or an absolute path. Default: graph_base.toml.",
    )

    config_path = CONFIGS_DIR / parser.parse_args().config
    with open(config_path, "rb") as f:
        config = tomllib.load(f)
    data_config, optimizer_config, train_config = (
        config["data"],
        config["optimizer"],
        config["train"],
    )
    run_dir = RUNS_DIR / f"{config_path.stem}_{datetime.now():%Y%m%d_%H%M%S}"
    run_dir.mkdir(parents=True)
    shutil.copy(config_path, run_dir / "config.toml")
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(run_dir / "train.log"),
        ],
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    table_generator = TableGenerator.from_config(data_config)
    validation_sets = {
        "prior": load_prior_graphs(data_config, config_path.stem),
        "pyg": load_pyg_graphs(VALIDATION_DATASETS, train_share=0.5, num_splits=1),
        "graphland": load_graphland_graphs(["tolokers-2"]),
        "pyg links": load_pyg_link_graphs(("cora",), num_splits=1),
    }
    records_path = run_dir / "eval.jsonl"
    for name, graphs in validation_sets.items():
        for model_name, records in baseline_records(graphs).items():
            logger.info(f"baseline {model_name}")
            log_evaluation(name, model_name, 0, records, records_path)

    model = GraphFM(
        max_classes=data_config["table"]["max_classes"], **config["model"]
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=optimizer_config["learning_rate"],
        weight_decay=optimizer_config["weight_decay"],
    )
    scheduler = build_scheduler(
        optimizer, train_config["num_steps"], optimizer_config["warmup_share"]
    )
    interval_metrics = defaultdict(list)
    interval_grad_norms, interval_graph_grad_norms = [], []
    interval_seconds, interval_generation_seconds = 0.0, 0.0
    torch.cuda.reset_peak_memory_stats()

    for step in range(1, train_config["num_steps"] + 1):
        lr = scheduler.get_last_lr()[0]
        start = time.perf_counter()
        metrics, grad_norms, graph_grad_norms, generation_seconds = train_step(
            model,
            optimizer,
            table_generator,
            data_config["graph"],
            train_config["batch_size"],
            optimizer_config["max_grad_norm"],
            device,
        )
        scheduler.step()
        seconds = time.perf_counter() - start
        logger.info(
            f"step {step}  {format_task_metrics(metrics)}  lr {lr:.2e}  "
            f"seconds {seconds:.2f}  prior_seconds {generation_seconds:.2f}"
        )
        for task, task_metrics in metrics.items():
            interval_metrics[task] += task_metrics
        interval_grad_norms.append(grad_norms)
        interval_graph_grad_norms += graph_grad_norms
        interval_seconds += seconds
        interval_generation_seconds += generation_seconds
        if step % train_config["log_interval"] == 0:
            logger.info(f"steps {step - train_config['log_interval'] + 1}-{step}")
            for task, task_metrics in interval_metrics.items():
                logger.info(
                    f"  train {task}: {format_metrics(mean_metrics(task_metrics))}"
                )
            logger.info(
                f"  gradients: {format_metrics(summarize_gradients(interval_grad_norms, optimizer_config['max_grad_norm']))}"
            )
            logger.info(
                f"  gradient noise: {format_metrics(gradient_noise(interval_grad_norms, interval_graph_grad_norms, train_config['batch_size']))}"
            )
            timing = {
                "seconds_per_step": interval_seconds / train_config["log_interval"],
                "prior_seconds_per_step": interval_generation_seconds
                / train_config["log_interval"],
                "gpu_gib_max": torch.cuda.max_memory_allocated() / 2**30,
            }
            logger.info(f"  timing: {format_metrics(timing)}")
            interval_metrics = defaultdict(list)
            interval_grad_norms, interval_graph_grad_norms = [], []
            interval_seconds, interval_generation_seconds = 0.0, 0.0
            torch.cuda.reset_peak_memory_stats()
        if step % train_config["eval_interval"] == 0:
            start = time.perf_counter()
            for name, graphs in validation_sets.items():
                records = evaluate(model, graphs, device)
                log_evaluation(name, "graph_fm", step, records, records_path)
            logger.info(f"  eval_seconds {time.perf_counter() - start:.0f}")
            torch.save(model.state_dict(), run_dir / "graph_fm_latest.pt")
        if step == train_config["num_steps"] // 2:
            torch.save(model.state_dict(), run_dir / f"graph_fm_step{step}.pt")
    torch.save(model.state_dict(), run_dir / "graph_fm.pt")
