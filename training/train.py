import argparse
import logging
import shutil
import sys
import tomllib
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.tabular_fm import TabularFM
from priors.generate_table import TableGenerator
from training.evaluation import (
    evaluate,
    format_metrics,
    load_prior_tables,
    load_real_tables,
    mean_metrics,
    table_metrics,
)


CONFIGS_DIR = Path(__file__).parents[1] / "configs"
RUNS_DIR = Path(__file__).parents[1] / "outputs" / "runs"

logger = logging.getLogger(__name__)


def build_scheduler(
    optimizer: torch.optim.Optimizer, num_steps: int, warmup_share: float
) -> torch.optim.lr_scheduler.LRScheduler:
    """Linear warmup over the first `warmup_share` of the steps, then cosine decay to 0."""
    num_warmup_steps = max(1, round(warmup_share * num_steps))
    warmup = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=1 / num_warmup_steps, total_iters=num_warmup_steps
    )
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=num_steps - num_warmup_steps
    )
    return torch.optim.lr_scheduler.SequentialLR(
        optimizer, [warmup, decay], milestones=[num_warmup_steps]
    )


def submodule_gradient_norms(model: nn.Module) -> dict[str, float]:
    """Gradient norm of each submodule of the model."""
    return {
        f"grad_norm_{name}": nn.utils.get_total_norm(
            [p.grad for p in submodule.parameters()]
        ).item()
        for name, submodule in model.named_children()
    }


def flat_gradient(model: nn.Module) -> torch.Tensor:
    """All gradients of the model in one vector."""
    return torch.cat([p.grad.flatten() for p in model.parameters()])


def train_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    table_generator: TableGenerator,
    batch_size: int,
    max_grad_norm: float,
    device: torch.device,
) -> tuple[list[dict[str, float]], dict[str, float], list[float]]:
    """Do one optimizer step on `batch_size` new tables from the prior.

    The model sees one table at a time. The gradients of the tables add up, and the loss of each
    table is the cross-entropy over its test rows.
    Return the metrics of each table, the gradient norms before clipping, and the gradient norm
    of each table.
    """
    model.train()
    optimizer.zero_grad()
    metrics, table_grad_norms = [], []
    previous_gradient = 0
    for _ in range(batch_size):
        # maybe do a curriculum and bundle some distributions together
        x, y, _, num_train, settings = table_generator.generate()
        x, y = x.to(device), y.to(device)
        logits = model(x, y[:num_train])
        loss = F.cross_entropy(logits, y[num_train:])
        if not loss.isfinite():
            raise RuntimeError(
                f"Loss is {loss.item()} on a table with settings {settings}"
            )
        (loss / batch_size).backward()
        metrics.append(table_metrics(logits.detach(), y[:num_train], y[num_train:]))
        gradient = flat_gradient(model)
        table_grad_norms.append(
            (batch_size * (gradient - previous_gradient)).norm().item()
        )
        previous_gradient = gradient
    grad_norms = submodule_gradient_norms(model)
    grad_norms["grad_norm"] = nn.utils.clip_grad_norm_(
        model.parameters(), max_grad_norm
    ).item()
    optimizer.step()
    return metrics, grad_norms, table_grad_norms


def summarize_gradients(
    grad_norms: list[dict[str, float]], max_grad_norm: float
) -> dict[str, float]:
    """Mean of each gradient norm over the steps, max of the total norm, and share of the steps that were clipped."""
    totals = [norms["grad_norm"] for norms in grad_norms]
    return {
        **mean_metrics(grad_norms),
        "grad_norm_max": max(totals),
        "clipped_share": sum(total > max_grad_norm for total in totals) / len(totals),
    }


def gradient_noise(
    grad_norms: list[dict[str, float]], table_grad_norms: list[float], batch_size: int
) -> dict[str, float]:
    """Estimate the squared norm of the true mean gradient (signal), the total variance of the table gradients (noise), and their ratio (noise scale).

    The noise scale is the batch size where the noise and the signal of the mean gradient are equal.
    The estimates are unbiased, from the squared norms of the batch gradients and the table gradients
    (McCandlish et al., 2018). A negative signal means that the signal is too small to measure.
    Also return the largest table gradient norm.
    """
    batch_grad_norms = [norms["grad_norm"] for norms in grad_norms]
    batch_square = sum(norm**2 for norm in batch_grad_norms) / len(batch_grad_norms)
    table_square = sum(norm**2 for norm in table_grad_norms) / len(table_grad_norms)
    signal = (batch_size * batch_square - table_square) / (batch_size - 1)
    noise = batch_size * (table_square - batch_square) / (batch_size - 1)
    return {
        "table_grad_norm_max": max(table_grad_norms),
        "grad_signal": signal,
        "grad_noise": noise,
        "noise_scale": noise / signal,
    }


def log_evaluation(name: str, results: dict[str, dict[str, float]]) -> None:
    """Log the evaluation metrics of each group of a validation set."""
    for group, metrics in results.items():
        logger.info(f"  {name} {group}: {format_metrics(metrics)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("base.toml"),
        help="TOML config file, as a name in `configs` or an absolute path. Default: base.toml.",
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
    prior_tables = load_prior_tables(data_config)
    real_tables = load_real_tables()
    model = TabularFM(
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
    interval_metrics, interval_grad_norms = [], []
    interval_table_grad_norms = []

    for step in range(1, train_config["num_steps"] + 1):
        lr = scheduler.get_last_lr()[0]
        metrics, grad_norms, table_grad_norms = train_step(
            model,
            optimizer,
            table_generator,
            train_config["batch_size"],
            optimizer_config["max_grad_norm"],
            device,
        )
        scheduler.step()
        logger.info(
            f"step {step}  {format_metrics(mean_metrics(metrics))}  lr {lr:.2e}"
        )
        interval_metrics += metrics
        interval_grad_norms.append(grad_norms)
        interval_table_grad_norms += table_grad_norms
        if step % train_config["log_interval"] == 0:
            logger.info(f"steps {step - train_config['log_interval'] + 1}-{step}")
            logger.info(f"  train: {format_metrics(mean_metrics(interval_metrics))}")
            logger.info(
                f"  gradients: {format_metrics(summarize_gradients(interval_grad_norms, optimizer_config['max_grad_norm']))}"
            )
            logger.info(
                f"  gradient noise: {format_metrics(gradient_noise(interval_grad_norms, interval_table_grad_norms, train_config['batch_size']))}"
            )
            log_evaluation("prior", evaluate(model, prior_tables, device))
            log_evaluation("real", evaluate(model, real_tables, device))
            interval_metrics, interval_grad_norms = [], []
            interval_table_grad_norms = []
    torch.save(model.state_dict(), run_dir / "tabular_fm.pt")
