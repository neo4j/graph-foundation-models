import logging
import sys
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


NUM_ROWS = 256
MAX_CLASSES = 10
EMBED_DIM = 128
NUM_HEADS = 8
NUM_INDUCING = 128
NUM_COLUMN_BLOCKS = 3
NUM_CLS_TOKENS = 4
NUM_ROW_BLOCKS = 3
NUM_ICL_BLOCKS = 12
NUM_STEPS = 100
BATCH_SIZE = 8
LEARNING_RATE = 1e-4
WARMUP_SHARE = 0.2
MAX_GRAD_NORM = 1.0
LOG_INTERVAL = 10
CHECKPOINT_PATH = (
    Path(__file__).parents[1] / "outputs" / "checkpoints" / "tabular_fm.pt"
)
LOG_PATH = (
    Path(__file__).parents[1]
    / "outputs"
    / "logs"
    / f"train_{datetime.now():%Y%m%d_%H%M%S}.log"
)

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


def train_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    table_generator: TableGenerator,
    batch_size: int,
    max_grad_norm: float,
    device: torch.device,
) -> tuple[list[dict[str, float]], dict[str, float]]:
    """Do one optimizer step on `batch_size` new tables from the prior.

    The model sees one table at a time. The gradients of the tables add up, and the loss of each
    table is the cross-entropy over its test rows.
    Return the metrics of each table, and the gradient norms before clipping.
    """
    model.train()
    optimizer.zero_grad()
    metrics = []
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
    grad_norms = submodule_gradient_norms(model)
    grad_norms["grad_norm"] = nn.utils.clip_grad_norm_(
        model.parameters(), max_grad_norm
    ).item()
    optimizer.step()
    return metrics, grad_norms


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


def log_evaluation(name: str, results: dict[str, dict[str, float]]) -> None:
    """Log the evaluation metrics of each group of a validation set."""
    for group, metrics in results.items():
        logger.info(f"  {name} {group}: {format_metrics(metrics)}")


if __name__ == "__main__":
    """Train the tabular foundation model on tables from the prior, then save its weights."""
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(LOG_PATH)],
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    table_generator = TableGenerator(num_rows=NUM_ROWS, max_classes=MAX_CLASSES)
    prior_tables = load_prior_tables(NUM_ROWS, MAX_CLASSES)
    real_tables = load_real_tables()
    model = TabularFM(
        embed_dim=EMBED_DIM,
        max_classes=MAX_CLASSES,
        num_heads=NUM_HEADS,
        num_inducing=NUM_INDUCING,
        num_column_blocks=NUM_COLUMN_BLOCKS,
        num_cls_tokens=NUM_CLS_TOKENS,
        num_row_blocks=NUM_ROW_BLOCKS,
        num_icl_blocks=NUM_ICL_BLOCKS,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=0.0
    )
    scheduler = build_scheduler(optimizer, NUM_STEPS, WARMUP_SHARE)
    interval_metrics, interval_grad_norms = [], []

    for step in range(1, NUM_STEPS + 1):
        lr = scheduler.get_last_lr()[0]
        metrics, grad_norms = train_step(
            model, optimizer, table_generator, BATCH_SIZE, MAX_GRAD_NORM, device
        )
        scheduler.step()
        logger.info(
            f"step {step}  {format_metrics(mean_metrics(metrics))}  lr {lr:.2e}"
        )
        interval_metrics += metrics
        interval_grad_norms.append(grad_norms)
        if step % LOG_INTERVAL == 0:
            logger.info(f"steps {step - LOG_INTERVAL + 1}-{step}")
            logger.info(f"  train: {format_metrics(mean_metrics(interval_metrics))}")
            logger.info(
                f"  gradients: {format_metrics(summarize_gradients(interval_grad_norms, MAX_GRAD_NORM))}"
            )
            log_evaluation("prior", evaluate(model, prior_tables, device))
            log_evaluation("real", evaluate(model, real_tables, device))
            interval_metrics, interval_grad_norms = [], []
    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), CHECKPOINT_PATH)
