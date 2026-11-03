from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.tabular_fm import TabularFM
from priors.generate_table import TableGenerator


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


def train_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    table_generator: TableGenerator,
    batch_size: int,
    max_grad_norm: float,
    device: torch.device,
) -> tuple[float, float]:
    """Do one optimizer step on `batch_size` new tables from the prior.

    The model sees one table at a time. The gradients of the tables add up, and the loss of each
    table is the cross-entropy over its test rows. Return the mean loss and test accuracy.
    """
    model.train()
    optimizer.zero_grad()
    mean_loss, mean_accuracy = 0.0, 0.0
    for _ in range(batch_size):
        # maybe do a curriculum and bundle some distributions together
        x, y, _, num_train, _ = table_generator.generate()
        x, y = x.to(device), y.to(device)
        logits = model(x, y[:num_train])
        loss = F.cross_entropy(logits, y[num_train:]) / batch_size
        loss.backward()
        mean_loss += loss.item()
        accuracy = (logits.argmax(dim=1) == y[num_train:]).float().mean()
        mean_accuracy += accuracy.item() / batch_size
    nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
    optimizer.step()
    return mean_loss, mean_accuracy


if __name__ == "__main__":
    """Train the tabular foundation model on tables from the prior, then save its weights."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    table_generator = TableGenerator(num_rows=NUM_ROWS, max_classes=MAX_CLASSES)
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
    for step in range(1, NUM_STEPS + 1):
        loss, accuracy = train_step(
            model, optimizer, table_generator, BATCH_SIZE, MAX_GRAD_NORM, device
        )
        scheduler.step()
        if step % LOG_INTERVAL == 0:
            print(
                f"step {step}  loss {loss:.4f}  accuracy {accuracy:.3f}  lr {scheduler.get_last_lr()[0]:.2e}"
            )
    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), CHECKPOINT_PATH)
