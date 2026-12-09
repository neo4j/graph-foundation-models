import argparse
import faulthandler
import json
import logging
import math
import multiprocessing
import random
import shutil
import signal
import sys
import threading
import time
import tomllib
from collections import defaultdict, deque
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import parameters_to_vector

from evaluation.benchmark import benchmark
from evaluation.graphs import (
    VALIDATION_DATASETS,
    VALIDATION_GRAPHLAND_DATASETS,
    VALIDATION_LINK_DATASETS,
    VALIDATION_SPLIT_DATASETS,
    baseline_records,
    evaluate,
    load_graphland_graphs,
    load_link_graphs,
    load_prior_graphs,
    load_pyg_graphs,
)
from evaluation.metrics import (
    format_metrics,
    log_evaluation,
    mean_metrics,
    model_metrics,
    standardize_targets,
)
from model.graph_fm import GraphFM, RegressionBins
from priors.generate_graph import (
    generate_step_graph,
    sample_batch_settings,
    sample_step_settings,
)
from priors.generate_nodes import NodeGenerator
from training import distributed
from training.muon import Muon


CONFIGS_DIR = Path(__file__).parents[1] / "configs"
RUNS_DIR = Path(__file__).parents[1] / "outputs" / "runs"
LOOKAHEAD_STEPS = 64
SLOW_GRAPH_SECONDS = 10
GRAPH_TIMEOUT_SECONDS = 60
GRAPH_TIMEOUT_NODES = 2048
CELL_GIB = 45 / 2**20
NODE_GIB = 0.85 / 2**10
METRICS_INTERVAL = 10
POWER_ITERATIONS = 20

logger = logging.getLogger(__name__)


def raise_timeout(*_: object) -> None:
    """Raise TimeoutError, as the handler of the alarm that bounds the generation of a graph."""
    raise TimeoutError


def generation_timeout(num_nodes: int) -> int:
    """The seconds allowed to generate a graph of `num_nodes` nodes: GRAPH_TIMEOUT_SECONDS up to GRAPH_TIMEOUT_NODES nodes, and in proportion above."""
    return GRAPH_TIMEOUT_SECONDS * max(1, num_nodes // GRAPH_TIMEOUT_NODES)


def generate_step_graph_again(
    node_generator: NodeGenerator,
    graph_config: dict[str, object],
    settings: dict[str, object],
) -> tuple:
    """A graph of the micro-batch `settings` (see generate_step_graph), drawn again after a failure or after generation_timeout seconds, both logged, as is a graph that takes more than SLOW_GRAPH_SECONDS."""
    start = time.perf_counter()
    while True:
        signal.alarm(generation_timeout(settings["num_nodes"]))
        try:
            graph = generate_step_graph(node_generator, graph_config, settings)
            break
        except Exception:
            logger.exception("skipped a graph that failed to generate")
        finally:
            signal.alarm(0)
    seconds = time.perf_counter() - start
    if seconds > SLOW_GRAPH_SECONDS:
        logger.warning(f"a graph took {seconds:.0f} s to generate: {graph[5]}")
    return graph


def generate_graphs(
    node_generator: NodeGenerator,
    data_config: dict[str, dict[str, object]],
    seed: int,
    schedule_seed: int,
    rank: int,
    next_unit: multiprocessing.Value,
    consumed_step: multiprocessing.Value,
    start_step: int,
    last_step: int,
    graphs_per_step: int,
    memory_gib: float,
    queue: multiprocessing.Queue,
) -> None:
    """Generate graphs of the training steps after `start_step` up to `last_step` of one process, `graphs_per_step` per step, seeded with `seed`, and put each in `queue` as (step, index, graph).

    The worker takes the next graph to make from the shared counter `next_unit`, which
    numbers the graphs of the steps in order, so that a slow graph delays no other graph,
    and waits while that graph is more than LOOKAHEAD_STEPS steps after the step
    `consumed_step` the training reached. The graphs of a step share their numbers of
    nodes and features, drawn from `schedule_seed` and the step, so that all processes
    agree on them, and the graphs of each micro-batch of the step (see micro_batch_size,
    with `memory_gib`) share their task, train share and average degree, drawn from
    `schedule_seed`, the `rank` of the process, the step and the micro-batch (see
    sample_batch_settings). The worker uses one thread. The tensors go through the queue as
    numpy arrays, by value. After the last graph, the worker waits to be stopped.
    """
    torch.set_num_threads(1)
    signal.signal(signal.SIGALRM, raise_timeout)
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed % 2**32)  # noqa: NPY002
    nodes_config, graph_config = data_config["nodes"], data_config["graph"]
    while True:
        with next_unit.get_lock():
            unit = next_unit.value
            next_unit.value += 1
        step, index = divmod(unit, graphs_per_step)
        step += start_step + 1
        if step > last_step:
            break
        while step > consumed_step.value + LOOKAHEAD_STEPS:
            time.sleep(0.05)
        step_settings = sample_step_settings(nodes_config, f"{schedule_seed} {step}")
        batch = index // micro_batch_size(
            step_settings["num_nodes"], step_settings["num_features"], memory_gib
        )
        settings = sample_batch_settings(
            nodes_config,
            graph_config,
            step_settings,
            f"{schedule_seed} {rank} {step} {batch}",
        )
        graph = generate_step_graph_again(node_generator, graph_config, settings)
        queue.put(
            (step, index, [t.numpy() if torch.is_tensor(t) else t for t in graph])
        )
    signal.pause()


def prior_graphs(
    node_generator: NodeGenerator,
    data_config: dict[str, dict[str, object]],
    num_workers: int,
    seed: int,
    start_step: int,
    last_step: int,
    graphs_per_step: int,
    memory_gib: float,
) -> Iterator[list]:
    """An iterator over the graphs of this process for each training step after `start_step` up to `last_step`, `graphs_per_step` per step in the order of their micro-batches, generated by `num_workers` processes up to LOOKAHEAD_STEPS steps ahead.

    The workers are seeded from `seed`, the step `start_step` the training starts from and
    the rank of this process, so that each process of a distributed run, each stage and
    each resumed run gets its own graphs. The numbers of nodes and features of a step come
    from `seed` and the step alone, and the task, train share and average degree of a
    micro-batch (see micro_batch_size, with `memory_gib`) from the rank and the micro-batch
    too (see generate_graphs). A thread collects the graphs as the workers finish them, so that no
    worker waits for the training. The workers are spawned, not forked, as a fork of a
    process that holds a CUDA context and NCCL threads can deadlock, and stop when the
    iterator is closed.
    """
    rank = distributed.rank()
    schedule_seed = seed
    seed = (seed + start_step) * distributed.world_size() + rank
    context = multiprocessing.get_context("spawn")
    queue = context.Queue()
    next_unit = context.Value("q", 0)
    consumed_step = context.Value("q", start_step)
    workers = [
        context.Process(
            target=generate_graphs,
            args=(
                node_generator,
                data_config,
                seed * num_workers + worker,
                schedule_seed,
                rank,
                next_unit,
                consumed_step,
                start_step,
                last_step,
                graphs_per_step,
                memory_gib,
                queue,
            ),
            daemon=True,
        )
        for worker in range(num_workers)
    ]
    for worker in workers:
        worker.start()
    ready = defaultdict(dict)
    arrivals = threading.Condition()

    def collect() -> None:
        while True:
            step, index, graph = queue.get()
            with arrivals:
                ready[step][index] = [
                    torch.from_numpy(t) if isinstance(t, np.ndarray) else t
                    for t in graph
                ]
                arrivals.notify()

    threading.Thread(target=collect, daemon=True).start()
    try:
        for step in range(start_step + 1, last_step + 1):
            with arrivals:
                arrivals.wait_for(lambda step=step: len(ready[step]) == graphs_per_step)
                graphs = ready.pop(step)
            consumed_step.value = step
            yield [graphs[index] for index in range(graphs_per_step)]
    finally:
        for worker in workers:
            worker.terminate()


def micro_batch_size(num_nodes: int, num_features: int, memory_gib: float) -> int:
    """The number of graphs of `num_nodes` nodes and `num_features` features that train together within `memory_gib` of GPU memory, at least one.

    The activations of the base model take about CELL_GIB per cell and NODE_GIB per node
    without checkpointing.
    """
    per_graph = num_nodes * (num_features * CELL_GIB + NODE_GIB)
    return max(1, int(memory_gib // per_graph))


def collate(
    graphs: list, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, int]:
    """Stack `graphs` (see generate_graph) of the same numbers of nodes, features, train targets and pairs into tensors on `device`.

    Return the node features (num_graphs, num_nodes, num_features), the standardized
    targets (num_graphs, num_targets), the edge index (2, num_edges) numbering the nodes
    of all graphs in order, the pairs (num_graphs, 2, num_pairs) or None, and num_train.
    """
    num_nodes = graphs[0][0].shape[0]
    x = torch.stack([x for x, *_ in graphs])
    y = torch.stack(
        [standardize_targets(y, num_train) for _, y, _, _, num_train, _ in graphs]
    )
    edge_index = torch.cat(
        [edge_index + i * num_nodes for i, (_, _, edge_index, *_) in enumerate(graphs)],
        dim=1,
    )
    pairs = graphs[0][3]
    if pairs is not None:
        pairs = torch.stack([pairs for _, _, _, pairs, *_ in graphs]).to(device)
    return x.to(device), y.to(device), edge_index.to(device), pairs, graphs[0][4]


def graph_task(y: torch.Tensor, pairs: torch.Tensor | None) -> str:
    """The task of a graph: links, regression or classification."""
    if pairs is not None:
        return "links"
    return "regression" if y.is_floating_point() else "classification"


def hidden_weights(model: nn.Module) -> list[nn.Parameter]:
    """The weights of the linear layers of the model that read a hidden vector: those with more than one input, except the output layer of the head."""
    output_layer = model.in_context_learner.head[-1]
    return [
        module.weight
        for module in model.modules()
        if isinstance(module, nn.Linear)
        and module.in_features > 1
        and module is not output_layer
    ]


def build_optimizers(
    model: nn.Module, optimizer_config: dict[str, object]
) -> list[torch.optim.Optimizer]:
    """The optimizers of the model with the learning_rate and weight_decay of `optimizer_config`: AdamW for all parameters, or with `muon`, Muon for the hidden weights (see hidden_weights) and AdamW for the other parameters.

    Muon (see training.muon) scales its update to the RMS of an AdamW update,
    so both share the learning rate. With Muon, weight decay applies to matrices
    only, not to biases and scale coefficients.
    """
    lr, weight_decay = (
        optimizer_config["learning_rate"],
        optimizer_config["weight_decay"],
    )
    if not optimizer_config["muon"]:
        return [torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)]
    hidden = hidden_weights(model)
    hidden_ids = {id(p) for p in hidden}
    others = [p for p in model.parameters() if id(p) not in hidden_ids]
    groups = [
        {"params": [p for p in others if p.dim() == 2], "weight_decay": weight_decay},
        {"params": [p for p in others if p.dim() != 2], "weight_decay": 0.0},
    ]
    return [
        Muon(hidden, lr=lr, weight_decay=weight_decay, adjust_lr_fn="match_rms_adamw"),
        torch.optim.AdamW(groups, lr=lr),
    ]


@torch.no_grad()
def flat_parameters(optimizer: torch.optim.Optimizer) -> torch.Tensor:
    """The parameters of the optimizer in one vector, a copy."""
    return parameters_to_vector(
        p for group in optimizer.param_groups for p in group["params"]
    )


def update_stats(
    optimizers: list[torch.optim.Optimizer], previous: list[torch.Tensor]
) -> dict[str, float]:
    """The RMS of the update of the parameters of each optimizer from their `previous` values, and the RMS of the parameters, by the name of the optimizer."""
    stats = {}
    for optimizer, before in zip(optimizers, previous, strict=True):
        name = type(optimizer).__name__.lower()
        after = flat_parameters(optimizer)
        stats[f"update_rms_{name}"] = (after - before).pow(2).mean().sqrt().item()
        stats[f"weight_rms_{name}"] = after.pow(2).mean().sqrt().item()
    return stats


@torch.no_grad()
def spectral_norms(weights: list[torch.Tensor]) -> dict[str, float]:
    """The largest and the mean spectral norm, the largest singular value, over `weights`, each estimated by POWER_ITERATIONS power iterations from a fixed random vector, so a lower bound within a few percent."""
    norms = []
    for weight in weights:
        generator = torch.Generator(device=weight.device).manual_seed(0)
        v = torch.randn(weight.shape[1], device=weight.device, generator=generator)
        for _ in range(POWER_ITERATIONS):
            v = F.normalize(weight.T @ (weight @ v), dim=0)
        norms.append((weight @ v).norm())
    norms = torch.stack(norms)
    return {
        "weight_spectral_max": norms.max().item(),
        "weight_spectral_mean": norms.mean().item(),
    }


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


def gradients(module: nn.Module) -> list[torch.Tensor]:
    """The gradient of each parameter of the module, zeros for a parameter that the batch did not use, such as the target embedding of the other task."""
    return [
        torch.zeros_like(p) if p.grad is None else p.grad for p in module.parameters()
    ]


def submodule_gradient_norms(model: nn.Module) -> dict[str, float]:
    """Gradient norm of each submodule of the model."""
    return {
        f"grad_norm_{name}": nn.utils.get_total_norm(gradients(submodule)).item()
        for name, submodule in model.named_children()
    }


def flat_gradient(model: nn.Module) -> torch.Tensor:
    """All gradients of the model in one vector."""
    return torch.cat([gradient.flatten() for gradient in gradients(model)])


def set_gradient(model: nn.Module, flat: torch.Tensor) -> None:
    """Set the gradient of each parameter of the model from `flat`, all gradients in one vector (see flat_gradient)."""
    parameters = list(model.parameters())
    sizes = [p.numel() for p in parameters]
    for p, gradient in zip(parameters, flat.split(sizes), strict=True):
        p.grad = gradient.view_as(p)


def prediction_loss(
    logits: torch.Tensor, y_test: torch.Tensor, bins: RegressionBins
) -> torch.Tensor:
    """Mean cross-entropy of the logits (..., num_classes) of the test nodes, or test pairs, over their classes, or over the bins of their regression targets `y_test` (...)."""
    targets = bins.index(y_test) if y_test.is_floating_point() else y_test
    return F.cross_entropy(logits.flatten(0, -2), targets.flatten())


def micro_batch_gradient(
    model: nn.Module, micro_batch: list, batch_size: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, int] | None:
    """Add to the gradients of the model those of the mean loss of the graphs of `micro_batch` (see collate) times their share of the `batch_size` graphs of the step.

    The loss of each graph is the mean cross-entropy of its test targets, which depends on the
    task (see prediction_loss). Regression targets are standardized with the train nodes, as
    in the validation sets. Return the logits, detached, the targets, the pairs and the number
    of train targets of the micro-batch, for its metrics, or None, with no gradient, when the
    loss is not finite, which is logged.
    """
    x, y, edge_index, pairs, num_train = collate(micro_batch, device)
    logits = model(x, y[:, :num_train], edge_index, pairs)
    loss = prediction_loss(logits, y[:, num_train:], model.bins)
    if not loss.isfinite():
        logger.warning(
            f"skipped a micro-batch with loss {loss.item()}: {micro_batch[0][5]}"
        )
        return None
    (loss * len(micro_batch) / batch_size).backward()
    return logits.detach(), y, pairs, num_train


def train_step(
    model: nn.Module,
    optimizers: list[torch.optim.Optimizer],
    graphs: Iterator[list],
    batch_size: int,
    memory_gib: float,
    max_grad_norm: float,
    device: torch.device,
    with_metrics: bool,
) -> tuple[
    list[dict[str, float]],
    dict[str, float],
    list[tuple[int, float]],
    dict[str, float],
    float,
]:
    """One step of the `optimizers` (see build_optimizers) on the next graphs of this process from `graphs` (see prior_graphs), its share of the `batch_size` graphs of the step over all processes, in micro-batches of as many graphs as fit in `memory_gib` (see micro_batch_size).

    The gradient of each micro-batch is computed on its own (see micro_batch_gradient), and
    the gradients are summed over the micro-batches and over the processes, so the step is
    the mean of the graph losses over the batch. A micro-batch that runs out of GPU memory
    is logged and tried again in two halves, down to one graph, which is skipped. The
    gradient norm is clipped to `max_grad_norm`, and the step is logged and skipped when the
    norm is not finite, so that the parameters stay finite.
    Return the metrics of the graphs of this process by task and the size and gradient norm
    of each micro-batch of this process, both empty without `with_metrics`, as they cost
    about a tenth of the step, the gradient norms before clipping, the update and weight
    statistics (see update_stats), and the seconds spent waiting for the graphs by the
    process that waited the longest, as all processes wait for it.
    """
    model.train()
    metrics, micro_grad_norms = defaultdict(list), []
    gradient = torch.zeros(sum(p.numel() for p in model.parameters()), device=device)
    start = time.perf_counter()
    step_graphs = next(graphs)
    generation_seconds = time.perf_counter() - start
    size = micro_batch_size(*step_graphs[0][0].shape, memory_gib)
    pending = deque(
        step_graphs[first : first + size] for first in range(0, len(step_graphs), size)
    )
    while pending:
        micro_batch = pending.popleft()
        for optimizer in optimizers:
            optimizer.zero_grad()
        try:
            outputs = micro_batch_gradient(model, micro_batch, batch_size, device)
        except torch.OutOfMemoryError:
            half = len(micro_batch) // 2
            logger.warning(
                f"a micro-batch of {len(micro_batch)} graphs ran out of GPU memory, "
                f"{'trying two halves' if half else 'skipped'}: {micro_batch[0][5]}"
            )
            torch.cuda.empty_cache()
            if half:
                pending.extendleft([micro_batch[half:], micro_batch[:half]])
            continue
        if outputs is None:
            continue
        micro_gradient = flat_gradient(model)
        gradient += micro_gradient
        if not with_metrics:
            continue
        logits, y, pairs, num_train = outputs
        task = graph_task(y, pairs)
        for graph_logits, graph_y in zip(logits, y, strict=True):
            metrics[task].append(
                model_metrics(graph_logits, graph_y, num_train, model.bins)
            )
        micro_grad_norms.append(
            (
                len(micro_batch),
                (batch_size / len(micro_batch) * micro_gradient).norm().item(),
            )
        )
    set_gradient(model, distributed.all_reduce(gradient))
    grad_norms = submodule_gradient_norms(model)
    grad_norms["grad_norm"] = nn.utils.clip_grad_norm_(
        model.parameters(), max_grad_norm
    ).item()
    previous = [flat_parameters(optimizer) for optimizer in optimizers]
    if math.isfinite(grad_norms["grad_norm"]):
        for optimizer in optimizers:
            optimizer.step()
    else:
        logger.warning(f"skipped a step with gradient norm {grad_norms['grad_norm']}")
    updates = update_stats(optimizers, previous)
    generation_seconds = distributed.max_over_processes(generation_seconds)
    return metrics, grad_norms, micro_grad_norms, updates, generation_seconds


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
    grad_norms: list[dict[str, float]],
    micro_grad_norms: list[tuple[int, float]],
    batch_size: int,
) -> dict[str, float]:
    """Estimate the squared norm of the true mean gradient (signal), the total variance of the graph gradients (noise), and their ratio (noise scale).

    The noise scale is the batch size where the noise and the signal of the mean gradient are equal.
    The estimates are unbiased, from the squared norms of the batch gradients and of the
    micro-batch gradients with their sizes (McCandlish et al., 2018), averaged over the
    micro-batches smaller than the batch, and nan without any. A negative signal means
    that the signal is too small to measure. Also return the largest micro-batch gradient norm.
    """
    batch_grad_norms = [norms["grad_norm"] for norms in grad_norms]
    batch_square = sum(norm**2 for norm in batch_grad_norms) / len(batch_grad_norms)
    small = [(size, norm**2) for size, norm in micro_grad_norms if size < batch_size]
    signals = [
        (batch_size * batch_square - size * square) / (batch_size - size)
        for size, square in small
    ]
    noises = [
        (square - batch_square) / (1 / size - 1 / batch_size) for size, square in small
    ]
    signal = np.mean(signals) if small else math.nan
    noise = np.mean(noises) if small else math.nan
    return {
        "micro_grad_norm_max": max(norm for _, norm in micro_grad_norms),
        "grad_signal": signal,
        "grad_noise": noise,
        "noise_scale": noise / signal,
    }


def format_task_metrics(metrics: dict[str, list[dict[str, float]]]) -> str:
    """One line with the mean metrics of each task."""
    return "  ".join(
        f"{task}: {format_metrics(mean_metrics(task_metrics))}"
        for task, task_metrics in metrics.items()
    )


def stage2_config(config: dict[str, object]) -> dict[str, object]:
    """The config of stage 2: the config with [stage2.nodes], [stage2.optimizer] and [stage2.train] in place of the settings of the same names in [data.nodes], [optimizer] and [train]."""
    stage2 = config["stage2"]
    return config | {
        "data": config["data"] | {"nodes": config["data"]["nodes"] | stage2["nodes"]},
        "optimizer": config["optimizer"] | stage2["optimizer"],
        "train": config["train"] | stage2["train"],
    }


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizers: list[torch.optim.Optimizer],
    schedulers: list[torch.optim.lr_scheduler.LRScheduler],
    step: int,
    stage: int,
) -> None:
    """Save the states of the model, the optimizers and the schedulers with the `step` and the `stage` index at `path`, on the main process.

    The checkpoint is written to a temporary file first and then moved into place, so that
    a crash during the save leaves the previous checkpoint.
    """
    if distributed.is_main():
        checkpoint = {
            "model": model.state_dict(),
            "optimizers": [optimizer.state_dict() for optimizer in optimizers],
            "schedulers": [scheduler.state_dict() for scheduler in schedulers],
            "step": step,
            "stage": stage,
        }
        torch.save(checkpoint, path.with_suffix(".tmp"))
        path.with_suffix(".tmp").replace(path)


def train_stage(
    model: nn.Module,
    config: dict[str, object],
    validation_sets: dict[str, list],
    run_dir: Path,
    device: torch.device,
    first_step: int,
    seed: int,
    stage: int,
    checkpoint: dict[str, object] | None = None,
) -> int:
    """Train the model on the prior of the `config` for its [train] num_steps, with fresh optimizers and schedules from its [optimizer] settings (see build_optimizers).

    The steps count on from `first_step`, so the logs and records of successive stages
    follow each other. With a `checkpoint` of this stage (see save_checkpoint), the
    optimizers and the schedulers take its states and the training continues from its step.
    The prior workers are seeded with `seed` (see prior_graphs). Every eval_interval steps,
    the model is evaluated on the validation sets, shared over the processes, the processes
    are put back in sync (see distributed.sync_parameters) and the model is saved. Every
    checkpoint_interval steps, and at the end of the stage, a checkpoint is saved. The train
    metrics and micro-batch gradient norms are gathered over the processes. Every
    log_interval steps, the mean train metrics, gradient, update, weight and timing
    statistics are logged and appended to train.jsonl. Return the last step.
    """
    data_config, optimizer_config, train_config = (
        config["data"],
        config["optimizer"],
        config["train"],
    )
    model.node_encoder.checkpoint_blocks = train_config["checkpoint_encoder"]
    optimizers = build_optimizers(model, optimizer_config)
    schedulers = [
        build_scheduler(
            optimizer, train_config["num_steps"], optimizer_config["warmup_share"]
        )
        for optimizer in optimizers
    ]
    start_step = first_step
    if checkpoint is not None:
        for optimizer, state in zip(optimizers, checkpoint["optimizers"], strict=True):
            optimizer.load_state_dict(state)
        for scheduler, state in zip(schedulers, checkpoint["schedulers"], strict=True):
            scheduler.load_state_dict(state)
        start_step = checkpoint["step"]
    last_step = first_step + train_config["num_steps"]
    world_size, rank = distributed.world_size(), distributed.rank()
    train_graphs = prior_graphs(
        NodeGenerator.from_config(data_config),
        data_config,
        train_config["num_workers"],
        seed,
        start_step,
        last_step,
        train_config["batch_size"] // world_size
        + (rank < train_config["batch_size"] % world_size),
        train_config["micro_batch_gib"],
    )
    checkpoint_path = run_dir / "checkpoint.pt"
    records_path = run_dir / "eval.jsonl"
    interval_metrics = defaultdict(list)
    interval_grad_norms, interval_micro_grad_norms, interval_updates = [], [], []
    interval_seconds, interval_generation_seconds = 0.0, 0.0
    torch.cuda.reset_peak_memory_stats()

    step = start_step
    for step in range(start_step + 1, last_step + 1):
        lr = schedulers[0].get_last_lr()[0]
        start = time.perf_counter()
        metrics, grad_norms, micro_grad_norms, updates, generation_seconds = train_step(
            model,
            optimizers,
            train_graphs,
            train_config["batch_size"],
            train_config["micro_batch_gib"],
            optimizer_config["max_grad_norm"],
            device,
            step % METRICS_INTERVAL == 0 or step % train_config["log_interval"] == 0,
        )
        metrics = distributed.gather_lists(metrics)
        micro_grad_norms = distributed.gather(micro_grad_norms)
        for scheduler in schedulers:
            scheduler.step()
        seconds = time.perf_counter() - start
        logger.info(
            f"step {step}  {format_task_metrics(metrics)}  lr {lr:.2e}  "
            f"seconds {seconds:.2f}  prior_seconds {generation_seconds:.2f}"
        )
        for task, task_metrics in metrics.items():
            interval_metrics[task] += task_metrics
        interval_grad_norms.append(grad_norms)
        interval_micro_grad_norms += micro_grad_norms
        interval_updates.append(updates)
        interval_seconds += seconds
        interval_generation_seconds += generation_seconds
        if step % train_config["log_interval"] == 0:
            summary = {
                "step": step,
                "train": {
                    task: mean_metrics(task_metrics)
                    for task, task_metrics in interval_metrics.items()
                },
                "gradients": summarize_gradients(
                    interval_grad_norms, optimizer_config["max_grad_norm"]
                ),
                "gradient noise": gradient_noise(
                    interval_grad_norms,
                    interval_micro_grad_norms,
                    train_config["batch_size"],
                ),
                "updates": mean_metrics(interval_updates),
                "weights": spectral_norms(hidden_weights(model)),
                "timing": {
                    "seconds_per_step": interval_seconds / train_config["log_interval"],
                    "prior_seconds_per_step": interval_generation_seconds
                    / train_config["log_interval"],
                    "gpu_gib_max": torch.cuda.max_memory_allocated() / 2**30,
                },
            }
            logger.info(f"steps {step - train_config['log_interval'] + 1}-{step}")
            for task, task_metrics in summary["train"].items():
                logger.info(f"  train {task}: {format_metrics(task_metrics)}")
            for name in ("gradients", "gradient noise", "updates", "weights", "timing"):
                logger.info(f"  {name}: {format_metrics(summary[name])}")
            if distributed.is_main():
                with open(run_dir / "train.jsonl", "a") as file:
                    file.write(json.dumps(summary) + "\n")
            interval_metrics = defaultdict(list)
            interval_grad_norms, interval_micro_grad_norms, interval_updates = (
                [],
                [],
                [],
            )
            interval_seconds, interval_generation_seconds = 0.0, 0.0
            torch.cuda.reset_peak_memory_stats()
        if step % train_config["eval_interval"] == 0:
            start = time.perf_counter()
            for name, graphs in validation_sets.items():
                records = evaluate(model, distributed.shard(graphs), device)
                log_gathered(name, "graph_fm", step, records, records_path)
            drift = distributed.sync_parameters(model)
            logger.info(
                f"  eval_seconds {time.perf_counter() - start:.0f}  parameter_drift {drift:.1e}"
            )
            if distributed.is_main():
                torch.save(model.state_dict(), run_dir / "graph_fm_latest.pt")
        if step % train_config["checkpoint_interval"] == 0:
            save_checkpoint(checkpoint_path, model, optimizers, schedulers, step, stage)
    save_checkpoint(checkpoint_path, model, optimizers, schedulers, step, stage)
    return step


def log_gathered(
    name: str, model_name: str, step: int, records: list[dict[str, object]], path: Path
) -> None:
    """Gather the `records` of all processes and log them on the main process (see log_evaluation)."""
    records = distributed.gather(records)
    if distributed.is_main():
        log_evaluation(name, model_name, step, records, path)


def load_real_validation_sets() -> dict[str, list]:
    """The validation sets of real graphs: PyG and GraphLand graphs, and PyG link tasks with uniform and with hard negatives."""
    return {
        "pyg": load_pyg_graphs(VALIDATION_DATASETS, train_share=0.5, num_splits=1)
        + load_pyg_graphs(VALIDATION_SPLIT_DATASETS, num_splits=1),
        "graphland": load_graphland_graphs(VALIDATION_GRAPHLAND_DATASETS),
        "pyg links": load_link_graphs(VALIDATION_LINK_DATASETS, num_splits=1),
        "pyg links, hard negatives": load_link_graphs(
            VALIDATION_LINK_DATASETS, num_splits=1, hard_share=1.0
        ),
    }


if __name__ == "__main__":
    faulthandler.register(signal.SIGUSR1, all_threads=True)
    torch.set_float32_matmul_precision("high")
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("base.toml"),
        help="TOML config file, as a name in `configs` or an absolute path. Default: base.toml.",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Run directory to continue from its checkpoint.pt, with its config.toml and its records.",
    )
    args = parser.parse_args()

    device = distributed.init()
    if args.resume is None:
        config_path = CONFIGS_DIR / args.config
        run_dir = RUNS_DIR / f"{config_path.stem}_{datetime.now():%Y%m%d_%H%M%S}"
        checkpoint = None
    else:
        run_dir = args.resume
        config_path = run_dir / "config.toml"
        checkpoint = torch.load(run_dir / "checkpoint.pt", map_location=device)
    with open(config_path, "rb") as f:
        config = tomllib.load(f)
    data_config = config["data"]
    handlers = [logging.StreamHandler(sys.stdout)]
    if distributed.is_main():
        if checkpoint is None:
            run_dir.mkdir(parents=True)
            shutil.copy(config_path, run_dir / "config.toml")
        handlers.append(logging.FileHandler(run_dir / "train.log"))
    logging.basicConfig(
        level=logging.INFO if distributed.is_main() else logging.WARNING,
        format="%(message)s",
        handlers=handlers,
    )
    sys.excepthook = lambda *info: logger.critical("crashed", exc_info=info)
    validation_sets = {
        "prior": load_prior_graphs(data_config, config_path.stem)
    } | distributed.main_first(load_real_validation_sets)
    for name, graphs in validation_sets.items() if checkpoint is None else ():
        baselines = distributed.gather_lists(
            baseline_records(distributed.shard(graphs))
        )
        if distributed.is_main():
            for model_name, records in baselines.items():
                logger.info(f"baseline {model_name}")
                log_evaluation(name, model_name, 0, records, run_dir / "eval.jsonl")

    seed = config["train"]["seed"]
    torch.manual_seed(seed)
    model = GraphFM(
        max_classes=data_config["nodes"]["max_classes"], **config["model"]
    ).to(device)
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model"])
        seed += checkpoint["step"]
        logger.info(f"resumed from step {checkpoint['step']}")
    distributed.sync_parameters(model)
    torch.cuda.manual_seed(seed * distributed.world_size() + distributed.rank())
    step = 0
    stages = (("stage1", config), ("stage2", stage2_config(config)))
    for stage, (name, stage_config) in enumerate(stages):
        if checkpoint is not None and stage < checkpoint["stage"]:
            step += stage_config["train"]["num_steps"]
            continue
        logger.info(name)
        step = train_stage(
            model,
            stage_config,
            validation_sets,
            run_dir,
            device,
            step,
            stage_config["train"]["seed"],
            stage,
            checkpoint
            if checkpoint is not None and stage == checkpoint["stage"]
            else None,
        )
        if distributed.is_main():
            torch.save(model.state_dict(), run_dir / f"graph_fm_{name}.pt")
        benchmark(
            model,
            device,
            run_dir / "benchmark.jsonl",
            step,
            num_estimators=config.get("inference", {}).get("num_estimators", 1),
        )
    distributed.destroy()
