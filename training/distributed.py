import os
from collections import defaultdict
from collections.abc import Callable
from datetime import timedelta

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.utils import parameters_to_vector


def init() -> torch.device:
    """Join the process group of a torchrun launch and return the device of this process.

    Each process takes the GPU of its local rank, modulo the number of GPUs, as its current
    device, and binds the process group to it. With more processes than GPUs, several
    processes share each GPU, which runs their kernels side by side under the CUDA
    Multi-Process Service (set NCCL_MULTI_RANK_GPU_ENABLE=1 for NCCL to accept that), and
    each process may reserve its share of the GPU memory, less a margin for the CUDA
    contexts, so that its allocator frees its cached blocks instead of starving the others.
    Without torchrun, there is one process on the GPU, or on the CPU without one. The timeout
    covers the data that the main process downloads or makes while the other processes wait.
    """
    if "RANK" not in os.environ:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(
        "cuda", int(os.environ["LOCAL_RANK"]) % torch.cuda.device_count()
    )
    torch.cuda.set_device(device)
    ranks_per_device = int(os.environ["WORLD_SIZE"]) // torch.cuda.device_count()
    if ranks_per_device > 1:
        torch.cuda.set_per_process_memory_fraction(0.95 / ranks_per_device)
    dist.init_process_group("nccl", timeout=timedelta(minutes=30), device_id=device)
    return device


def fork_rng():
    """A context that restores the random state of the CPU, and of the current GPU if there is one, on exit.

    torch.random.fork_rng alone would initialize and fork every GPU of the machine.
    """
    devices = [torch.cuda.current_device()] if torch.cuda.is_available() else []
    return torch.random.fork_rng(devices=devices)


def destroy() -> None:
    """Leave the process group, if there is one."""
    if dist.is_initialized():
        dist.destroy_process_group()


def rank() -> int:
    """The rank of this process, 0 without a process group."""
    return dist.get_rank() if dist.is_initialized() else 0


def world_size() -> int:
    """The number of processes, 1 without a process group."""
    return dist.get_world_size() if dist.is_initialized() else 1


def is_main() -> bool:
    """Whether this is the process of rank 0, which logs, writes and saves."""
    return rank() == 0


def shard(items: list, offset: int = 0) -> list:
    """The items of this process: every world_size-th item, starting at its rank minus `offset`.

    Lists sharded one after another with a running `offset`, the number of items before
    them, spread over the processes as one list would, even when each has fewer items than
    processes.
    """
    return items[(rank() - offset) % world_size() :: world_size()]


def all_gather(value: object) -> list[object]:
    """The `value` of each process, in rank order."""
    if not dist.is_initialized():
        return [value]
    values = [None] * world_size()
    dist.all_gather_object(values, value)
    return values


def gather(items: list) -> list:
    """The items of all processes, those of rank 0 first (see shard)."""
    return [item for rank_items in all_gather(items) for item in rank_items]


def gather_lists(lists: dict[str, list]) -> dict[str, list]:
    """The lists of all processes, joined by key, those of rank 0 first. The keys of the processes can differ."""
    gathered = defaultdict(list)
    for rank_lists in all_gather(lists):
        for key, items in rank_lists.items():
            gathered[key] += items
    return gathered


def main_first(load: Callable[[], object]) -> object:
    """Call `load` on the main process first and then on the others, so that only one process downloads or makes the files that all of them read."""
    if is_main():
        result = load()
    if dist.is_initialized():
        dist.barrier()
    if not is_main():
        result = load()
    return result


def max_over_processes(value: float) -> float:
    """The largest `value` over all processes."""
    if not dist.is_initialized():
        return value
    tensor = torch.tensor(value, device=torch.cuda.current_device())
    dist.all_reduce(tensor, op=dist.ReduceOp.MAX)
    return tensor.item()


def all_reduce_gradients(model: nn.Module) -> None:
    """Replace the gradient of each parameter by its sum over all processes. A parameter without a gradient counts as zero."""
    if not dist.is_initialized():
        return
    parameters = list(model.parameters())
    flat = torch.cat(
        [
            torch.zeros_like(p).flatten() if p.grad is None else p.grad.flatten()
            for p in parameters
        ]
    )
    dist.all_reduce(flat)
    sizes = [p.numel() for p in parameters]
    for p, gradient in zip(parameters, flat.split(sizes), strict=True):
        p.grad = gradient.view_as(p)


@torch.no_grad()
def sync_parameters(model: nn.Module) -> float:
    """Set the parameters of all processes to those of the main process.

    Return the largest difference before, over all parameters and processes: 0 when the
    processes were in sync, as they should be after identical optimizer steps.
    """
    if not dist.is_initialized():
        return 0.0
    parameters = list(model.parameters())
    vector = parameters_to_vector(parameters)
    reference = vector.clone()
    dist.broadcast(reference, src=0)
    drift = (vector - reference).abs().max()
    dist.all_reduce(drift, op=dist.ReduceOp.MAX)
    sizes = [p.numel() for p in parameters]
    for p, value in zip(parameters, reference.split(sizes), strict=True):
        p.copy_(value.view_as(p))
    return drift.item()
