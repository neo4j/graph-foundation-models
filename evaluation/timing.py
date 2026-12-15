"""Timing of the forward pass of a GraphFM by module group, with forward hooks."""

import time
from collections import defaultdict
from functools import partial

import torch
import torch.nn as nn

from neo4j_gfm.graph_fm import FeatureBlock, GraphFM, NeighborAttentionBlock, NodeBlock


ENCODER_GROUPS = {
    FeatureBlock: "encoder_feature",
    NodeBlock: "encoder_node",
    NeighborAttentionBlock: "encoder_cls_neighbor",
}
TOTAL = "forward"


def module_groups(model: GraphFM) -> list[tuple[str, nn.Module]]:
    """The timed modules of the model, each with the name of its group: the whole model as TOTAL, the cell embedding, the encoder blocks by type, the neighbor blocks, the in-context blocks, the pair encoder and the head."""
    groups = [(TOTAL, model), ("cell_embedding", model.cell_embedding)]
    groups += [
        (ENCODER_GROUPS[type(block)], block) for block in model.node_encoder.blocks
    ]
    groups += [("neighbor_attention", block) for block in model.neighbor_blocks]
    groups += [("icl_attention", block) for block in model.in_context_learner.blocks]
    groups += [
        ("pair_encoder", model.pair_encoder),
        ("head", model.in_context_learner.head),
    ]
    return groups


class ForwardTimer:
    """The seconds of each module group (see module_groups) over the forward passes of the model since the last reset.

    On a CUDA device, the times come from CUDA events that forward hooks record, read
    after a synchronization, so they count the GPU work and not the kernel launches. On
    the CPU, they come from the wall clock. A forward pass of the model that calls itself
    again, on one graph without the graph dimension, counts once.
    """

    def __init__(self, model: GraphFM):
        self.cuda = next(model.parameters()).is_cuda
        self.pending = defaultdict(list)
        self.spans = []
        self.handles = []
        for name, module in module_groups(model):
            self.handles.append(
                module.register_forward_pre_hook(partial(self._start, name))
            )
            self.handles.append(module.register_forward_hook(partial(self._end, name)))

    def _now(self) -> torch.cuda.Event | float:
        """A CUDA event recorded now, or the wall clock time on the CPU."""
        if not self.cuda:
            return time.perf_counter()
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        return event

    def _start(self, name: str, module: nn.Module, args: tuple) -> None:
        self.pending[name].append(self._now())

    def _end(self, name: str, module: nn.Module, args: tuple, output: object) -> None:
        start = self.pending[name].pop()
        if name == TOTAL and self.pending[name]:
            return
        self.spans.append((name, start, self._now()))

    def reset(self) -> None:
        """Forget the recorded spans."""
        self.spans.clear()

    def seconds(self) -> dict[str, float]:
        """The seconds of each group since the last reset, and as "other" the seconds of TOTAL that no other group covers, such as the feature IDs and the target embedding."""
        if self.cuda:
            torch.cuda.synchronize()
        seconds = defaultdict(float)
        for name, start, end in self.spans:
            seconds[name] += (
                start.elapsed_time(end) / 1000 if self.cuda else end - start
            )
        seconds["other"] = 2 * seconds[TOTAL] - sum(seconds.values())
        return dict(seconds)

    def remove(self) -> None:
        """Remove the hooks from the model."""
        for handle in self.handles:
            handle.remove()
