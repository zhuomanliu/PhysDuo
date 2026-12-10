"""Measure per-stride gradients of shared Pair features without changing updates."""

from __future__ import annotations

import torch
import torch.distributed as dist


def shared_gradient(parameters: list[torch.nn.Parameter]) -> torch.Tensor:
    if not parameters:
        raise ValueError("at least one shared parameter is required")
    return torch.cat([
        parameter.grad.detach().float().flatten().clone()
        if parameter.grad is not None else torch.zeros_like(parameter, dtype=torch.float32).flatten()
        for parameter in parameters
    ])


def stride_gradient_metrics(
    snapshots: list[torch.Tensor],
    combined: torch.Tensor,
    strides: tuple[int, ...],
    *,
    world_size: int = 1,
    process_group: dist.ProcessGroup | None = None,
) -> dict[str, float | None]:
    """Recover globally averaged, pre-clipping per-stride contributions.

    The first N-1 snapshots are local cumulative gradients in a DDP no_sync
    block; combined is the DDP-synchronized gradient after the last backward.
    """
    if len(snapshots) != len(strides) - 1 or len(strides) < 2:
        raise ValueError("require one cumulative snapshot per no_sync microbatch")
    if world_size < 1 or (world_size > 1 and not dist.is_initialized()):
        raise ValueError("distributed group must be initialized for world_size > 1")
    previous = torch.zeros_like(combined)
    gradients = []
    for snapshot in snapshots:
        if snapshot.shape != combined.shape:
            raise ValueError("snapshots must have the same shape as combined")
        gradient = snapshot - previous
        previous = snapshot
        if world_size > 1:
            dist.all_reduce(gradient, op=dist.ReduceOp.SUM, group=process_group)
            gradient /= world_size
        gradients.append(gradient)
    gradients.append(combined - sum(gradients))
    norms = [torch.linalg.vector_norm(gradient).item() for gradient in gradients]
    metrics: dict[str, float | None] = {
        f"grad/stride{stride}/norm": norm
        for stride, norm in zip(strides, norms)
    }
    for first_index, first_stride in enumerate(strides):
        for second_index in range(first_index + 1, len(strides)):
            second_stride = strides[second_index]
            denominator = norms[first_index] * norms[second_index]
            metrics[f"grad/cosine_{first_stride}_{second_stride}"] = (
                float(torch.dot(gradients[first_index], gradients[second_index]).item() / denominator)
                if denominator > 1e-12 else None
            )
    return metrics
