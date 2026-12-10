"""Training curricula shared by the published entry points."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .models import SelfDynamics
from .models.geometry import angular_velocity


def contact_weighted_smooth_l1(
    prediction: torch.Tensor,
    target: torch.Tensor,
    contact_target: torch.Tensor,
    *,
    beta: float,
    epsilon: float = 1.0e-8,
) -> torch.Tensor:
    """Smooth-L1 averaged over features and normalized by contact mass."""
    if prediction.shape != target.shape:
        raise ValueError("prediction and target must have identical shapes")
    if prediction.ndim < 2:
        raise ValueError("prediction must include batch and feature dimensions")
    weights = contact_target.reshape(-1).to(device=prediction.device, dtype=torch.float32)
    if prediction.shape[0] != weights.shape[0]:
        raise ValueError("contact_target must contain one value per batch item")
    per_scene = F.smooth_l1_loss(
        prediction.float(), target.float(), reduction="none", beta=float(beta)
    ).reshape(prediction.shape[0], -1).mean(dim=1)
    return (per_scene * weights).sum() / weights.sum().clamp_min(float(epsilon))


def generated_history_probability(
    step: int,
    *,
    start_step: int = 4_000,
    ramp_steps: int = 6_000,
    start_probability: float = 0.10,
    final_probability: float = 0.40,
) -> float:
    """Paper schedule for replacing GT pair histories with self rollouts."""
    if step < start_step:
        return 0.0
    if ramp_steps <= 0:
        return float(final_probability)
    progress = min(max((step - start_step) / ramp_steps, 0.0), 1.0)
    return float(start_probability + progress * (final_probability - start_probability))


def generated_history_prefix_limit(
    step: int,
    *,
    start_step: int = 4_000,
    curriculum_steps: int = 8_000,
    max_prefix_steps: int = 6,
) -> int:
    """Grow the allowed frozen-self rollout prefix used by the original run."""
    if step <= start_step or max_prefix_steps <= 0:
        return 0
    if max_prefix_steps == 1 or curriculum_steps <= 0:
        return int(max_prefix_steps)
    progress = min(max((step - start_step) / curriculum_steps, 0.0), 1.0)
    return min(1 + int(progress * max_prefix_steps), int(max_prefix_steps))


def ground_truth_gate_weight(
    step: int, *, teacher_steps: int = 2_000, transition_steps: int = 4_000,
) -> float:
    """Weight of the GT gate used to modulate pair corrections during training."""
    if step <= teacher_steps:
        return 1.0
    if transition_steps <= 0:
        return 0.0
    return max(1.0 - (step - teacher_steps) / transition_steps, 0.0)


@torch.no_grad()
def generate_self_history(
    self_model: SelfDynamics,
    history: torch.Tensor,
    omega: torch.Tensor,
    physical: torch.Tensor,
    dt: torch.Tensor,
    *,
    force: torch.Tensor | None = None,
    drag_point: torch.Tensor | None = None,
    probability: float,
    max_prefix_steps: int = 8,
    inference_steps: int = 4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Replace a sampled subset of GT histories with frozen-self rollouts.

    One prefix length is shared by the microbatch, while replacement is sampled
    independently per scene. At least two GT bootstrap states are retained.
    Gradients never enter the self model or the generated history.
    """
    if history.ndim != 5:
        raise ValueError("history must have shape (B, N, H, P, 3)")
    batch, objects, frames, points, coordinates = history.shape
    maximum = min(int(max_prefix_steps), max(frames - 2, 0))
    selected = torch.rand(batch, device=history.device) < float(probability)
    if maximum == 0 or probability <= 0.0 or not bool(selected.any()):
        return history, omega, selected, 0

    prefix = int(torch.randint(1, maximum + 1, (), device=history.device).item())
    generated = history.detach().clone()
    # Prefixes longer than one step begin earlier than the original current
    # frame. Initialize omega at that boundary from its two GT bootstrap poses.
    first_generated_frame = frames - prefix
    flat_source = history[:, :, first_generated_frame - 2].reshape(
        batch * objects, points, coordinates
    )
    flat_target = history[:, :, first_generated_frame - 1].reshape(
        batch * objects, points, coordinates
    )
    flat_dt = dt[:, None].expand(-1, objects).reshape(-1)
    initial_omega = angular_velocity(flat_source, flat_target, flat_dt).reshape(
        batch, objects, 3
    )
    scene_mask = selected[:, None, None, None]
    omega_mask = selected[:, None, None]
    generated_omega = torch.where(omega_mask, initial_omega, omega.detach())

    for frame in range(frames - prefix, frames):
        known = generated[:, :, :frame]
        padding = known[:, :, :1].expand(-1, -1, frames - frame, -1, -1)
        window = torch.cat((padding, known), dim=2)
        flat_window = window.reshape(batch * objects, frames, points, coordinates)
        flat_omega = generated_omega.reshape(batch * objects, 3)
        flat_physical = physical.reshape(batch * objects, -1)
        flat_dt = dt[:, None].expand(-1, objects).reshape(-1)
        conditions = {}
        if force is not None:
            conditions["force"] = force.reshape(batch * objects, *force.shape[2:])
        if drag_point is not None:
            conditions["drag_point"] = drag_point.reshape(
                batch * objects, *drag_point.shape[2:]
            )
        predicted, predicted_omega = self_model.sample_next(
            flat_window, flat_omega, flat_physical, flat_dt,
            steps=inference_steps, **conditions,
        )
        predicted = predicted.reshape(batch, objects, points, coordinates)
        predicted_omega = predicted_omega.reshape(batch, objects, 3)
        generated[:, :, frame] = torch.where(scene_mask, predicted, history[:, :, frame])
        generated_omega = torch.where(omega_mask, predicted_omega, generated_omega)
    return generated, generated_omega, selected, prefix
