"""Losses used to train the self-dynamics model."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .models.geometry import (
    kabsch_transform,
    rigid_angular_velocity,
    rotvec_to_rotation_matrix,
)


def sample_flow_time(
    batch_size: int,
    device: torch.device,
    *,
    mean: float = 0.0,
    std: float = 1.0,
    minimum: float = 1e-3,
    maximum: float = 1.0 - 1e-3,
    timesteps: int = 1000,
) -> torch.Tensor:
    """Sample the logit-normal flow level used by the self model."""
    normal = torch.randn(batch_size, device=device)
    sigma = torch.sigmoid(normal * float(std) + float(mean)).clamp(minimum, maximum)
    return (sigma * (timesteps - 1)).round() / (timesteps - 1)


def flow_matching_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    noisy: torch.Tensor,
    noise: torch.Tensor,
    flow_time: torch.Tensor,
) -> torch.Tensor:
    predicted_flow = (noisy.float() - prediction.float()) / flow_time[:, None, None]
    return F.mse_loss(predicted_flow, noise.float() - target.float())


def acceleration_residual_loss(
    model: torch.nn.Module,
    target: torch.Tensor,
    dt: torch.Tensor,
    *,
    beta: float,
) -> torch.Tensor:
    raw_prediction = model.last_anchor_raw_delta
    anchor = model.last_anchor_position
    if raw_prediction is None or anchor is None:
        raise RuntimeError("model forward did not expose anchor residuals")
    scale = dt.float().pow(model.anchor_residual_dt_power).view(-1, 1, 1, 1)
    raw_target = (target[:, None].float() - anchor.detach().float()) / scale
    return F.smooth_l1_loss(raw_prediction.float(), raw_target, beta=float(beta))


def centroid_acceleration_loss(
    model: torch.nn.Module,
    target: torch.Tensor,
    previous: torch.Tensor,
    floor: torch.Tensor,
    dt: torch.Tensor,
    *,
    beta: float,
    contact_margin: float,
    contact_weight: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    raw_prediction = model.last_anchor_raw_delta
    anchor = model.last_anchor_position
    if raw_prediction is None or anchor is None:
        raise RuntimeError("model forward did not expose anchor residuals")
    scale = dt.float().pow(model.anchor_residual_dt_power).view(-1, 1, 1, 1)
    raw_target = (target[:, None].float() - anchor.detach().float()) / scale
    prediction_com = raw_prediction.float().mean(dim=2)
    target_com = raw_target.mean(dim=2)
    per_sample = F.smooth_l1_loss(
        prediction_com, target_com, beta=float(beta), reduction="none"
    ).mean(dim=(1, 2))
    floor = floor.float().reshape(-1)
    previous_gap = previous.float()[..., 2].amin(dim=1) - floor
    target_gap = target.float()[..., 2].amin(dim=1) - floor
    crossing = (previous_gap > contact_margin) & (target_gap <= contact_margin)
    weights = 1.0 + (float(contact_weight) - 1.0) * crossing.float()
    loss = (weights * per_sample).sum() / weights.sum().clamp_min(1.0)
    return loss, crossing.float().mean()


def angular_geodesic_loss(
    previous: torch.Tensor,
    prediction: torch.Tensor,
    target: torch.Tensor,
    dt: torch.Tensor,
) -> torch.Tensor:
    error = (
        rigid_angular_velocity(previous, prediction, 1.0).float()
        - rigid_angular_velocity(previous, target, 1.0).float()
    ) / dt.float().unsqueeze(-1)
    return error.square().mean()


def omega_offset_consistency_loss(
    previous: torch.Tensor,
    prediction: torch.Tensor,
    predicted_omega: torch.Tensor,
    dt: torch.Tensor,
    *,
    radius_eps: float,
) -> torch.Tensor:
    previous = previous.float()
    prediction = prediction.float()
    previous_centered = previous - previous.mean(dim=1, keepdim=True)
    prediction_centered = prediction - prediction.mean(dim=1, keepdim=True)
    rotation = rotvec_to_rotation_matrix(predicted_omega.detach().float() * dt[:, None])
    rotated = previous_centered @ rotation
    radius = previous_centered.square().sum(-1).mean(-1).sqrt().clamp_min(radius_eps)
    residual = (prediction_centered - rotated) / (radius * dt).view(-1, 1, 1)
    return residual.square().mean()


def kabsch_shape_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    *,
    radius_eps: float,
) -> torch.Tensor:
    prediction = prediction.float()
    target = target.float()
    predicted_centered = prediction - prediction.mean(dim=1, keepdim=True)
    target_centered = target - target.mean(dim=1, keepdim=True)
    rotation, _ = kabsch_transform(predicted_centered, target_centered)
    aligned = predicted_centered @ rotation
    radius = target_centered.square().sum(-1).mean(-1).sqrt().clamp_min(radius_eps)
    return (((aligned - target_centered) / radius[:, None, None]).square().sum(-1)).mean()


def floor_penetration_loss(
    prediction: torch.Tensor, floor: torch.Tensor, *, axis: int = 2
) -> torch.Tensor:
    return torch.relu(floor.float().view(-1, 1) - prediction.float()[..., axis]).square().mean()
