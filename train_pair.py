#!/usr/bin/env python3
"""Train the PhysDuo pair-contact stage with a frozen self model."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from datetime import datetime, timedelta
import json
import math
import os
from pathlib import Path
import time

import torch
import torch.distributed as dist
import torch.nn.functional as functional
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
from torch.utils.checkpoint import checkpoint

from physduo.config import build_pair, build_self, load_config, load_weights
from physduo.contact import contact_mask
from physduo.regeneration import GEOMETRY_KEYS
from physduo.contact_physics import contact_physics_loss, material_pose, predicted_precontact_witness, solid_depths, transport
from physduo.data import StrideCycleBatchSampler, TrajectoryDataset
from physduo.gradient_diagnostics import shared_gradient, stride_gradient_metrics
from physduo.models.geometry import angular_velocity
from physduo.rollout import rollout
from physduo.training import (
    contact_weighted_smooth_l1,
    generate_self_history,
    generated_history_prefix_limit,
    generated_history_probability,
    ground_truth_gate_weight,
)


def _format_duration(seconds: float) -> str:
    seconds = max(int(seconds), 0)
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours}h{minutes:02d}m"
    if minutes:
        return f"{minutes}m{seconds:02d}s"
    return f"{seconds}s"


def _distributed_context(device_argument: str) -> tuple[torch.device, int, int, bool]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    distributed = world_size > 1
    if distributed:
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", timeout=timedelta(hours=2))
        return torch.device("cuda", local_rank), dist.get_rank(), world_size, True
    return torch.device(device_argument), 0, 1, False


def _reduce_metrics(values: dict[str, torch.Tensor], world_size: int) -> dict[str, float]:
    keys = tuple(values)
    packed = torch.stack([values[key].detach().float() for key in keys])
    if world_size > 1:
        dist.all_reduce(packed, op=dist.ReduceOp.SUM)
        packed /= world_size
    return {key: float(value.item()) for key, value in zip(keys, packed)}


def _scene_list(data_cfg: dict, kind: str, data_root: str, override: str | None) -> str | None:
    if override is not None:
        return override
    return data_cfg.get(f"{kind}_splits", {}).get(Path(data_root).name)


def _dataset(
    data_root: str,
    scene_list: str | None,
    test_scene_list: str | None,
    split: str,
    cfg: dict,
    self_cfg: dict,
) -> TrajectoryDataset:
    data_cfg = cfg["data"]
    training_cfg = cfg["training"]
    contact_cfg = training_cfg["contact_target"]
    return TrajectoryDataset(
        data_root,
        "pair",
        split=split,
        scene_list=scene_list,
        test_scene_list=test_scene_list,
        points=cfg["model"]["points"],
        history=self_cfg["model"]["history"],
        strides=tuple(data_cfg["strides"]),
        raw_dt=data_cfg["raw_dt"],
        world_scale=data_cfg["world_scale"],
        seed=cfg["seed"],
        reference_dt=self_cfg["model"]["reference_dt"],
        point_sampling=data_cfg.get("point_sampling", "random"),
        point_seed=data_cfg.get("point_seed", 0),
        collision_sampling=(
            tuple(training_cfg["collision_sampling"]) if split == "train" else None
        ),
        collision_bias_probability=training_cfg.get("collision_bias_probability", 0.75),
        impact_radius=training_cfg["impact_radius"],
        contact_proximity_scale=contact_cfg["proximity_scale"],
        contact_power=contact_cfg["power"],
        contact_neighbor_weight=contact_cfg["neighbor_weight"],
        contact_target_mode=contact_cfg.get("mode", "legacy"),
        contact_event_max_gap=contact_cfg.get("event_max_gap", 0.02),
        contact_window_enter_gap_m=contact_cfg.get("window_enter_gap_m", 0.02),
        contact_window_exit_gap_m=contact_cfg.get("window_exit_gap_m", 0.03),
        precontact_lead_raw_frames=(tuple(training_cfg["precontact_lead_raw_frames"])
                                    if split == "train" and training_cfg.get("precontact_lead_raw_frames") else None),
        rollout_steps=int(training_cfg.get("closed_loop", {}).get("steps", 1)),
        selection_rollout_steps=data_cfg.get("selection_rollout_steps"),
        contact_geometry=training_cfg.get("closed_loop", {}).get("physics"),
    )


def _differentiable_self_step(
    self_model: torch.nn.Module, history: torch.Tensor, omega: torch.Tensor,
    physical: torch.Tensor, dt: torch.Tensor, force: torch.Tensor,
    drag_point: torch.Tensor, inference_steps: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch, objects, frames, points, coordinates = history.shape
    flat_history = history.reshape(batch * objects, frames, points, coordinates)
    flat_omega = omega.reshape(batch * objects, 3)
    flat_physical = physical.reshape(batch * objects, -1)
    flat_dt = dt[:, None].expand(-1, objects).reshape(-1)
    flat_force = force.reshape(batch * objects, *force.shape[2:])
    flat_drag = drag_point.reshape(batch * objects, *drag_point.shape[2:])
    state = torch.randn_like(flat_history[:, -1])
    predicted_omega = flat_omega
    sigmas = torch.linspace(1.0, 0.0, inference_steps + 1, device=history.device)
    for index in range(inference_steps):
        sigma, next_sigma = sigmas[index], sigmas[index + 1]
        def self_forward(source: torch.Tensor, noise: torch.Tensor, rotation: torch.Tensor,
                         sigma_value: torch.Tensor = sigma):
            return self_model(
                source, rotation, flat_physical, flat_dt,
                sigma_value.expand(batch * objects), noise, flat_force, flat_drag,
            )
        prediction, predicted_omega = checkpoint(
            self_forward, flat_history, state, predicted_omega, use_reentrant=False,
        )
        state = prediction + (next_sigma / sigma) * (state - prediction)
    return (state.reshape(batch, objects, points, coordinates),
            predicted_omega.reshape(batch, objects, 3))


@torch.no_grad()
def _generated_pair_history(self_model: torch.nn.Module, pair_model: torch.nn.Module,
                            history: torch.Tensor, omega: torch.Tensor, tensor: dict,
                            probability: float, max_prefix_steps: int, inference_steps: int,
                            enter_scale: float, exit_scale: float, window_mode: str = "proximity_window") -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    batch, objects, frames, points, dimensions = history.shape
    maximum = min(max_prefix_steps, frames - 2)
    selected = torch.rand(batch, device=history.device) < probability
    if maximum <= 0 or not bool(selected.any()):
        return history, omega, selected, 0
    prefix = int(torch.randint(1, maximum + 1, (), device=history.device).item())
    boundary = frames - prefix
    source = history[:, :, boundary - 2]
    target = history[:, :, boundary - 1]
    initial_omega = angular_velocity(source.reshape(batch * objects, points, dimensions),
                                     target.reshape(batch * objects, points, dimensions),
                                     tensor["dt"][:, None].expand(-1, objects).reshape(-1)).reshape(batch, objects, 3)
    known = history[:, :, :boundary]
    padded = torch.cat((known[:, :, :1].expand(-1, -1, prefix, -1, -1), known), dim=2)
    trajectory, final_omega = rollout(
        self_model, pair_model, padded, initial_omega, tensor["physical"], tensor["mass"],
        tensor["dt"], prefix, hard_gate=True, sampling_steps=inference_steps,
        broad_phase_mode=window_mode, broad_phase_scale=enter_scale,
        contact_enter_scale=0.05, contact_exit_scale=exit_scale,
        force=tensor["force"], drag_point=tensor["drag_point"],
        contact_geometry=({k: tensor[k] for k in GEOMETRY_KEYS}
                          if window_mode == "regenerate" else None),
    )
    generated = torch.cat((known, trajectory[:, :, 1:]), dim=2)
    return (torch.where(selected[:, None, None, None, None], generated, history),
            torch.where(selected[:, None, None], final_omega, omega), selected, prefix)


def _window_mask(start: torch.Tensor, free: torch.Tensor, dt: torch.Tensor,
                 entered: torch.Tensor, enter_scale: float, exit_scale: float,
                 window_mode: str = "proximity_window", geometry: dict | None = None) -> torch.Tensor:
    active, _ = contact_mask(
        start.detach(), free.detach(), dt, entered, window_mode,
        broad_scale=enter_scale, exit_scale=exit_scale, geometry=geometry,
    )
    return active


def _penetration_weight(config: dict, step: int) -> float:
    start = int(config.get("penetration_start_step", 0))
    ramp = int(config.get("penetration_ramp_steps", 0))
    final = float(config["penetration_weight"])
    if ramp < 0 or final < 0:
        raise ValueError("penetration ramp and weight must be nonnegative")
    return final * min(max((step - start) / max(ramp, 1), 0.0), 1.0) if ramp else (final if step >= start else 0.0)


def _geometry_gate_target(free: torch.Tensor, target: torch.Tensor,
                          tensor: dict[str, torch.Tensor], world_scale: float,
                          tolerance_m: float, *, return_clear: bool = False,
                          clear_tolerance_m: float | None = None):
    with torch.no_grad(), torch.autocast(device_type=free.device.type, enabled=False):
        free_depth = solid_depths(free.float(), tensor)
        target_depth = solid_depths(target.float(), tensor)
        valid = tensor["geometry_sample_mask"]
        excess = (free_depth - target_depth) * valid
        recovery = (excess.amax(dim=(1, 2)) > tolerance_m * world_scale).float()
        if return_clear:
            return recovery, free_depth.amax((1, 2)) <= (
                tolerance_m if clear_tolerance_m is None else clear_tolerance_m) * world_scale
        return recovery


def _relative_recovery_loss(free: torch.Tensor, prediction: torch.Tensor, target: torch.Tensor,
                            tensor: dict[str, torch.Tensor], candidate: torch.Tensor,
                            config: dict, world_scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    tolerance = float(config["penetration_tolerance_m"])
    scale = float(config["penetration_scale_m"])
    mode = config.get("relative_recovery_mode", "fixed_gain")
    if (not all(math.isfinite(value) for value in (tolerance, scale, world_scale))
            or min(scale, world_scale) <= 0 or tolerance < 0):
        raise ValueError("invalid relative recovery scales")
    if mode == "fixed_gain":
        gain = float(config["relative_recovery_gain_m"])
        if not math.isfinite(gain) or gain <= 0:
            raise ValueError("relative recovery gain must be positive and finite")
    elif mode == "exponential_depth":
        tau = float(config["relative_recovery_tau_seconds"])
        if not math.isfinite(tau) or tau <= 0:
            raise ValueError("relative recovery tau must be positive and finite")
    else:
        raise ValueError(f"unknown relative recovery mode: {mode}")
    with torch.autocast(device_type=prediction.device.type, enabled=False):
        with torch.no_grad():
            free_depth = solid_depths(free.float(), tensor).amax((1, 2)) / world_scale
            gt_depth = solid_depths(target.float(), tensor).amax((1, 2)) / world_scale
            budget = gt_depth + tolerance
            eligible = candidate.bool() & (free_depth > budget)
            if mode == "exponential_depth":
                dt = tensor["dt"].detach().to(free_depth).reshape(-1)
                if (dt.numel() not in (1, free_depth.numel())
                        or not torch.isfinite(dt).all() or (dt <= 0).any()):
                    raise ValueError("relative recovery dt must be positive, finite and batch-aligned")
                # A constant recovery time scale gives a larger reduction for
                # deeper overlap and longer steps, without demanding instant exit.
                remaining = torch.exp(-dt / tau)
                desired = budget + remaining * (free_depth - budget).clamp_min(0)
            else:
                desired = torch.maximum(free_depth - gain, budget)
        after_depth = solid_depths(prediction.float(), tensor).amax((1, 2)) / world_scale
        if mode == "exponential_depth" or config.get("relative_recovery_protect_clear", False):
            # Protect free states inside the GT budget from newly introduced overlap.
            eligible = eligible | (candidate.bool() & (after_depth.detach() > budget))
        excess = (after_depth - desired).clamp_min(0) / scale
        return (excess.square() * eligible.float()).sum() / eligible.sum().clamp_min(1), eligible.float().mean()


def _quiet_window_loss(prediction: torch.Tensor, free: torch.Tensor,
                       predicted_omega: torch.Tensor, free_omega: torch.Tensor,
                       contact_window: torch.Tensor, correction_event: torch.Tensor,
                       candidate: torch.Tensor, scale: torch.Tensor, dt: torch.Tensor,
                       beta: float, *, exempt: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    weights = (contact_window * (1 - correction_event) * candidate.float()).float()
    if exempt is not None:
        weights = weights * (1 - exempt.float())
    position_error = functional.smooth_l1_loss(
        (prediction.float() - free.float()) / scale[:, :, None, None],
        torch.zeros_like(prediction.float()), reduction="none", beta=beta,
    ).flatten(1).mean(1)
    omega_error = functional.smooth_l1_loss(
        (predicted_omega.float() - free_omega.float()) * dt[:, None, None],
        torch.zeros_like(predicted_omega.float()), reduction="none", beta=beta,
    ).flatten(1).mean(1)
    return ((position_error + omega_error) * weights).mean(), weights.mean()


def _precontact_guard(tensor: dict, interval: int, candidate: torch.Tensor,
                      start_clear: torch.Tensor, free_clear: torch.Tensor, cfg: dict) -> torch.Tensor:
    independent = cfg.get("mode") == "predicted_directional"
    valid = tensor["independent_gt_separated" if independent else "approach_separated_valid"][:, interval].bool()
    if cfg.get("strides") is not None:
        valid = valid & torch.isin(
            tensor["frame_interval"], torch.as_tensor(cfg["strides"], device=valid.device),
        )
    if independent:
        return valid & start_clear & free_clear & candidate.bool()
    approaching = tensor["approach_normal_target_m_s"][:, interval] < -float(cfg["min_speed_m_s"])
    distant = tensor["approach_witness_gap_m"][:, interval] >= float(cfg["min_gt_gap_m"])
    return valid & approaching & distant & start_clear & free_clear & candidate.bool()


def _precontact_guard_loss(prediction: torch.Tensor, free: torch.Tensor,
                           omega: torch.Tensor, free_omega: torch.Tensor,
                           auxiliary: dict, mask: torch.Tensor, scale: torch.Tensor,
                           dt: torch.Tensor, cfg: dict) -> dict[str, torch.Tensor]:
    probability = auxiliary["gate_probability"].float().clamp(1e-6, 1 - 1e-6)
    count = mask.sum().clamp_min(1)
    gate = (-torch.log1p(-probability) * mask).sum() / count
    point_delta = ((prediction.float() - free.float()) / scale[:, :, None, None]).square().mean((1, 2, 3))
    omega_delta = ((omega.float() - free_omega.float()) * dt[:, None, None]).square().mean((1, 2))
    quiet = ((point_delta + omega_delta) * mask).sum() / count
    raw_velocity = (auxiliary["delta_velocity"].float() * dt[:, None, None] / scale[:, :, None]).square().mean((1, 2))
    raw_omega = (auxiliary["delta_omega"].float() * dt[:, None, None]).square().mean((1, 2))
    impulse = ((raw_velocity + raw_omega) * mask).sum() / count
    return {
        "precontact_gate": gate, "precontact_quiet": quiet, "precontact_impulse": impulse,
        "precontact_fraction": mask.float().mean(),
        "precontact_gate_open_fraction": ((probability > 0.5) & mask).float().sum() / count,
        "precontact_loss": (float(cfg["gate_weight"]) * gate
                            + float(cfg["quiet_weight"]) * quiet
                            + float(cfg["impulse_weight"]) * impulse),
    }



def _phase_balanced_suppression(start, prediction, free, omega, free_omega,
                                auxiliary, tensor, interval, mask, scale,
                                gate_target, cfg, world_scale):
    """Strong precontact suppression only where no contact/recovery is requested.

    The supplied mask requires GT interval separation and predicted start/free
    clearance. The shared inference sweep, corrected depth, and positive gate
    targets veto suppression. Ambiguous states retain the existing objectives.
    """
    from physduo.models.geometry import predicted_contact_risk
    with torch.no_grad():
        risk = predicted_contact_risk(start, free,
            float(cfg.get("safe_sweep_margin_m", .01)) * world_scale)
        depth = solid_depths(prediction.float(), tensor).amax((1, 2)) / world_scale
        safe = mask & ~risk & (depth <= float(cfg["max_depth_m"])) & (gate_target <= 0)
        if "contact_present" in tensor:
            safe = safe & ~tensor["contact_present"][:, interval].bool()
    result = _precontact_guard_loss(prediction, free, omega, free_omega,
                                   auxiliary, safe, scale, tensor["dt"].float(), cfg)
    return {"precontact_balanced_loss": result["precontact_loss"],
            "precontact_balanced_safe_fraction": safe.float().mean(),
            "precontact_balanced_veto_fraction": (mask & ~safe).float().mean(),
            "precontact_balanced_gate": result["precontact_gate"],
            "precontact_balanced_quiet": result["precontact_quiet"],
            "precontact_balanced_impulse": result["precontact_impulse"]}


def _precontact_directional_loss(start: torch.Tensor, prediction: torch.Tensor,
                                 free: torch.Tensor, tensor: dict[str, torch.Tensor],
                                 interval: int, mask: torch.Tensor, cfg: dict,
                                 world_scale: float) -> dict[str, torch.Tensor]:
    if min(float(cfg["speed_scale_m_s"]), float(cfg["beta"]), world_scale) <= 0 or float(cfg["margin_m_s"]) < 0:
        raise ValueError("invalid precontact directional loss scales")
    with torch.autocast(device_type=prediction.device.type, enabled=False):
        original_mask = mask
        if cfg.get("exempt_corrected_penetration", False):
            with torch.no_grad():
                corrected_depth = solid_depths(prediction.float(), tensor).amax((1, 2)) / world_scale
                mask = mask & (corrected_depth <= float(cfg["max_depth_m"]))
                if "contact_present" in tensor:
                    mask = mask & ~tensor["contact_present"][:, interval].bool()
        recovery_exempt = original_mask & ~mask
        independent = cfg.get("mode") == "predicted_directional"
        if independent:
            material, normal, witness_valid = predicted_precontact_witness(
                start, tensor, mask, world_scale=world_scale, band_m=float(cfg["witness_band_m"]),
                min_gap_m=float(cfg["min_predicted_gap_m"]),
            )
            mask = mask & witness_valid
            with torch.no_grad():
                gt_start = tensor["history"][:, :, -1] if interval == 0 else tensor["future_targets"][:, interval - 1]
                gt_end = tensor["future_targets"][:, interval]
                gt_begin = transport(material, *material_pose(gt_start.float(), tensor)).squeeze(2)
                gt_finish = transport(material, *material_pose(gt_end.float(), tensor)).squeeze(2)
                velocity = (gt_finish - gt_begin) / (tensor["dt"].float()[:, None, None] * world_scale)
                target_speed = ((velocity[:, 1] - velocity[:, 0]) * normal).sum(-1)
                mask = mask & (target_speed < -float(cfg["min_speed_m_s"]))
        else:
            material = tensor["approach_material_points"][:, interval, :, None].float()
            normal = tensor["approach_normals"][:, interval].float()
            target_speed = tensor["approach_normal_target_m_s"][:, interval].float()
        start_transform, start_center = material_pose(start.float(), tensor)
        begin = transport(material, start_transform, start_center).squeeze(2)
        speeds = []
        for state in (free, prediction):
            transform, center = material_pose(state.float(), tensor)
            end = transport(material, transform, center).squeeze(2)
            velocity = (end - begin) / (tensor["dt"].float()[:, None, None] * world_scale)
            speeds.append(((velocity[:, 1] - velocity[:, 0]) * normal).sum(-1))
        free_speed, predicted_speed = speeds
        target_limit = (torch.full_like(target_speed, float(cfg["margin_m_s"]))
                        if cfg.get("outward_only", False)
                        else target_speed + float(cfg["margin_m_s"]))
        limit = torch.maximum(free_speed.detach(), target_limit)
        relative_safe = torch.zeros_like(mask)
        if cfg.get("safe_free_relative", False):
            # Tighten only certified separated, clear, approaching states which
            # the shared predicted sweep also considers safe. Keep the existing
            # outward-only objective for uncertain/contact-risk states.
            from physduo.models.geometry import predicted_contact_risk
            relative_safe = mask & ~predicted_contact_risk(
                start, free, float(cfg.get("safe_sweep_margin_m", .01)) * world_scale)
            limit = torch.where(relative_safe,
                                free_speed.detach() + float(cfg["margin_m_s"]), limit)
        excess = (predicted_speed - limit).clamp_min(0) / float(cfg["speed_scale_m_s"])
        error = functional.smooth_l1_loss(
            excess, torch.zeros_like(excess), reduction="none", beta=float(cfg["beta"]),
        )
        count = mask.sum().clamp_min(1)
        return {
            "precontact_directional": (error * mask).sum() / count,
            "precontact_safe_relative_fraction": relative_safe.float().mean(),
            "precontact_safe_braking_fraction": ((predicted_speed > free_speed.detach() + float(cfg["margin_m_s"])) & relative_safe).float().sum() / relative_safe.sum().clamp_min(1),
            "precontact_fraction": mask.float().mean(),
            "precontact_eligible_before_exemption": original_mask.float().mean(),
            "precontact_recovery_exempt_fraction": recovery_exempt.float().mean(),
            "precontact_witness_valid_fraction": (witness_valid.float().mean() if independent
                                                   else original_mask.float().mean()),
            "precontact_outward_fraction": ((excess > 0) & mask).float().sum() / count,
        }


def _contact_response_losses(auxiliary, free, free_omega, target, target_omega,
                             mass, timestep, scale, correction_target, loss_cfg):
    """Linear and angular contact-response losses, Eqs. (14)–(15)."""
    dt = timestep.float()[:, None, None]
    target_velocity = (target.float() - free.float()).mean(2) / dt
    mass = mass.float().unsqueeze(-1).clamp_min(1.0e-8)
    shared_velocity = (mass * target_velocity).sum(1, keepdim=True) / mass.sum(
        1, keepdim=True
    )
    target_velocity = target_velocity - shared_velocity
    pair_scale = scale.mean(1).reshape(-1, 1, 1)
    beta = float(loss_cfg["smooth_l1_beta"])
    epsilon = float(loss_cfg.get("contact_epsilon", 1.0e-8))
    velocity_loss = contact_weighted_smooth_l1(
        auxiliary["delta_velocity"].float() * dt / pair_scale,
        target_velocity * dt / pair_scale,
        correction_target,
        beta=beta,
        epsilon=epsilon,
    )
    omega_loss = contact_weighted_smooth_l1(
        auxiliary["delta_omega"].float() * dt,
        (target_omega.float() - free_omega.float()) * dt,
        correction_target,
        beta=beta,
        epsilon=epsilon,
    )
    return velocity_loss, omega_loss


def _multistep_closed_loss(model: torch.nn.Module, self_model: torch.nn.Module,
                           tensor: dict[str, torch.Tensor], cfg: dict, step: int,
                           pair_history: torch.Tensor, first_free: torch.Tensor, prediction: torch.Tensor,
                           predicted_omega: torch.Tensor, window_mask: torch.Tensor,
                           recovery: torch.Tensor | None, expose_hard_gate: bool = False) -> tuple[torch.Tensor, dict]:
    training = cfg["training"]
    closed = training["closed_loop"]
    physics = closed.get("physics")
    geometry_window = training.get("contact_target", {}).get("mode") in {"geometry_window", "decoupled_window"}
    decoupled = training.get("contact_target", {}).get("mode") == "decoupled_window"
    targets = tensor["future_targets"]
    contacts = tensor["future_contact_targets"]
    corrections = tensor["future_correction_targets"]
    guard_cfg = training.get("precontact_guard")
    gate_mode = training.get("hard_gate_exposure", {}).get("mode")
    horizon = int(closed["steps"])
    if targets.shape[1] != horizon or contacts.shape[1] != horizon or corrections.shape[1] != horizon:
        raise ValueError("multi-step BPTT requires horizon-aligned targets and gate/correction labels")
    if not torch.allclose(targets[:, 0], tensor["target"]):
        raise ValueError("multi-step first target is misaligned")
    if physics is not None and tensor["contact_present"].shape[1] != horizon:
        raise ValueError("multi-step BPTT requires horizon-aligned geometry intervals")
    loss_cfg = training["loss"]
    next_losses = []
    position_losses = []
    gate_losses = []
    radial_losses = []
    physics_losses = []
    recovery_losses = []
    metrics = {}
    if physics is not None:
        present = tensor["contact_present"].bool()
        indices = torch.arange(horizon, device=present.device)[None]
        first = torch.where(present, indices, horizon).amin(1)
        last = torch.where(present, indices, -1).amax(1)
        metrics["horizon_contact_fraction"] = present.any(1).float().mean()
        metrics["horizon_pre_contact_post_fraction"] = ((first > 0) & (first < horizon) & (last < horizon - 1)).float().mean()
    metrics["horizon_seconds"] = tensor["dt"].float().mean() * horizon
    current_history = torch.cat((pair_history[:, :, 1:], prediction[:, :, None]), dim=2)
    current_omega = predicted_omega
    candidate = window_mask
    if physics is not None:
        first_physics = contact_physics_loss(
            pair_history[:, :, -1], prediction, targets[:, 0], tensor, 0, physics,
            float(cfg["data"]["world_scale"]), recovery=recovery if geometry_window else None,
        )
        physics_losses.append(first_physics)
        metrics.update({f"first_{name}": value for name, value in first_physics.items()})
        if float(physics.get("relative_recovery_weight", 0)) > 0:
            recovery_loss, active = _relative_recovery_loss(
                first_free, prediction, targets[:, 0], tensor, window_mask, physics,
                float(cfg["data"]["world_scale"]),
            )
            recovery_losses.append(recovery_loss)
            metrics["first_relative_recovery"] = recovery_loss
            metrics["first_relative_recovery_fraction"] = active
    for interval in range(1, horizon):
        if closed.get("detach_between_steps", False):
            current_history = current_history.detach()
            current_omega = current_omega.detach()
        current_state = current_history[:, :, -1]
        free, free_omega = _differentiable_self_step(
            self_model, current_history, current_omega, tensor["physical"], tensor["dt"],
            tensor["force"], tensor["drag_point"], int(closed.get("inference_steps", 4)),
        )
        candidate = _window_mask(
            current_state, free, tensor["dt"], candidate.float(),
            float(closed.get("enter_scale", 0.25)), float(closed.get("exit_scale", 0.35)),
            window_mode=closed.get("window_mode", "proximity_window"), geometry=tensor,
        )
        target = targets[:, interval]
        gate_target = contacts[:, interval]
        current_recovery = None
        current_free_clear = None
        current_start_clear = None
        contact = None
        if geometry_window:
            current_recovery, current_free_clear = _geometry_gate_target(
                free, target, tensor, float(cfg["data"]["world_scale"]),
                float(physics["penetration_tolerance_m"]), return_clear=True,
                clear_tolerance_m=guard_cfg["max_depth_m"] if guard_cfg else None,
            )
            if physics.get("recovery_from_start", False):
                start_recovery, current_start_clear = _geometry_gate_target(
                    current_state, targets[:, interval - 1], tensor,
                    float(cfg["data"]["world_scale"]), float(physics["penetration_tolerance_m"]),
                    return_clear=True, clear_tolerance_m=guard_cfg["max_depth_m"] if guard_cfg else None,
                )
                current_recovery = torch.maximum(current_recovery, start_recovery)
            contact = tensor["contact_normal_valid"][:, interval].float()
            if physics.get("quiet_exempt_contact_recovery", False):
                contact = torch.maximum(contact, tensor["contact_present"][:, interval].float())
            gate_target = torch.maximum(gate_target, torch.maximum(contact, current_recovery))
        precontact_mask = (_precontact_guard(tensor, interval, candidate,
                                            current_start_clear, current_free_clear, guard_cfg) if guard_cfg else None)
        if precontact_mask is not None and guard_cfg.get("mode", "suppress") == "suppress":
            gate_target = gate_target.masked_fill(precontact_mask, 0.0)
        correction_target = (corrections[:, interval].masked_fill(precontact_mask, 0.0)
                             if precontact_mask is not None and guard_cfg.get("mode", "suppress") == "suppress"
                             else corrections[:, interval])
        if closed.get("window_mode") == "regenerate" and training["contact_target"].get("mode") != "geometry_window":
            gate_target = candidate.float()
            correction_target = correction_target * candidate.float()
        next_prediction, next_omega, _, auxiliary = model(
            current_history[:, :, -2], current_state, free, free_omega,
            tensor["physical"], tensor["mass"], tensor["dt"],
            hard_gate=expose_hard_gate if guard_cfg or gate_mode else False,
            broad_phase_mask=candidate, return_aux=True,
            active_only=closed.get("window_mode") == "regenerate" and training["contact_target"].get("mode") != "geometry_window",
            **({"straight_through_gate": True} if gate_mode == "hard_all_steps" else {}),
        )
        if "predicted_contact_risk" in auxiliary:
            metrics[f"step{interval + 1}_phase_contact_fraction"] = auxiliary["predicted_contact_risk"].float().mean()
            metrics[f"step{interval + 1}_phase_threshold"] = auxiliary["effective_gate_threshold"].mean()
        scale = torch.linalg.vector_norm(target.float().amax(2) - target.float().amin(2), dim=-1).clamp_min(1e-6)
        position = ((next_prediction.float() - target.float()).square().sum((2, 3))
                    / (next_prediction.shape[2] * scale.square())).mean()
        probability = auxiliary["gate_probability"].float().clamp(1e-6, 1 - 1e-6)
        gate_loss = -(
            float(loss_cfg["gate_positive_weight"]) * gate_target * probability.log()
            + float(loss_cfg["gate_negative_weight"]) * (1 - gate_target) * (1 - probability).log()
        ).mean()
        direction = torch.nn.functional.normalize((target[:, 1].mean(1) - target[:, 0].mean(1)).float(), dim=-1)
        radial_prediction = ((next_prediction - current_state).float().mean(2)[:, 1]
                             - (next_prediction - current_state).float().mean(2)[:, 0]).mul(direction).sum(-1) / tensor["dt"].float()
        radial_target = ((target - targets[:, interval - 1]).float().mean(2)[:, 1]
                         - (target - targets[:, interval - 1]).float().mean(2)[:, 0]).mul(direction).sum(-1) / tensor["dt"].float()
        radial = (radial_prediction - radial_target).abs().mean()
        position_losses.append(position)
        gate_losses.append(gate_loss)
        radial_losses.append(radial)
        metrics[f"step{interval + 1}_position"] = position
        interval_loss = (float(closed.get("position_weight", 1.0)) * position
                         + float(closed.get("gate_weight", 0.2)) * gate_loss
                         + float(closed.get("radial_weight", 0.02)) * radial)
        if closed.get("supervise_contact_responses", False):
            target_omega = angular_velocity(
                targets[:, interval - 1].flatten(0, 1), target.flatten(0, 1),
                tensor["dt"].repeat_interleave(target.shape[1]),
            ).reshape_as(free_omega)
            velocity, omega = _contact_response_losses(
                auxiliary, free, free_omega, target, target_omega,
                tensor["mass"], tensor["dt"], scale, gate_target, loss_cfg,
            )
            interval_loss = (interval_loss + float(loss_cfg["delta_velocity"]) * velocity
                             + float(loss_cfg["delta_angular_velocity"]) * omega)
        if precontact_mask is not None:
            if guard_cfg.get("mode", "suppress") in {"directional", "predicted_directional"}:
                guard_metrics = _precontact_directional_loss(
                    current_state, next_prediction, free, tensor, interval, precontact_mask,
                    guard_cfg, float(cfg["data"]["world_scale"]),
                )
                interval_loss = interval_loss + float(guard_cfg["weight"]) * guard_metrics["precontact_directional"]
                if guard_cfg.get("phase_balanced", False):
                    combined = _phase_balanced_suppression(
                        current_state, next_prediction, free, next_omega, free_omega,
                        auxiliary, tensor, interval, precontact_mask, scale,
                        gate_target, guard_cfg, float(cfg["data"]["world_scale"]))
                    interval_loss = interval_loss + combined["precontact_balanced_loss"]
                    guard_metrics.update(combined)
            else:
                guard_metrics = _precontact_guard_loss(next_prediction, free, next_omega, free_omega,
                                                      auxiliary, precontact_mask, scale, tensor["dt"].float(), guard_cfg)
                interval_loss = interval_loss + guard_metrics["precontact_loss"]
            metrics.update({f"step{interval + 1}_{key}": value for key, value in guard_metrics.items()})
        if decoupled:
            quiet, quiet_fraction = _quiet_window_loss(
                next_prediction, free, next_omega, free_omega,
                gate_target, correction_target, candidate, scale, tensor["dt"].float(),
                float(loss_cfg["smooth_l1_beta"]),
                exempt=(torch.maximum(current_recovery, contact)
                        if physics.get("quiet_exempt_contact_recovery", False) else None),
            )
            interval_loss = interval_loss + float(loss_cfg["quiet_window_weight"]) * quiet
            metrics[f"quiet_step{interval + 1}"] = quiet
            metrics[f"quiet_fraction_step{interval + 1}"] = quiet_fraction
        if physics is not None:
            physics_loss = contact_physics_loss(
                current_state, next_prediction, target, tensor, interval, physics,
                float(cfg["data"]["world_scale"]), recovery=current_recovery if geometry_window else None,
            )
            physics_losses.append(physics_loss)
            metrics.update({f"step{interval + 1}_{name}": value for name, value in physics_loss.items()})
            if interval == 1:
                metrics.update({f"second_{name}": value for name, value in physics_loss.items()})
            if float(physics.get("relative_recovery_weight", 0)) > 0:
                recovery_loss, active = _relative_recovery_loss(
                    free, next_prediction, target, tensor, candidate, physics,
                    float(cfg["data"]["world_scale"]),
                )
                recovery_losses.append(recovery_loss)
                metrics[f"step{interval + 1}_relative_recovery"] = recovery_loss
                metrics[f"step{interval + 1}_relative_recovery_fraction"] = active
        metrics[f"step{interval + 1}_candidate_missed"] = (gate_target.bool() & ~candidate.bool()).float().mean()
        next_losses.append(interval_loss)
        current_history = torch.cat((current_history[:, :, 1:], next_prediction[:, :, None]), dim=2)
        current_omega = next_omega
    closed_loss = torch.stack(next_losses).mean()
    metrics["closed_position"] = torch.stack(position_losses).mean()
    metrics["closed_gate"] = torch.stack(gate_losses).mean()
    metrics["closed_radial"] = torch.stack(radial_losses).mean()
    if physics_losses:
        closed_loss = closed_loss + (2.0 / horizon) * sum(
            _penetration_weight(physics, step) * value["penetration"]
            + float(physics["normal_velocity_weight"]) * value["normal_velocity"]
            + float(physics.get("approach_velocity_weight", 0)) * value.get("approach_velocity", 0)
            for value in physics_losses
        )
        metrics["penetration_weight"] = prediction.new_tensor(_penetration_weight(physics, step))
    if recovery_losses:
        recovery_loss = torch.stack(recovery_losses).mean()
        closed_loss = closed_loss + float(physics["relative_recovery_weight"]) * recovery_loss
        metrics["relative_recovery"] = recovery_loss
        metrics["relative_recovery_fraction"] = torch.stack([
            metrics["first_relative_recovery_fraction"],
            *(metrics[f"step{interval}_relative_recovery_fraction"] for interval in range(2, horizon + 1)),
        ]).mean()
    metrics["closed_loss"] = closed_loss
    return closed_loss, metrics


_four_step_closed_loss = _multistep_closed_loss


def _pair_objective(
    model: torch.nn.Module,
    self_model: torch.nn.Module,
    tensor: dict[str, torch.Tensor],
    cfg: dict,
    *,
    step: int,
    use_generated_history: bool,
    use_gate_curriculum: bool,
) -> dict[str, torch.Tensor]:
    training_cfg = cfg["training"]
    history_cfg = training_cfg.get("generated_history", {})
    history_probability = (
        generated_history_probability(
            step,
            start_step=history_cfg.get("start_step", 4_000),
            ramp_steps=history_cfg.get("ramp_steps", 6_000),
            start_probability=history_cfg.get("start_probability", 0.10),
            final_probability=history_cfg.get("final_probability", 0.40),
        )
        if use_generated_history
        else 0.0
    )
    prefix_limit = (
        generated_history_prefix_limit(
            step,
            start_step=history_cfg.get("start_step", 4_000),
            curriculum_steps=history_cfg.get("prefix_curriculum_steps", 8_000),
            max_prefix_steps=history_cfg.get("max_prefix_steps", 6),
        )
        if use_generated_history
        else 0
    )
    history_mode = history_cfg.get("mode", "pair" if training_cfg.get("precontact_guard", {}).get("pair_prefix", False) else "self")
    if history_mode not in {"self", "pair"}:
        raise ValueError("generated_history.mode must be self or pair")
    # A no-grad Pair prefix must not populate autocast's parameter cache with
    # detached casts reused by the gradient-bearing Pair forwards below.
    history_device = tensor["history"].device.type
    history_autocast = torch.is_autocast_enabled() if history_device == "cuda" else torch.is_autocast_cpu_enabled()
    history_dtype = torch.get_autocast_gpu_dtype() if history_device == "cuda" else torch.get_autocast_cpu_dtype()
    with torch.autocast(device_type=history_device, enabled=history_autocast,
                        dtype=history_dtype, cache_enabled=False):
        if history_mode == "pair" and use_generated_history:
            pair_history, pair_omega, generated_mask, generated_prefix = _generated_pair_history(
                self_model, model.module if isinstance(model, DistributedDataParallel) else model,
                tensor["history"], tensor["omega"], tensor, history_probability, prefix_limit,
                int(history_cfg.get("inference_steps", 4)),
                float(training_cfg["closed_loop"].get("enter_scale", 0.25)),
                float(training_cfg["closed_loop"].get("exit_scale", 0.35)),
                window_mode=training_cfg["closed_loop"].get("window_mode", "proximity_window"),
            )
        else:
            pair_history, pair_omega, generated_mask, generated_prefix = generate_self_history(
                self_model, tensor["history"], tensor["omega"], tensor["physical"], tensor["dt"],
                force=tensor["force"], drag_point=tensor["drag_point"],
                probability=history_probability, max_prefix_steps=prefix_limit,
                inference_steps=history_cfg.get("inference_steps", 4),
            )
    with torch.no_grad():
        free, free_omega = [], []
        for object_index in range(2):
            position, omega = self_model.sample_next(
                pair_history[:, object_index],
                pair_omega[:, object_index],
                tensor["physical"][:, object_index],
                tensor["dt"],
                steps=history_cfg.get("inference_steps", 4),
                force=tensor["force"][:, object_index],
                drag_point=tensor["drag_point"][:, object_index],
            )
            free.append(position)
            free_omega.append(omega)
        free = torch.stack(free, dim=1)
        free_omega = torch.stack(free_omega, dim=1)

    gate_cfg = training_cfg["gate_curriculum"]
    gate_teacher_weight = (
        ground_truth_gate_weight(
            step,
            teacher_steps=gate_cfg["teacher_steps"],
            transition_steps=gate_cfg["transition_steps"],
        )
        if use_gate_curriculum
        else 0.0
    )
    if "gate_teacher_weight" in training_cfg:
        gate_teacher_weight = float(training_cfg["gate_teacher_weight"])
    target_mode = training_cfg.get("contact_target", {}).get("mode")
    geometry_window = target_mode in {"geometry_window", "decoupled_window"}
    decoupled_window = target_mode == "decoupled_window"
    gate_target = tensor["contact_target"].float()
    correction_target = tensor.get("correction_target", gate_target).float()
    closed_cfg = training_cfg.get("closed_loop", {})
    guard_cfg = training_cfg.get("precontact_guard")
    if guard_cfg and (not geometry_window or not closed_cfg.get("physics", {}).get("recovery_from_start")):
        raise ValueError("precontact guard requires geometry recovery from free and start states")
    closed_steps = int(closed_cfg.get("steps", 1))
    if closed_steps in (2, 4, 8):
        gate_teacher_weight = 0.0
    window_mask = None
    if closed_steps in (2, 4, 8):
        enter_scale = float(closed_cfg.get("enter_scale", 0.25))
        exit_scale = float(closed_cfg.get("exit_scale", 0.35))
        start = pair_history[:, :, -1]
        start_gap = torch.cdist(start[:, 0].float(), start[:, 1].float()).amin((1, 2))
        start_scale = sum(
            (cloud - cloud.mean(1, keepdim=True)).square().sum(-1).mean(1).sqrt()
            for cloud in start.float().unbind(1)
        )
        initially_open = (start_gap <= enter_scale * start_scale).float()
        if closed_cfg.get("window_mode") == "adaptive_window":
            initially_open = torch.zeros_like(initially_open)
        window_mask = _window_mask(start, free, tensor["dt"], initially_open, enter_scale, exit_scale,
                                   window_mode=closed_cfg.get("window_mode", "proximity_window"), geometry=tensor)
    if geometry_window:
        if window_mask is None or "geometry_sample_mask" not in tensor:
            raise ValueError("geometry_window requires multi-step training with contact geometry")
        physics_cfg = closed_cfg["physics"]
        recovery, free_clear = _geometry_gate_target(
            free, tensor["target"], tensor, float(cfg["data"]["world_scale"]),
            float(physics_cfg["penetration_tolerance_m"]), return_clear=True,
            clear_tolerance_m=guard_cfg["max_depth_m"] if guard_cfg else None,
        )
        if physics_cfg.get("recovery_from_start", False):
            start_recovery, start_clear = _geometry_gate_target(
                pair_history[:, :, -1], tensor["history"][:, :, -1], tensor,
                float(cfg["data"]["world_scale"]), float(physics_cfg["penetration_tolerance_m"]),
                return_clear=True, clear_tolerance_m=guard_cfg["max_depth_m"] if guard_cfg else None,
            )
            recovery = torch.maximum(recovery, start_recovery)
        geometric_contact = tensor["contact_normal_valid"][:, 0].float()
        if physics_cfg.get("quiet_exempt_contact_recovery", False):
            geometric_contact = torch.maximum(geometric_contact, tensor["contact_present"][:, 0].float())
        gate_target = torch.maximum(gate_target, torch.maximum(geometric_contact, recovery))
        if not decoupled_window:
            correction_target = gate_target
    precontact_mask = (_precontact_guard(tensor, 0, window_mask, start_clear, free_clear, guard_cfg)
                       if guard_cfg else None)
    if precontact_mask is not None and guard_cfg.get("mode", "suppress") == "suppress":
        gate_target = gate_target.masked_fill(precontact_mask, 0.0)
        correction_target = correction_target.masked_fill(precontact_mask, 0.0)
    hard_gate_cfg = training_cfg.get("hard_gate_exposure", {})
    gate_mode = hard_gate_cfg.get("mode")
    if gate_mode not in (None, "hard_all_steps", "soft_all_steps"):
        raise ValueError(f"unknown hard gate exposure mode: {gate_mode}")
    hard_gate_probability = (
        min(
            max((step - int(hard_gate_cfg.get("start_step", 0)))
                / max(int(hard_gate_cfg.get("ramp_steps", 1)), 1), 0.0),
            1.0,
        ) * float(hard_gate_cfg.get("final_probability", 0.0))
        if use_gate_curriculum else 0.0
    )
    if gate_mode is not None:
        hard_gate_probability = float(gate_mode == "hard_all_steps")
    expose_hard_gate = bool(
        hard_gate_probability > 0.0
        and torch.rand((), device=gate_target.device).item() < hard_gate_probability
    )
    if closed_cfg.get("window_mode") == "regenerate" and target_mode != "geometry_window":
        gate_target = window_mask.float()
        correction_target = correction_target * window_mask.float()
    prediction, predicted_omega, gate, auxiliary = model(
        pair_history[:, :, -2],
        pair_history[:, :, -1],
        free,
        free_omega,
        tensor["physical"],
        tensor["mass"],
        tensor["dt"],
        hard_gate=expose_hard_gate,
        gate_target=gate_target,
        gate_teacher_weight=gate_teacher_weight,
        active_only=closed_cfg.get("window_mode") == "regenerate" and target_mode != "geometry_window",
        **({"broad_phase_mask": window_mask} if window_mask is not None else {}),
        **({"straight_through_gate": True} if gate_mode == "hard_all_steps" else {}),
        return_aux=True,
    )

    phase_metrics = {}
    if "predicted_contact_risk" in auxiliary:
        phase_metrics = {"phase_contact_fraction": auxiliary["predicted_contact_risk"].float().mean(),
                         "phase_threshold": auxiliary["effective_gate_threshold"].mean()}
    scale = torch.linalg.vector_norm(
        tensor["target"].float().amax(2) - tensor["target"].float().amin(2), dim=-1
    ).clamp_min(1.0e-6)
    position = (
        (prediction.float() - tensor["target"].float()).square().sum(dim=(2, 3))
        / (prediction.shape[2] * scale.square())
    ).mean()

    loss_cfg = training_cfg["loss"]
    gate_probability = auxiliary["gate_probability"].float()
    gate_safe = gate_probability.clamp(1.0e-6, 1.0 - 1.0e-6)
    gate_loss = -(
        float(loss_cfg["gate_positive_weight"]) * gate_target * gate_safe.log()
        + float(loss_cfg["gate_negative_weight"])
        * (1.0 - gate_target)
        * (1.0 - gate_safe).log()
    ).mean()

    beta = float(loss_cfg["smooth_l1_beta"])
    velocity_loss, omega_loss = _contact_response_losses(
        auxiliary, free, free_omega, tensor["target"], tensor["target_omega"],
        tensor["mass"], tensor["dt"], scale, correction_target, loss_cfg,
    )
    loss = (
        float(loss_cfg["position"]) * position
        + float(loss_cfg["gate"]) * gate_loss
        + float(loss_cfg["delta_velocity"]) * velocity_loss
        + float(loss_cfg["delta_angular_velocity"]) * omega_loss
    )
    guard_metrics = {}
    if precontact_mask is not None:
        if guard_cfg.get("mode", "suppress") in {"directional", "predicted_directional"}:
            guard_metrics = _precontact_directional_loss(
                pair_history[:, :, -1], prediction, free, tensor, 0, precontact_mask,
                guard_cfg, float(cfg["data"]["world_scale"]),
            )
            loss = loss + float(guard_cfg["weight"]) * guard_metrics["precontact_directional"]
            if guard_cfg.get("phase_balanced", False):
                combined = _phase_balanced_suppression(
                    pair_history[:, :, -1], prediction, free, predicted_omega, free_omega,
                    auxiliary, tensor, 0, precontact_mask, scale,
                    gate_target, guard_cfg, float(cfg["data"]["world_scale"]))
                loss = loss + combined["precontact_balanced_loss"]
                guard_metrics.update(combined)
        else:
            guard_metrics = _precontact_guard_loss(prediction, free, predicted_omega, free_omega,
                                                  auxiliary, precontact_mask, scale, tensor["dt"].float(), guard_cfg)
            loss = loss + guard_metrics["precontact_loss"]
    closed_metrics = {}
    if decoupled_window:
        quiet_loss, quiet_fraction = _quiet_window_loss(
            prediction, free, predicted_omega, free_omega,
            gate_target, correction_target, window_mask, scale,
            tensor["dt"].float(), beta,
            exempt=(torch.maximum(recovery, geometric_contact)
                    if physics_cfg.get("quiet_exempt_contact_recovery", False) else None),
        )
        loss = loss + float(loss_cfg["quiet_window_weight"]) * quiet_loss
        closed_metrics.update({"quiet_first": quiet_loss, "quiet_fraction_first": quiet_fraction})
    if closed_steps in (4, 8):
        closed_loss, four_step_metrics = _multistep_closed_loss(
            model, self_model, tensor, cfg, step, pair_history, free, prediction,
            predicted_omega, window_mask, recovery if geometry_window else None, expose_hard_gate,
        )
        loss = loss + closed_loss
        closed_metrics.update(four_step_metrics)
    if closed_steps == 2:
        if "next_target" not in tensor or "next_contact_target" not in tensor:
            raise ValueError("two-step training requires next targets")
        physics_cfg = closed_cfg.get("physics")
        first_physics = None
        if physics_cfg is not None:
            if "geometry_reference" not in tensor:
                raise ValueError("physics loss requires collision asset geometry")
            first_physics = contact_physics_loss(
                pair_history[:, :, -1], prediction, tensor["target"], tensor,
                0, physics_cfg, float(cfg["data"]["world_scale"]),
                recovery=recovery if geometry_window else None,
            )
        next_history = torch.cat((pair_history[:, :, 1:], prediction[:, :, None]), dim=2)
        if closed_cfg.get("detach_between_steps", False):
            next_history = next_history.detach()
            predicted_omega = predicted_omega.detach()
        current_state = next_history[:, :, -1]
        free_next, omega_next = _differentiable_self_step(
            self_model, next_history, predicted_omega, tensor["physical"],
            tensor["dt"], tensor["force"], tensor["drag_point"],
            int(closed_cfg.get("inference_steps", 4)),
        )
        next_mask = _window_mask(
            current_state, free_next, tensor["dt"], window_mask.float(), enter_scale, exit_scale,
            window_mode=closed_cfg.get("window_mode", "proximity_window"), geometry=tensor,
        )
        next_gate_target = tensor["next_contact_target"].float()
        if geometry_window:
            next_recovery = _geometry_gate_target(
                free_next, tensor["next_target"], tensor,
                float(cfg["data"]["world_scale"]),
                float(physics_cfg["penetration_tolerance_m"]),
            )
            if physics_cfg.get("recovery_from_start", False):
                next_recovery = torch.maximum(next_recovery, _geometry_gate_target(
                    current_state, tensor["target"], tensor,
                    float(cfg["data"]["world_scale"]), float(physics_cfg["penetration_tolerance_m"]),
                ))
            next_geometric_contact = tensor["contact_normal_valid"][:, 1].float()
            if physics_cfg.get("quiet_exempt_contact_recovery", False):
                next_geometric_contact = torch.maximum(
                    next_geometric_contact, tensor["contact_present"][:, 1].float(),
                )
            next_gate_target = torch.maximum(next_gate_target, torch.maximum(
                next_geometric_contact, next_recovery,
            ))
        next_prediction, next_predicted_omega, _, next_aux = model(
            pair_history[:, :, -1], current_state, free_next, omega_next,
            tensor["physical"], tensor["mass"], tensor["dt"],
            hard_gate=False, broad_phase_mask=next_mask, return_aux=True,
        )
        next_scale = torch.linalg.vector_norm(
            tensor["next_target"].float().amax(2) - tensor["next_target"].float().amin(2), dim=-1,
        ).clamp_min(1.0e-6)
        next_position = (
            (next_prediction.float() - tensor["next_target"].float()).square().sum((2, 3))
            / (next_prediction.shape[2] * next_scale.square())
        ).mean()
        next_probability = next_aux["gate_probability"].float().clamp(1e-6, 1 - 1e-6)
        next_gate_loss = -(
            float(loss_cfg["gate_positive_weight"]) * next_gate_target * next_probability.log()
            + float(loss_cfg["gate_negative_weight"]) * (1 - next_gate_target) * (1 - next_probability).log()
        ).mean()
        direction = tensor["next_target"][:, 1].mean(1) - tensor["next_target"][:, 0].mean(1)
        direction = torch.nn.functional.normalize(direction.float(), dim=-1)
        predicted_radial = (
            (next_prediction - current_state).float().mean(2)[:, 1]
            - (next_prediction - current_state).float().mean(2)[:, 0]
        ).mul(direction).sum(-1) / tensor["dt"].float()
        target_radial = (
            (tensor["next_target"] - tensor["target"]).float().mean(2)[:, 1]
            - (tensor["next_target"] - tensor["target"]).float().mean(2)[:, 0]
        ).mul(direction).sum(-1) / tensor["dt"].float()
        radial_loss = (predicted_radial - target_radial).abs().mean()
        closed_loss = (
            float(closed_cfg.get("position_weight", 1.0)) * next_position
            + float(closed_cfg.get("gate_weight", 0.2)) * next_gate_loss
            + float(closed_cfg.get("radial_weight", 0.02)) * radial_loss
        )
        if decoupled_window:
            next_quiet, next_quiet_fraction = _quiet_window_loss(
                next_prediction, free_next, next_predicted_omega,
                omega_next, next_gate_target, tensor["next_correction_target"].float(),
                next_mask, next_scale, tensor["dt"].float(), beta,
                exempt=(torch.maximum(next_recovery, next_geometric_contact)
                        if physics_cfg.get("quiet_exempt_contact_recovery", False) else None),
            )
            closed_loss = closed_loss + float(loss_cfg["quiet_window_weight"]) * next_quiet
            closed_metrics.update({"quiet_second": next_quiet, "quiet_fraction_second": next_quiet_fraction})
        if first_physics is not None:
            second_physics = contact_physics_loss(
                current_state, next_prediction, tensor["next_target"], tensor,
                1, physics_cfg, float(cfg["data"]["world_scale"]),
                recovery=next_recovery if geometry_window else None,
            )
            for label, value in (("first", first_physics), ("second", second_physics)):
                closed_metrics.update({f"{label}_{name}": metric for name, metric in value.items()})
            penetration_weight = _penetration_weight(physics_cfg, step)
            closed_loss = closed_loss + (
                penetration_weight *
                (first_physics["penetration"] + second_physics["penetration"])
                + float(physics_cfg["normal_velocity_weight"]) *
                (first_physics["normal_velocity"] + second_physics["normal_velocity"])
            )
            closed_metrics["penetration_weight"] = prediction.new_tensor(penetration_weight)
            approach_weight = float(physics_cfg.get("approach_velocity_weight", 0))
            if approach_weight > 0:
                closed_loss = closed_loss + approach_weight * (
                    first_physics["approach_velocity"] + second_physics["approach_velocity"]
                )
            if geometry_window:
                closed_metrics["next_recovery_positive"] = next_recovery.mean()
        loss = loss + closed_loss
        closed_metrics.update({
            "closed_position": next_position, "closed_gate": next_gate_loss,
            "closed_radial": radial_loss, "closed_loss": closed_loss,
            "window_first": window_mask.float().mean(),
            "window_second": next_mask.float().mean(),
            "next_contact_mean": next_gate_target.mean(),
        })
        if geometry_window:
            closed_metrics["next_gate_candidate_missed"] = (
                next_gate_target.bool() & ~next_mask.bool()
            ).float().mean()
    if geometry_window:
        closed_metrics.update({
            "recovery_positive": recovery.mean(),
            "gate_candidate_missed": (gate_target.bool() & ~window_mask.bool()).float().mean(),
            "window_correction_mean": correction_target.mean(),
            "gate_target_mean": gate_target.mean(),
        })
    point_rmse = (prediction.float() - tensor["target"].float()).square().mean().sqrt()
    centroid_rmse = (
        prediction.float().mean(2) - tensor["target"].float().mean(2)
    ).square().mean().sqrt()
    omega_rmse = (
        predicted_omega.float() - tensor["target_omega"].float()
    ).square().mean().sqrt()
    hard_target = gate_target >= 0.5
    gate_accuracy = ((gate_probability >= 0.5) == hard_target).float().mean()
    return {
        "loss": loss,
        **phase_metrics,
        **guard_metrics,
        **closed_metrics,
        "position": position,
        "gate": gate_loss,
        "delta_velocity": velocity_loss,
        "delta_angular_velocity": omega_loss,
        "point_rmse": point_rmse,
        "centroid_rmse": centroid_rmse,
        "omega_rmse": omega_rmse,
        "gate_accuracy": gate_accuracy,
        "gate_mean": gate_probability.mean(),
        "hard_gate_probability": torch.tensor(hard_gate_probability, device=gate_target.device),
        "hard_gate_exposed": torch.tensor(float(expose_hard_gate), device=gate_target.device),
        "contact_mean": gate_target.mean(),
        "correction_target_mean": correction_target.mean(),
        "generated_fraction": generated_mask.float().mean(),
        "generated_prefix": torch.tensor(
            float(generated_prefix), device=tensor["history"].device
        ),
        "history_probability": torch.tensor(
            history_probability, device=tensor["history"].device
        ),
        "gate_teacher_weight": torch.tensor(
            gate_teacher_weight, device=tensor["history"].device
        ),
    }


@torch.no_grad()
def _run_validation(
    model: torch.nn.Module,
    self_model: torch.nn.Module,
    loaders: dict[int, DataLoader],
    cfg: dict,
    device: torch.device,
    *,
    global_step: int,
    num_batches: int,
    autocast_dtype: torch.dtype,
    use_autocast: bool,
) -> dict[str, float]:
    model.eval()
    all_metrics: dict[str, float] = {}
    total_samples = 0
    total_positives = 0
    total_sums: dict[str, float] = {}
    devices = [device.index] if device.type == "cuda" and device.index is not None else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(int(cfg["seed"]) + int(global_step))
        for stride, loader in loaders.items():
            loader.batch_sampler.epoch = 0
            stride_samples = 0
            stride_positives = 0
            stride_correction_positives = 0
            stride_sums: dict[str, float] = {}
            for batch_index, batch in enumerate(loader):
                if batch_index >= num_batches:
                    break
                tensor = {
                    key: value.to(device, non_blocking=True)
                    for key, value in batch.items()
                    if torch.is_tensor(value)
                }
                batch_size = int(tensor["history"].shape[0])
                with torch.autocast(
                    device_type=device.type, dtype=autocast_dtype, enabled=use_autocast
                ):
                    metrics = _pair_objective(
                        model,
                        self_model,
                        tensor,
                        cfg,
                        step=global_step,
                        use_generated_history=False,
                        use_gate_curriculum=False,
                    )
                stride_positives += round(float(metrics["contact_mean"]) * batch_size)
                stride_correction_positives += round(float(metrics["correction_target_mean"]) * batch_size)
                for name, value in metrics.items():
                    scalar = float(value.item()) * batch_size
                    stride_sums[name] = stride_sums.get(name, 0.0) + scalar
                    total_sums[name] = total_sums.get(name, 0.0) + scalar
                stride_samples += batch_size
                total_samples += batch_size
            if stride_samples == 0:
                raise RuntimeError(f"validation loader for stride {stride} produced no batches")
            for name, value in stride_sums.items():
                all_metrics[f"val/stride{stride}/{name}"] = value / stride_samples
            all_metrics[f"val/stride{stride}/sample_count"] = stride_samples
            all_metrics[f"val/stride{stride}/positive_count"] = stride_positives
            all_metrics[f"val/stride{stride}/correction_positive_count"] = stride_correction_positives
            total_positives += stride_positives
    if total_samples == 0:
        raise RuntimeError("validation produced no samples")
    for name, value in total_sums.items():
        all_metrics[f"val/{name}"] = value / total_samples
    all_metrics["val/sample_count"] = total_samples
    all_metrics["val/positive_count"] = total_positives
    model.train()
    return all_metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/pair.yaml")
    parser.add_argument("--self-config", default="configs/self.yaml")
    parser.add_argument("--self-checkpoint", required=True)
    parser.add_argument(
        "--data", default="datasets/kubric/movib-dual-collision-f481_points_h5"
    )
    parser.add_argument(
        "--scene-list",
        help="override the generated training scene list",
    )
    parser.add_argument("--validation-scene-list")
    parser.add_argument("--output", default="checkpoints/pair.pt")
    parser.add_argument("--resume", help="resume from a Pair training checkpoint")
    parser.add_argument("--init-pair-checkpoint", help="initialize Pair and bundled Self weights without resuming step/optimizer")
    parser.add_argument("--disable-closed-loop", action="store_true", help="train the original one-step objective as an initialization-matched control")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--wandb-project")
    parser.add_argument("--wandb-entity")
    parser.add_argument("--wandb-name")
    parser.add_argument("--wandb-mode", choices=("online", "offline", "disabled"))
    parser.add_argument("--wandb-api-key-file")
    parser.add_argument("--checkpoint-every", type=int)
    parser.add_argument("--validation-every", type=int)
    parser.add_argument("--validation-num-batches", type=int)
    args = parser.parse_args()
    if args.resume and args.init_pair_checkpoint:
        parser.error("--resume and --init-pair-checkpoint are mutually exclusive")

    cfg, self_cfg = load_config(args.config), load_config(args.self_config)
    if args.disable_closed_loop:
        cfg["training"]["closed_loop"] = {"steps": 1}
        cfg["training"]["contact_target"]["mode"] = "legacy"
        cfg["training"]["generated_history"]["mode"] = "self"
    device, rank, world_size, distributed = _distributed_context(args.device)
    is_main = rank == 0
    torch.manual_seed(int(cfg["seed"]) + rank)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(cfg["seed"]) + rank)

    self_model = build_self(self_cfg).to(device)
    load_weights(self_model, args.self_checkpoint)
    self_model.eval().requires_grad_(False)
    base_model = build_pair(cfg).to(device)
    if args.init_pair_checkpoint:
        initial = torch.load(args.init_pair_checkpoint, map_location="cpu", weights_only=True)
        base_model.load_state_dict(initial["model"], strict=True)
        self_model.load_state_dict(initial["self_model"], strict=True)
    resume_payload = None
    start_step = 0
    if args.resume:
        resume_payload = torch.load(args.resume, map_location="cpu", weights_only=True)
        if not isinstance(resume_payload, dict) or "model" not in resume_payload:
            raise ValueError(f"invalid Pair resume checkpoint: {args.resume}")
        base_model.load_state_dict(resume_payload["model"], strict=True)
        if "self_model" in resume_payload:
            self_model.load_state_dict(resume_payload["self_model"], strict=True)
        start_step = int(resume_payload.get("step", 0))
        if start_step <= 0:
            raise ValueError("resume checkpoint must contain a positive step")
    model: torch.nn.Module = base_model
    if distributed:
        model = DistributedDataParallel(base_model, device_ids=[device.index])

    data_cfg = cfg["data"]
    training_cfg = cfg["training"]
    strides = tuple(data_cfg["strides"])
    accumulation_steps = int(training_cfg.get("gradient_accumulation_steps", 1))
    if accumulation_steps != len(strides):
        raise ValueError(
            "gradient_accumulation_steps must equal the number of strides so every "
            "optimizer step sees the complete stride cycle"
        )
    train_scene_list = _scene_list(data_cfg, "train", args.data, args.scene_list)
    test_scene_list = _scene_list(data_cfg, "test", args.data, None)
    if test_scene_list is None:
        raise ValueError(f"no test split for dataset {Path(args.data).name}")
    dataset = _dataset(args.data, train_scene_list, test_scene_list, "train", cfg, self_cfg)
    batch_sampler = StrideCycleBatchSampler(
        len(dataset),
        int(training_cfg["batch_size"]),
        strides,
        seed=cfg["seed"],
        rank=rank,
        world_size=world_size,
        accumulation_steps=accumulation_steps,
    )
    loader = DataLoader(
        dataset,
        batch_sampler=batch_sampler,
        num_workers=int(training_cfg["workers"]),
        pin_memory=device.type == "cuda",
        persistent_workers=int(training_cfg["workers"]) > 0,
    )

    validation_cfg = training_cfg.get("validation", {})
    validation_every = int(
        args.validation_every
        if args.validation_every is not None
        else validation_cfg.get("every_steps", 0)
    )
    validation_num_batches = int(
        args.validation_num_batches
        if args.validation_num_batches is not None
        else validation_cfg.get("num_batches", 10)
    )
    validation_loaders: dict[int, DataLoader] = {}
    validation_scene_list = _scene_list(
        data_cfg, "validation", args.data, args.validation_scene_list
    )
    validation_dataset = None
    if is_main and validation_every > 0:
        validation_dataset = _dataset(
            args.data, validation_scene_list, test_scene_list, "validation", cfg, self_cfg
        )
        validation_batch_size = int(
            validation_cfg.get("batch_size", training_cfg["batch_size"])
        )
        validation_workers = int(validation_cfg.get("workers", 2))
        for stride in strides:
            sampler = StrideCycleBatchSampler(
                len(validation_dataset),
                validation_batch_size,
                (stride,),
                drop_last=False,
                seed=cfg["seed"],
            )
            validation_loaders[stride] = DataLoader(
                validation_dataset,
                batch_sampler=sampler,
                num_workers=validation_workers,
                pin_memory=device.type == "cuda",
                persistent_workers=validation_workers > 0,
            )

    trainable_parameters = [
        parameter for parameter in base_model.parameters() if parameter.requires_grad
    ]
    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=float(training_cfg["learning_rate"]),
        betas=(training_cfg["adam_beta1"], training_cfg["adam_beta2"]),
        eps=float(training_cfg.get("adam_epsilon", 1.0e-8)),
        weight_decay=float(training_cfg["weight_decay"]),
    )
    maximum_steps = args.steps if args.steps is not None else int(training_cfg["steps"])
    if maximum_steps <= 0:
        raise ValueError("steps must be positive")
    if start_step >= maximum_steps:
        raise ValueError(
            f"resume step {start_step} must be smaller than maximum step {maximum_steps}"
        )
    warmup = int(training_cfg.get("warmup_steps", 0))
    restart_schedule = start_step > 0 and bool(training_cfg.get("restart_lr_on_resume", False))
    schedule_start = (
        int(training_cfg.get("resume_schedule_origin", start_step))
        if restart_schedule else 0
    )
    if schedule_start > start_step or schedule_start >= maximum_steps:
        raise ValueError("resume_schedule_origin must not exceed the resume step")
    schedule_end = maximum_steps - schedule_start
    if restart_schedule:
        warmup = int(training_cfg.get("resume_warmup_steps", 0))
    def learning_rate_multiplier(step: int) -> float:
        step = max(step - schedule_start, 0)
        return (
            (step + 1) / max(warmup, 1)
            if step < warmup
            else 0.5
            * (1 + math.cos(math.pi * (step - warmup) / max(schedule_end - warmup, 1)))
        )

    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        learning_rate_multiplier,
    )
    optimizer_state_restored = False
    scheduler_state_restored = False
    if resume_payload is not None:
        if "optimizer" in resume_payload and "scheduler" in resume_payload:
            optimizer.load_state_dict(resume_payload["optimizer"])
            optimizer_state_restored = True
            previous_steps = (
                resume_payload.get("config", {})
                .get("training", {})
                .get("steps")
            )
            if (not restart_schedule and previous_steps is not None
                    and int(previous_steps) == maximum_steps):
                scheduler.load_state_dict(resume_payload["scheduler"])
                scheduler_state_restored = True
            else:
                resumed_lrs = []
                for base_lr, parameter_group in zip(scheduler.base_lrs, optimizer.param_groups):
                    resumed_lr = float(base_lr) * learning_rate_multiplier(start_step)
                    parameter_group["lr"] = resumed_lr
                    resumed_lrs.append(resumed_lr)
                scheduler.last_epoch = start_step
                scheduler._last_lr = resumed_lrs
        else:
            resumed_lrs = []
            for base_lr, parameter_group in zip(scheduler.base_lrs, optimizer.param_groups):
                resumed_lr = float(base_lr) * learning_rate_multiplier(start_step)
                parameter_group["lr"] = resumed_lr
                resumed_lrs.append(resumed_lr)
                scheduler.last_epoch = start_step
                scheduler._last_lr = resumed_lrs
    output = Path(args.output)
    if is_main:
        output.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_every = (
        args.checkpoint_every
        if args.checkpoint_every is not None
        else int(training_cfg.get("checkpoint_every", 0))
    )

    wandb_cfg = training_cfg.get("wandb", {})
    wandb_mode = args.wandb_mode or str(wandb_cfg.get("mode", "disabled"))
    wandb_run = None
    if is_main and wandb_mode != "disabled":
        if args.wandb_api_key_file:
            api_keys = load_config(args.wandb_api_key_file) or {}
            api_key = str(api_keys.get("wandb", "")).strip()
            if not api_key:
                raise ValueError(f"wandb key missing from {args.wandb_api_key_file}")
            os.environ["WANDB_API_KEY"] = api_key
        try:
            import wandb
        except ImportError as error:
            raise ImportError("wandb is required unless --wandb-mode disabled") from error
        wandb_run = wandb.init(
            project=args.wandb_project or str(wandb_cfg.get("project", "physduo")),
            entity=args.wandb_entity or wandb_cfg.get("entity"),
            name=args.wandb_name,
            config={
                **cfg,
                "run": {
                    "data": str(Path(args.data).resolve()),
                    "train_scene_list": str(Path(train_scene_list).resolve()),
                    "validation_scene_list": (
                        str(Path(validation_scene_list).resolve())
                        if validation_scene_list is not None
                        else None
                    ),
                    "self_checkpoint": str(Path(args.self_checkpoint).resolve()),
                    "output": str(output.resolve()),
                    "maximum_steps": maximum_steps,
                    "resume": str(Path(args.resume).resolve()) if args.resume else None,
                    "start_step": start_step,
                    "optimizer_state_restored": optimizer_state_restored,
                    "world_size": world_size,
                    "effective_batch_size": (
                        int(training_cfg["batch_size"]) * world_size * accumulation_steps
                    ),
                },
            },
            dir=str(output.parent),
            mode=wandb_mode,
            tags=("pair", "training"),
        )

    precision = str(training_cfg.get("mixed_precision", "no"))
    autocast_dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    use_autocast = device.type == "cuda" and precision in {"bf16", "fp16"}
    iterator = iter(loader)
    model.train()
    diagnostic_every = int(training_cfg.get("stride_gradient_diagnostics_every", 0))
    if diagnostic_every < 0:
        raise ValueError("stride_gradient_diagnostics_every must be nonnegative")
    shared_parameters = trainable_parameters
    if diagnostic_every and not shared_parameters:
        raise ValueError("no trainable Pair parameters for stride diagnostics")
    diagnostic_group = dist.new_group(backend="gloo") if distributed and diagnostic_every else None
    diagnostics_path = output.parent / "stride_gradients.jsonl"
    validation_path = output.parent / "stride_validation.jsonl"
    training_metrics_path = output.parent / "train_metrics.jsonl"
    started = time.monotonic()
    smoothed_step_seconds = None
    if is_main:
        total_parameters = sum(parameter.numel() for parameter in base_model.parameters())
        trainable_count = sum(parameter.numel() for parameter in trainable_parameters)
        effective_batch = int(training_cfg["batch_size"]) * world_size * accumulation_steps
        print(
            f"training=pair devices={world_size} steps={maximum_steps} "
            f"start_step={start_step} "
            f"batch_per_device={training_cfg['batch_size']} accumulation={accumulation_steps} "
            f"effective_batch={effective_batch} strides={strides} "
            f"parameters={total_parameters:,} trainable={trainable_count:,} "
            f"train_scenes={len(dataset)} output={output} wandb={wandb_mode}",
            flush=True,
        )
        if validation_every > 0 and validation_dataset is not None:
            print(
                f"validation_every={validation_every} batches_per_stride="
                f"{validation_num_batches} validation_scenes={len(validation_dataset)}",
                flush=True,
            )
        if wandb_run is not None:
            print(f"wandb_run={wandb_run.url or wandb_run.id}", flush=True)
        if args.resume:
            print(
                f"resume={args.resume} step={start_step} "
                f"optimizer_state_restored={optimizer_state_restored} "
                f"scheduler_state_restored={scheduler_state_restored} "
                f"restart_lr_on_resume={restart_schedule} "
                f"lr={optimizer.param_groups[0]['lr']:.3e}",
                flush=True,
            )
        if args.init_pair_checkpoint:
            print(f"init_pair_checkpoint={args.init_pair_checkpoint} start_step=0 optimizer_state_restored=False bundled_self=True", flush=True)

    try:
        for step in range(start_step + 1, maximum_steps + 1):
            step_started = time.monotonic()
            optimizer.zero_grad(set_to_none=True)
            metric_sums: dict[str, torch.Tensor] = {}
            stride_values: list[float] = []
            diagnostic_step = diagnostic_every > 0 and (step == start_step + 1 or step % diagnostic_every == 0)
            gradient_snapshots: list[torch.Tensor] = []
            positive_counts: list[torch.Tensor] = []
            stride_batch_sizes: list[torch.Tensor] = []
            stride_losses: list[torch.Tensor] = []
            for micro_step in range(accumulation_steps):
                try:
                    batch = next(iterator)
                except StopIteration:
                    iterator = iter(loader)
                    batch = next(iterator)
                tensor = {
                    key: value.to(device, non_blocking=True)
                    for key, value in batch.items()
                    if torch.is_tensor(value)
                }
                stride_values.append(float(tensor["frame_interval"][0].item()))
                if diagnostic_step:
                    stride_batch_sizes.append(torch.tensor(float(tensor["contact_target"].numel()), device=device))
                sync_context = (
                    model.no_sync()
                    if distributed and micro_step + 1 < accumulation_steps
                    else nullcontext()
                )
                with sync_context:
                    with torch.autocast(
                        device_type=device.type,
                        dtype=autocast_dtype,
                        enabled=use_autocast,
                    ):
                        batch_metrics = _pair_objective(
                            model,
                            self_model,
                            tensor,
                            cfg,
                            step=step,
                            use_generated_history=True,
                            use_gate_curriculum=True,
                        )
                    (batch_metrics["loss"] / accumulation_steps).backward()
                if diagnostic_step:
                    positive_counts.append(batch_metrics["contact_mean"].detach().float() * tensor["contact_target"].numel())
                    stride_losses.append(batch_metrics["loss"].detach().float())
                    if micro_step + 1 < accumulation_steps:
                        gradient_snapshots.append(shared_gradient(shared_parameters))
                if training_cfg.get("log_stride_physics", False):
                    for name, value in list(batch_metrics.items()):
                        if any(key in name for key in ("horizon_", "generated_", "precontact", "relative_recovery", "phase_")):
                            # One microbatch per stride; compensate the aggregate mean below.
                            batch_metrics[f"stride{int(stride_values[-1])}/{name}"] = value * accumulation_steps
                for name, value in batch_metrics.items():
                    metric_sums[name] = metric_sums.get(
                        name, torch.zeros_like(value.detach())
                    ) + value.detach()

            missing_gradients = [
                name
                for name, parameter in base_model.named_parameters()
                if parameter.requires_grad and parameter.grad is None
            ]
            nonfinite_gradients = [
                name
                for name, parameter in base_model.named_parameters()
                if parameter.grad is not None and not torch.isfinite(parameter.grad).all()
            ]
            if diagnostic_step:
                stride_ids = tuple(int(value) for value in stride_values)
                if stride_ids != strides:
                    raise RuntimeError(f"unexpected microbatch stride order: {stride_ids} != {strides}")
                diagnostics = stride_gradient_metrics(
                    [snapshot.cpu() for snapshot in gradient_snapshots],
                    shared_gradient(shared_parameters).cpu(), stride_ids,
                    world_size=world_size, process_group=diagnostic_group,
                )
                counts = torch.stack((torch.stack(positive_counts), torch.stack(stride_batch_sizes), torch.stack(stride_losses))).cpu()
                if distributed:
                    dist.all_reduce(counts, op=dist.ReduceOp.SUM, group=diagnostic_group)
                for index, stride in enumerate(stride_ids):
                    diagnostics[f"train/stride{stride}/positive_count"] = int(counts[0, index].item())
                    diagnostics[f"train/stride{stride}/sample_count"] = int(counts[1, index].item())
                    diagnostics[f"train/stride{stride}/positive_fraction"] = float(counts[0, index].item() / counts[1, index].item())
                    diagnostics[f"train/stride{stride}/loss"] = float(counts[2, index].item() / world_size)
                if is_main:
                    with diagnostics_path.open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps({
                            "step": step,
                            "shared_parameters": "all_trainable_pair",
                            "parameter_count": sum(parameter.numel() for parameter in shared_parameters),
                            "world_size": world_size,
                            "gradient_scale": 1.0 / accumulation_steps,
                            "pre_clip": True,
                            **diagnostics,
                        }) + "\n")
                    print(f"stride_gradients step={step} " + " ".join(
                        f"s{stride}_norm={diagnostics[f'grad/stride{stride}/norm']:.4g} "
                        f"s{stride}_positive={diagnostics[f'train/stride{stride}/positive_count']}"
                        for stride in stride_ids
                    ) + " " + " ".join(
                        f"cos_{first}_{second}={diagnostics[f'grad/cosine_{first}_{second}']}"
                        for index, first in enumerate(stride_ids)
                        for second in stride_ids[index + 1:]
                    ), flush=True)
            grad_norm = torch.nn.utils.clip_grad_norm_(
                trainable_parameters, float(training_cfg["max_grad_norm"]),
                error_if_nonfinite=True,
            )
            optimizer.step()
            scheduler.step()
            averaged = {
                name: value / accumulation_steps for name, value in metric_sums.items()
            }
            averaged["grad_norm"] = torch.as_tensor(grad_norm, device=device)
            metrics = _reduce_metrics(averaged, world_size)

            step_seconds = time.monotonic() - step_started
            smoothed_step_seconds = (
                step_seconds
                if smoothed_step_seconds is None
                else 0.98 * smoothed_step_seconds + 0.02 * step_seconds
            )
            eta_seconds = smoothed_step_seconds * (maximum_steps - step)
            estimated_finish = datetime.now() + timedelta(seconds=eta_seconds)
            learning_rate = float(optimizer.param_groups[0]["lr"])
            wandb_metrics = {
                **{f"train/{key}": value for key, value in metrics.items()},
                "train/learning_rate": learning_rate,
                **{
                    f"train/stride_micro_{index + 1}": value
                    for index, value in enumerate(stride_values)
                },
                "perf/step_seconds": step_seconds,
                "perf/smoothed_step_seconds": smoothed_step_seconds,
                "perf/steps_per_second": 1.0 / max(smoothed_step_seconds, 1.0e-12),
                "perf/elapsed_seconds": time.monotonic() - started,
                "perf/eta_seconds": eta_seconds,
                "perf/peak_cuda_allocated_gb": torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else 0.0,
            }
            should_validate = validation_every > 0 and step % validation_every == 0
            log_every = int(training_cfg["log_every"])
            if is_main and (step == start_step + 1 or step % log_every == 0):
                with training_metrics_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps({"step": step, **wandb_metrics}, allow_nan=False) + "\n")
                print(
                    f"step={step}/{maximum_steps} loss={metrics['loss']:.6f} "
                    f"pos={metrics['position']:.6f} gate={metrics['gate']:.6f} "
                    f"dv={metrics['delta_velocity']:.6f} "
                    f"dw={metrics['delta_angular_velocity']:.6f} "
                    f"contact={metrics['contact_mean']:.3f} "
                    f"correction_target={metrics['correction_target_mean']:.3f} "
                    f"gate_mean={metrics['gate_mean']:.3f} "
                    f"gate_acc={metrics['gate_accuracy']:.3f} "
                    f"generated_p={metrics['history_probability']:.3f} "
                    f"generated={metrics['generated_fraction']:.3f} "
                    f"prefix={metrics['generated_prefix']:.1f} "
                    f"gate_teacher={metrics['gate_teacher_weight']:.3f} "
                    f"grad={metrics['grad_norm']:.4f} lr={learning_rate:.3e} "
                    f"strides={'/'.join(f'{value:g}' for value in stride_values)} "
                    f"sec={step_seconds:.2f} "
                    f"elapsed={_format_duration(wandb_metrics['perf/elapsed_seconds'])} "
                    f"eta={_format_duration(eta_seconds)} finish={estimated_finish:%Y-%m-%d_%H:%M}",
                    flush=True,
                )
                if step <= start_step + 2:
                    print(
                        f"gradient_audit step={step} missing={len(missing_gradients)} "
                        f"nonfinite={len(nonfinite_gradients)}",
                        flush=True,
                    )
                    if missing_gradients or nonfinite_gradients:
                        print(
                            f"gradient_audit_details missing={missing_gradients} "
                            f"nonfinite={nonfinite_gradients}",
                            flush=True,
                        )
                if "first_penetration" in metrics:
                    print(
                        f"contact_physics step={step} " + " ".join(
                            f"{label}_{name}={metrics[f'{label}_{name}']:.6g}"
                            for label in ("first", "second")
                            for name in ("penetration", "normal_velocity", "normal_valid_fraction",
                                         "normal_mae_m_s", "depth_max_m")
                        ), flush=True,
                    )
                if "first_approach_velocity" in metrics:
                    print(f"approach_physics step={step} " + " ".join(
                        f"{label}_{name}={metrics[f'{label}_{name}']:.6g}"
                        for label in ("first", "second")
                        for name in ("approach_velocity", "approach_valid_fraction",
                                     "approach_early_outward_fraction")
                    ), flush=True)
                if wandb_run is not None:
                    wandb_run.log(wandb_metrics, step=step, commit=not should_validate)

            if is_main and checkpoint_every > 0 and step % checkpoint_every == 0:
                checkpoint = output.with_name(
                    f"{output.stem}_step_{step:06d}{output.suffix}"
                )
                temporary = checkpoint.with_suffix(checkpoint.suffix + ".tmp")
                torch.save(
                    {
                        "model": base_model.state_dict(),
                        "self_model": self_model.state_dict(),
                        "config": cfg,
                        "self_config": self_cfg,
                        "step": step,
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(),
                    },
                    temporary,
                )
                temporary.replace(checkpoint)
                print(f"checkpoint={checkpoint}", flush=True)
                keep_last = int(training_cfg.get("keep_last_checkpoints", 0))
                if keep_last > 0:
                    retained = sorted(
                        output.parent.glob(f"{output.stem}_step_*{output.suffix}")
                    )
                    for stale_checkpoint in retained[:-keep_last]:
                        stale_checkpoint.unlink()
                        print(f"removed_stale_checkpoint={stale_checkpoint}", flush=True)

            if should_validate:
                if is_main:
                    validation_started = time.monotonic()
                    validation_metrics = _run_validation(
                        base_model,
                        self_model,
                        validation_loaders,
                        cfg,
                        device,
                        global_step=step,
                        num_batches=validation_num_batches,
                        autocast_dtype=autocast_dtype,
                        use_autocast=use_autocast,
                    )
                    validation_seconds = time.monotonic() - validation_started
                    validation_metrics["perf/validation_seconds"] = validation_seconds
                    print(
                        f"validation step={step} loss={validation_metrics['val/loss']:.6f} "
                        f"pos={validation_metrics['val/position']:.6f} "
                        f"gate={validation_metrics['val/gate']:.6f} "
                        f"dv={validation_metrics['val/delta_velocity']:.6f} "
                        f"dw={validation_metrics['val/delta_angular_velocity']:.6f} "
                        f"point_rmse={validation_metrics['val/point_rmse']:.6f} "
                        f"gate_acc={validation_metrics['val/gate_accuracy']:.3f} "
                        f"sec={validation_seconds:.1f}",
                        flush=True,
                    )
                    with validation_path.open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps({"step": step, **validation_metrics}) + "\n")
                    for stride in strides:
                        print(
                            f"stride_validation step={step} stride={stride} "
                            f"loss={validation_metrics[f'val/stride{stride}/loss']:.6f} "
                            f"point_rmse={validation_metrics[f'val/stride{stride}/point_rmse']:.6f} "
                            f"gate_acc={validation_metrics[f'val/stride{stride}/gate_accuracy']:.4f} "
                            f"positive={validation_metrics[f'val/stride{stride}/positive_count']} "
                            f"correction_positive={validation_metrics[f'val/stride{stride}/correction_positive_count']} "
                            f"contact_mean={validation_metrics[f'val/stride{stride}/contact_mean']:.4f}",
                            flush=True,
                        )
                    if wandb_run is not None:
                        wandb_run.log(validation_metrics, step=step, commit=True)
                if distributed:
                    dist.barrier()
                model.train()

        if is_main:
            temporary = output.with_suffix(output.suffix + ".tmp")
            torch.save(
                {
                    "model": base_model.state_dict(),
                    "self_model": self_model.state_dict(),
                    "config": cfg,
                    "self_config": self_cfg,
                    "step": maximum_steps,
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                },
                temporary,
            )
            temporary.replace(output)
            print(f"complete step={maximum_steps} checkpoint={output}", flush=True)
    finally:
        if wandb_run is not None:
            wandb_run.finish()
        if distributed:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
