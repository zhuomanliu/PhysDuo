"""Opt-in contact timing prototypes for two-object pair rollouts."""

from __future__ import annotations

import torch

from .models.geometry import swept_aabb_toi


CONTACT_MODES = ("current_closing", "toi_closing", "toi_contact", "toi_hysteresis", "proximity_window", "adaptive_window", "regenerate")


def contact_mask(
    start: torch.Tensor,
    end: torch.Tensor,
    dt: torch.Tensor,
    remaining: torch.Tensor,
    mode: str,
    broad_scale: float = 0.25,
    enter_scale: float = 0.05,
    exit_scale: float = 0.10,
    samples: int = 5,
    geometry: dict | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    if mode not in CONTACT_MODES:
        raise ValueError(f"unknown contact mode: {mode}")
    if start.ndim != 4 or start.shape[1] != 2 or end.shape != start.shape:
        raise ValueError("contact prototypes require exactly two objects")
    if not 0 < enter_scale < exit_scale or broad_scale <= 0 or samples < 2:
        raise ValueError("require broad_scale > 0 and 0 < enter_scale < exit_scale")
    if mode == "regenerate":
        from .regeneration import regeneration_mask
        return regeneration_mask(start, end, geometry)
    start, end = start.float(), end.float()
    batch, _, points, _ = start.shape
    step_dt = dt.reshape(-1).to(start).expand(batch)
    if (step_dt <= 0).any():
        raise ValueError("dt must be positive")
    scale = sum(
        (cloud - cloud.mean(1, keepdim=True)).square().sum(-1).mean(1).sqrt()
        for cloud in end.unbind(1)
    ).clamp_min(1e-4)
    distances = torch.cdist(start[:, 0], start[:, 1])
    nearest = distances.flatten(1).argmin(1)
    first_index, second_index = nearest // points, nearest % points
    batch_index = torch.arange(batch, device=start.device)
    offset = start[batch_index, 1, second_index] - start[batch_index, 0, first_index]
    fallback = start[:, 1].mean(1) - start[:, 0].mean(1)
    offset = torch.where(offset.norm(dim=-1, keepdim=True) > 1e-6, offset, fallback)
    normal = torch.nn.functional.normalize(offset, dim=-1, eps=1e-8)
    displacement = end - start
    relative = (
        displacement[batch_index, 1, second_index]
        - displacement[batch_index, 0, first_index]
    ) / step_dt[:, None]
    normal_velocity = (relative * normal).sum(-1)
    closing = normal_velocity < -1e-6 * scale / step_dt
    toi = swept_aabb_toi(start[:, 0], end[:, 0], start[:, 1], end[:, 1])
    end_gap = torch.cdist(end[:, 0], end[:, 1]).amin((1, 2))
    swept_gap = end_gap
    if mode in ("toi_contact", "toi_hysteresis"):
        times = torch.linspace(0, 1, samples, device=end.device)
        path = start[:, None] + times[None, :, None, None, None] * displacement[:, None]
        swept_gap = torch.cdist(
            path[:, :, 0].reshape(batch * samples, points, 3),
            path[:, :, 1].reshape(batch * samples, points, 3),
        ).reshape(batch, samples, points, points).amin((1, 2, 3))
    if mode == "adaptive_window":
        # The closing displacement already contains dt. Rotation/deformation
        # padding protects motion away from the nearest-point witness.
        motion_center = displacement.mean(2, keepdim=True)
        rotational = (displacement - motion_center).norm(dim=-1).amax(2).sum(1)
        closing_displacement = (-normal_velocity * step_dt).clamp_min(0)
        enter_distance = enter_scale * scale + closing_displacement + rotational
        exit_distance = enter_distance + (exit_scale - enter_scale) * scale * (step_dt / .0417).clamp(max=1)
        start_gap = distances.amin((1, 2))
        near = (start_gap <= enter_distance) | (end_gap <= enter_scale * scale)
        # AABB overlap is only a conservative recovery veto, not proof of
        # penetration. Preserve original-window eligibility in ambiguous overlap.
        def overlaps(cloud):
            lo, hi = cloud.amin(2), cloud.amax(2)
            return ((lo[:, 0] <= hi[:, 1]) & (lo[:, 1] <= hi[:, 0])).all(-1)
        original_candidate = end_gap <= broad_scale * scale
        original_retained = (remaining > 0) & (end_gap <= exit_scale * scale)
        recovery_guard = (overlaps(start) | overlaps(end)) & (original_candidate | original_retained)
        candidate = near | recovery_guard
        retained = (remaining > 0) & ((end_gap <= exit_distance) | recovery_guard)
        entered = candidate & ~retained
        return entered | retained, {
            "contact_candidate": candidate, "contact_entered": entered,
            "contact_retained": retained, "contact_normal_velocity": normal_velocity,
            "contact_end_gap": end_gap, "contact_swept_gap": swept_gap,
            "contact_adaptive_enter_distance": enter_distance,
            "contact_adaptive_exit_distance": exit_distance,
            "contact_recovery_guard": recovery_guard,
            "toi_fraction": torch.where(torch.isfinite(toi), toi, -torch.ones_like(toi)),
        }
    candidate = (
        end_gap <= broad_scale * scale
        if mode in ("current_closing", "proximity_window")
        else torch.isfinite(toi)
    )
    if mode in ("toi_contact", "toi_hysteresis"):
        candidate = candidate & (swept_gap <= enter_scale * scale)
    retained = (
        (remaining > 0) & (end_gap <= exit_scale * scale)
        if mode in ("toi_hysteresis", "proximity_window") else torch.zeros_like(candidate)
    )
    entered = candidate & (closing if mode != "proximity_window" else torch.ones_like(closing)) & ~retained
    active = entered | retained if mode in ("toi_hysteresis", "proximity_window") else entered
    return active, {
        "contact_candidate": candidate,
        "contact_entered": entered,
        "contact_retained": retained,
        "contact_normal_velocity": normal_velocity,
        "contact_end_gap": end_gap,
        "contact_swept_gap": swept_gap,
        "toi_fraction": torch.where(torch.isfinite(toi), toi, -torch.ones_like(toi)),
    }
