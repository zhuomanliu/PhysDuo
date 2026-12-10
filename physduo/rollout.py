"""Autoregressive self prediction and sequential pair composition."""

from __future__ import annotations

import itertools
import torch

from .models import PairDynamics, SelfDynamics
from .models.geometry import (
    kabsch_transform,
    rotation_matrix_to_rotvec,
    rotvec_to_rotation_matrix,
    swept_aabb_toi,
)
from .contact import CONTACT_MODES, contact_mask


def _masked_pair_update(pair_model, start, current, omega, physical, mass, dt,
                        active, hard_gate):
    """Call Pair only for eligible batch entries; inactive states are exact no-ops."""
    ids = active.nonzero(as_tuple=True)[0]
    applied = current.new_zeros(current.shape[0])
    if not ids.numel():
        return current, omega, applied, None, None, ids
    all_active = ids.numel() == current.shape[0]
    select = lambda value: value if all_active else value.index_select(0, ids)
    step_dt = dt.reshape(-1)
    selected_dt = step_dt if step_dt.numel() == 1 else select(step_dt)
    corrected, corrected_omega, gate, aux = pair_model(
        select(start), select(start), select(current), select(omega),
        select(physical), select(mass), selected_dt, hard_gate=hard_gate,
        broad_phase_mode="none", broad_phase_mask=active.index_select(0, ids), return_aux=True,
    )
    def scatter(base, value):
        dtype = torch.promote_types(base.dtype, value.dtype)
        return base.to(dtype).index_copy(0, ids, value.to(dtype))
    applied = scatter(applied, aux["applied_gate"])
    if not all_active:
        corrected = scatter(current, corrected)
        corrected_omega = scatter(omega, corrected_omega)
    return corrected, corrected_omega, applied, gate, aux, ids


def _record_pair(records, objects, gate, auxiliary, forced=None, batch_offset=0, toi=None):
    """Detach genuine model decisions without changing rollout state or RNG."""
    values = {key: value.detach().cpu().tolist() for key, value in auxiliary.items()}
    gates = gate.detach().cpu().tolist()
    holds = forced.detach().cpu().tolist() if forced is not None else [False] * len(gates)
    for index, value in enumerate(gates):
        record = {
            "batch_index": batch_offset + index,
            "objects": list(objects),
            "gate": value,
            "force_broad_phase": bool(holds[index]),
            **{key: rows[index] for key, rows in values.items()},
        }
        if toi is not None:
            record["toi_fraction"] = toi
        records.append(record)


def _endpoint_penetration(
    current: torch.Tensor,
    geometry: dict[str, torch.Tensor],
    tolerance_m: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return sampled endpoint penetration above a world-space tolerance."""
    from .contact_physics import solid_depths

    scale = geometry["geometry_world_scale"].reshape(current.shape[0], -1)[:, 0]
    if not torch.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("invalid geometry world scale")
    depth_model = solid_depths(current.float(), geometry).amax((1, 2))
    depth_m = depth_model / scale.to(depth_model)
    return depth_m > tolerance_m, depth_m


def _all_endpoint_penetrations(
    current: torch.Tensor,
    geometry: dict[str, torch.Tensor],
    tolerance_m: float,
) -> tuple[list[tuple[int, int]], torch.Tensor, torch.Tensor]:
    """Check every pair in one batched solid-depth call."""
    pairs = list(itertools.combinations(range(current.shape[1]), 2))
    if not pairs:
        empty = torch.empty(current.shape[0], 0, device=current.device)
        return pairs, empty.bool(), empty
    batch = current.shape[0]
    states = torch.stack([
        current.index_select(1, torch.tensor(pair, device=current.device))
        for pair in pairs
    ], dim=1).flatten(0, 1)
    pair_geometry = {}
    for key, value in geometry.items():
        rows = torch.stack([
            value.index_select(1, torch.tensor(pair, device=current.device))
            for pair in pairs
        ], dim=1)
        pair_geometry[key] = rows.flatten(0, 1)
    active, depth_m = _endpoint_penetration(states, pair_geometry, tolerance_m)
    return pairs, active.reshape(batch, len(pairs)), depth_m.reshape(batch, len(pairs))


def _floor_depth_m(
    current: torch.Tensor,
    geometry: dict[str, torch.Tensor],
    physical: torch.Tensor,
) -> torch.Tensor:
    """Collision-mesh floor depth in metres for every object."""
    from .contact_physics import material_pose, transport

    transform, center = material_pose(current.float(), geometry)
    vertices = geometry["precontact_vertices"].to(current)
    valid = geometry["precontact_vertex_components"] >= 0
    world = transport(vertices, transform, center)
    minimum_z = world[..., 2].masked_fill(~valid, torch.inf).amin(-1)
    scale = geometry["geometry_world_scale"].reshape(current.shape[0], current.shape[1])
    floor = physical[..., 9].to(minimum_z)
    return (floor - minimum_z).clamp_min(0) / scale.to(minimum_z)


def _guard_residual_motion(
    start: torch.Tensor,
    before: torch.Tensor,
    candidate: torch.Tensor,
    before_omega: torch.Tensor,
    candidate_omega: torch.Tensor,
    physical: torch.Tensor,
    dt: torch.Tensor,
    geometry: dict[str, torch.Tensor],
    pairs: list[tuple[int, int]],
    active: torch.Tensor,
    excess_depth_m: torch.Tensor,
    ratio: float,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Turn a full retry response into a residual-sized rigid correction.

    The first Pair pass remains untouched.  A retry gets a world-space motion
    budget proportional to the penetration it is meant to remove.  Translation
    plus radius-weighted rotation is measured per active pair, then one scalar
    per batch item interpolates all object transforms on SE(3).
    """
    batch, objects, points = before.shape[:3]
    scale = geometry["geometry_world_scale"].reshape(batch, objects).to(before)
    flat_before = before.reshape(batch * objects, points, 3)
    flat_candidate = candidate.reshape(batch * objects, points, 3)
    rotation, _ = kabsch_transform(flat_before, flat_candidate)
    rotvec = rotation_matrix_to_rotvec(rotation).reshape(batch, objects, 3)
    angle = rotvec.norm(dim=-1)
    before_center = before.mean(2)
    candidate_center = candidate.mean(2)
    translation_m = (candidate_center - before_center).norm(dim=-1) / scale
    radius_m = (before - before_center[:, :, None]).norm(dim=-1).amax(2) / scale
    object_motion_m = translation_m + radius_m * angle
    pair_motion_m = torch.stack(
        [object_motion_m[:, i] + object_motion_m[:, j] for i, j in pairs], dim=1
    )
    raw_motion_m = pair_motion_m.masked_fill(~active, 0).amax(1)
    residual_m = excess_depth_m.masked_fill(~active, 0).amax(1)
    budget_m = ratio * residual_m
    alpha = torch.minimum(
        torch.ones_like(raw_motion_m),
        budget_m / raw_motion_m.clamp_min(1e-12),
    )

    partial_rotation = rotvec_to_rotation_matrix(
        (rotvec * alpha[:, None, None]).reshape(batch * objects, 3)
    ).reshape(batch, objects, 3, 3).to(before)
    interpolated_center = before_center + alpha[:, None, None] * (
        candidate_center - before_center
    )
    guarded = (
        (before - before_center[:, :, None]) @ partial_rotation
        + interpolated_center[:, :, None]
    )
    guarded_omega = before_omega + alpha[:, None, None] * (
        candidate_omega - before_omega
    )

    start_center = start.mean(2)
    guarded_center = guarded.mean(2)
    dt_batch = dt.reshape(-1).to(before)
    if dt_batch.numel() == 1:
        dt_batch = dt_batch.expand(batch)
    before_speed, guarded_speed = [], []
    for i, j in pairs:
        normal = before_center[:, j] - before_center[:, i]
        fallback = start_center[:, j] - start_center[:, i]
        normal = torch.where(normal.norm(dim=-1, keepdim=True) > 1e-8, normal, fallback)
        normal = torch.nn.functional.normalize(normal, dim=-1, eps=1e-8)
        initial_relative = start_center[:, j] - start_center[:, i]
        before_relative = before_center[:, j] - before_center[:, i]
        guarded_relative = guarded_center[:, j] - guarded_center[:, i]
        before_speed.append(((before_relative - initial_relative) * normal).sum(-1) / dt_batch)
        guarded_speed.append(((guarded_relative - initial_relative) * normal).sum(-1) / dt_batch)
    before_speed = torch.stack(before_speed, 1)
    guarded_speed = torch.stack(guarded_speed, 1)
    speed_limit = before_speed.clamp_min(0) + ratio * excess_depth_m / dt_batch[:, None]
    speed_ok = ((~active) | (guarded_speed <= speed_limit + 1e-5)).all(1)

    floor_before = _floor_depth_m(before, geometry, physical)
    floor_guarded = _floor_depth_m(guarded, geometry, physical)
    floor_ok = (floor_guarded <= floor_before + 1e-6).all(1)
    return guarded, guarded_omega, {
        "residual_motion_raw_m": raw_motion_m,
        "residual_motion_budget_m": budget_m,
        "residual_motion_alpha": alpha,
        "residual_motion_speed_ok": speed_ok,
        "floor_depth_before_m": floor_before.amax(1),
        "floor_depth_candidate_m": floor_guarded.amax(1),
        "floor_nonworsening": floor_ok,
    }


def _merge_multi_pass_records(passes: list[dict]) -> tuple[list[dict], list[dict]]:
    """Expose one display record per pair while preserving every pass verbatim."""
    candidates: dict[tuple[int, int, int], list[dict]] = {}
    skipped: dict[tuple[int, int, int], dict] = {}
    for pass_report in passes:
        pass_index = pass_report["pass_index"]
        for record in pass_report["pairs"]:
            value = {**record, "pass_index": pass_index}
            key = (value.get("batch_index", 0), *value["objects"])
            # Rejected retry sweeps are retained verbatim in multi_toi_passes
            # for audit, but they never changed the rollout and must not be
            # exposed as a displayed collision correction.
            if value.get("pass_accepted") is False:
                continue
            candidates.setdefault(key, []).append(value)
            skipped.pop(key, None)
        for record in pass_report["skipped_pairs"]:
            value = {**record, "pass_index": pass_index}
            key = (value.get("batch_index", 0), *value["objects"])
            skipped.setdefault(key, value)
    merged = []
    for records in candidates.values():
        applied = [record for record in records if record.get("applied_gate", 0) > 0]
        selected = dict(applied[-1] if applied else records[-1])
        selected["evaluations_across_passes"] = len(records)
        selected["applied_passes"] = [
            record["pass_index"] for record in records if record.get("applied_gate", 0) > 0
        ]
        merged.append(selected)
    return merged, list(skipped.values())


def _regenerate_pair_updates(
    pair_model: PairDynamics,
    start: torch.Tensor,
    current: torch.Tensor,
    omega: torch.Tensor,
    physical: torch.Tensor,
    mass: torch.Tensor,
    dt: torch.Tensor,
    hard_gate: bool | None,
    geometry: dict[str, torch.Tensor],
    max_passes: int,
    penetration_tolerance_m: float,
    residual_motion_ratio: float,
    report: dict | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run CCD once, then accept guarded monotonic endpoint-repair sweeps.

    The first sweep is the actual collision response and is always committed.
    Later sweeps are residual-only repairs. Their rigid motion is capped by the
    penetration left after the prior sweep. A retry must reduce penetration,
    avoid new penetrations, preserve the floor, and avoid excessive separating
    speed. A rejected candidate is rolled back and stops retries.
    """
    batch, objects = current.shape[:2]
    pass_reports = []
    stalled = torch.zeros(batch, dtype=torch.long, device=current.device)
    stopped = torch.zeros(batch, dtype=torch.bool, device=current.device)
    energy_epsilon = 1e-12
    depth_epsilon_m = 1e-9
    for pass_index in range(max_passes):
        if pass_index and stopped.all():
            break
        pass_report = {"pass_index": pass_index, "pairs": [], "skipped_pairs": []}
        retry_pairs, retry_active, retry_depth = _all_endpoint_penetrations(
            current, geometry, penetration_tolerance_m,
        ) if pass_index else ([], None, None)
        if pass_index:
            retry_active = retry_active & ~stopped[:, None]
            before_current = current.clone()
            before_omega = omega.clone()
            before_excess = (retry_depth - penetration_tolerance_m).clamp_min(0)
            before_energy = before_excess.square().sum(1)
            before_max = before_excess.amax(1) if before_excess.shape[1] else before_excess.new_zeros(batch)
            attempted = retry_active.any(1)
        retry_lookup = {pair: index for index, pair in enumerate(retry_pairs)}
        for i, j in itertools.combinations(range(objects), 2):
            indices = torch.tensor([i, j], device=current.device)
            pair_start = start.index_select(1, indices)
            pair_current = current.index_select(1, indices)
            pair_omega = omega.index_select(1, indices)
            pair_physical = physical.index_select(1, indices)
            pair_mass = mass.index_select(1, indices)
            pair_geometry = {key: value.index_select(1, indices) for key, value in geometry.items()}
            if pass_index == 0:
                active, contact_aux = contact_mask(
                    pair_start, pair_current, dt, torch.zeros(batch, device=current.device),
                    "regenerate", geometry=pair_geometry,
                )
            else:
                retry_index = retry_lookup[(i, j)]
                active = retry_active[:, retry_index]
                depth_m = retry_depth[:, retry_index]
                zeros = torch.zeros_like(active)
                contact_aux = {
                    "contact_candidate": active,
                    "contact_entered": active,
                    "contact_retained": zeros,
                    "toi_fraction": torch.zeros(batch, device=current.device),
                    "regeneration_geometry_confirmed": active,
                    "regeneration_retry": active,
                    "endpoint_penetration_before_m": depth_m,
                }
            corrected, corrected_omega, _, gate, auxiliary, evaluated = _masked_pair_update(
                pair_model, pair_start, pair_current, pair_omega,
                pair_physical, pair_mass, dt, active, hard_gate,
            )
            for local, original in enumerate(evaluated.tolist()):
                record_aux = {key: value[local:local + 1] for key, value in auxiliary.items()}
                record_aux.update({key: value[original:original + 1] for key, value in contact_aux.items()})
                _record_pair(
                    pass_report["pairs"], (i, j), gate[local:local + 1], record_aux,
                    contact_aux["contact_retained"][original:original + 1],
                    batch_offset=original,
                )
            for original in (~active).nonzero(as_tuple=True)[0].tolist():
                pass_report["skipped_pairs"].append({
                    "objects": [i, j], "batch_index": original,
                    "reason": "ccd_mask_false" if pass_index == 0 else "no_endpoint_penetration",
                    "network_evaluated": False,
                })
            current[:, i], current[:, j] = corrected[:, 0], corrected[:, 1]
            omega[:, i], omega[:, j] = corrected_omega[:, 0], corrected_omega[:, 1]

        guard = None
        if pass_index:
            current, omega, guard = _guard_residual_motion(
                start, before_current, current, before_omega, omega, physical, dt,
                geometry, retry_pairs, retry_active, before_excess,
                residual_motion_ratio,
            )
        checked_pairs, active, depth_m = _all_endpoint_penetrations(
            current, geometry, penetration_tolerance_m,
        )
        if pass_index:
            candidate_excess = (depth_m - penetration_tolerance_m).clamp_min(0)
            candidate_energy = candidate_excess.square().sum(1)
            candidate_max = (
                candidate_excess.amax(1)
                if candidate_excess.shape[1] else candidate_excess.new_zeros(batch)
            )
            new_penetration = (active & ~retry_active).any(1)
            accepted = (
                attempted
                & (candidate_energy < before_energy - energy_epsilon)
                & (candidate_max <= before_max + depth_epsilon_m)
                & ~new_penetration
                & guard["floor_nonworsening"]
                & guard["residual_motion_speed_ok"]
            )
            rejected = attempted & ~accepted
            view = accepted.reshape(batch, *([1] * (current.ndim - 1)))
            current = torch.where(view, current, before_current)
            omega_view = accepted.reshape(batch, *([1] * (omega.ndim - 1)))
            omega = torch.where(omega_view, omega, before_omega)
            stalled = torch.where(
                accepted,
                torch.zeros_like(stalled),
                torch.where(rejected, stalled + 1, stalled),
            )
            stopped = stopped | (stalled >= 1)
            accepted_list = accepted.detach().cpu().tolist()
            for record in pass_report["pairs"]:
                row = record.get("batch_index", 0)
                record["pass_accepted"] = bool(accepted_list[row])
                record["residual_motion_alpha"] = float(guard["residual_motion_alpha"][row])
                record["residual_motion_raw_m"] = float(guard["residual_motion_raw_m"][row])
                record["residual_motion_budget_m"] = float(guard["residual_motion_budget_m"][row])
            pass_report.update({
                "penetration_energy_before_m2": before_energy.detach().cpu().tolist(),
                "penetration_energy_candidate_m2": candidate_energy.detach().cpu().tolist(),
                "max_excess_depth_before_m": before_max.detach().cpu().tolist(),
                "max_excess_depth_candidate_m": candidate_max.detach().cpu().tolist(),
                "accepted_by_batch": accepted_list,
                "stall_count_by_batch": stalled.detach().cpu().tolist(),
                "new_penetration_by_batch": new_penetration.detach().cpu().tolist(),
                **{key: value.detach().cpu().tolist() for key, value in guard.items()},
            })
            # Report and stopping decisions must describe the committed state,
            # not a rejected candidate.
            checked_pairs, active, depth_m = _all_endpoint_penetrations(
                current, geometry, penetration_tolerance_m,
            )
        else:
            for record in pass_report["pairs"]:
                record["pass_accepted"] = True
            excess = (depth_m - penetration_tolerance_m).clamp_min(0)
            pass_report.update({
                "penetration_energy_after_m2": excess.square().sum(1).detach().cpu().tolist(),
                "max_excess_depth_after_m": (
                    excess.amax(1) if excess.shape[1] else excess.new_zeros(batch)
                ).detach().cpu().tolist(),
                "accepted_by_batch": [True] * batch,
                "stall_count_by_batch": stalled.detach().cpu().tolist(),
            })
        committed_excess = (depth_m - penetration_tolerance_m).clamp_min(0)
        pass_report["penetration_energy_after_m2"] = committed_excess.square().sum(1).detach().cpu().tolist()
        pass_report["max_excess_depth_after_m"] = (
            committed_excess.amax(1)
            if committed_excess.shape[1] else committed_excess.new_zeros(batch)
        ).detach().cpu().tolist()
        remaining = [list(pair) for index, pair in enumerate(checked_pairs) if active[:, index].any()]
        max_depth = float(depth_m.max().item()) if depth_m.numel() else 0.0
        pass_report["endpoint_max_penetration_after_m"] = max_depth
        pass_report["remaining_penetrating_pairs"] = remaining
        pass_reports.append(pass_report)
        if not remaining:
            break

    if report is not None:
        report["pairs"], report["skipped_pairs"] = _merge_multi_pass_records(pass_reports)
        report["multi_toi_passes"] = pass_reports
        report["multi_toi_pass_count"] = len(pass_reports)
        report["multi_toi_stopped_clear"] = not pass_reports[-1]["remaining_penetrating_pairs"]
        report["multi_toi_penetration_tolerance_m"] = penetration_tolerance_m
        report["multi_toi_monotonic_acceptance"] = True
        report["multi_toi_max_passes"] = max_passes
        report["multi_toi_stall_patience"] = 1
        report["residual_motion_guard"] = True
        report["residual_motion_ratio"] = residual_motion_ratio
        report["multi_toi_stop_reason"] = (
            "clear" if report["multi_toi_stopped_clear"]
            else "non_improving_or_guard_rejected" if stopped.all()
            else "max_passes"
        )
    return current, omega


def _toi_ordered_pair_updates(
    pair_model: PairDynamics,
    start: torch.Tensor,
    current: torch.Tensor,
    omega: torch.Tensor,
    physical: torch.Tensor,
    mass: torch.Tensor,
    dt: torch.Tensor,
    hard_gate: bool | None,
    report: dict | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply each candidate contact once in dynamic ascending TOI order."""
    batch, objects = current.shape[:2]
    pairs = list(itertools.combinations(range(objects), 2))
    if not pairs:
        return current, omega

    # Different batch elements can have different collision orders. Process
    # them independently; evaluation uses batch size one, while this keeps the
    # rollout semantics well-defined for batched callers too.
    for batch_index in range(batch):
        sample_start = start[batch_index : batch_index + 1]
        sample_current = current[batch_index : batch_index + 1]
        sample_omega = omega[batch_index : batch_index + 1]
        sample_physical = physical[batch_index : batch_index + 1]
        sample_mass = mass[batch_index : batch_index + 1]
        sample_dt = dt.reshape(-1)
        if sample_dt.numel() > 1:
            sample_dt = sample_dt[batch_index : batch_index + 1]

        pending = torch.ones(len(pairs), dtype=torch.bool, device=current.device)
        tois = torch.full(
            (len(pairs),), float("inf"), device=current.device, dtype=torch.float32
        )

        def recompute(pair_ids: list[int]) -> None:
            if not pair_ids:
                return
            first = torch.tensor(
                [pairs[index][0] for index in pair_ids], device=current.device
            )
            second = torch.tensor(
                [pairs[index][1] for index in pair_ids], device=current.device
            )
            values = swept_aabb_toi(
                sample_start[:, first].squeeze(0),
                sample_current[:, first].squeeze(0),
                sample_start[:, second].squeeze(0),
                sample_current[:, second].squeeze(0),
            )
            tois[torch.tensor(pair_ids, device=current.device)] = values.float()

        recompute(list(range(len(pairs))))
        while pending.any():
            candidate_tois = torch.where(
                pending, tois, torch.full_like(tois, float("inf"))
            )
            pair_id = int(candidate_tois.argmin().item())
            if not torch.isfinite(candidate_tois[pair_id]):
                break
            i, j = pairs[pair_id]
            indices = torch.tensor([i, j], device=current.device)
            output = pair_model(
                sample_start.index_select(1, indices),
                sample_start.index_select(1, indices),
                sample_current.index_select(1, indices),
                sample_omega.index_select(1, indices),
                sample_physical.index_select(1, indices),
                sample_mass.index_select(1, indices),
                sample_dt,
                hard_gate=hard_gate,
                broad_phase_mode="none",
                **({"return_aux": True} if report is not None else {}),
            )
            corrected, corrected_omega, gate = output[:3]
            if report is not None:
                # The external finite swept-AABB candidate is the actual broad
                # phase here; the pair module is deliberately called with none.
                _record_pair(report["pairs"], (i, j), gate, output[3],
                             batch_offset=batch_index, toi=float(candidate_tois[pair_id]))
            sample_current[:, i], sample_current[:, j] = (
                corrected[:, 0], corrected[:, 1]
            )
            sample_omega[:, i], sample_omega[:, j] = (
                corrected_omega[:, 0], corrected_omega[:, 1]
            )
            pending[pair_id] = False

            # Only pairs incident to a corrected object can have changed TOI.
            incident = [
                index
                for index, (first, second) in enumerate(pairs)
                if pending[index] and (first in (i, j) or second in (i, j))
            ]
            recompute(incident)

        if report is not None:
            for index, (i, j) in enumerate(pairs):
                if pending[index]:
                    report["skipped_pairs"].append({
                        "batch_index": batch_index, "objects": [i, j],
                        "broad_phase_trigger": False, "reason": "nonfinite_toi",
                    })
        current[batch_index : batch_index + 1] = sample_current
        omega[batch_index : batch_index + 1] = sample_omega
    return current, omega


@torch.no_grad()
def rollout(
    self_model: SelfDynamics,
    pair_model: PairDynamics | None,
    history: torch.Tensor,
    omega: torch.Tensor,
    physical: torch.Tensor,
    mass: torch.Tensor,
    dt: torch.Tensor,
    steps: int,
    hard_gate: bool | None = None,
    sampling_steps: int = 4,
    broad_phase_mode: str = "none",
    broad_phase_scale: float | None = None,
    broad_phase_hold_time: float = 0.0,
    swept_samples: int | None = None,
    generator: torch.Generator | None = None,
    force: torch.Tensor | None = None,
    drag_point: torch.Tensor | None = None,
    pair_reports: list[dict] | None = None,
    contact_enter_scale: float = 0.05,
    contact_exit_scale: float = 0.10,
    contact_hold_time: float = 0.0125,
    free_states: list[torch.Tensor] | None = None,
    contact_geometry: dict | None = None,
    regenerate_max_passes: int = 1,
    regenerate_penetration_tolerance_m: float = 0.001,
    regenerate_residual_motion_ratio: float = 1.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Roll out ``N`` objects with sequential lexicographic pair updates."""
    if history.ndim != 5:
        raise ValueError("history must have shape (B, N, H, P, 3)")
    if contact_hold_time < 0:
        raise ValueError("contact_hold_time must be nonnegative")
    if (regenerate_max_passes < 1 or regenerate_penetration_tolerance_m < 0
            or regenerate_residual_motion_ratio <= 0):
        raise ValueError("invalid regenerate retry configuration")
    positions = [history[:, :, -1]]
    pair_hold: dict[tuple[int, int], torch.Tensor] = {}
    for _ in range(steps):
        report = {"pairs": [], "skipped_pairs": []} if pair_reports is not None else None
        batch, objects = history.shape[:2]
        flat_dt = dt.reshape(-1, 1).expand(batch, objects).reshape(-1)
        flat_force = None if force is None else force.reshape(batch * objects, *force.shape[2:])
        flat_drag_point = (
            None if drag_point is None
            else drag_point.reshape(batch * objects, *drag_point.shape[2:])
        )
        current, next_omega = self_model.sample_next(
            history.reshape(batch * objects, *history.shape[2:]),
            omega.reshape(batch * objects, 3),
            physical.reshape(batch * objects, physical.shape[-1]),
            flat_dt,
            steps=sampling_steps,
            generator=generator,
            force=flat_force,
            drag_point=flat_drag_point,
        )
        current = current.reshape(batch, objects, *current.shape[1:])
        next_omega = next_omega.reshape(batch, objects, 3)
        if free_states is not None:
            free_states.append(current.detach().cpu().clone())
        if pair_model is not None and broad_phase_mode == "regenerate" and regenerate_max_passes > 1:
            current, next_omega = _regenerate_pair_updates(
                pair_model, history[:, :, -1], current, next_omega,
                physical, mass, dt, hard_gate, contact_geometry,
                regenerate_max_passes, regenerate_penetration_tolerance_m,
                regenerate_residual_motion_ratio, report,
            )
        elif pair_model is not None and broad_phase_mode in CONTACT_MODES:
            start = history[:, :, -1]
            for i, j in itertools.combinations(range(objects), 2):
                # A contact window and its hysteresis belong to one pair. Later
                # pairs see corrections already made during this same step.
                indices = torch.tensor([i, j], device=history.device)
                pair_start = start if objects == 2 else start.index_select(1, indices)
                pair_current = current if objects == 2 else current.index_select(1, indices)
                pair_omega = next_omega if objects == 2 else next_omega.index_select(1, indices)
                pair_physical = physical if objects == 2 else physical.index_select(1, indices)
                pair_mass = mass if objects == 2 else mass.index_select(1, indices)
                remaining = pair_hold.get((i, j), torch.zeros(batch, device=history.device))
                active, contact_aux = contact_mask(
                    pair_start, pair_current, dt, remaining, broad_phase_mode,
                    broad_scale=pair_model.broad_phase_scale if broad_phase_scale is None else broad_phase_scale,
                    enter_scale=contact_enter_scale, exit_scale=contact_exit_scale,
                    samples=pair_model.swept_samples if swept_samples is None else swept_samples,
                    geometry=({k: v.index_select(1, indices) for k, v in contact_geometry.items()}
                              if contact_geometry is not None else None),
                )
                corrected, corrected_omega, applied_gate, gate, auxiliary, evaluated = _masked_pair_update(
                    pair_model, pair_start, pair_current, pair_omega,
                    pair_physical, pair_mass, dt, active, hard_gate,
                )
                if report is not None:
                    # No invented model gate for skipped samples.
                    for local, original in enumerate(evaluated.tolist()):
                        record_aux = {key: value[local:local+1] for key, value in auxiliary.items()}
                        record_aux.update({key: value[original:original+1] for key, value in contact_aux.items()})
                        _record_pair(report["pairs"], (i, j), gate[local:local+1], record_aux,
                                     contact_aux["contact_retained"][original:original+1], batch_offset=original)
                    for original in (~active).nonzero(as_tuple=True)[0].tolist():
                        report["skipped_pairs"].append({"objects": [i,j], "batch_index": original,
                            "reason": "contact_mask_false", "network_evaluated": False})
                if objects == 2:
                    # Inactive samples bypass the network and rigid-fit roundoff.
                    current, next_omega = corrected, corrected_omega
                else:
                    current[:, i], current[:, j] = corrected[:, 0], corrected[:, 1]
                    next_omega[:, i], next_omega[:, j] = corrected_omega[:, 0], corrected_omega[:, 1]
                step_dt = dt.reshape(-1).to(remaining).expand_as(remaining)
                pair_hold[(i, j)] = (
                    active.to(remaining)
                    if broad_phase_mode in ("proximity_window", "adaptive_window")
                    else torch.where(
                        contact_aux["contact_entered"] & (applied_gate > 0),
                        torch.full_like(remaining, contact_hold_time),
                        (remaining - step_dt).clamp_min(0),
                    ) * active.to(remaining)
                )
        elif pair_model is not None and objects > 1 and broad_phase_mode == "toi":
            current, next_omega = _toi_ordered_pair_updates(
                pair_model,
                history[:, :, -1],
                current,
                next_omega,
                physical,
                mass,
                dt,
                hard_gate,
                report,
            )
        elif pair_model is not None and objects > 1:
            start = history[:, :, -1]
            for i, j in itertools.combinations(range(objects), 2):
                indices = torch.tensor([i, j], device=history.device)
                remaining = pair_hold.get(
                    (i, j), torch.zeros(batch, device=history.device)
                )
                corrected, corrected_omega, gate, auxiliary = pair_model(
                    start.index_select(1, indices), start.index_select(1, indices),
                    current.index_select(1, indices), next_omega.index_select(1, indices),
                    physical.index_select(1, indices), mass.index_select(1, indices), dt,
                    hard_gate=hard_gate,
                    broad_phase_mode=broad_phase_mode,
                    broad_phase_scale=broad_phase_scale,
                    swept_samples=swept_samples,
                    force_broad_phase=remaining > 0.0,
                    return_aux=True,
                )
                if report is not None:
                    _record_pair(report["pairs"], (i, j), gate, auxiliary, remaining > 0.0)
                current[:, i], current[:, j] = corrected[:, 0], corrected[:, 1]
                next_omega[:, i], next_omega[:, j] = corrected_omega[:, 0], corrected_omega[:, 1]
                if broad_phase_hold_time > 0.0:
                    step_dt = dt.reshape(-1).to(remaining)
                    if step_dt.numel() == 1:
                        step_dt = step_dt.expand_as(remaining)
                    pair_hold[(i, j)] = torch.where(
                        auxiliary["broad_phase_trigger"],
                        torch.full_like(remaining, broad_phase_hold_time),
                        torch.clamp(remaining - step_dt, min=0.0),
                    )
        history = torch.cat((history, current[:, :, None]), dim=2)
        history = history[:, :, -self_model.history :]
        omega = next_omega
        positions.append(current)
        if pair_reports is not None:
            pair_reports.append(report)
    return torch.stack(positions, 2), omega
