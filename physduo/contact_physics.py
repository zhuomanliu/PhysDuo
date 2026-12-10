"""Differentiable sampled-solid and material-contact velocity objectives."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as functional

from .collision_geometry import CollisionAsset, align_asset, fit_rigid, read_collision_asset
from .geometry_events import union_distance


@lru_cache(maxsize=16)
def _asset(path: str):
    return read_collision_asset(path)


class ContactGeometry:
    def __init__(self, objects: str, *, world_scale: float, points: int,
                 point_seed: int, samples: int = 256, max_faces: int = 2160,
                 max_components: int = 76, contact_band_m: float = 0.01,
                 normal_min_gap_m: float = 1e-5, point_sampling: str = "random",
                 approach_band_m: float | None = None, independent_precontact: bool = False):
        self.objects = Path(objects)
        if not self.objects.is_dir():
            raise FileNotFoundError(self.objects)
        if min(world_scale, points, samples, max_faces, max_components,
               contact_band_m, normal_min_gap_m) <= 0 or normal_min_gap_m >= contact_band_m:
            raise ValueError("invalid contact geometry scales or sizes")
        self.world_scale, self.points, self.point_seed = world_scale, points, point_seed
        self.point_sampling = point_sampling
        self.samples, self.max_faces, self.max_components = samples, max_faces, max_components
        self.contact_band = contact_band_m * world_scale
        self.normal_min_gap = normal_min_gap_m * world_scale
        if approach_band_m is not None and approach_band_m <= contact_band_m:
            raise ValueError("approach band must exceed contact band")
        self.approach_band = None if approach_band_m is None else approach_band_m * world_scale
        self.independent_precontact = independent_precontact
        self._cache = {}

    def _load(self, path: Path):
        from .data import point_sample_indices

        key = str(path)
        if key in self._cache:
            return self._cache[key]
        with h5py.File(path) as handle:
            scale = self.world_scale / float(handle["norm_coeffs/scale"][()])
            trajectory = np.asarray(handle["x"], dtype=np.float64) * scale
            name = handle["asset_id"][()].decode()
            asset, residual = align_asset(
                _asset(str(self.objects / name / "collision_geometry.obj")),
                np.asarray(handle["mesh_vertex_indices"]),
                trajectory[0, np.asarray(handle["point_source"]) == 1],
                tolerance=1e-5 * self.world_scale,
            )
        indices = point_sample_indices(
            trajectory[0], self.points, method=self.point_sampling, seed=self.point_seed,
        ).numpy()
        reference = trajectory[0, indices]
        center = reference.mean(0)
        centered = reference - center
        if np.linalg.matrix_rank(centered) != 3:
            raise ValueError(f"degenerate geometry reference: {path}")
        planes = np.concatenate(asset.equations)
        component_ids = np.concatenate([
            np.full(len(equations), index) for index, equations in enumerate(asset.equations)
        ])
        if len(planes) > self.max_faces or len(asset.components) > self.max_components:
            raise ValueError(f"geometry padding too small for {name}")
        packed_planes = np.zeros((self.max_faces, 4), dtype=np.float32)
        packed_planes[:len(planes)] = planes
        packed_planes[:len(planes), 3] += planes[:, :3] @ center
        packed_ids = np.zeros(self.max_faces, dtype=np.int64)
        packed_ids[:len(planes)] = component_ids
        face_mask = np.arange(self.max_faces) < len(planes)
        component_mask = np.arange(self.max_components) < len(asset.components)
        candidates = np.concatenate((asset.vertices, trajectory[0]))
        selected = np.random.default_rng(self.point_seed).choice(
            len(candidates), min(self.samples, len(candidates)), replace=False,
        )
        query = np.zeros((self.samples, 3), dtype=np.float32)
        query[:len(selected)] = candidates[selected] - center
        sample_mask = np.arange(self.samples) < len(selected)
        tensors = {
            "geometry_world_scale": torch.tensor(self.world_scale),
            "geometry_reference": torch.from_numpy(reference.astype(np.float32)),
            "geometry_inverse": torch.from_numpy(np.linalg.pinv(centered).astype(np.float32)),
            "geometry_samples": torch.from_numpy(query),
            "geometry_sample_mask": torch.from_numpy(sample_mask),
            "geometry_planes": torch.from_numpy(packed_planes),
            "geometry_face_ids": torch.from_numpy(packed_ids),
            "geometry_face_mask": torch.from_numpy(face_mask),
            "geometry_component_mask": torch.from_numpy(component_mask),
        }
        if self.independent_precontact:
            # Duplicate shared vertices across components for compact, padded
            # convex-union topology. This does not change the depth samples.
            vertices = np.concatenate([asset.vertices[part] - center for part in asset.components])
            ids = np.concatenate([np.full(len(part), i) for i, part in enumerate(asset.components)])
            capacity = self.max_faces * 3
            if len(vertices) > capacity:
                raise ValueError("independent precontact vertex padding too small")
            packed = np.zeros((capacity, 3), dtype=np.float32)
            packed[:len(vertices)] = vertices
            packed_ids = np.full(capacity, -1, dtype=np.int64)
            packed_ids[:len(ids)] = ids
            tensors["precontact_vertices"] = torch.from_numpy(packed)
            tensors["precontact_vertex_components"] = torch.from_numpy(packed_ids)
        value = (asset, trajectory[:, indices], tensors, residual)
        if len(self._cache) >= 16:
            self._cache.pop(next(iter(self._cache)))
        self._cache[key] = value
        return value

    def sample(self, paths: list[Path], current: int, stride: int, raw_dt: float,
               *, intervals: int = 2) -> dict:
        loaded = [self._load(path) for path in paths]
        if len(loaded) != 2:
            raise ValueError("contact geometry requires two objects")
        tensors = {key: torch.stack([obj[2][key] for obj in loaded]) for key in loaded[0][2]}
        start = max(0, current - stride)
        end = current + intervals * stride
        poses = [fit_rigid(np.broadcast_to(cloud[0], cloud[start:end + 1].shape),
                           cloud[start:end + 1]) for _, cloud, _, _ in loaded]
        contact_points, contact_normals, normal_velocities, valid, gaps, present = [], [], [], [], [], []
        approach_points, approach_normals, approach_velocities, approach_valid, approach_gaps = [], [], [], [], []
        separated_intervals = []
        for interval in range(intervals):
            first = current + interval * stride
            last = first + stride
            closest = None
            has_contact = False
            separated = True
            approach_witness = None
            for frame in range(first, last + 1):
                pose = [(rotation[frame - start], translation[frame - start]) for rotation, translation in poses]
                result = union_distance(
                    loaded[0][0], loaded[1][0], *pose,
                    cutoff=self.approach_band or self.contact_band, tolerance=self.normal_min_gap * 0.1,
                )
                separated = separated and result["lower_m"] > self.contact_band
                separated = separated and not (result["upper_m"] is not None
                                               and result["upper_m"] <= self.contact_band)
                if (self.approach_band is not None and result["converged"]
                        and result["normal"] is not None and result["upper_m"] is not None
                        and self.contact_band < result["upper_m"] <= self.approach_band):
                    if approach_witness is None or result["upper_m"] < approach_witness[1]["upper_m"]:
                        approach_witness = (frame, result)
                if result["upper_m"] is not None and result["upper_m"] <= self.contact_band:
                    has_contact = True
                    if (result["converged"] and result["normal"] is not None
                            and result["upper_m"] >= self.normal_min_gap):
                        if closest is None or result["upper_m"] < closest[1]["upper_m"]:
                            closest = (frame, result)
            if has_contact and closest is None:
                for frame in range(first - 1, start - 1, -1):
                    pose = [(rotation[frame - start], translation[frame - start]) for rotation, translation in poses]
                    result = union_distance(
                        loaded[0][0], loaded[1][0], *pose,
                        cutoff=self.contact_band, tolerance=self.normal_min_gap * 0.1,
                    )
                    if (result["converged"] and result["normal"] is not None
                            and result["upper_m"] is not None
                            and self.normal_min_gap <= result["upper_m"] <= self.contact_band):
                        closest = (frame, result)
                        break
            material = np.zeros((2, 3), dtype=np.float32)
            normal = np.zeros(3, dtype=np.float32)
            velocity = 0.0
            gap = -1.0
            if has_contact and closest is not None:
                frame, result = closest
                normal = np.asarray(result["normal"], dtype=np.float32)
                displacements = []
                for obj, witness in enumerate((result["witness_first"], result["witness_second"])):
                    rotation, translation = poses[obj]
                    reference_point = (witness - translation[frame - start]) @ rotation[frame - start]
                    center = loaded[obj][1][0].mean(0)
                    material[obj] = reference_point - center
                    begin_point = reference_point @ rotation[first - start].T + translation[first - start]
                    end_point = reference_point @ rotation[last - start].T + translation[last - start]
                    displacements.append(end_point - begin_point)
                velocity = float((displacements[1] - displacements[0]) @ normal
                                 / (stride * raw_dt * self.world_scale))
                gap = float(result["upper_m"] / self.world_scale)
            contact_points.append(material)
            separated_intervals.append(separated)
            contact_normals.append(normal)
            normal_velocities.append(velocity)
            valid.append(has_contact and closest is not None)
            present.append(has_contact)
            gaps.append(gap)
            if self.approach_band is not None:
                material, normal, velocity = self._material_velocity(
                    approach_witness, loaded, poses, start, first, last, stride * raw_dt,
                )
                approach_points.append(material)
                approach_normals.append(normal)
                approach_velocities.append(velocity)
                approach_valid.append(separated and approach_witness is not None)
                approach_gaps.append(float(approach_witness[1]["upper_m"] / self.world_scale)
                                     if approach_witness is not None else -1.0)
        tensors.update({
            "contact_material_points": torch.from_numpy(np.stack(contact_points)),
            "contact_normals": torch.from_numpy(np.stack(contact_normals)),
            "contact_normal_target_m_s": torch.tensor(normal_velocities, dtype=torch.float32),
            "contact_normal_valid": torch.tensor(valid),
            "contact_present": torch.tensor(present),
            "contact_witness_gap_m": torch.tensor(gaps, dtype=torch.float32),
        })
        if self.approach_band is not None:
            tensors.update({
                "approach_material_points": torch.from_numpy(np.stack(approach_points)),
                "approach_normals": torch.from_numpy(np.stack(approach_normals)),
                "approach_normal_target_m_s": torch.tensor(approach_velocities, dtype=torch.float32),
                "approach_separated_valid": torch.tensor(approach_valid),
                "approach_witness_gap_m": torch.tensor(approach_gaps, dtype=torch.float32),
            })
        if self.independent_precontact:
            # Certification does not require a GT witness inside the old 10cm band.
            tensors["independent_gt_separated"] = torch.tensor(separated_intervals, dtype=torch.bool)
        return tensors

    def _material_velocity(self, witness, loaded, poses, start, first, last, dt):
        material = np.zeros((2, 3), dtype=np.float32)
        normal = np.zeros(3, dtype=np.float32)
        velocity = 0.0
        if witness is not None:
            frame, result = witness
            normal = np.asarray(result["normal"], dtype=np.float32)
            displacements = []
            for obj, point in enumerate((result["witness_first"], result["witness_second"])):
                rotation, translation = poses[obj]
                reference_point = (point - translation[frame - start]) @ rotation[frame - start]
                material[obj] = reference_point - loaded[obj][1][0].mean(0)
                begin_point = reference_point @ rotation[first - start].T + translation[first - start]
                end_point = reference_point @ rotation[last - start].T + translation[last - start]
                displacements.append(end_point - begin_point)
            velocity = float((displacements[1] - displacements[0]) @ normal / (dt * self.world_scale))
        return material, normal, velocity


@torch.no_grad()
def predicted_precontact_witness(start: torch.Tensor, tensor: dict, eligible: torch.Tensor,
                                 *, world_scale: float, band_m: float,
                                 min_gap_m: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Detached convex witnesses in the predicted pose; transport stays differentiable."""
    material = start.new_zeros((len(start), 2, 1, 3), dtype=torch.float32)
    normal = start.new_zeros((len(start), 3), dtype=torch.float32)
    valid = torch.zeros(len(start), device=start.device, dtype=torch.bool)
    selected = eligible.nonzero().flatten().tolist()
    if not selected:
        return material, normal, valid
    transform, center = material_pose(start.float(), tensor)
    transforms = transform[selected].cpu().numpy().astype(np.float64)
    centers = center[selected].cpu().numpy().astype(np.float64)
    vertices = tensor["precontact_vertices"][selected].cpu().numpy()
    ids = tensor["precontact_vertex_components"][selected].cpu().numpy()
    for local, batch in enumerate(selected):
        assets = [CollisionAsset(vertices[local, obj],
                  [np.flatnonzero(ids[local, obj] == i) for i in np.unique(ids[local, obj]) if i >= 0], [])
                  for obj in range(2)]
        poses = [(transforms[local, obj].T, centers[local, obj]) for obj in range(2)]
        witness = union_distance(*assets, *poses, cutoff=band_m * world_scale,
                                 tolerance=1e-6 * world_scale)
        if (not witness["converged"] or witness["normal"] is None
                or witness["upper_m"] is None or witness["lower_m"] <= min_gap_m * world_scale
                or witness["upper_m"] > band_m * world_scale):
            continue
        for obj, point in enumerate((witness["witness_first"], witness["witness_second"])):
            local_point = np.linalg.solve(transforms[local, obj].T, point - centers[local, obj])
            material[batch, obj, 0] = torch.as_tensor(local_point, device=start.device, dtype=torch.float32)
        normal[batch] = torch.as_tensor(witness["normal"], device=start.device, dtype=torch.float32)
        valid[batch] = True
    return material, normal, valid


def material_pose(state: torch.Tensor, tensor: dict) -> tuple[torch.Tensor, torch.Tensor]:
    centered = state - state.mean(2, keepdim=True)
    transform = tensor["geometry_inverse"].to(state) @ centered
    return transform, state.mean(2)


def transport(material: torch.Tensor, transform: torch.Tensor, center: torch.Tensor) -> torch.Tensor:
    return material @ transform + center[:, :, None]


def solid_depths(state: torch.Tensor, tensor: dict) -> torch.Tensor:
    transform, center = material_pose(state, tensor)
    world = transport(tensor["geometry_samples"].to(state), transform, center)
    depths = []
    for source, receiver in ((0, 1), (1, 0)):
        local = (world[:, source] - center[:, receiver, None]) @ transform[:, receiver].transpose(-2, -1)
        planes = tensor["geometry_planes"][:, receiver].to(state)
        values = local @ planes[:, :, :3].transpose(-2, -1) + planes[:, None, :, 3]
        values = values.masked_fill(~tensor["geometry_face_mask"][:, receiver, None], -torch.inf)
        component_count = tensor["geometry_component_mask"].shape[-1]
        components = state.new_full((*local.shape[:2], component_count), -torch.inf)
        indices = tensor["geometry_face_ids"][:, receiver, None].expand_as(values)
        components = components.scatter_reduce(2, indices, values, reduce="amax", include_self=True)
        components = components.masked_fill(~tensor["geometry_component_mask"][:, receiver, None], torch.inf)
        field = components.amin(-1)
        depths.append((-field).clamp_min(0) * tensor["geometry_sample_mask"][:, source])
    return torch.stack(depths, dim=1)


def contact_physics_loss(start: torch.Tensor, prediction: torch.Tensor, target: torch.Tensor,
                         tensor: dict, interval: int, config: dict, world_scale: float,
                         *, recovery: torch.Tensor | None = None) -> dict:
    with torch.autocast(device_type=prediction.device.type, enabled=False):
        prediction, start = prediction.float(), start.float()
        depth = solid_depths(prediction, tensor) / world_scale
        with torch.no_grad():
            gt_depth = solid_depths(target.float(), tensor) / world_scale
        tolerance = float(config.get("penetration_tolerance_m", 0.001))
        excess = (depth - gt_depth - tolerance).clamp_min(0)
        length_scale = float(config.get("penetration_scale_m", 0.01))
        if min(tolerance, length_scale) < 0 or length_scale == 0:
            raise ValueError("invalid penetration scales")
        squared = (excess / length_scale).square()
        sample_mask = tensor["geometry_sample_mask"]
        average = squared.sum(-1) / sample_mask.sum(-1).clamp_min(1)
        penetration = 0.5 * (average + squared.amax(-1)).mean()
        begin_transform, begin_center = material_pose(start, tensor)
        end_transform, end_center = material_pose(prediction, tensor)
        material = tensor["contact_material_points"][:, interval, :, None].float()
        begin_point = transport(material, begin_transform, begin_center).squeeze(2)
        end_point = transport(material, end_transform, end_center).squeeze(2)
        point_velocity = (end_point - begin_point) / (tensor["dt"][:, None, None] * world_scale)
        normal_velocity = ((point_velocity[:, 1] - point_velocity[:, 0])
                           * tensor["contact_normals"][:, interval]).sum(-1)
        normal_target = tensor["contact_normal_target_m_s"][:, interval]
        valid = tensor["contact_normal_valid"][:, interval]
        speed_scale = float(config.get("normal_speed_scale_m_s", 1.0))
        if speed_scale <= 0:
            raise ValueError("normal speed scale must be positive")
        velocity_error = functional.smooth_l1_loss(
            normal_velocity / speed_scale, normal_target / speed_scale,
            reduction="none", beta=float(config.get("normal_beta", 0.1)),
        )
        normal_loss = (velocity_error * valid).sum() / valid.sum().clamp_min(1)
        normal_mae = ((normal_velocity - normal_target).abs() * valid).sum() / valid.sum().clamp_min(1)
        metrics = {
            "penetration": penetration, "normal_velocity": normal_loss,
            "normal_valid_fraction": valid.float().mean(), "normal_mae_m_s": normal_mae,
            "depth_max_m": depth.amax(), "depth_excess_mean_m": excess.mean(),
            "penetrating_fraction": (depth.amax(-1).amax(-1) > tolerance).float().mean(),
        }
        if float(config.get("approach_velocity_weight", 0)) > 0:
            material = tensor["approach_material_points"][:, interval, :, None].float()
            begin_point = transport(material, begin_transform, begin_center).squeeze(2)
            end_point = transport(material, end_transform, end_center).squeeze(2)
            velocity = (end_point - begin_point) / (tensor["dt"][:, None, None] * world_scale)
            normal_speed = ((velocity[:, 1] - velocity[:, 0])
                            * tensor["approach_normals"][:, interval]).sum(-1)
            target_speed = tensor["approach_normal_target_m_s"][:, interval]
            approaching = tensor["approach_separated_valid"][:, interval].bool()
            approaching = approaching & (target_speed < -float(config.get("approach_min_speed_m_s", 0.05)))
            if recovery is not None:
                approaching = approaching & ~recovery.bool()
            margin = float(config.get("approach_velocity_margin_m_s", 0.05))
            if margin < 0:
                raise ValueError("approach velocity margin must be nonnegative")
            early_excess = (normal_speed - target_speed - margin).clamp_min(0) / speed_scale
            early_error = functional.smooth_l1_loss(
                early_excess, torch.zeros_like(early_excess), reduction="none",
                beta=float(config.get("normal_beta", 0.1)),
            )
            metrics.update({
                "approach_velocity": (early_error * approaching).sum() / approaching.sum().clamp_min(1),
                "approach_valid_fraction": approaching.float().mean(),
                "approach_early_outward_fraction": ((normal_speed > margin) & approaching).float().mean(),
            })
        return metrics
