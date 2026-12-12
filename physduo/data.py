"""HDF5 trajectory loading for Self, Pair, and MOVi variants."""

from __future__ import annotations

import re
import itertools
import random
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from .models.geometry import angular_velocity, farthest_point_indices
from .contact_targets import event_targets, impulse_candidates, proximity_window_targets

_OBJECT_FILE = re.compile(r"^(?P<scene>.+)_(?P<object>\d+)\.h5$")


def _scalar(handle: h5py.File, key: str, default: float) -> float:
    return float(np.asarray(handle[key]).reshape(-1)[0]) if key in handle else default


def initial_velocity(handle: h5py.File, coordinate_scale: float) -> np.ndarray:
    """Read initial velocity in model coordinates from either released H5 format."""
    # Full-mesh exports store scene-normalized initial velocity as drag_force.
    key = "velocities" if "velocities" in handle else "drag_force"
    velocity = (
        np.asarray(handle[key], dtype=np.float32).reshape(-1, 3)[0]
        if key in handle else np.zeros(3, dtype=np.float32)
    )
    return velocity * coordinate_scale


def _read_scene_list(path: str | Path) -> list[str]:
    scene_list_path = Path(path)
    scenes = [
        line.strip() for line in scene_list_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if len(scenes) != len(set(scenes)):
        raise ValueError(f"scene list contains duplicates: {scene_list_path}")
    return scenes


def point_sample_indices(
    first_frame: np.ndarray | torch.Tensor,
    count: int,
    *,
    method: str = "random",
    seed: int = 0,
) -> torch.Tensor:
    """Return the deterministic point subset used throughout a trajectory."""
    points = torch.as_tensor(first_frame, dtype=torch.float32)
    if count > points.shape[0]:
        raise ValueError(f"cannot sample {count} points from {points.shape[0]}")
    if method == "random":
        values = np.random.default_rng(seed=seed).choice(
            points.shape[0], count, replace=False
        )
        return torch.from_numpy(values.astype(np.int64, copy=False))
    if method == "fps":
        return farthest_point_indices(points[None], count)[0]
    raise ValueError("point sampling must be 'random' or 'fps'")


def force_conditions(
    handle: h5py.File,
    *,
    coordinate_scale: float,
    initial_velocity: np.ndarray,
    mass: float,
    reference_dt: float,
    center: np.ndarray,
    gravity: float,
    max_forces: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Build the released model's padded impulse and application-point tokens."""
    force = np.zeros((max_forces, 3), dtype=np.float32)
    drag_point = np.zeros_like(force)
    next_slot = 0
    if "vol" in handle and ("drag_force" in handle or "velocities" in handle):
        volume = np.asarray(handle["vol"], dtype=np.float32) * coordinate_scale**3
        mask = (
            np.asarray(handle["drag_mask"], dtype=bool).reshape(-1, volume.size)[0]
            if "drag_mask" in handle
            else np.ones(volume.size, dtype=bool)
        )
        if mask.any():
            masked_volume = float(volume[mask].sum())
            mask_ratio = masked_volume / max(float(volume.sum()), 1e-12)
            mean_masked_volume = masked_volume / int(mask.sum())
            coefficient = 9.8 * 1000.0 * mean_masked_volume / max(mask_ratio, 1e-12)
            force[0] = initial_velocity * (mass / reference_dt) / max(coefficient, 1e-12)
            drag_point[0] = (
                np.asarray(handle["drag_point"], dtype=np.float32).reshape(-1, 3)[0]
                * coordinate_scale
                if "drag_point" in handle else center
            )
            next_slot = 1
    if next_slot < max_forces and gravity:
        force[next_slot, 2] = -9.81
        drag_point[next_slot] = center
    return force, drag_point


class TrajectoryDataset(Dataset):
    """Load scene trajectories from the released per-object HDF5 format.

    The loader groups ``<scene>_<object>.h5`` files into scenes. ``mode='self'``
    exposes one object per sample; ``mode='pair'`` exposes exactly two. MOVi-A,
    MOVi-B and MOVi-S use the same pair path and only change ``root``.
    """

    def __init__(
        self,
        root: str | Path,
        mode: str,
        split: str = "train",
        points: int = 128,
        history: int = 8,
        strides: tuple[int, ...] = (1, 5, 10),
        raw_dt: float = 0.00417,
        world_scale: float = 0.125,
        reference_dt: float = 0.0417,
        seed: int = 0,
        point_sampling: str = "random",
        point_seed: int = 0,
        scene_list: str | Path | None = None,
        test_scene_list: str | Path | None = None,
        collision_sampling: tuple[float, float, float] | None = None,
        collision_bias_probability: float = 1.0,
        impact_radius: int = 2,
        contact_proximity_scale: float = 0.03,
        contact_power: float = 1.5,
        contact_neighbor_weight: float = 0.25,
        contact_target_mode: str = "legacy",
        contact_event_max_gap: float = 0.02,
        contact_window_enter_gap_m: float = 0.02,
        contact_window_exit_gap_m: float = 0.03,
        precontact_lead_raw_frames: tuple[int, int] | None = None,
        rollout_steps: int = 1,
        selection_rollout_steps: int | None = None,
        contact_geometry: dict | None = None,
    ) -> None:
        self.root = Path(root)
        if mode not in {"self", "pair", "scene"}:
            raise ValueError("mode must be 'self', 'pair', or 'scene'")
        if not self.root.is_dir():
            raise FileNotFoundError(f"dataset directory not found: {self.root}")
        self.mode, self.points, self.history = mode, points, history
        self.strides, self.raw_dt = strides, raw_dt
        self.world_scale, self.reference_dt = world_scale, reference_dt
        self.point_sampling, self.point_seed = point_sampling, int(point_seed)
        if self.point_sampling not in {"random", "fps"}:
            raise ValueError("point_sampling must be 'random' or 'fps'")
        self.collision_sampling = collision_sampling
        self.collision_bias_probability = float(collision_bias_probability)
        self.impact_radius = int(impact_radius)
        if precontact_lead_raw_frames is not None and (len(precontact_lead_raw_frames) != 2
                or not 0 < precontact_lead_raw_frames[0] < precontact_lead_raw_frames[1]):
            raise ValueError("precontact lead window must contain increasing positive raw frames")
        self.precontact_lead_raw_frames = precontact_lead_raw_frames
        self.contact_proximity_scale = float(contact_proximity_scale)
        self.contact_power = float(contact_power)
        self.contact_neighbor_weight = float(contact_neighbor_weight)
        if contact_target_mode not in {"legacy", "event_proxy", "event_window", "geometry_window", "decoupled_window"}:
            raise ValueError("unknown contact_target_mode")
        if contact_event_max_gap <= 0:
            raise ValueError("contact_event_max_gap must be positive")
        if not 0 < contact_window_enter_gap_m < contact_window_exit_gap_m:
            raise ValueError("contact window requires 0 < enter_gap_m < exit_gap_m")
        self.contact_target_mode = contact_target_mode
        self.contact_event_max_gap = float(contact_event_max_gap)
        self.contact_window_enter_gap_m = float(contact_window_enter_gap_m)
        self.contact_window_exit_gap_m = float(contact_window_exit_gap_m)
        if rollout_steps not in (1, 2, 4, 8) or (rollout_steps > 1 and mode != "pair"):
            raise ValueError("multi-step rollout requires pair mode and 2, 4 or 8 steps")
        self.rollout_steps = rollout_steps
        self.selection_rollout_steps = rollout_steps if selection_rollout_steps is None else int(selection_rollout_steps)
        if self.selection_rollout_steps < rollout_steps:
            raise ValueError("selection horizon must cover rollout horizon")
        self.contact_geometry = None
        if contact_geometry is not None:
            if mode != "pair" or rollout_steps not in (2, 4, 8):
                raise ValueError("contact geometry requires multi-step pair training")
            from .contact_physics import ContactGeometry

            self.contact_geometry = ContactGeometry(
                contact_geometry["objects"], world_scale=world_scale, points=points,
                point_seed=self.point_seed, point_sampling=self.point_sampling,
                samples=int(contact_geometry.get("samples", 256)),
                max_faces=int(contact_geometry.get("max_faces", 2160)),
                max_components=int(contact_geometry.get("max_components", 76)),
                contact_band_m=float(contact_geometry.get("contact_band_m", 0.01)),
                normal_min_gap_m=float(contact_geometry.get("normal_min_gap_m", 1e-5)),
                approach_band_m=contact_geometry.get("approach_band_m"),
                independent_precontact=bool(contact_geometry.get("independent_precontact", False)),
            )
        self._contact_cache: dict[tuple[str, str, int], tuple[np.ndarray, np.ndarray, int]] = {}
        self._event_cache: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
        self._window_cache: dict[tuple[str, str, int], np.ndarray] = {}
        self._gap_cache: dict[tuple[str, str], np.ndarray] = {}
        if collision_sampling is not None:
            if mode != "pair" or len(collision_sampling) != 3:
                raise ValueError("collision_sampling requires pair mode and three probabilities")
            if not np.isclose(sum(collision_sampling), 1.0):
                raise ValueError("collision_sampling probabilities must sum to one")
            if not 0.0 <= self.collision_bias_probability <= 1.0:
                raise ValueError("collision_bias_probability must be in [0, 1]")
        grouped: dict[str, list[Path]] = {}
        for path in sorted(self.root.glob("*.h5")):
            match = _OBJECT_FILE.match(path.name)
            scene = match.group("scene") if match else path.stem
            grouped.setdefault(scene, []).append(path)
        test_scenes = set(_read_scene_list(test_scene_list)) if test_scene_list else set()
        missing_test = test_scenes - grouped.keys()
        if missing_test:
            raise ValueError(
                f"test scene list {test_scene_list} contains {len(missing_test)} missing scenes; "
                f"first missing scene: {sorted(missing_test)[0]}"
            )
        if scene_list is not None:
            scene_list_path = Path(scene_list)
            requested = _read_scene_list(scene_list_path)
            missing = [scene for scene in requested if scene not in grouped]
            if missing:
                raise ValueError(
                    f"scene list {scene_list_path} contains {len(missing)} missing scenes; "
                    f"first missing scene: {missing[0]}"
                )
            overlap = test_scenes.intersection(requested)
            if overlap:
                raise ValueError(
                    f"scene list {scene_list_path} overlaps the test split; "
                    f"first overlapping scene: {sorted(overlap)[0]}"
                )
            scene_groups = [(scene, grouped[scene]) for scene in requested]
        else:
            scene_groups = list(grouped.items())
            random.Random(seed).shuffle(scene_groups)
            held_out = min(100, max(1, len(scene_groups) // 10)) if len(scene_groups) > 1 else 0
            if split == "train" and held_out:
                scene_groups = scene_groups[:-held_out]
            elif split != "train" and held_out:
                scene_groups = scene_groups[-held_out:]
            scene_groups = [item for item in scene_groups if item[0] not in test_scenes]
        samples = []
        for scene, paths in scene_groups:
            paths.sort(key=lambda p: int(_OBJECT_FILE.match(p.name).group("object")) if _OBJECT_FILE.match(p.name) else 0)
            if mode == "self":
                samples.extend((scene, [path]) for path in paths)
            elif mode == "pair" and len(paths) >= 2:
                samples.extend((scene, list(pair)) for pair in itertools.combinations(paths, 2))
            elif mode == "scene" and len(paths) >= 2:
                samples.append((scene, paths))
        self.samples = samples
        self.split = split

    def __len__(self) -> int:
        return len(self.samples)

    def _pair_contact_scores(
        self, paths: list[Path], stride: int,
    ) -> tuple[np.ndarray, np.ndarray, int]:
        key = (str(paths[0]), str(paths[1]), int(stride))
        if key in self._contact_cache:
            return self._contact_cache[key]
        if self.contact_target_mode in {"event_window", "geometry_window", "decoupled_window"}:
            return self._pair_window_scores(paths, stride)
        if self.contact_target_mode == "event_proxy":
            return self._pair_event_scores(paths, stride)
        trajectories = []
        for path in paths:
            with h5py.File(path, "r") as handle:
                trajectories.append(np.asarray(handle["x"], dtype=np.float32))
        length = min(value.shape[0] for value in trajectories)
        a, b = trajectories[0][:length], trajectories[1][:length]
        if length <= 2 * stride:
            raise ValueError(f"pair trajectory is too short for stride {stride}")
        relative = b.mean(axis=1) - a.mean(axis=1)
        delta_relative = relative[2 * stride:] - 2 * relative[stride:-stride] + relative[:-2 * stride]
        current_a, current_b = a[stride:-stride], b[stride:-stride]
        a_min, a_max = current_a.min(axis=1), current_a.max(axis=1)
        b_min, b_max = current_b.min(axis=1), current_b.max(axis=1)
        separation = np.maximum(np.maximum(b_min - a_max, a_min - b_max), 0.0)
        gap = np.linalg.norm(separation, axis=-1)
        scale = 0.5 * (
            np.linalg.norm(a_max - a_min, axis=-1)
            + np.linalg.norm(b_max - b_min, axis=-1)
        )
        scale = np.maximum(scale, 1e-6)
        score = np.linalg.norm(delta_relative, axis=-1) / scale
        score *= np.exp(-gap / np.maximum(self.contact_proximity_scale * scale, 1e-6))
        normalized = score / max(float(score.max()), 1e-8)
        base = normalized ** self.contact_power
        neighbor_offset = min(stride, base.size)
        previous = np.concatenate((base[:neighbor_offset], base[:-neighbor_offset]))
        following = np.concatenate((base[neighbor_offset:], base[-neighbor_offset:]))
        target = np.maximum.reduce(
            (base, self.contact_neighbor_weight * previous, self.contact_neighbor_weight * following)
        ).astype(np.float32)
        target_indices = np.arange(stride, length - stride, dtype=np.int64)
        peak = int(target_indices[int(np.argmax(score))])
        result = target_indices, target, peak
        self._contact_cache[key] = result
        return result

    def _pair_event_scores(
        self, paths: list[Path], stride: int,
    ) -> tuple[np.ndarray, np.ndarray, int]:
        key = (str(paths[0]), str(paths[1]))
        if key not in self._event_cache:
            from scipy.spatial import cKDTree

            positions, velocities, masses = [], [], []
            for path in paths:
                with h5py.File(path, "r") as handle:
                    scale = _scalar(handle, "norm_coeffs/scale", 1.0)
                    if "world_positions" in handle and "world_velocities" in handle:
                        position = np.asarray(handle["world_positions"], dtype=np.float64)
                        velocity = np.asarray(handle["world_velocities"], dtype=np.float64)
                    else:
                        # MOVi H5 files store material points but omit the rigid-body
                        # world pose.  Their point coordinates use the same scene
                        # normalization as the Pair data, so the point-cloud centroid
                        # divided by scene scale preserves relative world positions.
                        # Event labels only consume pair-relative position/velocity;
                        # the common scene translation therefore cancels exactly.
                        position = np.asarray(handle["x"], dtype=np.float64).mean(axis=1) / scale
                        velocity = np.gradient(position, self.raw_dt, axis=0)
                    positions.append(position)
                    velocities.append(velocity)
                    masses.append(
                        float(np.asarray(handle["mass"]).mean()) if "mass" in handle
                        else float(np.asarray(handle["vol"]).sum()) / scale ** 3 * 1000.0
                    )
            length = min(map(len, positions + velocities))
            positions_array = np.stack([value[:length] for value in positions])
            velocities_array = np.stack([value[:length] for value in velocities])
            offsets = positions_array[1] - positions_array[0]
            normals = offsets / np.maximum(np.linalg.norm(offsets, axis=-1, keepdims=True), 1e-8)
            radial_speed = np.sum((velocities_array[1] - velocities_array[0]) * normals, axis=-1)
            candidates = impulse_candidates(positions_array, velocities_array, np.asarray(masses))
            impacts = []
            if candidates.size:
                with h5py.File(paths[0], "r") as first, h5py.File(paths[1], "r") as second:
                    coordinate_scale = self.world_scale / _scalar(first, "norm_coeffs/scale", 1.0)
                    for index in candidates:
                        first_points = np.asarray(first["x"][index], dtype=np.float32)
                        second_points = np.asarray(second["x"][index], dtype=np.float32)
                        gap = cKDTree(first_points).query(second_points, k=1)[0].min()
                        if gap * coordinate_scale <= self.contact_event_max_gap:
                            impacts.append(index)
            self._event_cache[key] = (np.asarray(impacts, dtype=np.int64), radial_speed)
        impacts, radial_speed = self._event_cache[key]
        labels = event_targets(len(radial_speed), stride, impacts, radial_speed)
        valid, target = labels["current"], labels["target"]
        peak = int(impacts[0] - stride) if impacts.size else int(valid[len(valid) // 2])
        result = valid, target, int(np.clip(peak, valid[0], valid[-1]))
        self._contact_cache[(str(paths[0]), str(paths[1]), int(stride))] = result
        return result

    def _pair_window_scores(
        self, paths: list[Path], stride: int,
    ) -> tuple[np.ndarray, np.ndarray, int]:
        key = (str(paths[0]), str(paths[1]), int(stride))
        if key in self._contact_cache:
            return self._contact_cache[key]
        valid, event, peak = self._pair_event_scores(paths, stride)
        pair_key = (str(paths[0]), str(paths[1]))
        if pair_key not in self._gap_cache:
            from scipy.spatial import cKDTree

            trajectories = []
            for path in paths:
                with h5py.File(path, "r") as handle:
                    scene_scale = _scalar(handle, "norm_coeffs/scale", 1.0)
                    trajectories.append(np.asarray(handle["x"], dtype=np.float32)
                                        / scene_scale)
            first, second = trajectories
            gaps = np.full(min(len(first), len(second)), self.contact_window_exit_gap_m + 1.0)
            for frame in range(len(gaps)):
                first_cloud, second_cloud = first[frame], second[frame]
                aabb_gap = np.maximum(
                    np.maximum(first_cloud.min(0) - second_cloud.max(0),
                               second_cloud.min(0) - first_cloud.max(0)), 0.0,
                )
                if np.linalg.norm(aabb_gap) <= self.contact_window_exit_gap_m:
                    gaps[frame] = cKDTree(first_cloud).query(second_cloud, k=1)[0].min()
            self._gap_cache[pair_key] = gaps
        gate_target = proximity_window_targets(
            self._gap_cache[pair_key], stride, event,
            enter_gap_m=self.contact_window_enter_gap_m,
            exit_gap_m=self.contact_window_exit_gap_m,
        )
        result = valid, gate_target, peak
        self._window_cache[key] = gate_target
        self._contact_cache[key] = result
        return result

    def _select_target(self, paths: list[Path], stride: int) -> tuple[int, float | None]:
        with h5py.File(paths[0], "r") as handle:
            length = int(handle["x"].shape[0])
        valid = np.arange(stride, length - stride, dtype=np.int64)
        if self.rollout_steps > 1:
            valid = valid[valid + self.selection_rollout_steps * stride < length]
        if valid.size == 0:
            raise ValueError(f"trajectory is too short for stride {stride}: {paths[0]}")
        if self.mode == "pair":
            valid, contact_targets, peak = self._pair_contact_scores(paths, stride)
            if self.rollout_steps > 1:
                kept = valid + self.selection_rollout_steps * stride < length
                valid, contact_targets = valid[kept], contact_targets[kept]
                peak = int(valid[np.abs(valid - peak).argmin()])
            if (
                self.split == "train"
                and self.collision_sampling is not None
                and random.random() < self.collision_bias_probability
            ):
                phase = random.choices(range(3), weights=self.collision_sampling, k=1)[0]
                radius = self.impact_radius * stride
                masks = (valid < peak - radius, np.abs(valid - peak) <= radius, valid > peak + radius)
                if phase == 0 and self.precontact_lead_raw_frames is not None:
                    lower, upper = self.precontact_lead_raw_frames
                    candidates = np.flatnonzero((valid >= peak - upper) & (valid <= peak - lower))
                else:
                    candidates = np.flatnonzero(masks[phase])
                if candidates.size == 0:
                    candidates = np.arange(valid.size)
                offset = int(candidates[torch.randint(candidates.size, ()).item()])
            elif self.split == "train":
                offset = int(torch.randint(valid.size, ()).item())
            elif self.split == "validation":
                # Stable, collision-centered one-step validation for Pair.
                offset = int(np.abs(valid - peak).argmin())
            else:
                offset = int(np.abs(valid - self.history * stride).argmin())
            return int(valid[offset]), float(contact_targets[offset])
        target = (
            int(valid[torch.randint(valid.size, ()).item()])
            if self.split == "train"
            else int(valid[np.abs(valid - self.history * stride).argmin()])
        )
        return target, None

    def _load_object(self, path: Path, stride: int, target: int) -> dict[str, torch.Tensor]:
        with h5py.File(path, "r") as handle:
            trajectory = np.asarray(handle["x"], dtype=np.float32)
            scene_scale = _scalar(handle, "norm_coeffs/scale", 1.0)
            coordinate_scale = self.world_scale / scene_scale
            trajectory = torch.from_numpy(trajectory) * coordinate_scale
            if trajectory.shape[1] < self.points:
                raise ValueError(f"{path} contains fewer than {self.points} points")
            indices = point_sample_indices(
                trajectory[0], self.points,
                method=self.point_sampling, seed=self.point_seed,
            )
            trajectory = trajectory[:, indices]
            history_indices = torch.arange(target - (self.history - 1) * stride, target + 1, stride).clamp_min(0)
            history = trajectory[history_indices]
            next_index = target + stride
            if self.rollout_steps >= 2:
                further_index = next_index + stride
                if further_index >= len(trajectory):
                    raise ValueError("multi-step rollout exceeds trajectory")
                next_target = trajectory[further_index]
                next_target_omega = angular_velocity(
                    trajectory[next_index:next_index + 1],
                    trajectory[further_index:further_index + 1], self.raw_dt * stride,
                )[0]
            gravity_flag = _scalar(handle, "gravity", 1.0)
            gravity = torch.tensor([0.0, 0.0, -9.81 * gravity_flag])
            velocity = torch.from_numpy(initial_velocity(handle, coordinate_scale))
            if "mass" in handle:
                mass = float(np.asarray(handle["mass"]).reshape(-1).mean())
            elif "vol" in handle:
                mass = max(
                    float(np.asarray(handle["vol"]).sum()) * coordinate_scale ** 3 * 1000.0,
                    1e-6,
                )
            else:
                mass = 1.0
            friction = (_scalar(handle, "object_friction", 0.6) - 0.6) / 0.2
            restitution = (_scalar(handle, "object_restitution", 0.5) - 0.5) / 0.2
            floor = _scalar(handle, "floor_height", 0.0) * coordinate_scale
            material = _scalar(handle, "mat_type", 3.0)
            force, drag_point = force_conditions(
                handle,
                coordinate_scale=coordinate_scale,
                initial_velocity=velocity.numpy(),
                mass=mass,
                reference_dt=self.reference_dt,
                center=trajectory[0].mean(0).numpy(),
                gravity=gravity_flag,
            )
        step_dt = self.raw_dt * stride
        previous_index = max(target - stride, 0)
        omega = angular_velocity(
            trajectory[previous_index:previous_index + 1], trajectory[target:target + 1], step_dt
        )[0]
        target_omega = angular_velocity(
            trajectory[target:target + 1], trajectory[next_index:next_index + 1], step_dt
        )[0]
        physical = torch.cat((
            gravity,
            velocity,
            torch.tensor([
                mass, friction, restitution, floor, gravity_flag, material,
            ]),
        ))
        result = {
            "history": history,
            "target": trajectory[next_index],
            "omega": omega,
            "target_omega": target_omega,
            "physical": physical,
            "mass": torch.tensor(mass),
            "force": torch.from_numpy(force),
            "drag_point": torch.from_numpy(drag_point),
        }
        if self.rollout_steps == 2:
            result["next_target"] = next_target
            result["next_target_omega"] = next_target_omega
        if self.rollout_steps in (4, 8):
            result["future_targets"] = torch.stack([
                trajectory[target + interval * stride] for interval in range(1, self.rollout_steps + 1)
            ])
        return result

    def __getitem__(self, index: int | tuple[int, int]) -> dict[str, torch.Tensor | str]:
        forced_stride = None
        if isinstance(index, tuple):
            index, forced_stride = index
        scene, paths = self.samples[index]
        stride = int(forced_stride or self.strides[index % len(self.strides)])
        target_index, contact_target = self._select_target(paths, stride)
        objects = [self._load_object(path, stride, target_index) for path in paths]
        sample: dict[str, torch.Tensor | str] = {"scene_id": scene, "dt": torch.tensor(self.raw_dt * stride)}
        for key in objects[0]:
            sample[key] = objects[0][key] if self.mode == "self" else torch.stack([obj[key] for obj in objects])
        if self.contact_geometry is not None:
            sample.update(self.contact_geometry.sample(
                paths, target_index, stride, self.raw_dt, intervals=self.rollout_steps,
            ))
        if self.rollout_steps in (4, 8):
            sample["future_targets"] = sample["future_targets"].transpose(0, 1)
        if contact_target is not None:
            sample["contact_target"] = torch.tensor(contact_target, dtype=torch.float32)
        if self.mode == "pair" and self.contact_target_mode in {"event_proxy", "event_window", "geometry_window", "decoupled_window"}:
            impacts, radial_speed = self._event_cache[(str(paths[0]), str(paths[1]))]
            labels = event_targets(len(radial_speed), stride, impacts, radial_speed)
            offset = target_index - stride
            if self.contact_target_mode in {"event_window", "geometry_window", "decoupled_window"}:
                sample["correction_target"] = torch.tensor(
                    float(contact_target if self.contact_target_mode == "geometry_window" else labels["target"][offset])
                )
            sample["contact_phase"] = torch.tensor(
                {"separated": 0, "approaching": 1, "impact": 2, "sustained": 3, "separating": 4}[labels["state"][offset]],
                dtype=torch.long,
            )
            sample["contact_event_fraction"] = torch.tensor(
                float(labels["first_fraction"][offset])
                if np.isfinite(labels["first_fraction"][offset]) else -1.0,
                dtype=torch.float32,
            )
            if self.rollout_steps in (4, 8):
                sample["future_contact_targets"] = torch.tensor([
                    float(self._window_cache[(str(paths[0]), str(paths[1]), stride)][offset + interval * stride])
                    if self.contact_target_mode in {"event_window", "geometry_window", "decoupled_window"}
                    else float(labels["target"][offset + interval * stride])
                    for interval in range(self.rollout_steps)
                ], dtype=torch.float32)
                sample["future_correction_targets"] = torch.tensor([
                    float(labels["target"][offset + interval * stride])
                    if self.contact_target_mode == "decoupled_window"
                    else float(sample["future_contact_targets"][interval])
                    for interval in range(self.rollout_steps)
                ], dtype=torch.float32)
            if self.rollout_steps == 2:
                sample["next_contact_target"] = torch.tensor(
                    float(self._window_cache[(str(paths[0]), str(paths[1]), stride)][offset + stride])
                    if self.contact_target_mode in {"event_window", "geometry_window", "decoupled_window"}
                    else float(labels["target"][offset + stride]), dtype=torch.float32
                )
                if self.contact_target_mode == "decoupled_window":
                    sample["next_correction_target"] = torch.tensor(
                        float(labels["target"][offset + stride]), dtype=torch.float32,
                    )
        elif self.mode == "pair" and self.rollout_steps == 2:
            _, targets, _ = self._pair_contact_scores(paths, stride)
            sample["next_contact_target"] = torch.tensor(
                float(targets[target_index]), dtype=torch.float32
            )
        sample["frame_interval"] = torch.tensor(stride, dtype=torch.long)
        sample["target_index"] = torch.tensor(target_index, dtype=torch.long)
        return sample


class StrideCycleBatchSampler(Sampler[list[tuple[int, int]]]):
    """Shuffle samples and cycle one homogeneous stride per microbatch.

    When ``accumulation_steps == len(strides)``, every optimizer update sees
    the complete stride cycle in order (for example, 1, 5, then 10), matching
    the original training sampler.
    """

    def __init__(
        self, dataset_size: int, batch_size: int, strides: tuple[int, ...],
        *, drop_last: bool = True, seed: int = 0, rank: int = 0,
        world_size: int = 1, accumulation_steps: int = 1,
    ) -> None:
        self.dataset_size = int(dataset_size)
        self.batch_size = int(batch_size)
        self.strides = tuple(int(value) for value in strides)
        self.drop_last = bool(drop_last)
        self.rank, self.world_size = int(rank), int(world_size)
        self.accumulation_steps = int(accumulation_steps)
        if not 0 <= self.rank < self.world_size:
            raise ValueError("rank must be in [0, world_size)")
        if self.accumulation_steps < 1:
            raise ValueError("accumulation_steps must be positive")
        self.seed, self.epoch = int(seed), 0

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        indices = torch.randperm(self.dataset_size, generator=generator).tolist()
        if self.world_size > 1:
            usable = len(indices) - len(indices) % self.world_size
            indices = indices[:usable][self.rank::self.world_size]
        for batch_index in range(len(self)):
            start = batch_index * self.batch_size
            batch = indices[start:start + self.batch_size]
            if not batch:
                break
            if len(batch) < self.batch_size and self.drop_last:
                continue
            stride_offset = self.epoch * len(self)
            stride = self.strides[(stride_offset + batch_index) % len(self.strides)]
            yield [(index, stride) for index in batch]
        self.epoch += 1

    def __len__(self) -> int:
        local_size = self.dataset_size // self.world_size
        if self.drop_last:
            batches = local_size // self.batch_size
            if self.accumulation_steps > 1:
                batches -= batches % self.accumulation_steps
            return batches
        return (local_size + self.batch_size - 1) // self.batch_size
