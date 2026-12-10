"""Paper-protocol rollout evaluation and result serialization."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import h5py
import numpy as np
import torch
import trimesh

from .models import PairDynamics, SelfDynamics
from .data import force_conditions, point_sample_indices
from .rollout import rollout
from .contact import CONTACT_MODES
from .collision_geometry import fit_rigid
from .paper_metrics import endpoint_errors, initial_origin, interval_mean, interval_samples, metric_object

PAPER_STRIDES = (1, 5, 10)
PAPER_HORIZONS = (50, 100, 200, 300, 400)
PAPER_VIOU_PITCH_M = {
    "self": 0.1,
    "pair": 0.1,
    "movia": 0.1,
    "movib": 0.1,
    "movis": 0.1,
}
VIOU_GRID_MIN_M = -1.5
VIOU_GRID_MAX_M = 1.5
_OBJECT_FILE = re.compile(r"^(.+)_(\d+)\.h5$")


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_scene_ids(path: str | Path) -> list[str]:
    values = [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines()]
    return [value for value in values if value and not value.startswith("#")]


def _scalar(handle: h5py.File, key: str, default: float) -> float:
    return float(np.asarray(handle[key]).reshape(-1)[0]) if key in handle else default


def _scene_paths(root: Path, scene_id: str, benchmark: str) -> list[Path]:
    paths = list(root.glob(f"{scene_id}_*.h5"))
    paths.sort(key=lambda path: int(_OBJECT_FILE.match(path.name).group(2)))
    expected = 1 if benchmark == "self" else 2 if benchmark == "pair" else None
    if not paths or (expected is not None and len(paths) < expected):
        raise FileNotFoundError(f"scene {scene_id} is incomplete under {root}")
    return paths[:expected] if expected is not None else paths


def _load_object(
    path: Path,
    *,
    points: int,
    world_scale: float,
    point_sampling: str,
    point_seed: int,
    reference_dt: float,
) -> tuple[
    np.ndarray, np.ndarray, float, np.ndarray, np.ndarray,
    dict[str, np.ndarray | float | str],
]:
    with h5py.File(path, "r") as handle:
        raw = np.asarray(handle["x"], dtype=np.float32)
        scene_scale = _scalar(handle, "norm_coeffs/scale", 1.0)
        coordinate_scale = world_scale / scene_scale
        trajectory = torch.from_numpy(raw) * coordinate_scale
        indices = point_sample_indices(
            trajectory[0], points, method=point_sampling, seed=point_seed
        )
        sampled = trajectory[:, indices].numpy()
        gravity_flag = _scalar(handle, "gravity", 1.0)
        velocity_key = "velocities" if "velocities" in handle else "drag_force"
        velocity = (
            np.asarray(handle[velocity_key], dtype=np.float32).reshape(-1, 3)[0]
            if velocity_key in handle
            else np.zeros(3, dtype=np.float32)
        ) * coordinate_scale
        if "mass" in handle:
            mass = float(np.asarray(handle["mass"]).reshape(-1).mean())
        elif "vol" in handle:
            mass = max(float(np.asarray(handle["vol"]).sum()) * coordinate_scale**3 * 1000.0, 1e-6)
        else:
            mass = 1.0
        physical = np.concatenate((
            np.asarray([0.0, 0.0, -9.81 * gravity_flag], dtype=np.float32),
            velocity.astype(np.float32),
            np.asarray([
                mass,
                (_scalar(handle, "object_friction", 0.6) - 0.6) / 0.2,
                (_scalar(handle, "object_restitution", 0.5) - 0.5) / 0.2,
                _scalar(handle, "floor_height", 0.0) * coordinate_scale,
                gravity_flag,
                _scalar(handle, "mat_type", 3.0),
            ], dtype=np.float32),
        ))
        force, drag_point = force_conditions(
            handle,
            coordinate_scale=coordinate_scale,
            initial_velocity=velocity,
            mass=mass,
            reference_dt=reference_dt,
            center=sampled[0].mean(0),
            gravity=gravity_flag,
        )
        mesh_data = object_metadata(handle, raw[0], scene_scale)
    return sampled, physical, mass, force, drag_point, mesh_data


def object_metadata(handle, cloud0, scene_scale):
    center_xy = (
        np.asarray(handle["norm_coeffs/center_xy"], dtype=np.float64)
        if "norm_coeffs/center_xy" in handle
        else np.zeros(2, dtype=np.float64)
    )
    z_min = _scalar(handle, "norm_coeffs/z_min", 0.0)
    mesh_data: dict[str, np.ndarray | float | str] = {
        "cloud0": np.asarray(cloud0, dtype=np.float64),
        "scene_scale": scene_scale,
        "world_offset": np.asarray(
            [center_xy[0], center_xy[1], z_min / scene_scale], dtype=np.float64
        ),
    }
    if "world_positions" in handle:
        mesh_data["world_origin"] = np.asarray(handle["world_positions"][0], dtype=np.float64)
    if "mass" in handle:
        mesh_data["recorded_mass"] = _scalar(handle, "mass", 1.0)
    for key in ("floor_friction", "floor_restitution", "object_friction", "object_restitution"):
        if key in handle:
            mesh_data[key] = _scalar(handle, key, 0)
    for key in ("faces", "vertices", "mesh_vertex_indices", "point_source"):
        if key in handle:
            mesh_data[key] = np.asarray(handle[key])
    if "asset_id" in handle:
        asset = handle["asset_id"][()]
        mesh_data["asset_id"] = asset.decode() if isinstance(asset, bytes) else str(asset)
    return mesh_data


def _rigid_fit(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    source_center, target_center = source.mean(0), target.mean(0)
    u, _, vh = np.linalg.svd((source - source_center).T @ (target - target_center))
    rotation = vh.T @ u.T
    if np.linalg.det(rotation) < 0:
        vh[-1] *= -1
        rotation = vh.T @ u.T
    translation = target_center - source_center @ rotation.T
    return rotation, translation


def _uniform_similarity(
    source: np.ndarray,
    target: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Match the asset-to-H5 similarity fit used by the paper evaluator."""
    source_center, target_center = source.mean(0), target.mean(0)
    source_radius = np.linalg.norm(source - source_center, axis=1)
    target_radius = np.linalg.norm(target - target_center, axis=1)
    scale = float(np.median(target_radius / np.maximum(source_radius, 1e-12)))
    rotation, translation = _rigid_fit(source * scale, target)
    return scale, rotation, translation


def _h5_to_world(points: np.ndarray, data: dict[str, np.ndarray | float | str]) -> np.ndarray:
    """Undo the H5 scene normalization used by the original paper evaluator."""
    return np.asarray(points, dtype=np.float64) / float(data["scene_scale"]) + np.asarray(
        data["world_offset"], dtype=np.float64
    )


def _base_mesh(
    data: dict[str, np.ndarray | float | str], objects_dir: Path | None
) -> trimesh.Trimesh:
    cloud = _h5_to_world(np.asarray(data["cloud0"]), data)
    if "vertices" in data and "faces" in data:
        vertices = np.asarray(data["vertices"], dtype=np.float64)
        vertices = vertices[0] if vertices.ndim == 3 else vertices
        return trimesh.Trimesh(
            _h5_to_world(vertices, data), np.asarray(data["faces"]), process=False
        )
    asset_path = None
    if objects_dir is not None and "asset_id" in data:
        asset_path = objects_dir / str(data["asset_id"]) / "collision_geometry.obj"
    if (
        asset_path is not None
        and asset_path.exists()
        and "mesh_vertex_indices" in data
        and "point_source" in data
    ):
        asset = trimesh.load(asset_path, process=False, force="mesh")
        vertices, faces = np.asarray(asset.vertices), np.asarray(asset.faces)
        indices = np.asarray(data["mesh_vertex_indices"], dtype=np.int64).reshape(-1)
        mask = np.asarray(data["point_source"]).reshape(-1) == 1
        if (
            mask.sum() >= 8
            and mask.sum() == len(indices)
            and indices.min() >= 0
            and indices.max() < len(vertices)
        ):
            fit_scale, rotation, translation = _uniform_similarity(vertices[indices], cloud[mask])
            mapped = (vertices * fit_scale) @ rotation.T + translation
            correspondence = (vertices[indices] * fit_scale) @ rotation.T + translation
            if np.abs(correspondence - cloud[mask]).max() <= 1e-3:
                return trimesh.Trimesh(mapped, faces, process=False)
    return trimesh.points.PointCloud(cloud).convex_hull


def _filled_volume(
    data: dict[str, np.ndarray | float | str],
    *,
    objects_dir: Path | None,
    pitch: float,
) -> np.ndarray:
    return _base_mesh(data, objects_dir).voxelized(pitch).fill().points


def _voxel_keys(points: np.ndarray, pitch: float) -> set[tuple[int, int, int]]:
    """Match the paper evaluator's bounded, GT-centered world-space grid."""
    valid = points[
        (points >= VIOU_GRID_MIN_M).all(axis=1)
        & (points < VIOU_GRID_MAX_M).all(axis=1)
    ]
    indices = np.floor((valid - VIOU_GRID_MIN_M) / pitch).astype(np.int32)
    return {tuple(row) for row in indices}


def _volume_iou(
    volume: np.ndarray,
    canonical_mesh_center: np.ndarray,
    initial: np.ndarray,
    target: np.ndarray,
    prediction: np.ndarray,
    pitch: float,
    world_scale: float,
    world_offset: np.ndarray,
) -> float:
    # Rollouts are stored in model coordinates.  The paper metric voxelizes and
    # transports meshes in meters, so restore the shared H5 world translation
    # as well as the global model scale before fitting either pose.
    offset = np.asarray(world_offset, dtype=np.float64)
    initial = np.asarray(initial, dtype=np.float64) / world_scale + offset
    target = np.asarray(target, dtype=np.float64) / world_scale + offset
    prediction = np.asarray(prediction, dtype=np.float64) / world_scale + offset
    gt_rotation, gt_translation = _rigid_fit(initial, target)
    pred_rotation, pred_translation = _rigid_fit(initial, prediction)
    gt_volume = volume @ gt_rotation.T + gt_translation
    pred_volume = volume @ pred_rotation.T + pred_translation
    # The original shared implementation centers its integer grid on the GT
    # *mesh-vertex* centroid, not on the sampled trajectory-point centroid.
    origin = np.asarray(canonical_mesh_center) @ gt_rotation.T + gt_translation
    gt_keys = _voxel_keys(gt_volume - origin, pitch)
    pred_keys = _voxel_keys(pred_volume - origin, pitch)
    union = gt_keys | pred_keys
    return len(gt_keys & pred_keys) / len(union) if union else 0.0


class SceneScorer:
    """Score poses in model coordinates on a zero-based native H5 frame grid."""

    def __init__(self, metadata, objects_path, pitch, compute_viou):
        self.pitch = pitch
        if compute_viou:
            meshes = [_base_mesh(meta, objects_path) for meta in metadata]
            self.volumes = [mesh.voxelized(pitch).fill().points for mesh in meshes]
            self.mesh_centers = [np.asarray(mesh.vertices).mean(0) for mesh in meshes]
        else:
            self.volumes, self.mesh_centers = [], []
        self.objects = []
        if len(metadata) == 1:
            self.origins = [initial_origin(metadata[0], objects_path, _uniform_similarity)]
        else:
            self.objects = [metric_object(meta, objects_path, _uniform_similarity) for meta in metadata]
            self.origins = [obj.origin for obj in self.objects]
        self.offsets = np.stack([meta["world_offset"] for meta in metadata])[:, None, None, :]

    def score(self, prediction_np, target, h5_indices, stride, horizons, world_scale, raw_dt, bootstrap_states):
        if not np.array_equal(h5_indices, np.arange(target.shape[1]) * stride):
            raise ValueError("Paper scoring requires the native H5[0], H5[s], ... frame grid")
        initial_world = target[:, 0].astype(np.float64) / world_scale + self.offsets[:, 0]
        pred_world = prediction_np.astype(np.float64) / world_scale + self.offsets
        gt_world = target.astype(np.float64) / world_scale + self.offsets
        pred_poses = [fit_rigid(x, pred) for x, pred in zip(initial_world, pred_world)]
        gt_poses = [fit_rigid(x, gt) for x, gt in zip(initial_world, gt_world)]
        if self.objects:
            pen_frames, penetration, mom_frames, momentum = interval_samples(
                self.objects, pred_poses, h5_indices, stride, raw_dt, bootstrap_states
            )
        result = {}
        for horizon in horizons:
            index = horizon // stride
            errors = [endpoint_errors(origin, pred, gt, index)
                      for origin, pred, gt in zip(self.origins, pred_poses, gt_poses)]
            pos_rmse, ori_rmse = np.sqrt(np.mean(np.square(errors), axis=0))
            scene_metrics = {"position_rmse_m": float(pos_rmse), "orientation_rmse_deg": float(ori_rmse)}
            if self.volumes:
                ious = []
                for i, (rotation, translation) in enumerate(pred_poses):
                    rigid_prediction = initial_world[i] @ rotation[index].T + translation[index]
                    ious.append(_volume_iou(
                        self.volumes[i], self.mesh_centers[i], target[i, 0], target[i, index],
                        (rigid_prediction - self.offsets[i, 0]) * world_scale,
                        self.pitch, world_scale, self.offsets[i, 0, 0],
                    ))
                scene_metrics["filled_mesh_viou_percent"] = 100 * float(np.mean(ious))
            if self.objects:
                lower = max((h for h in PAPER_HORIZONS if h < horizon), default=0)
                scene_metrics["penetration_percent"] = interval_mean(pen_frames, penetration, lower, horizon)
                scene_metrics["momentum_error"] = interval_mean(mom_frames, momentum, lower, horizon)
            result[horizon] = scene_metrics
        return result


def evaluate(
    *,
    benchmark: str,
    data_root: str | Path,
    scene_ids: list[str],
    self_model: SelfDynamics,
    pair_model: PairDynamics | None,
    device: torch.device,
    output_dir: str | Path,
    checkpoint_path: str | Path,
    self_checkpoint_path: str | Path | None = None,
    strides: tuple[int, ...] = PAPER_STRIDES,
    horizons: tuple[int, ...] = PAPER_HORIZONS,
    raw_dt: float = 0.00417,
    world_scale: float = 0.125,
    reference_dt: float = 0.0417,
    objects_dir: str | Path | None = None,
    seed: int = 0,
    sampling_steps: int = 4,
    hard_gate: bool | None = None,
    broad_phase_mode: str = "none",
    broad_phase_scale: float | None = None,
    broad_phase_hold_time: float = 0.0,
    swept_samples: int = 5,
    compute_viou: bool = True,
    point_sampling: str = "random",
    point_seed: int = 0,
    bootstrap_states: int = 2,
    report_pairs: bool = False,
    audit_pair_states: bool = False,
    contact_enter_scale: float = 0.05,
    contact_exit_scale: float = 0.10,
    contact_hold_time: float = 0.0125,
    regenerate_max_passes: int = 1,
    regenerate_penetration_tolerance_m: float = 0.001,
    regenerate_residual_motion_ratio: float = 1.5,
) -> dict:
    """Evaluate canonical scenes and save per-rollout NPZ plus aggregate JSON."""
    if benchmark not in {"self", "pair", "movia", "movib", "movis"}:
        raise ValueError(f"unknown benchmark: {benchmark}")
    if not scene_ids:
        raise ValueError("scene list is empty")
    if any(value <= 0 for value in strides + horizons):
        raise ValueError("strides and horizons must be positive")
    if any(horizon % stride for horizon in horizons for stride in strides):
        raise ValueError("every horizon must be divisible by every stride")
    if bootstrap_states < 1:
        raise ValueError("bootstrap_states must be positive")
    data_root, output_dir = Path(data_root), Path(output_dir)
    rollout_dir = output_dir / "rollouts"
    rollout_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_sha = file_sha256(checkpoint_path) if report_pairs else None
    objects_path = Path(objects_dir) if objects_dir else Path(__file__).resolve().parents[1] / "datasets/objects"
    pitch_m = PAPER_VIOU_PITCH_M[benchmark]
    pitch = pitch_m
    aggregate: dict[str, dict[str, list[dict[str, float | None]]]] = {
        str(stride): {str(horizon): [] for horizon in horizons} for stride in strides
    }
    per_scene = []

    for scene_number, scene_id in enumerate(scene_ids):
        paths = _scene_paths(data_root, scene_id, benchmark)
        loaded = [
            _load_object(
                path,
                points=self_model.n_points,
                world_scale=world_scale,
                point_sampling=point_sampling,
                point_seed=point_seed,
                reference_dt=reference_dt,
            )
            for path in paths
        ]
        contact_geometry = None
        if broad_phase_mode == "regenerate":
            if objects_dir is None:
                raise ValueError("regenerate inference requires collision objects_dir")
            from .contact_physics import ContactGeometry
            geometry_loader = ContactGeometry(str(objects_dir), world_scale=world_scale,
                points=self_model.n_points, point_seed=point_seed, point_sampling=point_sampling,
                independent_precontact=True)
            geometry_rows = [geometry_loader._load(path)[2] for path in paths]
            contact_geometry = {key: torch.stack([row[key] for row in geometry_rows]).unsqueeze(0).to(device)
                                for key in geometry_rows[0]}
        length = min(item[0].shape[0] for item in loaded)
        available_horizons = tuple(horizon for horizon in horizons if horizon < length)
        if not available_horizons:
            raise ValueError(f"scene {scene_id} has no requested horizon")
        max_horizon = max(available_horizons)
        trajectories = np.stack([item[0][:length] for item in loaded])
        physical_np = np.stack([item[1] for item in loaded])
        mass_np = np.asarray([item[2] for item in loaded], dtype=np.float32)
        force_np = np.stack([item[3] for item in loaded])
        drag_point_np = np.stack([item[4] for item in loaded])
        scorer = SceneScorer([item[5] for item in loaded], objects_path, pitch, compute_viou)
        scene_row = {"scene_id": scene_id, "strides": {}}

        for stride in strides:
            state_count = max_horizon // stride + 1
            h5_indices = np.arange(state_count, dtype=np.int64) * stride
            raw_frames = h5_indices + 1
            target = trajectories[:, h5_indices]
            if bootstrap_states >= state_count:
                raise ValueError(
                    f"bootstrap_states must be smaller than the {state_count} states "
                    f"for stride {stride}"
                )
            bootstrap = torch.from_numpy(target[:, :bootstrap_states]).unsqueeze(0).to(device)
            omega = torch.zeros(1, len(paths), 3, device=device)
            physical = torch.from_numpy(physical_np).unsqueeze(0).to(device)
            mass = torch.from_numpy(mass_np).unsqueeze(0).to(device)
            force = torch.from_numpy(force_np).unsqueeze(0).to(device)
            drag_point = torch.from_numpy(drag_point_np).unsqueeze(0).to(device)
            dt = torch.tensor([raw_dt * stride], device=device)
            scene_seed = int(hashlib.sha1(scene_id.encode("utf-8")).hexdigest()[:8], 16)
            generator = torch.Generator(device=device).manual_seed(
                seed + 200_000 + scene_seed % (2**31)
            )
            pair_reports = [] if report_pairs else None
            free_states = [] if audit_pair_states else None
            generated, _ = rollout(
                self_model,
                pair_model,
                bootstrap,
                omega,
                physical,
                mass,
                dt,
                state_count - bootstrap_states,
                hard_gate=hard_gate,
                sampling_steps=sampling_steps,
                broad_phase_mode=broad_phase_mode,
                broad_phase_scale=broad_phase_scale,
                broad_phase_hold_time=broad_phase_hold_time,
                swept_samples=swept_samples,
                generator=generator,
                force=force,
                drag_point=drag_point,
                pair_reports=pair_reports,
                free_states=free_states,
                contact_enter_scale=contact_enter_scale,
                contact_exit_scale=contact_exit_scale,
                contact_hold_time=contact_hold_time,
                contact_geometry=contact_geometry,
                regenerate_max_passes=regenerate_max_passes,
                regenerate_penetration_tolerance_m=regenerate_penetration_tolerance_m,
                regenerate_residual_motion_ratio=regenerate_residual_motion_ratio,
            )
            prediction = torch.cat((bootstrap[:, :, :-1], generated), dim=2)
            prediction_np = prediction[0].detach().float().cpu().numpy()
            free_before_pair = None
            if free_states is not None:
                if pair_model is None or len(paths) != 2:
                    raise ValueError("paired free-state audit requires exactly two objects and a Pair model")
                free_before_pair = np.full_like(prediction_np, np.nan)
                free_before_pair[:, bootstrap_states:] = torch.stack(free_states, 2)[0].numpy()
            rollout_name = f"{scene_id}_stride{stride}.npz"
            rollout_path = rollout_dir / rollout_name
            temporary = rollout_path.with_suffix(".tmp.npz")
            with temporary.open("wb") as handle:
                np.savez_compressed(
                    handle,
                    scene_id=np.asarray(scene_id),
                    stride=np.asarray(stride),
                    raw_frames=raw_frames,
                    h5_indices=h5_indices,
                    bootstrap_states=np.asarray(bootstrap_states),
                    world_scale=np.asarray(world_scale),
                    raw_dt=np.asarray(raw_dt),
                    prediction=prediction_np,
                    ground_truth=target,
                    **({"free_before_pair": free_before_pair} if free_before_pair is not None else {}),
                )
            temporary.replace(rollout_path)
            stride_row = {"rollout": f"rollouts/{rollout_name}", "horizons": {}}
            if pair_reports is not None:
                frames = [
                    {"frame": int(frame), "pairs": [], "skipped_pairs": [], "bootstrap": True}
                    for frame in raw_frames[:bootstrap_states]
                ]
                frames.extend(
                    {"frame": int(frame), **report}
                    for frame, report in zip(raw_frames[bootstrap_states:], pair_reports, strict=True)
                )
                effective_hard = hard_gate if hard_gate is not None else not pair_model.training if pair_model else False
                trace = {
                    "version": 1,
                    "source": f"{checkpoint_path} sha256:{checkpoint_sha}; {rollout_name}",
                    "gate_kind": "hard" if effective_hard else "soft",
                    "gate_threshold": pair_model.gate_threshold if pair_model else None,
                    "phase_gate": getattr(pair_model, "phase_gate", None),
                    "frames": frames,
                    "objects": [
                        {"file": path.name, "mass": float(mass_np[i]),
                         "friction": float(physical_np[i, 7] * 0.2 + 0.6),
                         "restitution": float(physical_np[i, 8] * 0.2 + 0.5)}
                        for i, path in enumerate(paths)
                    ],
                    "provenance": {
                        "benchmark": benchmark, "scene_id": scene_id,
                        "checkpoint_sha256": checkpoint_sha,
                        "self_checkpoint_sha256": file_sha256(self_checkpoint_path) if self_checkpoint_path else None,
                        "rollout": rollout_name, "rollout_sha256": file_sha256(rollout_path),
                        "raw_dt": raw_dt, "stride": stride, "bootstrap_states": bootstrap_states,
                        "seed": seed, "scene_seed": generator.initial_seed(),
                        "point_sampling": point_sampling, "point_seed": point_seed,
                        "sampling_steps": sampling_steps, "world_scale": world_scale,
                        "reference_dt": reference_dt,
                        "broad_phase": broad_phase_mode, "broad_phase_scale": broad_phase_scale,
                        "broad_phase_hold_time": broad_phase_hold_time,
                        "swept_samples": swept_samples,
                        "regenerate_min_passes": 1 if broad_phase_mode == "regenerate" else None,
                        "regenerate_max_passes": regenerate_max_passes if broad_phase_mode == "regenerate" else None,
                        "regenerate_penetration_tolerance_m": regenerate_penetration_tolerance_m if broad_phase_mode == "regenerate" else None,
                        "regenerate_residual_motion_ratio": regenerate_residual_motion_ratio if broad_phase_mode == "regenerate" else None,
                        "frame_alignment": "resulting corrected pose; raw_frame - 1 = H5 index",
                        "toi_broad_phase": "finite dynamically recomputed swept-AABB TOI; skipped pairs are not evaluated" if broad_phase_mode == "toi" else None,
                    },
                }
                report_path = rollout_path.with_suffix(".pairs.json")
                report_temporary = report_path.with_suffix(".tmp.json")
                report_temporary.write_text(json.dumps(trace, allow_nan=False) + "\n")
                report_temporary.replace(report_path)
                stride_row["pair_report"] = f"rollouts/{report_path.name}"
            scored = scorer.score(prediction_np, target, h5_indices, stride, available_horizons,
                                  world_scale, raw_dt, bootstrap_states)
            for horizon, scene_metrics in scored.items():
                stride_row["horizons"][str(horizon)] = scene_metrics
                aggregate[str(stride)][str(horizon)].append(scene_metrics)
            scene_row["strides"][str(stride)] = stride_row
        per_scene.append(scene_row)
        print(f"[{scene_number + 1}/{len(scene_ids)}] {scene_id}", flush=True)

    summary = {}
    for stride, horizons_by_stride in aggregate.items():
        summary[stride] = {}
        for horizon, rows in horizons_by_stride.items():
            if rows:
                averaged = {}
                for name in rows[0]:
                    values = [row[name] for row in rows if row[name] is not None]
                    averaged[name] = float(np.mean(values)) if values else None
                summary[stride][horizon] = {**averaged, "num_scenes": len(rows), "available": True}
            else:
                summary[stride][horizon] = {"num_scenes": 0, "available": False}
    payload = {
        "format_version": 2,
        "benchmark": benchmark,
        "protocol": {
            "strides": list(strides),
            "raw_horizons": list(horizons),
            "raw_dt_seconds": raw_dt,
            "reference_dt_seconds": reference_dt,
            "position_unit": "meter",
            "orientation_unit": "degree",
            "filled_mesh_viou_unit": "percent",
            "filled_mesh_voxel_pitch_m": pitch_m if compute_viou else None,
            "filled_mesh_coordinate_space": "world meters, per-frame shared GT-mesh-center origin",
            "filled_mesh_grid_bounds_relative_to_gt_center_m": [
                VIOU_GRID_MIN_M,
                VIOU_GRID_MAX_M,
            ] if compute_viou else None,
            "filled_mesh_source": (
                "complete collision mesh, voxelized then interior-filled"
                if compute_viou else None
            ),
            "filled_mesh_pose_transport": (
                "frame-0 canonical mesh fitted independently to GT and prediction"
                if compute_viou else None
            ),
            "aggregation": "scene RMS for official-origin position and orientation, object mean for vIoU; equal scene mean",
            "endpoint": "reported horizon h = zero-based H5[h]; saved raw_frames are one-based",
            "rollout_frame_grid": "H5[0], H5[s], H5[2*s], ...",
            "physical_intervals": "previous paper horizon < native frame/window end <= horizon",
            "physical_warmup": "penetration after max(3*s, last bootstrap frame); momentum windows start at or after it",
            "penetration": "intersection volume / smaller collision solid, percent; mean over pairs, then frames, then scenes",
            "momentum_error": "mean normalized group impulse residual with bounded floor impulse; prediction only",
            "num_inference_steps": sampling_steps,
            "bootstrap_states": bootstrap_states,
            "raw_frame_to_h5_index": "raw_frame - 1",
            "point_sampling": point_sampling,
            "point_seed": point_seed,
            "model_world_scale": world_scale,
            "history_window": self_model.history,
            "pair_order": (
                "dynamic ascending swept-AABB TOI"
                if broad_phase_mode == "toi"
                else "lexicographic i<j"
            ),
            "gate": (
                None if pair_model is None else "hard" if hard_gate else "soft"
            ),
            "gate_threshold": pair_model.gate_threshold if pair_model is not None else None,
            "phase_gate": getattr(pair_model, "phase_gate", None),
            "broad_phase": broad_phase_mode,
            "broad_phase_scale": broad_phase_scale,
            "broad_phase_hold_time_seconds": broad_phase_hold_time,
            "swept_samples": swept_samples if broad_phase_mode == "swept" else None,
            "contact_prototype": ({
                "enter_scale": contact_enter_scale,
                "exit_scale": contact_exit_scale,
                "hold_time_seconds": contact_hold_time,
                "scope": ("collision convex-union CCD; same-frame endpoint regeneration; no TOI substep"
                          if broad_phase_mode == "regenerate" else "two objects; nearest-point normal; no TOI substep"),
                **({"contact_skin_world_m": 0.0001,
                    "path": "linear reference-centre translation + shortest-arc rigid rotation",
                    "uncertain_policy": "raise; never substitute proximity or AABB overlap",
                    "history_commit": "corrected endpoint only"}
                   if broad_phase_mode == "regenerate" else {}),
                **({"adaptive_rule": "enter_scale*pair_scale + closing_speed*dt + rotational_endpoint_motion",
                    "exit_rule": "enter_distance + (exit_scale-enter_scale)*pair_scale*min(dt/0.0417,1)",
                    "recovery_guard": "preserve original-window eligibility for start/end AABB overlap"}
                   if broad_phase_mode == "adaptive_window" else {}),
            } if broad_phase_mode in CONTACT_MODES else None),
        },
        "checkpoint": {
            "file": Path(checkpoint_path).name,
            "sha256": file_sha256(checkpoint_path),
        },
        "self_checkpoint_override": (
            {
                "file": Path(self_checkpoint_path).name,
                "sha256": file_sha256(self_checkpoint_path),
            }
            if self_checkpoint_path is not None
            else None
        ),
        "metrics": summary,
        "per_scene": per_scene,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics.json"
    temporary = metrics_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(metrics_path)
    return payload
