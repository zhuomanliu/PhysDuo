"""Scene-level endpoint and interval metrics for the PhysDuo benchmarks."""
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from pathlib import Path
import json

import numpy as np
from scipy.spatial.transform import Rotation

from .collision_geometry import read_collision_asset


@dataclass
class MetricObject:
    origin: np.ndarray
    vertices: np.ndarray
    components: list[np.ndarray]
    center: np.ndarray
    mass: float
    radius: float
    friction: float
    restitution: float


@lru_cache(maxsize=32)
def _asset(path):
    return read_collision_asset(path)


@lru_cache(maxsize=1)
def _inertial_properties():
    path = Path(__file__).resolve().parents[1] / "datasets/objects/inertial.json"
    return json.loads(path.read_text())


def _placed_asset(meta, objects_dir, similarity):
    asset_id = meta["asset_id"]
    asset = _asset(objects_dir / asset_id / "collision_geometry.obj")
    indices = meta["mesh_vertex_indices"]
    samples = meta["cloud0"][meta["point_source"] == 1] / meta["scene_scale"] + meta["world_offset"]
    scale, rot, translation = similarity(asset.vertices[indices], samples)
    vertices = scale * asset.vertices @ rot.T + translation
    if not np.allclose(vertices[indices], samples, atol=1e-4, rtol=0):
        raise ValueError(f"Could not align the {asset_id} collision mesh to the initial state")
    return asset, scale, rot, translation, vertices


def initial_origin(meta, objects_dir, similarity):
    if "world_origin" in meta:
        return meta["world_origin"]
    # The MOVi files store mesh correspondences rather than a translation channel.
    return _placed_asset(meta, objects_dir, similarity)[3]


def metric_object(meta, objects_dir, similarity):
    asset_id = meta["asset_id"]
    asset, scale, rot, translation, vertices = _placed_asset(meta, objects_dir, similarity)
    inertial = _inertial_properties()[asset_id]
    center = scale * np.asarray(inertial["center"]) @ rot.T + translation
    mass = meta.get("recorded_mass")
    if mass is None:
        material = (meta["object_friction"], meta["object_restitution"])
        if np.allclose(material, (0.4, 0.3)):
            density = 2.7
        elif np.allclose(material, (0.8, 0.7)):
            density = 1.1
        else:
            raise ValueError(f"No recorded mass or benchmark material density for {asset_id}: {material}")
        mass = inertial["base_mass"] * density * scale**3
    if not np.isfinite(mass) or mass <= 0:
        raise ValueError(f"Expected a positive dynamic mass for {asset_id}, got {mass}")
    return MetricObject(
        meta.get("world_origin", translation), vertices, asset.components, center, mass,
        np.linalg.norm(vertices - center, axis=1).max(),
        meta["object_friction"] * meta["floor_friction"],
        meta["object_restitution"] * meta["floor_restitution"],
    )


def endpoint_errors(origin, pred_pose, gt_pose, index):
    pr, pt = pred_pose
    gr, gt = gt_pose
    delta = (pr[index] - gr[index]) @ origin + pt[index] - gt[index]
    cosine = (np.trace(pr[index] @ gr[index].T) - 1) * 0.5
    return np.linalg.norm(delta), np.degrees(np.arccos(np.clip(cosine, -1, 1)))


def _collision_solid(obj):
    import manifold3d as mf

    parts = [mf.Manifold.hull_points(np.ascontiguousarray(obj.vertices[ids])) for ids in obj.components]
    solid = mf.Manifold.batch_boolean(parts, mf.OpType.Add)
    if solid.status() != mf.Error.NoError or solid.volume() <= 0:
        raise ValueError("Invalid collision solid")
    return solid


def _penetration(objects, poses, boxes, eligible):
    import manifold3d as mf

    solids = [_collision_solid(obj) for obj in objects]
    sizes = [solid.volume() for solid in solids]
    rates = np.zeros(len(eligible))
    for i, j in combinations(range(len(objects)), 2):
        lower = np.maximum(boxes[i][0], boxes[j][0])
        upper = np.minimum(boxes[i][1], boxes[j][1])
        for t in np.flatnonzero(eligible & (upper > lower).all(axis=1)):
            ri, ti = poses[i]
            rj, tj = poses[j]
            intersect = solids[i].transform(np.c_[ri[t], ti[t]]) ^ solids[j].transform(np.c_[rj[t], tj[t]])
            volume = intersect.volume()
            limit = min(sizes[i], sizes[j])
            if intersect.status() != mf.Error.NoError or not -1e-9 <= volume <= limit + max(1e-9, limit * 1e-7):
                raise ValueError("Invalid mesh intersection volume")
            rates[t] += np.clip(volume / limit, 0, 1)
    num_pairs = len(objects) * (len(objects) - 1) // 2
    return 100 * rates / num_pairs


def _groups(low, high):
    parent = list(range(len(low)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in combinations(range(len(parent)), 2):
        if np.all(np.maximum(low[i], low[j]) <= np.minimum(high[i], high[j]) + 0.02):
            parent[root(i)] = root(j)
    groups = {}
    for i in range(len(parent)):
        groups.setdefault(root(i), []).append(i)
    return groups.values()


def _floor_residual(impulse, friction, cap):
    horizontal = np.linalg.norm(impulse[:2])
    vertical = impulse[2]
    height = vertical if horizontal <= friction * vertical and vertical >= 0 else (
        (friction * horizontal + vertical) / (1 + friction**2)
    )
    height = np.clip(height, 0, cap)
    return np.hypot(max(0, horizontal - friction * height), vertical - height)


def interval_samples(objects, poses, frames, stride, raw_dt, bootstrap_states):
    centers, spins, boxes = [], [], []
    dt = np.diff(frames) * raw_dt
    for obj, (rot, trans) in zip(objects, poses):
        centers.append(rot @ obj.center + trans)
        spin = Rotation.from_matrix(rot[1:] @ rot[:-1].transpose(0, 2, 1)).as_rotvec()
        spins.append(np.linalg.norm(spin[:, :2], axis=1) / dt)
        vertices = obj.vertices @ rot.transpose(0, 2, 1) + trans[:, None]
        boxes.append((vertices.min(axis=1), vertices.max(axis=1)))
    warmup = max(3 * stride, frames[bootstrap_states - 1])
    eligible = frames > warmup
    penetration = _penetration(objects, poses, boxes, eligible)
    centers = np.asarray(centers)
    velocity = np.diff(centers, axis=1) / dt[None, :, None]
    spins = np.asarray(spins)
    mass = np.array([o.mass for o in objects])
    radius = np.array([o.radius for o in objects])
    friction = np.array([o.friction for o in objects])
    restitution = np.array([o.restitution for o in objects])
    near_floor = np.array([(lo[:, 2] <= .05) & (hi[:, 2] >= -.05) for lo, hi in boxes])
    times, errors = [], []
    for t in range(1, len(frames) - 1):
        if frames[t - 1] < warmup:
            continue
        window = centers[:, t - 1:t + 2]
        groups = _groups(window.min(axis=1) - radius[:, None], window.max(axis=1) + radius[:, None])
        for members in groups:
            ids = np.asarray(members)
            weights = mass[ids]
            before, after = velocity[ids, t - 1], velocity[ids, t]
            gravity_impulse = 10 * weights.sum() * (dt[t - 1] + dt[t]) / 2
            impulse = (weights[:, None] * (after - before)).sum(axis=0)
            impulse[2] += gravity_impulse
            floor_ids = ids[near_floor[ids, t - 1:t + 2].any(axis=1)]
            if floor_ids.size:
                approach = np.maximum(0, -before[:, 2] + spins[ids, t - 1] * radius[ids])
                cap = gravity_impulse + (1 + restitution[floor_ids].max()) * (weights @ approach)
                residual = _floor_residual(impulse, friction[floor_ids].max(), cap)
            else:
                residual = np.linalg.norm(impulse)
            scale = max(weights @ np.linalg.norm(before, axis=1),
                        weights @ np.linalg.norm(after, axis=1), weights.sum() * .1)
            times.append(frames[t + 1])
            errors.append(residual / scale)
    return frames[eligible], penetration[eligible], np.asarray(times), np.asarray(errors)


def interval_mean(times, values, lower, upper):
    values = values[(times > lower) & (times <= upper)]
    return float(values.mean()) if len(values) else None
