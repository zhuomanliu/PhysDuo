"""Collision asset alignment and sampled containment in convex decompositions."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull
import torch


@dataclass
class CollisionAsset:
    vertices: np.ndarray
    components: list[np.ndarray]
    equations: list[np.ndarray]


def read_collision_asset(path: str | Path) -> CollisionAsset:
    vertices = []
    component_faces: list[list[int]] = []
    current_faces: list[int] = []
    for line in Path(path).read_text().splitlines():
        fields = line.split()
        if not fields:
            continue
        if fields[0] == "v":
            vertices.append([float(value) for value in fields[1:4]])
        elif fields[0] in ("o", "g"):
            if current_faces:
                component_faces.append(current_faces)
                current_faces = []
        elif fields[0] == "f":
            for value in fields[1:]:
                index = int(value.split("/")[0])
                current_faces.append(index - 1 if index > 0 else len(vertices) + index)
    if current_faces:
        component_faces.append(current_faces)
    points = np.asarray(vertices, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or not component_faces:
        raise ValueError(f"invalid OBJ collision asset: {path}")
    components = [np.unique(indices) for indices in component_faces]
    if any(indices.min() < 0 or indices.max() >= len(points) for indices in components):
        raise ValueError(f"out-of-range OBJ vertex index: {path}")
    if any(len(indices) < 4 for indices in components):
        raise ValueError(f"degenerate collision component: {path}")
    equations = [ConvexHull(points[indices]).equations for indices in components]
    return CollisionAsset(points, components, equations)


def fit_rigid(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    source_center, target_center = source.mean(-2), target.mean(-2)
    centered_source = source - source_center[..., None, :]
    centered_target = target - target_center[..., None, :]
    left, _, right = np.linalg.svd(np.swapaxes(centered_source, -1, -2) @ centered_target)
    rotation = np.swapaxes(right, -1, -2) @ np.swapaxes(left, -1, -2)
    reflected = np.linalg.det(rotation) < 0
    right = right.copy()
    right[..., -1, :] *= np.where(reflected, -1.0, 1.0)[..., None]
    rotation = np.swapaxes(right, -1, -2) @ np.swapaxes(left, -1, -2)
    translation = target_center - np.einsum("...ij,...j->...i", rotation, source_center)
    return rotation, translation


def align_asset(
    asset: CollisionAsset,
    indices: np.ndarray,
    corresponding_points: np.ndarray,
    tolerance: float = 1e-5,
) -> tuple[CollisionAsset, float]:
    indices = np.asarray(indices, dtype=np.int64)
    if len(indices) < 4 or indices.min() < 0 or indices.max() >= len(asset.vertices):
        raise ValueError("invalid H5 mesh vertex correspondence")
    source = asset.vertices[indices]
    if source.shape != corresponding_points.shape:
        raise ValueError("mesh correspondence shape mismatch")
    source_radius = np.linalg.norm(source - source.mean(0), axis=-1)
    target_radius = np.linalg.norm(corresponding_points - corresponding_points.mean(0), axis=-1)
    scale = float(np.median(target_radius / np.maximum(source_radius, 1e-12)))
    rotation, translation = fit_rigid(source * scale, corresponding_points)
    vertices = asset.vertices * scale @ rotation.T + translation
    residual = float(np.abs(vertices[indices] - corresponding_points).max())
    if residual > tolerance:
        raise ValueError(f"collision asset alignment residual {residual:.8g} exceeds {tolerance}")
    equations = [ConvexHull(vertices[component]).equations for component in asset.components]
    return CollisionAsset(vertices, asset.components, equations), residual


def convex_union_field(
    points: torch.Tensor,
    equations: list[torch.Tensor],
) -> torch.Tensor:
    if not equations:
        raise ValueError("at least one convex component is required")
    field = torch.full(points.shape[:-1], float("inf"), dtype=points.dtype, device=points.device)
    for component in equations:
        component_field = (points @ component[:, :3].T + component[:, 3]).amax(-1)
        field = torch.minimum(field, component_field)
    return field


def sampled_penetration(
    first_points: np.ndarray,
    second_points: np.ndarray,
    first_pose: tuple[np.ndarray, np.ndarray],
    second_pose: tuple[np.ndarray, np.ndarray],
    first_asset: CollisionAsset,
    second_asset: CollisionAsset,
    *,
    device: torch.device,
    tolerance: float = 1e-4,
    batch_size: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    counts, depths = [], []
    first_rotation, first_translation = first_pose
    second_rotation, second_translation = second_pose
    equations_first = [torch.as_tensor(value, dtype=torch.float64, device=device) for value in first_asset.equations]
    equations_second = [torch.as_tensor(value, dtype=torch.float64, device=device) for value in second_asset.equations]
    for start in range(0, len(first_rotation), batch_size):
        selection = slice(start, start + batch_size)
        first_world = first_points @ np.swapaxes(first_rotation[selection], -1, -2) + first_translation[selection, None]
        second_world = second_points @ np.swapaxes(second_rotation[selection], -1, -2) + second_translation[selection, None]
        first_in_second = (first_world - second_translation[selection, None]) @ second_rotation[selection]
        second_in_first = (second_world - first_translation[selection, None]) @ first_rotation[selection]
        with torch.no_grad():
            field_first = convex_union_field(torch.as_tensor(first_in_second, device=device), equations_second)
            field_second = convex_union_field(torch.as_tensor(second_in_first, device=device), equations_first)
            field = torch.cat((field_first, field_second), dim=-1)
            counts.append((field < -tolerance).sum(-1).cpu().numpy())
            depths.append((-field.amin(-1)).clamp_min(0).cpu().numpy())
    return np.concatenate(counts), np.concatenate(depths)


def sampled_geometry_features(
    first_asset: CollisionAsset,
    second_asset: CollisionAsset,
    first_pose: tuple[np.ndarray, np.ndarray],
    second_pose: tuple[np.ndarray, np.ndarray],
    *,
    device: torch.device,
    tolerance: float = 1e-4,
) -> dict[str, np.ndarray]:
    """Return framewise vertex-to-convex-union proximity and containment proxies.

    The convex-halfspace field is signed for each convex component and unioned by
    minimum: negative means a sampled vertex is inside the other collision solid.
    Positive values measure the nearest violated supporting plane for the sampled
    vertices. This is a geometry event proxy, not an exact mesh distance or SDF.
    """
    first_rotation, first_translation = first_pose
    second_rotation, second_translation = second_pose
    first_vertices = first_asset.vertices
    second_vertices = second_asset.vertices
    equations_first = [torch.as_tensor(value, dtype=torch.float64, device=device) for value in first_asset.equations]
    equations_second = [torch.as_tensor(value, dtype=torch.float64, device=device) for value in second_asset.equations]
    first_minimum, second_minimum, first_counts, second_counts = [], [], [], []
    for offset in range(0, len(first_rotation), 8):
        selected = slice(offset, offset + 8)
        first_world = first_vertices @ np.swapaxes(first_rotation[selected], -1, -2) + first_translation[selected, None]
        second_world = second_vertices @ np.swapaxes(second_rotation[selected], -1, -2) + second_translation[selected, None]
        first_local = (first_world - second_translation[selected, None]) @ second_rotation[selected]
        second_local = (second_world - first_translation[selected, None]) @ first_rotation[selected]
        first_field = convex_union_field(torch.as_tensor(first_local, device=device), equations_second)
        second_field = convex_union_field(torch.as_tensor(second_local, device=device), equations_first)
        first_minimum.append(first_field.amin(-1).cpu().numpy())
        second_minimum.append(second_field.amin(-1).cpu().numpy())
        first_counts.append((first_field < -tolerance).sum(-1).cpu().numpy())
        second_counts.append((second_field < -tolerance).sum(-1).cpu().numpy())
    first_minimum, second_minimum = np.concatenate(first_minimum), np.concatenate(second_minimum)
    inside_first, inside_second = np.concatenate(first_counts), np.concatenate(second_counts)
    min_field = np.minimum(first_minimum, second_minimum)
    return {
        "first_to_second_min_field_m": first_minimum,
        "second_to_first_min_field_m": second_minimum,
        "min_field_m": min_field,
        "inside_first_count": inside_first,
        "inside_second_count": inside_second,
        "inside_sample_count": inside_first + inside_second,
        "sampled_depth_lower_bound_m": np.maximum(-min_field, 0),
    }
