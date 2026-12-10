"""Offline convex-solid distance bounds and raw-frame contact event candidates."""

from __future__ import annotations

from itertools import combinations

import numpy as np

from .collision_geometry import CollisionAsset


def closest_simplex(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    best_indices, best_weights, best_squared = None, None, float("inf")
    for size in range(1, min(len(points), 4) + 1):
        for subset in combinations(range(len(points)), size):
            selected = points[list(subset)]
            if size == 1:
                weights = np.ones(1)
            else:
                basis = (selected[1:] - selected[0]).T
                coefficients = np.linalg.lstsq(basis, -selected[0], rcond=1e-12)[0]
                weights = np.r_[1 - coefficients.sum(), coefficients]
                if (weights < -1e-10).any():
                    continue
                weights = np.maximum(weights, 0)
                weights /= weights.sum()
            squared = float(np.square(weights @ selected).sum())
            if squared < best_squared:
                best_indices, best_weights, best_squared = np.asarray(subset), weights, squared
    retained = best_weights > 1e-12
    weights = best_weights[retained]
    return best_indices[retained], weights / weights.sum()


def convex_distance(first: np.ndarray, second: np.ndarray, *, tolerance: float = 1e-6,
                    max_iterations: int = 64) -> dict:
    """GJK distance bounds for convex hulls, including edge/face witness pairs."""
    if tolerance <= 0 or max_iterations < 1:
        raise ValueError("positive tolerance and iteration limit required")
    first, second = np.asarray(first, dtype=np.float64), np.asarray(second, dtype=np.float64)
    if any(points.ndim != 2 or points.shape[1] != 3 or len(points) == 0 or not np.isfinite(points).all()
           for points in (first, second)):
        raise ValueError("finite nonempty (N, 3) vertex arrays required")
    origin = first.mean(0)
    first, second = first - origin, second - origin
    direction = first.mean(0) - second.mean(0)
    if np.linalg.norm(direction) < 1e-12:
        direction = np.array([1., 0., 0.])
    first_support = [first[np.argmin(first @ direction)]]
    second_support = [second[np.argmax(second @ direction)]]
    lower = 0.0
    converged = False
    for iteration in range(max_iterations):
        difference = np.asarray(first_support) - np.asarray(second_support)
        indices, weights = closest_simplex(difference)
        first_support = [first_support[index] for index in indices]
        second_support = [second_support[index] for index in indices]
        witness_first = weights @ np.asarray(first_support)
        witness_second = weights @ np.asarray(second_support)
        closest = witness_first - witness_second
        upper = float(np.linalg.norm(closest))
        if upper <= tolerance:
            converged = True
            break
        direction = closest / upper
        new_first = first[np.argmin(first @ direction)]
        new_second = second[np.argmax(second @ direction)]
        lower = max(lower, float(direction @ (new_first - new_second)), 0.0)
        if upper - lower <= tolerance:
            converged = True
            break
        if iteration + 1 < max_iterations:
            first_support.append(new_first)
            second_support.append(new_second)
    return {
        "lower_m": min(lower, upper), "upper_m": upper, "converged": converged,
        "normal": (witness_second - witness_first) / upper if upper > tolerance else None,
        "witness_first": witness_first + origin, "witness_second": witness_second + origin,
        "iterations": iteration + 1,
    }


def union_distance(first: CollisionAsset, second: CollisionAsset, first_pose, second_pose,
                   *, cutoff: float, tolerance: float = 1e-6) -> dict:
    """Bound convex-union distance; prune pairs only by certified AABB lower bounds."""
    first_world = first.vertices @ first_pose[0].T + first_pose[1]
    second_world = second.vertices @ second_pose[0].T + second_pose[1]
    first_parts = [first_world[indices] for indices in first.components]
    second_parts = [second_world[indices] for indices in second.components]
    first_lower = np.asarray([part.min(0) for part in first_parts])
    first_upper = np.asarray([part.max(0) for part in first_parts])
    second_lower = np.asarray([part.min(0) for part in second_parts])
    second_upper = np.asarray([part.max(0) for part in second_parts])
    gaps = np.maximum(np.maximum(first_lower[:, None] - second_upper[None], second_lower[None] - first_upper[:, None]), 0)
    bounds = np.linalg.norm(gaps, axis=-1)
    lower = bounds.copy()
    best, best_pair = None, None
    for flat in np.argsort(bounds, axis=None):
        first_index, second_index = np.unravel_index(flat, bounds.shape)
        limit = min(cutoff, best["upper_m"]) if best else cutoff
        if bounds[first_index, second_index] > limit:
            break
        result = convex_distance(first_parts[first_index], second_parts[second_index], tolerance=tolerance)
        lower[first_index, second_index] = max(lower[first_index, second_index], result["lower_m"])
        if best is None or result["upper_m"] < best["upper_m"]:
            best, best_pair = result, [int(first_index), int(second_index)]
        if best["upper_m"] <= tolerance:
            break
    global_lower = float(lower.min())
    if best is None:
        return {"lower_m": global_lower, "upper_m": None, "converged": True,
                "normal": None, "witness_first": None, "witness_second": None, "component_pair": None}
    global_upper = best["upper_m"]
    return {**best, "lower_m": min(global_lower, global_upper),
            "converged": global_upper - global_lower <= tolerance, "component_pair": best_pair}


def classify_events(lower: np.ndarray, upper: np.ndarray, overlap: np.ndarray, *,
                    enter_margin: float, exit_margin: float, tolerance: float) -> dict:
    """Keep uncertain geometry explicit; margins define proximity, not true contact."""
    if not 0 < tolerance < enter_margin < exit_margin:
        raise ValueError("require 0 < tolerance < enter_margin < exit_margin")
    states, active, starts, ends = [], False, [], []
    candidate = np.zeros(len(lower), dtype=bool)
    uncertain = np.zeros(len(lower), dtype=bool)
    for index, (minimum, maximum, inside) in enumerate(zip(lower, upper, overlap)):
        if minimum > exit_margin:
            if active:
                ends.append(index)
            active = False
            state = "separated"
        elif inside or np.isfinite(maximum) and maximum <= enter_margin:
            if not active:
                starts.append(index)
            active = True
            state = "sampled_overlap" if inside else "near"
        elif active and np.isfinite(maximum) and maximum <= exit_margin:
            state = "near_retained"
        else:
            state = "uncertain"
            uncertain[index] = True
        candidate[index] = active and not uncertain[index]
        states.append(state)
    return {"geometry_state": states, "candidate_mask": candidate, "uncertain_mask": uncertain,
            "entry_indices": starts, "exit_indices": ends}


def stride_events(candidate: np.ndarray, uncertain: np.ndarray, stride: int) -> list[dict]:
    if stride < 1 or candidate.shape != uncertain.shape:
        raise ValueError("positive stride and matching event masks required")
    rows = []
    for current in range(stride, len(candidate) - stride):
        interval = np.flatnonzero(candidate[current + 1:current + stride + 1])
        rows.append({"current_index": current, "next_index": current + stride,
                     "interval_has_candidate": bool(len(interval)),
                     "interval_has_uncertainty": bool(uncertain[current + 1:current + stride + 1].any()),
                     "first_candidate_fraction": float((interval[0] + 1) / stride) if len(interval) else None})
    return rows
