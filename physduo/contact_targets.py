"""Conservative H5-derived collision-event proxies for Pair training."""

from __future__ import annotations

import numpy as np


def impulse_candidates(
    positions: np.ndarray,
    velocities: np.ndarray,
    masses: np.ndarray,
    *,
    minimum_approach_speed: float = 0.05,
    minimum_speed_change: float = 0.2,
    momentum_balance_limit: float = 0.65,
) -> np.ndarray:
    """Return raw-frame indices of plausible two-body normal impulses."""
    positions = np.asarray(positions, dtype=np.float64)
    velocities = np.asarray(velocities, dtype=np.float64)
    masses = np.asarray(masses, dtype=np.float64)
    if positions.shape != velocities.shape or positions.ndim != 3 or positions.shape[0] != 2 or positions.shape[2] != 3:
        raise ValueError("positions/velocities must have shape (2, frames, 3)")
    if masses.shape != (2,) or not np.isfinite(masses).all() or (masses <= 0).any():
        raise ValueError("masses must contain two positive finite values")
    if not np.isfinite(positions).all() or not np.isfinite(velocities).all():
        raise ValueError("positions and velocities must be finite")
    offset = positions[1] - positions[0]
    normal = offset / np.maximum(np.linalg.norm(offset, axis=-1, keepdims=True), 1e-8)
    radial_speed = np.sum((velocities[1] - velocities[0]) * normal, axis=-1)
    momentum_change = np.diff(velocities, axis=1) * masses[:, None, None]
    balance = np.linalg.norm(momentum_change.sum(axis=0), axis=-1) / np.maximum(
        np.linalg.norm(momentum_change, axis=-1).sum(axis=0), 1e-8
    )
    speed_change = radial_speed[1:] - radial_speed[:-1]
    plausible = (
        (radial_speed[:-1] < -minimum_approach_speed)
        & (speed_change >= np.maximum(minimum_speed_change, 0.2 * -radial_speed[:-1]))
        & (balance < momentum_balance_limit)
    )
    return np.flatnonzero(plausible).astype(np.int64) + 1


def event_targets(
    frame_count: int,
    stride: int,
    impacts: np.ndarray,
    radial_speed: np.ndarray,
    *,
    sustained_frames: int = 2,
    stationary_speed: float = 0.2,
) -> dict[str, np.ndarray]:
    """Label each [current, current+stride] interval; indices are zero-based."""
    if stride < 1 or frame_count <= 2 * stride or sustained_frames < 0:
        raise ValueError("invalid frame count, stride, or sustained window")
    radial_speed = np.asarray(radial_speed, dtype=np.float64)
    impacts = np.asarray(impacts, dtype=np.int64)
    if radial_speed.shape != (frame_count,) or (impacts < 1).any() or (impacts >= frame_count).any():
        raise ValueError("invalid radial speed or impact indices")
    current = np.arange(stride, frame_count - stride, dtype=np.int64)
    end = current + stride
    state = np.full(current.shape, "separated", dtype="<U12")
    first_fraction = np.full(current.shape, np.nan, dtype=np.float32)
    if impacts.size:
        impacts = np.unique(impacts)
        nearest_future = np.searchsorted(impacts, current, side="right")
        valid_future = nearest_future < impacts.size
        next_impact = impacts[np.minimum(nearest_future, impacts.size - 1)]
        approaching = valid_future & (next_impact - current <= 10) & (radial_speed[current] < -0.05)
        state[approaching] = "approaching"
        nearest_past = np.searchsorted(impacts, current, side="right") - 1
        valid_past = nearest_past >= 0
        previous_impact = impacts[np.maximum(nearest_past, 0)]
        recent = valid_past & (current - previous_impact <= 10) & (current >= previous_impact)
        state[recent & (radial_speed[end] > stationary_speed)] = "separating"
        state[recent & (current - previous_impact <= sustained_frames) & (np.abs(radial_speed[end]) <= stationary_speed)] = "sustained"
        interval_impact = valid_future & (next_impact <= end)
        state[interval_impact] = "impact"
        first_fraction[interval_impact] = (next_impact[interval_impact] - current[interval_impact]) / stride
    return {
        "current": current,
        "state": state,
        "target": np.isin(state, ("impact", "sustained")).astype(np.float32),
        "first_fraction": first_fraction,
    }


def proximity_window_targets(
    gaps_m: np.ndarray,
    stride: int,
    event_target: np.ndarray,
    *,
    enter_gap_m: float,
    exit_gap_m: float,
) -> np.ndarray:
    """Label near-contact intervals, retaining contact until the raw gap exits."""
    gaps_m = np.asarray(gaps_m, dtype=np.float64)
    event_target = np.asarray(event_target, dtype=np.float32)
    if (gaps_m.ndim != 1 or stride < 1 or len(gaps_m) <= 2 * stride
            or event_target.shape != (len(gaps_m) - 2 * stride,)
            or not np.isfinite(gaps_m).all() or (gaps_m < 0).any()
            or not 0 < enter_gap_m < exit_gap_m):
        raise ValueError("invalid proximity-window gaps, stride, events, or thresholds")
    active = False
    raw_window = np.zeros(len(gaps_m), dtype=bool)
    for index, gap in enumerate(gaps_m):
        if active:
            active = gap <= exit_gap_m
        else:
            active = gap <= enter_gap_m
        raw_window[index] = active
    current = np.arange(stride, len(gaps_m) - stride)
    window = np.array([raw_window[index + 1:index + stride + 1].any()
                       for index in current], dtype=bool)
    return np.maximum(window.astype(np.float32), event_target)
