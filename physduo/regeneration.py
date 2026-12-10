"""Same-frame regeneration eligibility on convex collision geometry.

This is a detached CPU reference CCD for a declared rigid pose interpolation:
linear centre translation and shortest-arc rotation. It is not an exact sweep of
an unknown neural trajectory. Numerical contact skin is 0.1 mm in world units.
Ambiguous/unconverged sweeps fail explicitly rather than masquerading as contact.
"""
from __future__ import annotations
import numpy as np
import os
from pathlib import Path
import time
import torch
from scipy.spatial.transform import Rotation
from .collision_geometry import CollisionAsset, fit_rigid
from .geometry_events import union_distance

GEOMETRY_KEYS = ('geometry_reference', 'precontact_vertices',
                 'precontact_vertex_components', 'geometry_world_scale')


def _interval_sweep(assets, pose, radii, angles, begin, epsilon, tolerance, speed,
                    max_nodes=8192):
    """Resolve grazing sweeps with certified swept-volume lower bounds.

    Work in the translating frame of object 0. Each rotating vertex deviates
    from its endpoint chord by at most r * angle**2 * interval**2 / 8.
    Thus the distance between endpoint convex hulls, minus these errors, is
    a lower bound over the entire interval. Hull overlap is NEVER contact:
    only an actual interpolated-pose distance witness can activate Pair.
    """
    identity = (np.eye(3), np.zeros(3))
    cache = {}
    def sample(t):
        if t not in cache:
            rotations, centers = pose(t)
            centers = centers - centers[0]
            vertices = [asset.vertices @ rotation.T + center
                        for asset, rotation, center in zip(assets, rotations, centers)]
            shapes = [CollisionAsset(v, a.components, []) for v, a in zip(vertices, assets)]
            distance = union_distance(*shapes, identity, identity,
                                      cutoff=float('inf'), tolerance=tolerance)
            cache[t] = (vertices, distance)
        return cache[t]
    def witness(t):
        upper = sample(t)[1]['upper_m']
        return upper is not None and upper <= epsilon + tolerance

    best = 1. if witness(1.) else None
    pending = [(begin, 1.)]
    for node in range(max_nodes):
        if not pending:
            return best is not None, best if best is not None else -1., len(cache)
        a, b = pending.pop()
        if best is not None:
            if a >= best:
                continue
            b = min(b, best)
            if speed * (best - a) <= tolerance:
                # Left-to-right traversal certified all earlier intervals;
                # this contact witness is within the numerical motion tolerance.
                return True, best, len(cache)
        va, _ = sample(a); vb, _ = sample(b)
        swept = []
        for asset, first, last in zip(assets, va, vb):
            count = len(first)
            parts = [np.r_[indices, indices + count] for indices in asset.components]
            swept.append(CollisionAsset(np.concatenate([first, last]), parts, []))
        lower = union_distance(*swept, identity, identity, cutoff=float('inf'),
                               tolerance=tolerance)['lower_m']
        chord_error = float(np.sum(radii * angles**2)) * (b - a)**2 / 8
        if lower - chord_error > epsilon:
            continue
        middle = (a + b) / 2
        if middle == a or middle == b:
            raise RuntimeError('regeneration CCD interval unresolved at machine precision')
        if witness(middle):
            best = middle
            pending.append((a, middle))
        else:
            pending.extend([(middle, b), (a, middle)])
    raise RuntimeError('regeneration CCD interval budget exhausted; no proximity fallback')


def _sweep(assets, reference, start, end, epsilon, max_iterations=64):
    rotations0, centers0 = fit_rigid(reference, start)
    rotations1, centers1 = fit_rigid(reference, end)
    rv = Rotation.from_matrix(rotations1 @ rotations0.swapaxes(-1, -2)).as_rotvec()
    radii = np.array([np.linalg.norm(a.vertices, axis=1).max() for a in assets])
    displacement = centers1 - centers0
    relative0 = centers0[1] - centers0[0]
    relative_step = displacement[1] - displacement[0]
    fraction = np.clip(-relative0 @ relative_step / max(relative_step @ relative_step, 1e-30), 0, 1)
    if np.linalg.norm(relative0 + fraction * relative_step) > radii.sum() + epsilon:
        return False, -1., 0
    bound = np.linalg.norm(relative_step) + np.sum(radii * np.linalg.norm(rv, axis=1))
    tolerance = epsilon * .05
    def pose(t):
        return Rotation.from_rotvec(rv * t).as_matrix() @ rotations0, centers0 + t * displacement
    t = 0.
    for iteration in range(max_iterations):
        rot = Rotation.from_rotvec(rv * t).as_matrix() @ rotations0
        centers = centers0 + t * displacement
        result = union_distance(assets[0], assets[1], (rot[0], centers[0]),
                                (rot[1], centers[1]), cutoff=float('inf'), tolerance=tolerance)
        upper, lower = result['upper_m'], result['lower_m']
        if upper is not None and upper <= epsilon + tolerance:
            return True, t, iteration + 1
        if bound < 1e-15 or lower - bound * (1 - t) > epsilon:
            return False, -1., iteration + 1
        if t >= 1 and lower > epsilon:
            return False, -1., iteration + 1
        if lower <= epsilon:
            break
        advance = .9 * (lower - epsilon) / bound
        if advance < 1e-14:
            break
        t = min(1., t + advance)
    yes, toi, work = _interval_sweep(assets, pose, radii, np.linalg.norm(rv, axis=1),
                                    t, epsilon, tolerance, bound)
    return yes, toi, iteration + 1 + work


@torch.no_grad()
def regeneration_mask(start, end, geometry):
    if geometry is None or any(k not in geometry for k in GEOMETRY_KEYS):
        raise ValueError('regenerate requires full collision components and matched geometry reference')
    arrays = {k: geometry[k].detach().double().cpu().numpy() for k in GEOMETRY_KEYS}
    first, last = start.detach().double().cpu().numpy(), end.detach().double().cpu().numpy()
    if first.shape != last.shape or first.ndim != 4 or first.shape[1] != 2:
        raise ValueError('regenerate expects B,2,P,3 states')
    if not np.isfinite(first).all() or not np.isfinite(last).all():
        raise ValueError('nonfinite regeneration states')
    active, fraction, iterations = [], [], []
    for b in range(len(first)):
        scale = arrays['geometry_world_scale'][b].reshape(-1)
        if not (scale > 0).all() or not np.allclose(scale, scale[0]):
            raise ValueError('inconsistent geometry world scales')
        assets = []
        for o in range(2):
            ids = arrays['precontact_vertex_components'][b, o].astype(int)
            vertices = arrays['precontact_vertices'][b, o][ids >= 0]
            component_ids = ids[ids >= 0]
            parts = [np.flatnonzero(component_ids == i) for i in np.unique(component_ids)]
            if not parts: raise ValueError('missing collision components')
            assets.append(CollisionAsset(vertices, parts, []))
        ref = arrays['geometry_reference'][b]
        ref = ref - ref.mean(1, keepdims=True)
        try:
            yes, toi, work = _sweep(assets, ref, first[b], last[b], epsilon=1e-4 * scale[0])
        except RuntimeError as exc:
            dump_dir = os.environ.get('PHYSDUO_CCD_FAILURE_DIR')
            if dump_dir:
                destination = Path(dump_dir)
                destination.mkdir(parents=True, exist_ok=True)
                destination = destination / f'ccd_{os.getpid()}_{time.time_ns()}.npz'
                np.savez_compressed(destination, start=first[b:b+1], end=last[b:b+1],
                                    **{key: value[b:b+1] for key, value in arrays.items()})
                raise RuntimeError(f'{exc}; reproduction={destination}') from exc
            raise
        active.append(yes); fraction.append(toi); iterations.append(work)
    mask = torch.tensor(active, dtype=torch.bool, device=start.device)
    return mask, {'contact_candidate': mask, 'contact_entered': mask,
                  'contact_retained': torch.zeros_like(mask),
                  'toi_fraction': torch.tensor(fraction, dtype=torch.float32, device=start.device),
                  'regeneration_geometry_confirmed': mask,
                  'regeneration_ccd_iterations': torch.tensor(iterations, device=start.device)}
