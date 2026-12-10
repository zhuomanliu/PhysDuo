"""Rigid-geometry utilities shared by both model stages."""

from __future__ import annotations

import torch


def _matrix_to_rotvec_quaternion(rotation: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    if rotation.ndim != 3 or rotation.shape[-2:] != (3, 3):
        raise ValueError(f"rotation must have shape (B, 3, 3), got {tuple(rotation.shape)}")
    m00, m01, m02 = rotation[:, 0, 0], rotation[:, 0, 1], rotation[:, 0, 2]
    m10, m11, m12 = rotation[:, 1, 0], rotation[:, 1, 1], rotation[:, 1, 2]
    m20, m21, m22 = rotation[:, 2, 0], rotation[:, 2, 1], rotation[:, 2, 2]
    trace = m00 + m11 + m22
    s_trace = 2.0 * torch.sqrt(torch.clamp(trace + 1.0, min=eps))
    s_x = 2.0 * torch.sqrt(torch.clamp(1.0 + m00 - m11 - m22, min=eps))
    s_y = 2.0 * torch.sqrt(torch.clamp(1.0 + m11 - m00 - m22, min=eps))
    s_z = 2.0 * torch.sqrt(torch.clamp(1.0 + m22 - m00 - m11, min=eps))
    q_trace = torch.stack(
        (0.25 * s_trace, (m21 - m12) / (s_trace + eps),
         (m02 - m20) / (s_trace + eps), (m10 - m01) / (s_trace + eps)), dim=1
    )
    q_x = torch.stack(
        ((m21 - m12) / (s_x + eps), 0.25 * s_x,
         (m01 + m10) / (s_x + eps), (m02 + m20) / (s_x + eps)), dim=1
    )
    q_y = torch.stack(
        ((m02 - m20) / (s_y + eps), (m01 + m10) / (s_y + eps),
         0.25 * s_y, (m12 + m21) / (s_y + eps)), dim=1
    )
    q_z = torch.stack(
        ((m10 - m01) / (s_z + eps), (m02 + m20) / (s_z + eps),
         (m12 + m21) / (s_z + eps), 0.25 * s_z), dim=1
    )
    trace_mask = trace > 0.0
    x_mask = ~trace_mask & (m00 >= m11) & (m00 >= m22)
    y_mask = ~trace_mask & ~x_mask & (m11 >= m22)
    quaternion = torch.where(trace_mask[:, None], q_trace, q_z)
    quaternion = torch.where(x_mask[:, None], q_x, quaternion)
    quaternion = torch.where(y_mask[:, None], q_y, quaternion)
    quaternion = quaternion / torch.linalg.vector_norm(
        quaternion, dim=1, keepdim=True
    ).clamp_min(eps)
    quaternion = torch.where(quaternion[:, :1] < 0.0, -quaternion, quaternion)
    scalar = quaternion[:, 0].clamp(-1.0, 1.0)
    vector = quaternion[:, 1:]
    norm = torch.linalg.vector_norm(vector, dim=1)
    angle = 2.0 * torch.atan2(norm, scalar)
    scale = torch.where(norm > eps, angle / norm.clamp_min(eps), torch.full_like(norm, 2.0))
    return scale[:, None] * vector


def rigid_angular_velocity(
    previous: torch.Tensor,
    current: torch.Tensor,
    dt: float,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Estimate rigid angular velocity through a batched Kabsch solve."""
    if previous.ndim != 3 or previous.shape != current.shape or previous.shape[-1] != 3:
        raise ValueError("previous and current must have matching shape (B, N, 3)")
    source = previous.float() - previous.float().mean(dim=1, keepdim=True)
    target = current.float() - current.float().mean(dim=1, keepdim=True)
    u, _, vh = torch.linalg.svd(source.transpose(1, 2) @ target, full_matrices=False)
    v = vh.transpose(-2, -1)
    rotation = v @ u.transpose(-2, -1)
    reflected = torch.det(rotation) < 0
    if reflected.any():
        v = v.clone()
        v[reflected, :, -1] *= -1
        rotation = v @ u.transpose(-2, -1)
    return _matrix_to_rotvec_quaternion(rotation, eps=eps) / float(dt)


def farthest_point_indices(points: torch.Tensor, count: int) -> torch.Tensor:
    """Deterministic batched farthest-point sampling for ``(B, P, 3)`` clouds."""
    if points.ndim != 3 or points.shape[-1] != 3:
        raise ValueError("points must have shape (B, P, 3)")
    if not 3 <= count <= points.shape[1]:
        raise ValueError("count must be between 3 and the number of points")
    batch = points.shape[0]
    selected = torch.empty(batch, count, dtype=torch.long, device=points.device)
    center = points.mean(dim=1, keepdim=True)
    selected[:, 0] = ((points - center) ** 2).sum(-1).argmax(-1)
    rows = torch.arange(batch, device=points.device)
    distance = ((points - points[rows, selected[:, 0]][:, None]) ** 2).sum(-1)
    for index in range(1, count):
        selected[:, index] = distance.argmax(-1)
        candidate = points[rows, selected[:, index]][:, None]
        distance = torch.minimum(distance, ((points - candidate) ** 2).sum(-1))
    return selected


def kabsch_transform(source: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit the row-vector transform ``source @ R + t = target``."""
    output_dtype = source.dtype
    # CUDA determinant/SVD do not support BF16. Disabling autocast for the
    # entire solve is necessary because autocast would otherwise cast the
    # FP32 matrix products following SVD back to BF16 before ``det``.
    with torch.autocast(device_type=source.device.type, enabled=False):
        source_float = source.float()
        target_float = target.float()
        source_center = source_float.mean(dim=1, keepdim=True)
        target_center = target_float.mean(dim=1, keepdim=True)
        covariance = (source_float - source_center).transpose(1, 2) @ (
            target_float - target_center
        )
        u, _, vh = torch.linalg.svd(covariance)
        rotation = u @ vh
        determinant = torch.det(rotation)
        correction = torch.ones(
            source.shape[0], 3, device=source.device, dtype=rotation.dtype
        )
        correction[:, -1] = determinant
        rotation = u @ torch.diag_embed(correction) @ vh
        translation = target_center - source_center @ rotation
    return rotation.to(output_dtype), translation.to(output_dtype)


def rotation_matrix_to_rotvec(rotation: torch.Tensor) -> torch.Tensor:
    """Convert row-vector rotation matrices to axis-angle vectors."""
    column_rotation = rotation.transpose(-1, -2).float()
    trace = column_rotation.diagonal(dim1=-2, dim2=-1).sum(-1)
    angle = torch.acos(((trace - 1.0) * 0.5).clamp(-1.0 + 1e-7, 1.0 - 1e-7))
    skew = torch.stack(
        (column_rotation[..., 2, 1] - column_rotation[..., 1, 2],
         column_rotation[..., 0, 2] - column_rotation[..., 2, 0],
         column_rotation[..., 1, 0] - column_rotation[..., 0, 1]),
        dim=-1,
    )
    scale = angle / (2.0 * torch.sin(angle)).clamp_min(1e-7)
    vector = skew * scale[..., None]
    small = angle < 1e-4
    return torch.where(small[..., None], 0.5 * skew, vector).to(rotation.dtype)


def rotvec_to_rotation_matrix(vector: torch.Tensor) -> torch.Tensor:
    """Convert axis-angle vectors to row-vector rotation matrices."""
    vector = vector.float()
    angle = torch.linalg.vector_norm(vector, dim=-1, keepdim=True)
    axis = vector / angle.clamp_min(1e-8)
    x, y, z = axis.unbind(-1)
    zero = torch.zeros_like(x)
    skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1).reshape(*x.shape, 3, 3)
    identity = torch.eye(3, device=vector.device, dtype=vector.dtype).expand_as(skew)
    column_rotation = identity + torch.sin(angle)[..., None] * skew + (
        1.0 - torch.cos(angle)
    )[..., None] * (skew @ skew)
    return column_rotation.transpose(-1, -2)


def angular_velocity(source: torch.Tensor, target: torch.Tensor, dt: float | torch.Tensor) -> torch.Tensor:
    rotation, _ = kabsch_transform(source, target)
    dt_tensor = torch.as_tensor(dt, device=source.device, dtype=source.dtype)
    return rotation_matrix_to_rotvec(rotation) / dt_tensor[..., None]


def swept_aabb_toi(
    previous_a: torch.Tensor, current_a: torch.Tensor,
    previous_b: torch.Tensor, current_b: torch.Tensor,
    margin: float = 0.0,
) -> torch.Tensor:
    """First overlap time in ``[0,1]`` for linearly swept point-cloud AABBs."""
    a0_min, a0_max = previous_a.amin(1), previous_a.amax(1)
    b0_min, b0_max = previous_b.amin(1), previous_b.amax(1)
    a1_min, a1_max = current_a.amin(1), current_a.amax(1)
    b1_min, b1_max = current_b.amin(1), current_b.amax(1)
    enter = torch.zeros(previous_a.shape[0], device=previous_a.device)
    leave = torch.ones_like(enter)
    valid = torch.ones_like(enter, dtype=torch.bool)
    for start, end in ((a0_min - b0_max, a1_min - b1_max),
                       (b0_min - a0_max, b1_min - a1_max)):
        start = start - margin
        end = end - margin
        slope = end - start
        stationary = slope.abs() < 1e-12
        valid &= ~(stationary & (start > 0)).any(dim=-1)
        candidate = -start / torch.where(stationary, torch.ones_like(slope), slope)
        enter = torch.maximum(enter, torch.where(slope < 0, candidate, torch.zeros_like(candidate)).amax(-1))
        leave = torch.minimum(leave, torch.where(slope > 0, candidate, torch.ones_like(candidate)).amin(-1))
    hit = valid & (enter <= leave) & (leave >= 0) & (enter <= 1)
    return torch.where(hit, enter.clamp(0, 1), torch.full_like(enter, float("inf")))


@torch.no_grad()
def predicted_contact_risk(start: torch.Tensor, free: torch.Tensor,
                           margin: float) -> torch.Tensor:
    """Conservative point-cloud swept-AABB proxy, using predicted states only.

    Include both endpoints and within-step crossings. Inflate the pair margin
    by non-translational endpoint motion to reduce missed rotational contacts.
    This is not exact continuous collision detection on the collision meshes.
    """
    start, free = start.float(), free.float()
    motion = free - start
    non_translation = motion - motion.mean(2, keepdim=True)
    padding = non_translation.norm(dim=-1).amax(2).sum(1)
    toi = swept_aabb_toi(start[:, 0], free[:, 0], start[:, 1], free[:, 1],
                         margin=margin + padding[:, None])
    return torch.isfinite(toi)
