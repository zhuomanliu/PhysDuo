"""Checkpoint-compatible pairwise interaction model."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


def _transformer(
    width: int,
    heads: int,
    layers: int,
    mlp_ratio: float,
    dropout: float,
) -> nn.TransformerEncoder:
    block = nn.TransformerEncoderLayer(
        d_model=width,
        nhead=heads,
        dim_feedforward=int(mlp_ratio * width),
        dropout=dropout,
        activation="gelu",
        batch_first=True,
        norm_first=True,
    )
    return nn.TransformerEncoder(block, num_layers=layers, norm=nn.LayerNorm(width))


class PairDynamics(nn.Module):
    """Pair correction network used for both Pair and MOVi scenes."""

    def __init__(
        self,
        points: int = 128,
        anchors: int = 4,
        width: int = 256,
        heads: int = 8,
        layers: int = 3,
        stage_layers: int = 1,
        point_hidden_dim: int = 128,
        gate_hidden_dim: int = 192,
        dt_hidden_dim: int = 128,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        gate_initial_probability: float = 0.05,
        max_translation_scale: float = 0.25,
        max_delta_omega: float = 40.0,
        physical_dim: int = 12,
        reference_dt: float = 0.0417,
        gate_threshold: float = 0.5,
        proximity_scale: float = 0.03,
        broad_phase_scale: float = 0.25,
        swept_samples: int = 5,
        phase_gate: dict | None = None,
    ) -> None:
        super().__init__()
        if not 3 <= anchors <= points:
            raise ValueError("anchors must be between 3 and points")
        if physical_dim != 12:
            raise ValueError("the released data representation has 12 physical channels")
        if width % heads:
            raise ValueError("width must be divisible by heads")
        if reference_dt <= 0.0:
            raise ValueError("reference_dt must be positive")
        if min(layers, stage_layers, point_hidden_dim, gate_hidden_dim, dt_hidden_dim) <= 0:
            raise ValueError("layer counts and hidden dimensions must be positive")
        if mlp_ratio <= 0.0:
            raise ValueError("mlp_ratio must be positive")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if not 0.0 < gate_initial_probability < 1.0:
            raise ValueError("gate_initial_probability must be in (0, 1)")
        if max_translation_scale <= 0.0 or max_delta_omega <= 0.0:
            raise ValueError("correction scales must be positive")

        self.points = int(points)
        self.anchors = int(anchors)
        self.width = int(width)
        self.reference_dt = float(reference_dt)
        self.gate_threshold = float(gate_threshold)
        self.configure_phase_gate(phase_gate)
        self.proximity_scale = float(proximity_scale)
        self.broad_phase_scale = float(broad_phase_scale)
        self.swept_samples = int(swept_samples)
        self.max_translation_scale = float(max_translation_scale)
        self.max_delta_omega = float(max_delta_omega)
        if self.broad_phase_scale <= 0.0 or self.swept_samples < 2:
            raise ValueError("broad_phase_scale must be positive and swept_samples >= 2")

        # These frozen layers are retained because they are part of the released
        # checkpoint layout. The paper's self-aligned path does not execute them.
        self.object_token_type = nn.Parameter(torch.zeros(1, 1, width))
        self.contact_token_type = nn.Parameter(torch.zeros(1, 1, width))
        nn.init.normal_(self.object_token_type, mean=0.0, std=0.02)
        nn.init.normal_(self.contact_token_type, mean=0.0, std=0.02)
        self.point_encoder = nn.Sequential(
            nn.Linear(7, point_hidden_dim), nn.SiLU(),
            nn.Linear(point_hidden_dim, point_hidden_dim), nn.SiLU(),
        )
        self.contact_pool = nn.Sequential(
            nn.Linear(2 * point_hidden_dim, width), nn.SiLU(), nn.LayerNorm(width)
        )
        self.state_encoder = nn.Sequential(
            nn.Linear(19, width), nn.SiLU(), nn.Linear(width, width), nn.LayerNorm(width)
        )
        self.contact_token_proj = nn.Sequential(
            nn.Linear(point_hidden_dim, width), nn.LayerNorm(width)
        )
        self.pair_transformer = _transformer(
            width, heads, layers, mlp_ratio, dropout
        )

        self.self_point_encoder = nn.Sequential(
            nn.Linear(9, width), nn.SiLU(), nn.LayerNorm(width)
        )
        self.self_physics_encoder = nn.Sequential(
            nn.Linear(6, width), nn.SiLU(), nn.Linear(width, width)
        )
        self.self_spatial_encoder = _transformer(
            width, heads, stage_layers, mlp_ratio, dropout
        )
        self.self_object_encoder = _transformer(
            width, heads, stage_layers, mlp_ratio, dropout
        )
        self.self_temporal_encoder = _transformer(
            width, heads, stage_layers, mlp_ratio, dropout
        )

        self.anchor_correction_head = nn.Linear(width, 3 * anchors + 3)
        nn.init.zeros_(self.anchor_correction_head.weight)
        nn.init.zeros_(self.anchor_correction_head.bias)

        # Also retained for strict loading; only anchor_correction_head is used.
        self.correction_head = nn.Linear(width, 9)
        nn.init.zeros_(self.correction_head.weight)
        nn.init.zeros_(self.correction_head.bias)
        self.impulse_head = nn.Sequential(
            nn.LayerNorm(3 * width),
            nn.Linear(3 * width, width),
            nn.SiLU(),
            nn.Linear(width, 4),
        )
        nn.init.zeros_(self.impulse_head[-1].weight)
        nn.init.zeros_(self.impulse_head[-1].bias)
        nn.init.constant_(self.impulse_head[-1].bias[0], -4.0)

        self.learned_gate_head = nn.Sequential(
            nn.LayerNorm(3 * width),
            nn.Linear(3 * width, gate_hidden_dim),
            nn.SiLU(),
            nn.Linear(gate_hidden_dim, 1),
        )
        nn.init.zeros_(self.learned_gate_head[-1].weight)
        gate_logit = math.log(gate_initial_probability / (1.0 - gate_initial_probability))
        nn.init.constant_(self.learned_gate_head[-1].bias, gate_logit)
        self.learned_gate_geo_head = nn.Sequential(
            nn.Linear(4, gate_hidden_dim), nn.SiLU(), nn.Linear(gate_hidden_dim, 1)
        )
        nn.init.zeros_(self.learned_gate_geo_head[-1].weight)
        nn.init.zeros_(self.learned_gate_geo_head[-1].bias)
        self.register_buffer("learned_gate_alpha", torch.tensor(1.0), persistent=True)

        self.step_dt_encoder = nn.Sequential(
            nn.Linear(1, dt_hidden_dim), nn.SiLU(), nn.Linear(dt_hidden_dim, width)
        )
        nn.init.zeros_(self.step_dt_encoder[-1].weight)
        nn.init.zeros_(self.step_dt_encoder[-1].bias)

        for module in (
            self.point_encoder,
            self.contact_pool,
            self.state_encoder,
            self.contact_token_proj,
            self.pair_transformer,
            self.correction_head,
            self.impulse_head,
            self.learned_gate_geo_head,
        ):
            module.requires_grad_(False)
        self.object_token_type.requires_grad_(False)
        self.contact_token_type.requires_grad_(False)

    def _encode_dt(self, dt: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        value = dt.reshape(-1).float()
        log_ratio = torch.log(value / self.reference_dt)[:, None]
        reference = torch.zeros_like(log_ratio)
        encoder_dtype = next(self.step_dt_encoder.parameters()).dtype
        embedding = self.step_dt_encoder(log_ratio.to(encoder_dtype))
        embedding = embedding - self.step_dt_encoder(reference.to(encoder_dtype))
        return embedding.to(dtype=dtype)

    @staticmethod
    def _condition(physical: torch.Tensor, index: int) -> tuple[torch.Tensor, ...]:
        value = physical[:, index]
        return value[:, :3], value[:, 7:8], value[:, 8:9]

    @staticmethod
    def _farthest_point_indices(
        points: torch.Tensor, count: int
    ) -> torch.Tensor:
        batch_size = points.shape[0]
        if not 3 <= count <= points.shape[1]:
            raise ValueError("count must be between 3 and the number of points")
        selected = torch.zeros(batch_size, count, dtype=torch.long, device=points.device)
        batch = torch.arange(batch_size, device=points.device)
        distance = (points - points[batch, selected[:, 0]][:, None]).square().sum(dim=-1)
        for index in range(1, count):
            selected[:, index] = distance.argmax(dim=-1)
            chosen = points[batch, selected[:, index]]
            distance = torch.minimum(
                distance, (points - chosen[:, None]).square().sum(dim=-1)
            )
        return selected

    @staticmethod
    def _kabsch(
        source_anchors: torch.Tensor,
        target_anchors: torch.Tensor,
        source_points: torch.Tensor,
    ) -> torch.Tensor:
        with torch.autocast(device_type=source_points.device.type, enabled=False):
            source = source_anchors.float()
            target = target_anchors.float()
            points = source_points.float()
            source_center = source.mean(dim=1, keepdim=True)
            target_center = target.mean(dim=1, keepdim=True)
            covariance = (
                (source - source_center).transpose(-2, -1) @ (target - target_center)
            )
            u, _, vh = torch.linalg.svd(covariance)
            v = vh.transpose(-2, -1)
            correction = torch.eye(3, device=points.device).expand(
                points.shape[0], 3, 3
            ).clone()
            determinant = torch.linalg.det(v @ u.transpose(-2, -1))
            correction[:, 2, 2] = torch.where(determinant < 0, -1.0, 1.0)
            rotation = v @ correction @ u.transpose(-2, -1)
            point_center = points.mean(dim=1, keepdim=True)
            translation = target_center - source_center
            result = (
                (points - point_center) @ rotation.transpose(-2, -1)
                + point_center
                + translation
            )
        return result.to(source_points.dtype)

    def _predict(
        self,
        current: torch.Tensor,
        free: torch.Tensor,
        omega: torch.Tensor,
        physical: torch.Tensor,
        mass: torch.Tensor,
        dt: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size, _, points, _ = free.shape
        dt_column = dt[:, None]
        scale = 0.5 * sum(
            (
                2.0
                * torch.sqrt(
                    (cloud.float() - cloud.float().mean(1, keepdim=True))
                    .square()
                    .sum(-1)
                    .mean(1)
                )
                for cloud in (free[:, 0], free[:, 1])
            )
        ).clamp(min=1e-4)

        encoded_objects = []
        for index in range(2):
            previous = current[:, index]
            position = free[:, index]
            motion = position.float() - previous.float()
            gravity, friction, restitution = self._condition(physical, index)
            physics = torch.cat(
                (
                    gravity.float(),
                    torch.log(mass[:, index, None].clamp_min(1e-8)),
                    friction.float(),
                    restitution.float(),
                ),
                dim=-1,
            )
            physics_embedding = self.self_physics_encoder(physics)
            time_tokens = []
            for cloud, delta in (
                (previous, torch.zeros_like(motion)),
                (position, motion),
            ):
                omega_step = (omega[:, index].float() * dt_column).unsqueeze(1)
                omega_step = omega_step.expand(-1, points, -1)
                tokens = self.self_point_encoder(
                    torch.cat((cloud.float(), delta, omega_step), dim=-1)
                )
                tokens = tokens + physics_embedding[:, None]
                tokens = tokens + self._encode_dt(dt, tokens.dtype)[:, None]
                time_tokens.append(self.self_spatial_encoder(tokens))
            encoded_objects.append(torch.stack(time_tokens, dim=1))

        tokens = torch.stack(encoded_objects, dim=2)
        mixed = self.self_object_encoder(
            tokens.reshape(batch_size * 2, 2 * points, self.width)
        ).reshape(batch_size, 2, 2, points, self.width)
        temporal = mixed.permute(0, 2, 3, 1, 4).reshape(
            batch_size * 2 * points, 2, self.width
        )
        latest_points = self.self_temporal_encoder(temporal)[:, -1]
        latest = latest_points.reshape(batch_size, 2, points, self.width).mean(dim=2)

        raw = self.anchor_correction_head(latest).float()
        anchor_channels = 3 * self.anchors
        anchor_raw = raw[..., :anchor_channels].reshape(
            batch_size, 2, self.anchors, 3
        )
        omega_raw = raw[..., anchor_channels:]
        dt_ratio = dt / self.reference_dt
        anchor_reference = torch.tanh(anchor_raw) * (
            self.max_translation_scale * scale
        )[:, None, None, None]
        mean_reference = anchor_reference.mean(dim=2)
        centered = (anchor_reference - mean_reference[:, :, None])
        centered = centered * dt_ratio.square()[:, None, None, None]
        mean_delta = mean_reference * dt_ratio[:, None, None]
        delta_velocity = mean_delta / dt_column[:, None]
        center_velocity = (
            mass[:, 0, None] * delta_velocity[:, 0]
            + mass[:, 1, None] * delta_velocity[:, 1]
        ) / mass.sum(dim=1, keepdim=True)
        delta_velocity = delta_velocity - center_velocity[:, None]
        anchor_delta = centered + delta_velocity[:, :, None] * dt[:, None, None, None]
        delta_omega = (
            torch.tanh(omega_raw)
            * self.max_delta_omega
            * dt_ratio[:, None, None]
        )

        first, second = latest.unbind(dim=1)
        invariant = torch.cat(
            (0.5 * (first + second), (first - second).abs(), first * second), dim=-1
        )
        gate = torch.sigmoid(self.learned_gate_head(invariant).squeeze(-1).float())
        return anchor_delta, delta_velocity, delta_omega, gate

    @staticmethod
    def _pair_scale(points: torch.Tensor) -> torch.Tensor:
        return 0.5 * sum(
            2.0
            * torch.sqrt(
                (cloud.float() - cloud.float().mean(1, keepdim=True))
                .square()
                .sum(-1)
                .mean(1)
            )
            for cloud in (points[:, 0], points[:, 1])
        ).clamp(min=1e-4)

    def _broad_phase(
        self,
        start: torch.Tensor,
        end: torch.Tensor,
        mode: str,
        scale: float,
        samples: int,
    ) -> torch.Tensor:
        if mode == "none":
            return torch.ones(end.shape[0], device=end.device, dtype=torch.bool)
        if mode == "current":
            distance = torch.cdist(end[:, 0].float(), end[:, 1].float()).amin((1, 2))
        elif mode == "swept":
            times = torch.linspace(0.0, 1.0, samples, device=end.device, dtype=end.dtype)
            path = start[:, None] + times[None, :, None, None, None] * (
                end - start
            )[:, None]
            batch, count, _, points, _ = path.shape
            distance = torch.cdist(
                path[:, :, 0].reshape(batch * count, points, 3).float(),
                path[:, :, 1].reshape(batch * count, points, 3).float(),
            ).reshape(batch, count, points, points).amin((1, 2, 3))
        else:
            raise ValueError("broad_phase_mode must be none, current, or swept")
        return distance <= scale * self._pair_scale(end)

    def configure_phase_gate(self, policy: dict | None) -> None:
        if policy is None:
            self.phase_gate = None
            return
        import math
        required = {"mode", "safe_threshold", "contact_threshold", "margin_m", "world_scale"}
        if set(policy) != required or policy["mode"] != "predicted_swept_aabb":
            raise ValueError("invalid phase gate policy")
        if (not all(math.isfinite(float(policy[k])) for k in required - {"mode"})
                or not 0 < policy["contact_threshold"] <= policy["safe_threshold"] < 1
                or policy["margin_m"] < 0 or policy["world_scale"] <= 0):
            raise ValueError("invalid phase gate thresholds or scales")
        self.phase_gate = dict(policy)

    def forward(
        self,
        previous: torch.Tensor,
        current: torch.Tensor,
        free: torch.Tensor,
        omega: torch.Tensor,
        physical: torch.Tensor,
        mass: torch.Tensor,
        dt: torch.Tensor,
        hard_gate: bool | None = None,
        gate_target: torch.Tensor | None = None,
        gate_teacher_weight: float = 0.0,
        broad_phase_mode: str = "none",
        broad_phase_scale: float | None = None,
        swept_samples: int | None = None,
        force_broad_phase: torch.Tensor | None = None,
        return_aux: bool = False,
        broad_phase_mask: torch.Tensor | None = None,
        straight_through_gate: bool = False,
        active_only: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        if active_only:
            if broad_phase_mask is None or force_broad_phase is not None:
                raise ValueError("active_only requires an explicit mask and no forced proximity")
            active = broad_phase_mask.reshape(-1).bool()
            if active.numel() != free.shape[0]:
                raise ValueError("active_only mask batch mismatch")
            if not bool(active.all()):
                ids = active.nonzero(as_tuple=True)[0]
                # Keep all parameters in the graph on empty distributed batches,
                # without invoking the neural network or perturbing inactive poses.
                zero = sum((p.reshape(-1)[0] * 0 for p in self.parameters()), free.new_zeros(()))
                output = free + zero
                next_omega = omega + zero
                probability = free.new_zeros(free.shape[0]) + zero
                auxiliary = {
                    "delta_velocity": torch.zeros_like(omega) + zero,
                    "delta_omega": torch.zeros_like(omega) + zero,
                    "applied_gate": probability.clone(),
                    "broad_phase_trigger": active,
                    "gate_probability": probability.clone(),
                    "effective_gate_threshold": probability + self.gate_threshold,
                    "predicted_contact_risk": torch.zeros_like(active),
                }
                if ids.numel():
                    take = lambda x: x.index_select(0, ids)
                    selected_dt = dt if dt.numel() == 1 else take(dt)
                    result = self.forward(
                        take(previous), take(current), take(free), take(omega),
                        take(physical), take(mass), selected_dt,
                        hard_gate=hard_gate,
                        gate_target=take(gate_target) if gate_target is not None else None,
                        gate_teacher_weight=gate_teacher_weight,
                        broad_phase_mask=take(active), return_aux=True,
                        straight_through_gate=straight_through_gate,
                    )
                    def scatter(base, value):
                        dtype = torch.promote_types(base.dtype, value.dtype)
                        return base.to(dtype).index_copy(0, ids, value.to(dtype))
                    output = scatter(output, result[0])
                    next_omega = scatter(next_omega, result[1])
                    probability = scatter(probability, result[2])
                    for key, value in result[3].items():
                        auxiliary[key] = scatter(auxiliary[key], value)
                result = (output, next_omega, probability)
                return result + (auxiliary,) if return_aux else result
        del previous
        if free.ndim != 4 or free.shape[1:] != (2, self.points, 3):
            raise ValueError(f"free must have shape (B, 2, {self.points}, 3)")
        batch_size = free.shape[0]
        step_dt = dt.reshape(-1).to(device=free.device, dtype=torch.float32)
        if step_dt.numel() == 1:
            step_dt = step_dt.expand(batch_size)
        if step_dt.shape != (batch_size,):
            raise ValueError("dt must be scalar or contain one value per batch item")

        anchor_delta, delta_velocity, delta_omega, predicted_gate = self._predict(
            current, free, omega, physical, mass.float().clamp_min(1e-8), step_dt
        )
        trigger = self._broad_phase(
            current,
            free,
            broad_phase_mode,
            self.broad_phase_scale if broad_phase_scale is None else broad_phase_scale,
            self.swept_samples if swept_samples is None else swept_samples,
        )
        if broad_phase_mask is not None:
            if broad_phase_mask.numel() != batch_size:
                raise ValueError("broad_phase_mask must contain one value per batch item")
            trigger = broad_phase_mask.to(device=free.device, dtype=torch.bool).reshape(-1)
        active = trigger
        if force_broad_phase is not None:
            active = active | force_broad_phase.reshape(-1).bool()
        if hard_gate is None:
            hard_gate = not self.training
        gate_probability = predicted_gate
        effective_threshold = torch.full_like(predicted_gate, self.gate_threshold)
        contact_risk = torch.zeros_like(predicted_gate, dtype=torch.bool)
        if self.phase_gate is not None:
            from .geometry import predicted_contact_risk
            contact_risk = predicted_contact_risk(
                current, free, self.phase_gate["margin_m"] * self.phase_gate["world_scale"])
            effective_threshold = torch.where(contact_risk,
                torch.full_like(predicted_gate, self.phase_gate["contact_threshold"]),
                torch.full_like(predicted_gate, self.phase_gate["safe_threshold"]))
        if hard_gate:
            hard_value = (predicted_gate > effective_threshold).to(predicted_gate.dtype)
            predicted_gate = (predicted_gate + (hard_value - predicted_gate).detach()
                              if straight_through_gate else hard_value)
        if gate_target is None:
            applied_gate = predicted_gate
        else:
            weight = min(max(float(gate_teacher_weight), 0.0), 1.0)
            applied_gate = weight * gate_target + (1.0 - weight) * predicted_gate
        applied_gate = applied_gate * active.to(applied_gate.dtype)

        gated_delta = anchor_delta * applied_gate[:, None, None, None]
        corrected = []
        batch = torch.arange(batch_size, device=free.device)[:, None]
        for index in range(2):
            indices = self._farthest_point_indices(free[:, index], self.anchors)
            anchors = free[:, index][batch, indices]
            corrected.append(
                self._kabsch(anchors, anchors + gated_delta[:, index], free[:, index])
            )
        corrected_omega = omega + applied_gate[:, None, None] * delta_omega
        output = (torch.stack(corrected, dim=1), corrected_omega, predicted_gate)
        if return_aux:
            output += ({
                "delta_velocity": delta_velocity,
                "delta_omega": delta_omega,
                "applied_gate": applied_gate,
                "broad_phase_trigger": trigger,
                "gate_probability": gate_probability,
                "effective_gate_threshold": effective_threshold,
                "predicted_contact_risk": contact_risk,
            },)
        return output
