import math
from typing import Any, Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.models.embeddings import TimestepEmbedding, Timesteps

from .blocks import AdaLayerNormCompat, PointSTDiTBlockARCausalCompat
from .geometry import rigid_angular_velocity

class PointEmbed(nn.Module):
    """
    Fourier-feature point encoder used by aligned autoregressive input.
    """

    def __init__(self, hidden_dim: int=96, dim: int=512) -> None:
        super().__init__()
        if hidden_dim % 6 != 0:
            raise ValueError(f'PointEmbed hidden_dim must be divisible by 6, got {hidden_dim}.')
        self.embedding_dim = hidden_dim
        basis_freq = torch.pow(2, torch.arange(self.embedding_dim // 6)).float() * math.pi
        basis = torch.stack([torch.cat([basis_freq, torch.zeros(self.embedding_dim // 6), torch.zeros(self.embedding_dim // 6)]), torch.cat([torch.zeros(self.embedding_dim // 6), basis_freq, torch.zeros(self.embedding_dim // 6)]), torch.cat([torch.zeros(self.embedding_dim // 6), torch.zeros(self.embedding_dim // 6), basis_freq])])
        self.register_buffer('basis', basis)
        self.mlp = nn.Linear(self.embedding_dim + 3, dim)

    @staticmethod
    def embed(input_tensor: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
        projections = torch.einsum('bnd,de->bne', input_tensor, basis)
        return torch.cat([projections.sin(), projections.cos()], dim=2)

    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:
        embedding = torch.cat([self.embed(input_tensor, self.basis), input_tensor], dim=2)
        return self.mlp(embedding)

def _get_1d_sincos_pos_embed_from_grid(embed_dim: int, pos: torch.Tensor) -> torch.Tensor:
    if embed_dim % 2 != 0:
        raise ValueError(f'sin-cos embed_dim must be divisible by 2, got {embed_dim}.')
    omega = torch.arange(embed_dim // 2, device=pos.device, dtype=torch.float64)
    omega /= embed_dim / 2.0
    omega = 1.0 / 10000 ** omega
    out = torch.outer(pos.reshape(-1), omega)
    emb = torch.concat([torch.sin(out), torch.cos(out)], dim=1)
    return emb

def _get_physctrl_sincos_pos_embed(embed_dim: int, points: int, frames: int, device: Optional[torch.device]) -> torch.Tensor:
    if embed_dim % 4 != 0:
        raise ValueError(f'sin positional embedding requires embed_dim divisible by 4; got {embed_dim}.')
    embed_dim_spatial = 3 * embed_dim // 4
    embed_dim_temporal = embed_dim // 4
    point_grid = torch.arange(points, device=device, dtype=torch.float32)
    frame_grid = torch.arange(frames, device=device, dtype=torch.float32)
    pos_embed_spatial = _get_1d_sincos_pos_embed_from_grid(embed_dim_spatial, point_grid)
    pos_embed_temporal = _get_1d_sincos_pos_embed_from_grid(embed_dim_temporal, frame_grid)
    pos_embed_spatial = pos_embed_spatial[None, :, :].repeat_interleave(frames, dim=0)
    pos_embed_temporal = pos_embed_temporal[:, None, :].repeat_interleave(points, dim=1)
    return torch.concat([pos_embed_temporal, pos_embed_spatial], dim=-1)

class SelfDynamics(nn.Module):
    """Causal one-object dynamics model used by the released Self checkpoint."""

    def __init__(
        self,
        points: int = 128,
        history: int = 8,
        anchors: int = 4,
        width: int = 512,
        layers: int = 12,
        heads: int = 8,
        max_frames: int = 48,
        point_embedding_dim: int = 96,
        dt_hidden_dim: int = 128,
        max_forces: int = 2,
        num_materials: int = 4,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        rope_base: float = 10_000.0,
        physical_dim: int = 12,
        reference_dt: float = 0.0417,
    ) -> None:
        super().__init__()
        if physical_dim != 12:
            raise ValueError("the released data representation has 12 physical channels")
        self.history = int(history)
        n_points, latent_dim, n_layers = int(points), int(width), int(layers)
        num_attention_heads, attention_head_dim = int(heads), width // heads
        if num_attention_heads * attention_head_dim != latent_dim:
            raise ValueError("width must be divisible by heads")
        if not 3 <= anchors <= points:
            raise ValueError("anchors must be between 3 and points")
        if not 1 <= history <= max_frames:
            raise ValueError("history must be between 1 and max_frames")
        if point_embedding_dim <= 0 or point_embedding_dim % 6:
            raise ValueError("point_embedding_dim must be positive and divisible by 6")
        if dt_hidden_dim <= 0 or max_forces <= 0 or num_materials <= 0:
            raise ValueError("dt_hidden_dim, max_forces, and num_materials must be positive")
        if mlp_ratio <= 0.0:
            raise ValueError("mlp_ratio must be positive")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if rope_base <= 0.0 or reference_dt <= 0.0:
            raise ValueError("rope_base and reference_dt must be positive")
        self.n_points = n_points
        self.latent_dim = latent_dim
        self.max_frames = int(max_frames)
        self.max_num_forces = int(max_forces)
        self.num_mat = int(num_materials)
        self.rigid_anchor_decoder_num_anchors = int(anchors)
        self.velocity_dt = float(reference_dt)
        self.step_dt_reference = float(reference_dt)
        self.anchor_residual_dt_power = 2.0
        self.anchor_head_predicts_acceleration = True
        self.last_anchor_position: Optional[torch.Tensor] = None
        self.last_anchor_raw_delta: Optional[torch.Tensor] = None
        self.step_dt_encoder = nn.Sequential(
            nn.Linear(1, dt_hidden_dim), nn.SiLU(),
            nn.Linear(dt_hidden_dim, latent_dim),
        )
        nn.init.zeros_(self.step_dt_encoder[-1].weight)
        nn.init.zeros_(self.step_dt_encoder[-1].bias)
        self.angular_velocity_fn = rigid_angular_velocity
        self.angular_velocity_method = 'rigid_angular_velocity'
        self.cur_feature_dim, self.mem_feature_dim = 3, 6
        self.cur_input_proj = nn.Linear(3, latent_dim)
        self.mem_input_proj = nn.Linear(6, latent_dim)
        self.time_proj = Timesteps(latent_dim, True, 0)
        self.time_embedding = TimestepEmbedding(latent_dim, latent_dim, 'silu')
        self.register_parameter('point_pos_embed', None)
        self.register_parameter('frame_pos_embed', None)
        sincos = _get_physctrl_sincos_pos_embed(
            embed_dim=latent_dim, points=n_points, frames=self.max_frames, device=None
        )
        self.register_buffer('sincos_pos_embed', sincos.unsqueeze(0), persistent=False)
        self.input_encoder = PointEmbed(hidden_dim=point_embedding_dim, dim=latent_dim)
        self.friction_cond_encoder = nn.Linear(1, latent_dim)
        self.restitution_cond_encoder = nn.Linear(1, latent_dim)
        self.force_cond_encoder = nn.Linear(3, latent_dim)
        self.drag_point_encoder = nn.Linear(3, latent_dim)
        self.gravity_embedding = nn.Embedding(2, latent_dim)
        self.floor_encoder = nn.Linear(1, latent_dim)
        self.class_embedding = nn.Embedding(self.num_mat, latent_dim)
        block_kwargs = {
            'dim': latent_dim,
            'num_points': n_points,
            'num_attention_heads': num_attention_heads,
            'attention_head_dim': attention_head_dim,
            'time_embed_dim': latent_dim,
            'ff_inner_dim': int(mlp_ratio * latent_dim),
            'dropout': float(dropout),
            'temporal_causal_mask': True,
            'temporal_concat_self_attn': True,
            'temporal_pos_mode': 'rope',
            'rope_base': float(rope_base),
        }
        self.blocks = nn.ModuleList(
            [PointSTDiTBlockARCausalCompat(**block_kwargs) for _ in range(n_layers)]
        )
        self.norm_final = nn.LayerNorm(latent_dim)
        self.norm_out = AdaLayerNormCompat(
            embedding_dim=latent_dim,
            output_dim=2 * latent_dim,
            norm_elementwise_affine=True,
            norm_eps=1e-5,
        )
        self.delta_head = nn.Linear(latent_dim, 3)
        self.omega_head = nn.Linear(latent_dim, 3)
        nn.init.zeros_(self.omega_head.weight)
        nn.init.zeros_(self.omega_head.bias)

    def _prepare_pointwise_vector(self, value: Union[torch.Tensor, float, int], *, batch_size: int, n_points: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        expanded = self._expand_condition(value, batch_size=batch_size, n_frames=1, n_points=n_points, target_dim=3, device=device, dtype=dtype)
        return expanded[:, 0]

    def _compute_angular_velocity_from_velocity(self, x_ref: torch.Tensor, v_ref: Union[torch.Tensor, float, int], step_dt: Optional[Union[torch.Tensor, float, int]]=None) -> torch.Tensor:
        if x_ref.ndim != 3 or x_ref.shape[-1] != 3:
            raise ValueError(f'x_ref must have shape (B,N,3), got {tuple(x_ref.shape)}.')
        batch_size, n_points, _ = x_ref.shape
        v_ref_pointwise = self._prepare_pointwise_vector(v_ref, batch_size=batch_size, n_points=n_points, device=x_ref.device, dtype=x_ref.dtype)
        dt_batch = self._prepare_step_dt(step_dt, batch_size=batch_size, device=x_ref.device)
        prev = x_ref.float()
        curr = prev + v_ref_pointwise.float() * dt_batch.view(batch_size, 1, 1)
        if prev.is_cuda:
            with torch.autocast(device_type='cuda', enabled=False):
                rotvec = self.angular_velocity_fn(prev, curr, 1.0)
        else:
            rotvec = self.angular_velocity_fn(prev, curr, 1.0)
        omega = rotvec / dt_batch.view(batch_size, 1)
        return omega.to(device=x_ref.device, dtype=x_ref.dtype).unsqueeze(1).expand(-1, n_points, -1)

    def _compute_angular_velocity_history(self, x_prev: torch.Tensor, v_init: Optional[Union[torch.Tensor, float, int]]=None, step_dt: Optional[Union[torch.Tensor, float, int]]=None) -> torch.Tensor:
        batch_size, n_mem_frames, n_points, _ = x_prev.shape
        if n_mem_frames > self.max_frames:
            raise ValueError(f'History has {n_mem_frames} frames but max_frames={self.max_frames}. Increase ar.model.max_frames.')
        dt_batch = self._prepare_step_dt(step_dt, batch_size=batch_size, device=x_prev.device)
        if v_init is not None:
            omega0 = self._compute_angular_velocity_from_velocity(x_prev[:, 0], v_init, step_dt=dt_batch)
        else:
            omega0 = torch.zeros(batch_size, n_points, 3, device=x_prev.device, dtype=x_prev.dtype)
        if n_mem_frames <= 1:
            return omega0.unsqueeze(1)
        prev_flat = x_prev[:, :-1].reshape(batch_size * (n_mem_frames - 1), n_points, 3).float()
        curr_flat = x_prev[:, 1:].reshape(batch_size * (n_mem_frames - 1), n_points, 3).float()
        dt_flat = dt_batch.repeat_interleave(n_mem_frames - 1)
        if prev_flat.is_cuda:
            with torch.autocast(device_type='cuda', enabled=False):
                rotvec = self.angular_velocity_fn(prev_flat, curr_flat, 1.0)
        else:
            rotvec = self.angular_velocity_fn(prev_flat, curr_flat, 1.0)
        omega = rotvec / dt_flat.view(-1, 1)
        omega = omega.to(device=x_prev.device, dtype=x_prev.dtype).view(batch_size, n_mem_frames - 1, 1, 3)
        omega = omega.expand(-1, -1, n_points, -1)
        return torch.cat([omega0.unsqueeze(1), omega], dim=1)

    def _prepare_step_dt(self, step_dt: Optional[Union[torch.Tensor, float, int]], *, batch_size: int, device: torch.device) -> torch.Tensor:
        value = self.velocity_dt if step_dt is None else step_dt
        dt = torch.as_tensor(value, device=device, dtype=torch.float32)
        if dt.ndim == 0:
            dt = dt.expand(batch_size)
        else:
            dt = dt.reshape(-1)
            if dt.numel() == 1:
                dt = dt.expand(batch_size)
        if dt.shape != (batch_size,):
            raise ValueError(f'step_dt must be scalar or contain one value per batch item; expected ({batch_size},), got {tuple(dt.shape)}.')
        if not bool(torch.isfinite(dt).all().item()) or not bool((dt > 0).all().item()):
            raise ValueError(f'step_dt values must be finite and > 0, got {dt}.')
        return dt

    def _encode_step_dt(self, step_dt: torch.Tensor, *, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        dt = self._prepare_step_dt(step_dt, batch_size=batch_size, device=device)
        encoder_dtype = next(self.step_dt_encoder.parameters()).dtype
        log_ratio = torch.log(dt / float(self.step_dt_reference)).unsqueeze(-1).to(encoder_dtype)
        reference = torch.zeros_like(log_ratio)
        embedding = self.step_dt_encoder(log_ratio) - self.step_dt_encoder(reference)
        return embedding.to(dtype=dtype)

    @staticmethod
    def _ensure_tensor(value: Union[torch.Tensor, float, int], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if torch.is_tensor(value):
            return value.to(device=device, dtype=dtype)
        return torch.tensor(value, device=device, dtype=dtype)

    @staticmethod
    def _fit_last_dim(x: torch.Tensor, target_dim: int) -> torch.Tensor:
        if x.shape[-1] == target_dim:
            return x
        if x.shape[-1] == 1:
            return x.expand(*x.shape[:-1], target_dim)
        if x.shape[-1] > target_dim:
            return x[..., :target_dim]
        return F.pad(x, (0, target_dim - x.shape[-1]), mode='constant', value=0.0)

    def _expand_condition(self, value: Union[torch.Tensor, float, int], *, batch_size: int, n_frames: int, n_points: int, target_dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        x = self._ensure_tensor(value, device=device, dtype=dtype)
        if x.ndim == 0:
            x = x.view(1, 1, 1, 1)
        elif x.ndim == 1:
            if x.shape[0] in (1, batch_size):
                x = x.view(x.shape[0], 1, 1, 1)
            else:
                raise ValueError(f'Unexpected shape for 1D condition: {tuple(x.shape)}')
        elif x.ndim == 2:
            if x.shape[1] == n_points and target_dim == 1:
                x = x.unsqueeze(1).unsqueeze(-1)
            else:
                x = x.unsqueeze(1).unsqueeze(1)
        elif x.ndim == 3:
            if x.shape[1] == n_points:
                x = x.unsqueeze(1)
            elif x.shape[1] == n_frames:
                x = x.unsqueeze(2)
            else:
                raise ValueError(f'Unexpected rank-3 condition shape: {tuple(x.shape)}')
        elif x.ndim != 4:
            raise ValueError(f'Condition must have rank <=4, got {x.ndim}.')
        x = self._fit_last_dim(x, target_dim)
        if x.shape[0] == 1 and batch_size > 1:
            x = x.expand(batch_size, -1, -1, -1)
        if x.shape[1] == 1 and n_frames > 1:
            x = x.expand(-1, n_frames, -1, -1)
        if x.shape[2] == 1 and n_points > 1:
            x = x.expand(-1, -1, n_points, -1)
        if x.shape[0] != batch_size or x.shape[1] != n_frames or x.shape[2] != n_points:
            raise ValueError(f'Broadcast failed for condition. Expected (B,K,N,*)=({batch_size},{n_frames},{n_points},*), got {tuple(x.shape)}.')
        return x

    def _prepare_scalar_condition_token(self, value: Optional[Union[torch.Tensor, float, int]], *, batch_size: int, device: torch.device, dtype: torch.dtype, default: float=0.0) -> torch.Tensor:
        if value is None:
            return torch.full((batch_size, 1, 1), float(default), device=device, dtype=dtype)
        if torch.is_tensor(value) and value.ndim >= 2 and (value.shape[1] > 1):
            value = value[:, :1]
        expanded = self._expand_condition(value, batch_size=batch_size, n_frames=1, n_points=1, target_dim=1, device=device, dtype=dtype)
        return expanded[:, :1, :1, :].squeeze(2)

    def _prepare_force_tokens(self, force: Optional[torch.Tensor], *, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if force is None:
            return torch.zeros(batch_size, self.max_num_forces, 3, device=device, dtype=dtype)
        if not torch.is_tensor(force):
            force = torch.tensor(force, device=device, dtype=dtype)
        if force.ndim == 3 and force.shape[1] == 0:
            return torch.zeros(batch_size, self.max_num_forces, 3, device=device, dtype=dtype)
        if force.ndim == 3 and force.shape[1] > self.max_num_forces:
            force = force[:, :self.max_num_forces]
        expanded = self._expand_condition(force, batch_size=batch_size, n_frames=self.max_num_forces, n_points=1, target_dim=3, device=device, dtype=dtype)
        return expanded[:, :self.max_num_forces, :1, :].squeeze(2)

    def _prepare_drag_point_tokens(self, drag_point: Optional[torch.Tensor], *, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if drag_point is None:
            return torch.zeros(batch_size, self.max_num_forces, 3, device=device, dtype=dtype)
        if not torch.is_tensor(drag_point):
            drag_point = torch.tensor(drag_point, device=device, dtype=dtype)
        if drag_point.ndim == 3 and drag_point.shape[1] == 0:
            return torch.zeros(batch_size, self.max_num_forces, 3, device=device, dtype=dtype)
        if drag_point.ndim == 3 and drag_point.shape[1] > self.max_num_forces:
            drag_point = drag_point[:, :self.max_num_forces]
        expanded = self._expand_condition(drag_point, batch_size=batch_size, n_frames=self.max_num_forces, n_points=1, target_dim=3, device=device, dtype=dtype)
        return expanded[:, :self.max_num_forces, :1, :].squeeze(2)

    def _prepare_gravity_label_tokens(self, gravity_label: Optional[torch.Tensor], *, gravity: Optional[torch.Tensor], batch_size: int, device: torch.device) -> torch.Tensor:
        src = gravity_label if gravity_label is not None else gravity
        if src is None:
            return torch.zeros(batch_size, 1, device=device, dtype=torch.long)
        if not torch.is_tensor(src):
            src = torch.tensor(src, device=device)
        else:
            src = src.to(device=device)
        if src.ndim == 0:
            labels = src.view(1, 1)
        elif src.ndim == 1:
            if src.shape[0] in (1, batch_size):
                labels = src.view(src.shape[0], 1)
            elif src.shape[0] == 3:
                labels = (src.float().abs().sum().view(1, 1) > 0).long()
            else:
                raise ValueError(f'Unexpected gravity label shape: {tuple(src.shape)}')
        else:
            if src.shape[0] not in (1, batch_size):
                raise ValueError(f'Unexpected gravity label batch shape: {tuple(src.shape)}')
            if src.shape[-1] >= 3:
                labels = (src.float().abs().sum(dim=-1, keepdim=False) > 0).long()
            else:
                labels = src[..., 0]
            labels = labels.reshape(labels.shape[0], -1)[:, :1]
        if labels.shape[0] == 1 and batch_size > 1:
            labels = labels.expand(batch_size, -1)
        if labels.dtype != torch.long:
            labels = (labels.float() > 0).long()
        return torch.clamp(labels, min=0, max=1)

    def _prepare_class_label_tokens(self, y: Optional[torch.Tensor], *, batch_size: int, device: torch.device) -> torch.Tensor:
        if y is None:
            return torch.zeros(batch_size, 1, device=device, dtype=torch.long)
        labels = y.to(device=device)
        if labels.ndim == 0:
            labels = labels.view(1, 1)
        elif labels.ndim == 1:
            labels = labels.view(labels.shape[0], 1)
        else:
            labels = labels.reshape(labels.shape[0], -1)[:, :1]
        if labels.shape[0] == 1 and batch_size > 1:
            labels = labels.expand(batch_size, -1)
        if labels.dtype != torch.long:
            labels = labels.long()
        if self.num_mat > 0:
            labels = torch.clamp(labels, min=0, max=self.num_mat - 1)
        return labels

    def _build_aligned_condition_tokens(self, *, force: torch.Tensor, friction: torch.Tensor, restitution: torch.Tensor, drag_point: torch.Tensor, floor_height: torch.Tensor, gravity: torch.Tensor, gravity_label: torch.Tensor, y: torch.Tensor, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if friction is None or restitution is None:
            raise ValueError("friction and restitution are required")
        scalar = self._prepare_scalar_condition_token
        material = (
            self.friction_cond_encoder(
                scalar(friction, batch_size=batch_size, device=device, dtype=dtype)
            ),
            self.restitution_cond_encoder(
                scalar(restitution, batch_size=batch_size, device=device, dtype=dtype)
            ),
        )
        gravity_tokens = self.gravity_embedding(
            self._prepare_gravity_label_tokens(
                gravity_label, gravity=gravity, batch_size=batch_size, device=device
            )
        )
        force_tokens = self._prepare_force_tokens(
            force, batch_size=batch_size, device=device, dtype=dtype
        )
        drag_tokens = self._prepare_drag_point_tokens(
            drag_point, batch_size=batch_size, device=device, dtype=dtype
        )
        class_tokens = self.class_embedding(
            self._prepare_class_label_tokens(y, batch_size=batch_size, device=device)
        )
        floor_tokens = self.floor_encoder(
            scalar(floor_height, batch_size=batch_size, device=device, dtype=dtype)
        )
        return torch.cat(
            (
                *material,
                self.force_cond_encoder(force_tokens) + gravity_tokens,
                self.drag_point_encoder(drag_tokens),
                gravity_tokens,
                class_tokens,
                floor_tokens,
            ),
            dim=1,
        ).to(dtype=dtype)

    def _normalize_timesteps(self, diffusion_t: Union[torch.Tensor, int], *, batch_size: int, device: torch.device, n_frames: Optional[int]=None) -> torch.Tensor:
        if not torch.is_tensor(diffusion_t):
            diffusion_t = torch.tensor(diffusion_t, device=device)
        timesteps = diffusion_t.to(device=device)
        if n_frames is None:
            if timesteps.ndim == 0:
                return timesteps.repeat(batch_size)
            if timesteps.ndim == 1 and timesteps.shape[0] == 1:
                return timesteps.repeat(batch_size)
            if timesteps.ndim == 1 and timesteps.shape[0] == batch_size:
                return timesteps
            raise ValueError(f'diffusion_t must be scalar or shape (B,). Got shape {tuple(timesteps.shape)} for batch size {batch_size}.')
        if timesteps.ndim == 0:
            return timesteps.repeat(batch_size, n_frames)
        if timesteps.ndim == 1:
            if timesteps.shape[0] == 1:
                return timesteps.repeat(batch_size, n_frames)
            if timesteps.shape[0] == batch_size:
                return timesteps[:, None].expand(-1, n_frames)
            raise ValueError(f'diffusion_t must be scalar, shape (B,), or shape (B, K) when n_frames is provided. Got shape {tuple(timesteps.shape)} for batch size {batch_size} and n_frames={n_frames}.')
        if timesteps.ndim == 2:
            if timesteps.shape == (1, 1):
                return timesteps.expand(batch_size, n_frames)
            if timesteps.shape[0] == 1 and timesteps.shape[1] == n_frames:
                return timesteps.expand(batch_size, -1)
            if timesteps.shape[0] == batch_size and timesteps.shape[1] == 1:
                return timesteps.expand(-1, n_frames)
            if timesteps.shape == (batch_size, n_frames):
                return timesteps
        raise ValueError(f'diffusion_t must be scalar, shape (B,), or shape (B, K) when n_frames is provided. Got shape {tuple(timesteps.shape)} for batch size {batch_size} and n_frames={n_frames}.')

    def _embed_timesteps(self, timesteps: torch.Tensor, *, dtype: torch.dtype) -> torch.Tensor:
        flat_timesteps = timesteps.reshape(-1)
        t_proj = self.time_proj(flat_timesteps).to(dtype=dtype)
        temb = self.time_embedding(t_proj)
        if timesteps.ndim == 1:
            return temb
        return temb.view(*timesteps.shape, self.latent_dim)

    def _prepare_temb(
        self,
        diffusion_t: Union[torch.Tensor, int],
        *,
        batch_size: int,
        dtype: torch.dtype,
        device: torch.device,
        n_frames: Optional[int] = None,
    ) -> torch.Tensor:
        timesteps = self._normalize_timesteps(
            diffusion_t,
            batch_size=batch_size,
            device=device,
            n_frames=n_frames,
        )
        return self._embed_timesteps(timesteps, dtype=dtype)

    @staticmethod
    def _run_block(
        block: nn.Module,
        cur_tokens: torch.Tensor,
        mem_tokens: torch.Tensor,
        temb: torch.Tensor,
        mem_temb: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        **_: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return block(
            cur_tokens=cur_tokens,
            mem_tokens=mem_tokens,
            temb=temb,
            mem_temb=mem_temb,
            encoder_hidden_states=encoder_hidden_states,
        )

    def _apply_positional_encoding(self, *, cur_tokens: torch.Tensor, mem_tokens: torch.Tensor, n_points: int, n_mem_frames: int) -> Tuple[torch.Tensor, torch.Tensor]:
        cur_frame_idx = min(n_mem_frames, self.max_frames - 1)
        sincos = self.sincos_pos_embed[:, :, :n_points, :].to(
            device=cur_tokens.device, dtype=cur_tokens.dtype
        ).clone()
        sincos[..., : self.latent_dim // 4] = 0.0
        return (
            cur_tokens + sincos[:, cur_frame_idx : cur_frame_idx + 1],
            mem_tokens + sincos[:, :n_mem_frames],
        )

    def _prepare_backbone_inputs(
        self,
        *,
        x_noisy: torch.Tensor,
        x_prev: torch.Tensor,
        v0: torch.Tensor,
        gravity: torch.Tensor,
        diffusion_t: Union[torch.Tensor, int],
        step_dt: torch.Tensor,
        history_diffusion_t: Union[torch.Tensor, int],
        force: torch.Tensor,
        friction: torch.Tensor,
        restitution: torch.Tensor,
        drag_point: torch.Tensor,
        floor_height: torch.Tensor,
        gravity_label: torch.Tensor,
        y: torch.Tensor,
    ) -> Dict[str, Any]:
        if x_noisy.ndim != 4 or x_prev.ndim != 4:
            raise ValueError('x_noisy and x_prev must have shape (B, K, N, 3)')
        batch_size, n_mem_frames, n_points, mem_feat_dim = x_prev.shape
        if mem_feat_dim != 3:
            raise ValueError(f'Expected last dim=3 for coordinates in x_prev, got {mem_feat_dim}.')
        if n_mem_frames < 1:
            raise ValueError('x_prev must contain at least one history frame.')
        if n_mem_frames > self.max_frames:
            raise ValueError(f'History has {n_mem_frames} frames but max_frames={self.max_frames}. Increase ar.model.max_frames.')
        if x_noisy.shape[0] != batch_size or x_noisy.shape[2] != n_points or x_noisy.shape[3] != 3:
            raise ValueError(f'x_noisy must match x_prev batch/point dimensions and have last dim=3. Got x_noisy={x_noisy.shape}, x_prev={x_prev.shape}.')
        if n_points != self.n_points:
            raise ValueError(f'Model initialized with n_points={self.n_points}, but got N={n_points}.')
        device = x_prev.device
        dtype = x_prev.dtype
        x_noisy_cur = x_noisy[:, -1:].to(device=device, dtype=dtype)
        n_query_frames = int(x_noisy_cur.shape[1])
        v_prev_tokens = self._compute_angular_velocity_history(
            x_prev.to(device=device, dtype=dtype), v_init=v0, step_dt=step_dt
        )
        encoder_hidden_states = self._build_aligned_condition_tokens(
            force=force,
            friction=friction,
            restitution=restitution,
            drag_point=drag_point,
            floor_height=floor_height,
            gravity=gravity,
            gravity_label=gravity_label,
            y=y,
            batch_size=batch_size,
            device=device,
            dtype=dtype,
        ).to(device=device, dtype=dtype)
        cur_tokens = self.cur_input_proj(x_noisy_cur)
        memory_features = torch.cat(
            (x_prev.to(device=device, dtype=dtype), v_prev_tokens), dim=-1
        )
        mem_tokens = self.mem_input_proj(memory_features)
        cur_temb = self._prepare_temb(diffusion_t, batch_size=batch_size, dtype=dtype, device=device)
        if history_diffusion_t is None:
            history_timesteps = self._normalize_timesteps(0, batch_size=batch_size, device=device, n_frames=n_mem_frames)
        else:
            history_timesteps = self._normalize_timesteps(history_diffusion_t, batch_size=batch_size, device=device, n_frames=n_mem_frames)
        mem_temb = self._embed_timesteps(history_timesteps, dtype=dtype)
        step_dt_embedding = self._encode_step_dt(step_dt, batch_size=batch_size, device=device, dtype=dtype)
        cur_temb = cur_temb + step_dt_embedding
        mem_temb = mem_temb + step_dt_embedding.unsqueeze(1)
        return {'batch_size': batch_size, 'device': device, 'dtype': dtype, 'n_query_frames': n_query_frames, 'n_mem_frames': n_mem_frames, 'n_points': n_points, 'cur_tokens': cur_tokens, 'mem_tokens': mem_tokens, 'cur_temb': cur_temb, 'mem_temb': mem_temb, 'encoder_hidden_states': encoder_hidden_states, 'v_prev_tokens': v_prev_tokens}

    def _run_backbone(self, *, cur_tokens: torch.Tensor, mem_tokens: torch.Tensor, cur_temb: torch.Tensor, mem_temb: torch.Tensor, encoder_hidden_states: torch.Tensor, n_points: int) -> torch.Tensor:
        if cur_tokens.ndim != 4 or mem_tokens.ndim != 4:
            raise ValueError('cur_tokens and mem_tokens must be rank-4 tensors shaped (B,K,N,C).')
        batch_size, n_query_frames, cur_n_points, channels = cur_tokens.shape
        mem_batch_size, n_mem_frames, mem_n_points, mem_channels = mem_tokens.shape
        if mem_batch_size != batch_size or mem_channels != channels:
            raise ValueError(f'cur_tokens and mem_tokens must share batch/channel dims. Got {cur_tokens.shape} vs {mem_tokens.shape}.')
        if cur_n_points != n_points or mem_n_points != n_points:
            raise ValueError(f'Token point mismatch. Expected N={n_points}, got cur={cur_n_points}, mem={mem_n_points}.')
        cur_tokens, mem_tokens = self._apply_positional_encoding(
            cur_tokens=cur_tokens,
            mem_tokens=mem_tokens,
            n_points=n_points,
            n_mem_frames=n_mem_frames,
        )
        cur_tokens = cur_tokens.reshape(batch_size, n_query_frames * n_points, self.latent_dim)
        mem_tokens = mem_tokens.reshape(batch_size, n_mem_frames * n_points, self.latent_dim)
        for block in self.blocks:
            cur_tokens, mem_tokens, encoder_hidden_states = self._run_block(
                block=block,
                cur_tokens=cur_tokens,
                mem_tokens=mem_tokens,
                temb=cur_temb,
                mem_temb=mem_temb,
                encoder_hidden_states=encoder_hidden_states,
            )
        return cur_tokens

    def _decode_current_tokens(self, *, cur_tokens: torch.Tensor, cur_temb: torch.Tensor, n_query_frames: int, n_points: int, anchor_indices: Optional[torch.Tensor]=None) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        if cur_tokens.ndim != 3:
            raise ValueError(f'cur_tokens must be rank-3 shaped (B,K*N,C), got {tuple(cur_tokens.shape)}.')
        batch_size, token_len, _ = cur_tokens.shape
        expected_token_len = n_query_frames * n_points
        if token_len != expected_token_len:
            raise ValueError(f'cur_tokens length mismatch: expected {expected_token_len}, got {token_len}.')
        hidden = self.norm_final(cur_tokens)
        hidden = self.norm_out(hidden, temb=cur_temb)
        hidden = hidden.view(batch_size, n_query_frames, n_points, self.latent_dim)
        if anchor_indices is None:
            raise ValueError("anchor_indices are required")
        gather_idx = anchor_indices[:, None, :, None].expand(
            batch_size, n_query_frames, anchor_indices.shape[1], self.latent_dim
        )
        delta_hidden = hidden.gather(2, gather_idx)
        delta_pred = self.delta_head(delta_hidden)
        omega_object = self.omega_head(hidden.mean(dim=2))
        motion_pred = omega_object.unsqueeze(2).expand(-1, -1, n_points, -1)
        return (delta_pred, motion_pred, hidden)

    @staticmethod
    @torch.no_grad()
    def _fps_indices(points: torch.Tensor, count: int) -> torch.Tensor:
        """Deterministic batched FPS indices, anchored to the initial geometry."""
        if points.ndim != 3 or points.shape[-1] != 3:
            raise ValueError(f'FPS points must be (B,N,3), got {tuple(points.shape)}.')
        batch, num_points, _ = points.shape
        if count > num_points:
            raise ValueError(f'Cannot select {count} anchors from {num_points} points.')
        center = points.mean(dim=1, keepdim=True)
        selected = torch.empty(batch, count, dtype=torch.long, device=points.device)
        selected[:, 0] = ((points - center) ** 2).sum(dim=-1).argmax(dim=-1)
        batch_idx = torch.arange(batch, device=points.device)
        first = points[batch_idx, selected[:, 0]]
        min_dist_sq = ((points - first[:, None]) ** 2).sum(dim=-1)
        for anchor_idx in range(1, count):
            selected[:, anchor_idx] = min_dist_sq.argmax(dim=-1)
            chosen = points[batch_idx, selected[:, anchor_idx]]
            min_dist_sq = torch.minimum(min_dist_sq, ((points - chosen[:, None]) ** 2).sum(dim=-1))
        return selected

    @staticmethod
    def _kabsch_rigid_reconstruct(source_anchors: torch.Tensor, target_anchors: torch.Tensor, source_points: torch.Tensor) -> torch.Tensor:
        """Fit a proper rigid transform on anchors and apply it to all points."""
        with torch.autocast(device_type=source_points.device.type, enabled=False):
            source = source_anchors.float()
            target = target_anchors.float()
            points = source_points.float()
            source_center = source.mean(dim=1, keepdim=True)
            target_center = target.mean(dim=1, keepdim=True)
            source_zero = source - source_center
            target_zero = target - target_center
            covariance = source_zero.transpose(-2, -1) @ target_zero
            u, _, vh = torch.linalg.svd(covariance)
            v = vh.transpose(-2, -1)
            correction = torch.eye(3, device=source.device, dtype=source.dtype).expand(source.shape[0], 3, 3).clone()
            correction[:, 2, 2] = torch.where(torch.linalg.det(v @ u.transpose(-2, -1)) < 0, -1.0, 1.0)
            rotation = v @ correction @ u.transpose(-2, -1)
            reconstructed = (points - source_center) @ rotation.transpose(-2, -1) + target_center
        return reconstructed.to(dtype=source_points.dtype)

    def _apply_omega_head_parameterization(
        self,
        omega_head_output: torch.Tensor,
        omega_history: torch.Tensor,
        step_dt: torch.Tensor,
    ) -> torch.Tensor:
        dt = self._prepare_step_dt(
            step_dt, batch_size=omega_head_output.shape[0], device=omega_head_output.device
        ).to(dtype=omega_head_output.dtype)
        omega_base = omega_history[:, -1:].to(
            device=omega_head_output.device, dtype=omega_head_output.dtype
        )
        return omega_base + omega_head_output * (
            dt / self.step_dt_reference
        ).view(-1, 1, 1, 1)

    def _compute_ballistic_anchor(
        self,
        x_prev: torch.Tensor,
        *,
        device: torch.device,
        dtype: torch.dtype,
        **_: Any,
    ) -> torch.Tensor:
        """Extrapolate the latest linear motion by one step."""
        x_last = x_prev[:, -1:].to(device=device, dtype=dtype)
        if x_prev.shape[1] >= 2:
            return 2.0 * x_last - x_prev[:, -2:-1].to(device=device, dtype=dtype)
        return x_last

    def _scale_anchor_residual(
        self, residual: torch.Tensor, step_dt: torch.Tensor
    ) -> torch.Tensor:
        dt = self._prepare_step_dt(
            step_dt, batch_size=residual.shape[0], device=residual.device
        ).to(dtype=residual.dtype)
        return residual * dt.square().view(-1, 1, 1, 1)

    def _forward_backbone(
        self,
        x_noisy: torch.Tensor,
        x_prev: torch.Tensor,
        x0: torch.Tensor,
        v0: torch.Tensor,
        gravity: torch.Tensor,
        diffusion_t: Union[torch.Tensor, int],
        step_dt: torch.Tensor,
        history_diffusion_t: Union[torch.Tensor, int],
        force: torch.Tensor,
        friction: torch.Tensor,
        restitution: torch.Tensor,
        drag_point: torch.Tensor,
        floor_height: torch.Tensor,
        gravity_label: torch.Tensor,
        y: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        prepared = self._prepare_backbone_inputs(
            x_noisy=x_noisy,
            x_prev=x_prev,
            v0=v0,
            gravity=gravity,
            diffusion_t=diffusion_t,
            step_dt=step_dt,
            history_diffusion_t=history_diffusion_t,
            force=force,
            friction=friction,
            restitution=restitution,
            drag_point=drag_point,
            floor_height=floor_height,
            gravity_label=gravity_label,
            y=y,
        )
        tokens = self._run_backbone(
            cur_tokens=prepared["cur_tokens"],
            mem_tokens=prepared["mem_tokens"],
            cur_temb=prepared["cur_temb"],
            mem_temb=prepared["mem_temb"],
            encoder_hidden_states=prepared["encoder_hidden_states"],
            n_points=prepared["n_points"],
        )
        initial = x0[:, 0] if x0.ndim == 4 else x0
        anchor_indices = self._fps_indices(
            initial.to(device=prepared["device"]), self.rigid_anchor_decoder_num_anchors
        )
        delta, omega_points, _ = self._decode_current_tokens(
            cur_tokens=tokens,
            cur_temb=prepared["cur_temb"],
            n_query_frames=prepared["n_query_frames"],
            n_points=prepared["n_points"],
            anchor_indices=anchor_indices,
        )
        omega_points = self._apply_omega_head_parameterization(
            omega_points, prepared["v_prev_tokens"], step_dt=step_dt
        )
        anchor = self._compute_ballistic_anchor(
            x_prev,
            gravity=gravity,
            step_dt=step_dt,
            device=prepared["device"],
            dtype=prepared["dtype"],
        )
        gather = anchor_indices[:, None, :, None].expand(-1, 1, -1, 3)
        target_anchors = anchor.gather(2, gather)
        target_anchors = target_anchors + self._scale_anchor_residual(
            delta[:, -1:], step_dt
        )
        current = x_prev[:, -1].to(device=prepared["device"], dtype=prepared["dtype"])
        current_anchors = current.gather(1, anchor_indices[:, :, None].expand(-1, -1, 3))
        prediction = self._kabsch_rigid_reconstruct(
            current_anchors, target_anchors[:, 0], current
        ).unsqueeze(1)
        # Keep the equivalent full-point acceleration residual used by the
        # published auxiliary objectives. These tensors are training state,
        # not parameters, and therefore do not change checkpoint compatibility.
        dt = self._prepare_step_dt(
            step_dt, batch_size=prepared["batch_size"], device=prepared["device"]
        ).to(dtype=prepared["dtype"])
        residual_scale = dt.pow(self.anchor_residual_dt_power).view(-1, 1, 1, 1)
        self.last_anchor_position = anchor
        self.last_anchor_raw_delta = (
            (prediction - anchor) / residual_scale.clamp_min(1e-12)
        )
        return prediction, omega_points[:, -1:]

    @staticmethod
    def _conditions(physical: torch.Tensor) -> dict[str, torch.Tensor]:
        if physical.ndim != 2 or physical.shape[-1] != 12:
            raise ValueError("physical must have shape (B, 12)")
        return {
            "gravity": physical[:, :3],
            "friction": physical[:, 7:8],
            "restitution": physical[:, 8:9],
            "floor_height": physical[:, 9:10],
            "gravity_label": physical[:, 10].long(),
            "y": physical[:, 11].long(),
        }

    def forward(
        self,
        history: torch.Tensor,
        omega: torch.Tensor,
        physical: torch.Tensor,
        dt: torch.Tensor,
        flow_time: torch.Tensor | None = None,
        noisy: torch.Tensor | None = None,
        force: torch.Tensor | None = None,
        drag_point: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del omega
        if history.ndim != 4 or history.shape[-1] != 3:
            raise ValueError("history must have shape (B, H, P, 3)")
        history = history[:, -self.history :]
        batch = history.shape[0]
        if noisy is None:
            noisy = torch.randn_like(history[:, -1])
        if flow_time is None:
            flow_time = torch.ones(batch, device=history.device, dtype=history.dtype)
        timestep = (flow_time.reshape(batch) * 999.0).round()
        if force is None:
            force = torch.zeros(batch, 2, 3, device=history.device, dtype=history.dtype)
        if drag_point is None:
            drag_point = torch.zeros_like(force)
        prediction, omega_points = self._forward_backbone(
            x_noisy=noisy[:, None],
            x_prev=history,
            x0=history[:, :1],
            v0=physical[:, 3:6],
            diffusion_t=timestep,
            step_dt=dt,
            history_diffusion_t=0,
            force=force,
            drag_point=drag_point,
            **self._conditions(physical),
        )
        return prediction[:, -1], omega_points[:, -1].mean(dim=1)

    @torch.no_grad()
    def sample_next(
        self,
        history: torch.Tensor,
        omega: torch.Tensor,
        physical: torch.Tensor,
        dt: torch.Tensor,
        steps: int = 4,
        generator: torch.Generator | None = None,
        force: torch.Tensor | None = None,
        drag_point: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if steps < 1:
            raise ValueError("steps must be positive")
        state = torch.randn(
            history[:, -1].shape,
            device=history.device,
            dtype=history.dtype,
            generator=generator,
        )
        predicted_omega = omega
        sigmas = torch.linspace(1.0, 0.0, steps + 1, device=history.device)
        for index in range(steps):
            sigma, next_sigma = sigmas[index], sigmas[index + 1]
            prediction, predicted_omega = self(
                history,
                predicted_omega,
                physical,
                dt,
                sigma.expand(history.shape[0]),
                state,
                force,
                drag_point,
            )
            state = prediction + (next_sigma / sigma) * (state - prediction)
        return state, predicted_omega
