from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from diffusers.models.attention import Attention, FeedForward
from diffusers.models.attention_processor import CogVideoXAttnProcessor2_0
from diffusers.models.normalization import CogVideoXLayerNormZero

def build_rotary_cos_sin(seq_len, head_dim, base, device, dtype, offset=0):
    """Return (cos, sin), each (seq_len, head_dim), Llama/NeoX layout."""
    half = head_dim // 2
    inv_freq = 1.0 / base ** (torch.arange(0, half, device=device, dtype=torch.float32) / half)
    pos = torch.arange(offset, offset + seq_len, device=device, dtype=torch.float32)
    ang = torch.outer(pos, inv_freq)
    emb = torch.cat([ang, ang], dim=-1)
    return (emb.cos().to(dtype), emb.sin().to(dtype))

def _rotate_half(x):
    x1 = x[..., :x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2:]
    return torch.cat([-x2, x1], dim=-1)

def _apply_rope(x, cos, sin):
    """x: (B, H, S, D); cos/sin: (S, D)."""
    cos = cos[None, None, :, :].to(x.dtype)
    sin = sin[None, None, :, :].to(x.dtype)
    return x * cos + _rotate_half(x) * sin

class TemporalRoPEAttnProcessor:
    """AttnProcessor2_0 + RoPE on q,k along the sequence (frame) axis.

    Self-attention only (key/value default to the query sequence). The rotary
    (cos, sin) are passed per-call via ``rope_cos`` / ``rope_sin`` kwargs
    (Attention.forward forwards cross_attention_kwargs to the processor). When
    they are None this is identical to the default AttnProcessor2_0.
    """

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, temb=None, rope_cos=None, rope_sin=None, **kwargs):
        if attn.spatial_norm is not None:
            hidden_states = attn.spatial_norm(hidden_states, temb)
        batch_size, sequence_length, _ = hidden_states.shape if encoder_hidden_states is None else encoder_hidden_states.shape
        if attention_mask is not None:
            attention_mask = attn.prepare_attention_mask(attention_mask, sequence_length, batch_size)
            attention_mask = attention_mask.view(batch_size, attn.heads, -1, attention_mask.shape[-1])
        if attn.group_norm is not None:
            hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)
        query = attn.to_q(hidden_states)
        if encoder_hidden_states is None:
            encoder_hidden_states = hidden_states
        elif attn.norm_cross:
            encoder_hidden_states = attn.norm_encoder_hidden_states(encoder_hidden_states)
        key = attn.to_k(encoder_hidden_states)
        value = attn.to_v(encoder_hidden_states)
        inner_dim = key.shape[-1]
        head_dim = inner_dim // attn.heads
        query = query.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        key = key.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        value = value.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        if attn.norm_q is not None:
            query = attn.norm_q(query)
        if attn.norm_k is not None:
            key = attn.norm_k(key)
        if rope_cos is not None:
            query = _apply_rope(query, rope_cos, rope_sin)
            key = _apply_rope(key, rope_cos, rope_sin)
        hidden_states = F.scaled_dot_product_attention(query, key, value, attn_mask=attention_mask, dropout_p=0.0, is_causal=False)
        hidden_states = hidden_states.transpose(1, 2).reshape(batch_size, -1, attn.heads * head_dim)
        hidden_states = hidden_states.to(query.dtype)
        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)
        return hidden_states

class AdaLayerNormCompat(nn.Module):
    """
    Minimal adaptive layer normalization for temporal attention.
    """

    def __init__(self, embedding_dim: int, output_dim: Optional[int]=None, norm_elementwise_affine: bool=False, norm_eps: float=1e-05) -> None:
        super().__init__()
        output_dim = output_dim or embedding_dim * 2
        self.silu = nn.SiLU()
        self.linear = nn.Linear(embedding_dim, output_dim)
        self.norm = nn.LayerNorm(output_dim // 2, norm_eps, norm_elementwise_affine)

    def forward(self, x: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
        if temb is None:
            raise ValueError('temb is required for AdaLayerNormCompat.')
        temb = self.linear(self.silu(temb))
        shift, scale = temb.chunk(2, dim=-1)
        while shift.ndim < x.ndim:
            shift = shift.unsqueeze(1)
            scale = scale.unsqueeze(1)
        return self.norm(x) * (1.0 + scale) + shift

def _ensure_frame_temb(temb: torch.Tensor, *, batch_size: int, n_frames: int, channels: int, name: str) -> torch.Tensor:
    if temb.ndim == 2:
        if temb.shape != (batch_size, channels):
            raise ValueError(f'{name} must have shape {(batch_size, channels)} or {(batch_size, n_frames, channels)}. Got {tuple(temb.shape)}.')
        return temb[:, None, :].expand(-1, n_frames, -1)
    if temb.ndim == 3:
        if temb.shape[0] != batch_size or temb.shape[2] != channels:
            raise ValueError(f'{name} must have batch/channel shape {(batch_size, channels)} in dims (0, 2). Got {tuple(temb.shape)}.')
        if temb.shape[1] == 1:
            return temb.expand(-1, n_frames, -1)
        if temb.shape[1] != n_frames:
            raise ValueError(f'{name} frame dimension mismatch: expected 1 or {n_frames}, got {temb.shape[1]}.')
        return temb
    raise ValueError(f'{name} must be rank-2 or rank-3, got rank {temb.ndim} with shape {tuple(temb.shape)}.')

def _expand_frame_temb_to_points(frame_temb: torch.Tensor, *, num_points: int) -> torch.Tensor:
    batch_size, n_frames, channels = frame_temb.shape
    return frame_temb[:, None, :, :].expand(-1, num_points, -1, -1).reshape(batch_size * num_points, n_frames, channels)

class PointSTDiTBlockARCausalCompat(nn.Module):
    """
    Checkpoint-compatible causal autoregressive block.
      - norm1 / attn1
      - norm_temp / attn_temp
      - norm2 / ff
    Causality is introduced with temporal prefix masking over [memory, current].
    """

    def __init__(self, dim: int, num_points: int, num_attention_heads: int, attention_head_dim: int, time_embed_dim: int, dropout: float=0.0, activation_fn: str='gelu-approximate', attention_bias: bool=True, qk_norm: bool=True, ff_inner_dim: Optional[int]=None, ff_bias: bool=True, temporal_causal_mask: bool=True, temporal_concat_self_attn: bool=False, norm_elementwise_affine: bool=True, norm_eps: float=1e-05, attention_out_bias: bool=True, temporal_pos_mode: str='sin', rope_base: float=10000.0) -> None:
        super().__init__()
        del temporal_concat_self_attn
        self.num_points = num_points
        self.temporal_causal_mask = bool(temporal_causal_mask)
        self.temporal_pos_mode = str(temporal_pos_mode).strip().lower()
        self.rope_base = float(rope_base)
        self.attention_head_dim = int(attention_head_dim)
        self.norm1 = CogVideoXLayerNormZero(time_embed_dim, dim, norm_elementwise_affine, norm_eps, bias=True)
        self.attn1 = Attention(query_dim=dim, dim_head=attention_head_dim, heads=num_attention_heads, qk_norm='layer_norm' if qk_norm else None, eps=1e-06, dropout=dropout, bias=attention_bias, out_bias=attention_out_bias, processor=CogVideoXAttnProcessor2_0())
        self.norm_temp = AdaLayerNormCompat(embedding_dim=dim, output_dim=2 * dim, norm_elementwise_affine=False, norm_eps=norm_eps)
        self.attn_temp = Attention(query_dim=dim, dim_head=attention_head_dim, heads=num_attention_heads, qk_norm='layer_norm' if qk_norm else None, eps=1e-06, dropout=dropout, bias=attention_bias, out_bias=attention_out_bias)
        self.norm2 = CogVideoXLayerNormZero(time_embed_dim, dim, norm_elementwise_affine, norm_eps, bias=True)
        self.ff = FeedForward(dim=dim, dropout=dropout, activation_fn=activation_fn, inner_dim=ff_inner_dim, bias=ff_bias, final_dropout=True)
        if self.temporal_pos_mode == 'rope':
            self.attn_temp.set_processor(TemporalRoPEAttnProcessor())
        elif self.temporal_pos_mode != 'sin':
            raise ValueError(f"Unknown temporal_pos_mode={temporal_pos_mode!r}; expected 'sin' or 'rope'.")

    def forward(self, cur_tokens: torch.Tensor, mem_tokens: torch.Tensor, temb: torch.Tensor, mem_temb: Optional[torch.Tensor]=None, encoder_hidden_states: Optional[torch.Tensor]=None, spatial_attn_mask: Optional[torch.Tensor]=None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if cur_tokens.ndim != 3 or mem_tokens.ndim != 3:
            raise ValueError('cur_tokens and mem_tokens must be rank-3 tensors shaped as (B, K*N, C).')
        batch_size, cur_token_len, channels = cur_tokens.shape
        mem_batch_size, mem_token_len, mem_channels = mem_tokens.shape
        if mem_batch_size != batch_size or mem_channels != channels:
            raise ValueError(f'cur_tokens and mem_tokens must share batch/channel dims. Got {cur_tokens.shape} vs {mem_tokens.shape}.')
        if cur_token_len % self.num_points != 0:
            raise ValueError(f'Current token length ({cur_token_len}) must be divisible by num_points ({self.num_points}).')
        if mem_token_len % self.num_points != 0:
            raise ValueError(f'Memory token length ({mem_token_len}) must be divisible by num_points ({self.num_points}).')
        kq_frames = cur_token_len // self.num_points
        km_frames = mem_token_len // self.num_points
        total_frames = km_frames + kq_frames
        if mem_temb is None:
            mem_temb = temb
        cur_frame_temb = _ensure_frame_temb(temb, batch_size=batch_size, n_frames=kq_frames, channels=channels, name='temb')
        mem_frame_temb = _ensure_frame_temb(mem_temb, batch_size=batch_size, n_frames=km_frames, channels=channels, name='mem_temb')
        all_frame_temb = torch.cat([mem_frame_temb, cur_frame_temb], dim=1)
        cur_frame_tokens = rearrange(cur_tokens, 'b (k n) c -> b k n c', n=self.num_points)
        mem_frame_tokens = rearrange(mem_tokens, 'b (k n) c -> b k n c', n=self.num_points)
        all_frame_tokens = torch.cat([mem_frame_tokens, cur_frame_tokens], dim=1)
        hidden_states = all_frame_tokens.reshape(batch_size * total_frames, self.num_points, channels)
        if encoder_hidden_states is None:
            if km_frames > 0:
                encoder_hidden_states = mem_frame_tokens.mean(dim=2)
            else:
                encoder_hidden_states = cur_frame_tokens.mean(dim=2)[:, :1]
            encoder_hidden_states = encoder_hidden_states.repeat_interleave(total_frames, dim=0)
        else:
            if encoder_hidden_states.ndim != 3:
                raise ValueError(f'encoder_hidden_states must be rank-3 tensor shaped (B,L,C) or (B*(Km+Kq),L,C). Got shape {tuple(encoder_hidden_states.shape)}.')
            if encoder_hidden_states.shape[-1] != channels:
                raise ValueError(f'encoder_hidden_states channel mismatch. Expected C={channels}, got shape {tuple(encoder_hidden_states.shape)}.')
            if encoder_hidden_states.shape[0] == batch_size:
                encoder_hidden_states = encoder_hidden_states.repeat_interleave(total_frames, dim=0)
            elif encoder_hidden_states.shape[0] != batch_size * total_frames:
                raise ValueError(f'encoder_hidden_states batch mismatch. Expected first dim to be B or B*(Km+Kq). Got shape {tuple(encoder_hidden_states.shape)} with B={batch_size}, total_frames={total_frames}.')
        temb_frame = all_frame_temb.reshape(batch_size * total_frames, channels)
        norm_hidden_states, norm_encoder_hidden_states, gate_msa, enc_gate_msa = self.norm1(hidden_states, encoder_hidden_states, temb_frame)
        attn_out = self.attn1(hidden_states=norm_hidden_states, encoder_hidden_states=norm_encoder_hidden_states, attention_mask=spatial_attn_mask)
        if isinstance(attn_out, tuple):
            attn_hidden_states, attn_encoder_hidden_states = attn_out
        else:
            attn_hidden_states = attn_out
            attn_encoder_hidden_states = torch.zeros_like(encoder_hidden_states)
        hidden_states = hidden_states + gate_msa * attn_hidden_states
        encoder_hidden_states = encoder_hidden_states + enc_gate_msa * attn_encoder_hidden_states
        norm_hidden_states, norm_encoder_hidden_states, gate_ff, enc_gate_ff = self.norm2(hidden_states, encoder_hidden_states, temb_frame)
        text_seq_length = encoder_hidden_states.size(1)
        ff_input = torch.cat([norm_encoder_hidden_states, norm_hidden_states], dim=1)
        ff_output = self.ff(ff_input)
        hidden_states = hidden_states + gate_ff * ff_output[:, text_seq_length:]
        encoder_hidden_states = encoder_hidden_states + enc_gate_ff * ff_output[:, :text_seq_length]
        all_frame_tokens = hidden_states.reshape(batch_size, total_frames, self.num_points, channels)
        temporal_tokens = rearrange(all_frame_tokens, 'b f n c -> (b n) f c')
        temb_points = _expand_frame_temb_to_points(all_frame_temb, num_points=self.num_points)
        norm_temporal = self.norm_temp(temporal_tokens, temb=temb_points)
        rope_kwargs = {}
        if self.temporal_pos_mode == 'rope':
            rope_cos, rope_sin = build_rotary_cos_sin(total_frames, self.attention_head_dim, self.rope_base, device=norm_temporal.device, dtype=norm_temporal.dtype)
            rope_kwargs = {'rope_cos': rope_cos, 'rope_sin': rope_sin}
        if self.temporal_causal_mask:
            bn = norm_temporal.shape[0]
            upper = torch.triu(torch.ones(total_frames, total_frames, dtype=torch.bool, device=norm_temporal.device), diagonal=1)
            causal_mask = torch.zeros(bn, 1, total_frames, total_frames, dtype=norm_temporal.dtype, device=norm_temporal.device)
            causal_mask.masked_fill_(upper, float('-inf'))
            temporal_tokens = self.attn_temp(hidden_states=norm_temporal, attention_mask=causal_mask, **rope_kwargs) + temporal_tokens
        else:
            temporal_tokens = self.attn_temp(hidden_states=norm_temporal, **rope_kwargs) + temporal_tokens
        all_frame_tokens = rearrange(temporal_tokens, '(b n) f c -> b f n c', b=batch_size, f=total_frames, n=self.num_points)
        mem_frame_tokens = all_frame_tokens[:, :km_frames]
        cur_frame_tokens = all_frame_tokens[:, km_frames:]
        cur_tokens = rearrange(cur_frame_tokens, 'b k n c -> b (k n) c')
        mem_tokens = rearrange(mem_frame_tokens, 'b k n c -> b (k n) c')
        return (cur_tokens, mem_tokens, encoder_hidden_states)
