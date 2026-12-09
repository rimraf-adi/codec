from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """Pointwise Root Mean Square Layer Normalization over the last dimension."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_fp32 = x.float()
        rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        out = (x_fp32 * rms).to(x.dtype)
        return out * self.weight


class CausalConv1d(nn.Module):
    """Strictly causal 1D convolution with exact streaming state equivalence."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = True,
    ) -> None:
        super().__init__()
        if stride > 1:
            if dilation != 1:
                raise ValueError("CausalConv1d requires dilation == 1 when stride > 1")
            if kernel_size < stride:
                raise ValueError("CausalConv1d requires kernel_size >= stride when stride > 1")
            self.left_pad = kernel_size - stride
        else:
            self.left_pad = (kernel_size - 1) * dilation

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.dilation = dilation
        self.groups = groups

        self.conv = nn.Conv1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=0,
            dilation=dilation,
            groups=groups,
            bias=bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.left_pad > 0:
            x = F.pad(x, (self.left_pad, 0))
        return self.conv(x)

    def forward_step(
        self,
        x_chunk: torch.Tensor,
        state: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if self.left_pad == 0:
            return self.conv(x_chunk), None

        if state is None:
            state = torch.zeros(
                x_chunk.size(0),
                self.in_channels,
                self.left_pad,
                device=x_chunk.device,
                dtype=x_chunk.dtype,
            )

        x_cat = torch.cat([state, x_chunk], dim=-1)
        out = self.conv(x_cat)
        next_state = x_cat[..., -self.left_pad :]
        return out, next_state


class CausalResBlock1d(nn.Module):
    """Causal residual block using RMSNorm, SiLU, and CausalConv1d."""

    def __init__(self, channels: int, kernel_size: int = 3, dilation: int = 1) -> None:
        super().__init__()
        self.norm1 = RMSNorm(channels)
        self.conv1 = CausalConv1d(
            channels, channels, kernel_size=kernel_size, stride=1, dilation=dilation
        )
        self.norm2 = RMSNorm(channels)
        self.conv2 = CausalConv1d(channels, channels, kernel_size=1, stride=1, dilation=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.norm1(x.transpose(1, 2)).transpose(1, 2))
        h = self.conv1(h)
        h = F.silu(self.norm2(h.transpose(1, 2)).transpose(1, 2))
        h = self.conv2(h)
        return x + h

    def forward_step(
        self,
        x_chunk: torch.Tensor,
        state: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        h = F.silu(self.norm1(x_chunk.transpose(1, 2)).transpose(1, 2))
        h, next_state = self.conv1.forward_step(h, state)
        h = F.silu(self.norm2(h.transpose(1, 2)).transpose(1, 2))
        h, _ = self.conv2.forward_step(h, None)
        return x_chunk + h, next_state


class RotaryEmbedding(nn.Module):
    """Rotary Position Embedding (RoPE) supporting arbitrary streaming offsets."""

    def __init__(self, head_dim: int, base: float = 10000.0) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even for RoPE, got {head_dim}")
        self.head_dim = head_dim
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def get_cos_sin(
        self,
        seq_len: int,
        offset: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        positions = torch.arange(offset, offset + seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(positions, self.inv_freq.to(device=device))
        emb = torch.cat([freqs, freqs], dim=-1)
        cos = emb.cos().to(dtype)[None, None, :, :]
        sin = emb.sin().to(dtype)[None, None, :, :]
        return cos, sin


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    q_rot = (q * cos) + (_rotate_half(q) * sin)
    k_rot = (k * cos) + (_rotate_half(k) * sin)
    return q_rot, k_rot


class ChunkCausalSelfAttention(nn.Module):
    """Chunk-causal multi-head self-attention with sliding KV-cache."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        chunk_size: int = 8,
        window_size: int = 240,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.chunk_size = chunk_size
        self.window_size = window_size
        self.dropout = dropout

        self.norm = RMSNorm(d_model)
        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.rope = RotaryEmbedding(self.head_dim)

    def _project_qkv(
        self, x: torch.Tensor, offset: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, _ = x.shape
        h = self.norm(x)
        qkv = self.qkv_proj(h).view(B, T, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # (B, H, T, Dh)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        cos, sin = self.rope.get_cos_sin(T, offset=offset, device=x.device, dtype=x.dtype)
        q, k = apply_rope(q, k, cos, sin)
        return q, k, v

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        q, k, v = self._project_qkv(x, offset=0)

        q_idx = torch.arange(T, device=x.device)[:, None]
        k_idx = torch.arange(T, device=x.device)[None, :]
        chunk_idx = q_idx // self.chunk_size
        min_k = (chunk_idx * self.chunk_size - self.window_size).clamp(min=0)
        max_k = (chunk_idx + 1) * self.chunk_size
        attn_mask = (k_idx >= min_k) & (k_idx < max_k)

        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        out = out.transpose(1, 2).contiguous().view(B, T, self.d_model)
        return x + self.out_proj(out)

    def forward_step(
        self,
        x_chunk: torch.Tensor,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        offset: int = 0,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        B, L, _ = x_chunk.shape
        q, k, v = self._project_qkv(x_chunk, offset=offset)

        if kv_cache is not None:
            k_past, v_past = kv_cache
            k_all = torch.cat([k_past, k], dim=2)
            v_all = torch.cat([v_past, v], dim=2)
        else:
            k_all, v_all = k, v

        out = F.scaled_dot_product_attention(
            q,
            k_all,
            v_all,
            attn_mask=None,
            is_causal=False,
            dropout_p=self.dropout if self.training else 0.0,
        )
        out = out.transpose(1, 2).contiguous().view(B, L, self.d_model)

        if self.window_size > 0:
            next_kv = (
                k_all[:, :, -self.window_size :, :],
                v_all[:, :, -self.window_size :, :],
            )
        else:
            next_kv = None

        return x_chunk + self.out_proj(out), next_kv


class CausalConformerConvModule(nn.Module):
    """Causal Conformer convolution module with GLU and depthwise CausalConv1d."""

    def __init__(self, d_model: int, kernel_size: int = 15, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.pw_in = nn.Linear(d_model, 2 * d_model)
        self.dw_conv = CausalConv1d(
            d_model, d_model, kernel_size=kernel_size, stride=1, groups=d_model
        )
        self.norm2 = RMSNorm(d_model)
        self.pw_out = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.glu(self.pw_in(self.norm1(x)), dim=-1)
        h = self.dw_conv(h.transpose(1, 2)).transpose(1, 2)
        h = F.silu(self.norm2(h))
        h = self.dropout(self.pw_out(h))
        return x + h

    def forward_step(
        self,
        x_chunk: torch.Tensor,
        conv_state: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        h = F.glu(self.pw_in(self.norm1(x_chunk)), dim=-1)
        h, next_conv_state = self.dw_conv.forward_step(h.transpose(1, 2), conv_state)
        h = h.transpose(1, 2)
        h = F.silu(self.norm2(h))
        h = self.dropout(self.pw_out(h))
        return x_chunk + h, next_conv_state


class MacaronFFN(nn.Module):
    """Half-step Macaron feed-forward network with SiLU activation."""

    def __init__(self, d_model: int, expansion: int = 4, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_model * expansion)
        self.fc2 = nn.Linear(d_model * expansion, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dropout(F.silu(self.fc1(self.norm(x))))
        h = self.dropout(self.fc2(h))
        return x + 0.5 * h


@dataclass
class ConformerBlockState:
    kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    conv_state: Optional[torch.Tensor] = None


class ChunkCausalConformerBlock(nn.Module):
    """Chunk-causal Conformer block supporting full-sequence and streaming inference."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        chunk_size: int = 8,
        window_size: int = 240,
        conv_kernel_size: int = 15,
        ffn_expansion: int = 4,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.ffn1 = MacaronFFN(d_model, expansion=ffn_expansion, dropout=dropout)
        self.attn = ChunkCausalSelfAttention(
            d_model=d_model,
            num_heads=num_heads,
            chunk_size=chunk_size,
            window_size=window_size,
            dropout=dropout,
        )
        self.conv = CausalConformerConvModule(
            d_model=d_model, kernel_size=conv_kernel_size, dropout=dropout
        )
        self.ffn2 = MacaronFFN(d_model, expansion=ffn_expansion, dropout=dropout)
        self.final_norm = RMSNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.ffn1(x)
        x = self.attn(x)
        x = self.conv(x)
        x = self.ffn2(x)
        return self.final_norm(x)

    def forward_step(
        self,
        x_chunk: torch.Tensor,
        state: Optional[ConformerBlockState] = None,
        offset: int = 0,
    ) -> Tuple[torch.Tensor, ConformerBlockState]:
        if state is None:
            state = ConformerBlockState()

        x = self.ffn1(x_chunk)
        x, next_kv = self.attn.forward_step(x, kv_cache=state.kv_cache, offset=offset)
        x, next_conv = self.conv.forward_step(x, conv_state=state.conv_state)
        x = self.ffn2(x)
        x = self.final_norm(x)
        return x, ConformerBlockState(kv_cache=next_kv, conv_state=next_conv)
