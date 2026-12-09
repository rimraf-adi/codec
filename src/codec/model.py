from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from codec.modules import (
    CausalConv1d,
    CausalResBlock1d,
    ChunkCausalConformerBlock,
    ConformerBlockState,
    RMSNorm,
)


@dataclass
class CodecConfig:
    sample_rate: int = 16000
    strides: Tuple[int, ...] = (2, 4, 8, 10)
    chunk_frames: int = 8  # 8 * 640 / 16000 = 320 ms
    enc_channels: Tuple[int, ...] = (64, 128, 256, 512)
    d_model: int = 512
    latent_dim: int = 512  # Set to 768 for Matryoshka / mT5-base alignment
    num_conformer_layers: int = 4
    num_heads: int = 8
    window_frames: int = 240  # 240 frames = 9.6 s sliding KV-cache
    conv_kernel_size: int = 15
    ffn_expansion: int = 4
    dropout: float = 0.0
    ctc_vocab_size: int = 257  # 0 = blank, 1..256 = UTF-8 bytes
    dec_channels: Tuple[int, ...] = (512, 256, 128, 64)

    @property
    def hop_length(self) -> int:
        return math.prod(self.strides)

    @property
    def chunk_samples(self) -> int:
        return self.chunk_frames * self.hop_length

    @property
    def frame_rate(self) -> float:
        return self.sample_rate / self.hop_length


@dataclass
class EncoderState:
    stem_state: Optional[torch.Tensor] = None
    stage_states: List[Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]] = field(
        default_factory=list
    )
    conformer_states: List[ConformerBlockState] = field(default_factory=list)
    frame_offset: int = 0


class _DownsampleStage(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int) -> None:
        super().__init__()
        self.res1 = CausalResBlock1d(in_ch, kernel_size=3, dilation=1)
        self.res2 = CausalResBlock1d(in_ch, kernel_size=3, dilation=3)
        self.down = CausalConv1d(in_ch, out_ch, kernel_size=2 * stride, stride=stride)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.res1(x)
        x = self.res2(x)
        return self.down(x)

    def forward_step(
        self,
        x_chunk: torch.Tensor,
        state: Optional[Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]] = None,
    ) -> Tuple[torch.Tensor, Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]]:
        s1, s2, s_down = state if state is not None else (None, None, None)
        x, ns1 = self.res1.forward_step(x_chunk, s1)
        x, ns2 = self.res2.forward_step(x, s2)
        x, ns_down = self.down.forward_step(x, s_down)
        return x, (ns1, ns2, ns_down)


class CausalCodecEncoder(nn.Module):
    """Causal 1D ResConv + Chunk-Causal Conformer + Continuous VAE Bottleneck."""

    def __init__(self, cfg: CodecConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.stem = CausalConv1d(1, cfg.enc_channels[0], kernel_size=7, stride=1)

        stages = []
        for i, stride in enumerate(cfg.strides):
            in_ch = cfg.enc_channels[i]
            out_ch = cfg.enc_channels[i + 1] if i + 1 < len(cfg.strides) else cfg.enc_channels[-1]
            stages.append(_DownsampleStage(in_ch, out_ch, stride=stride))
        self.stages = nn.ModuleList(stages)

        self.in_proj = nn.Linear(cfg.enc_channels[-1], cfg.d_model)
        self.conformer = nn.ModuleList(
            [
                ChunkCausalConformerBlock(
                    d_model=cfg.d_model,
                    num_heads=cfg.num_heads,
                    chunk_size=cfg.chunk_frames,
                    window_size=cfg.window_frames,
                    conv_kernel_size=cfg.conv_kernel_size,
                    ffn_expansion=cfg.ffn_expansion,
                    dropout=cfg.dropout,
                )
                for _ in range(cfg.num_conformer_layers)
            ]
        )
        self.mu_proj = nn.Linear(cfg.d_model, cfg.latent_dim)
        self.logvar_proj = nn.Linear(cfg.d_model, cfg.latent_dim)

    def _bottleneck(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu = self.mu_proj(h)
        logvar = self.logvar_proj(h).clamp(min=-10.0, max=2.0)
        if self.training:
            std = torch.exp(0.5 * logvar)
            z = mu + std * torch.randn_like(std)
        else:
            z = mu
        return z, mu, logvar

    def forward(self, wav: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if wav.dim() == 2:
            wav = wav.unsqueeze(1)
        if wav.size(-1) % self.cfg.hop_length != 0:
            raise ValueError(
                f"Input waveform length ({wav.size(-1)}) must be divisible by hop_length ({self.cfg.hop_length})"
            )

        h = self.stem(wav)
        for stage in self.stages:
            h = stage(h)
        h = self.in_proj(h.transpose(1, 2))
        for block in self.conformer:
            h = block(h)
        return self._bottleneck(h)

    def forward_step(
        self,
        wav_chunk: torch.Tensor,
        state: Optional[EncoderState] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, EncoderState]:
        if wav_chunk.dim() == 2:
            wav_chunk = wav_chunk.unsqueeze(1)
        if wav_chunk.size(-1) % self.cfg.hop_length != 0:
            raise ValueError(
                f"Chunk length ({wav_chunk.size(-1)}) must be divisible by hop_length ({self.cfg.hop_length})"
            )

        if state is None:
            state = EncoderState(
                stem_state=None,
                stage_states=[None] * len(self.stages),  # type: ignore[list-item]
                conformer_states=[ConformerBlockState() for _ in self.conformer],
                frame_offset=0,
            )

        h, next_stem = self.stem.forward_step(wav_chunk, state.stem_state)

        next_stage_states = []
        for stage, st in zip(self.stages, state.stage_states):
            h, nst = stage.forward_step(h, st)
            next_stage_states.append(nst)

        h = self.in_proj(h.transpose(1, 2))
        num_frames = h.size(1)

        next_conf_states: List[ConformerBlockState] = []
        for block, cst in zip(self.conformer, state.conformer_states):
            h, ncst = block.forward_step(h, state=cst, offset=state.frame_offset)
            next_conf_states.append(ncst)

        z, mu, logvar = self._bottleneck(h)
        next_state = EncoderState(
            stem_state=next_stem,
            stage_states=next_stage_states,
            conformer_states=next_conf_states,
            frame_offset=state.frame_offset + num_frames,
        )
        return z, mu, logvar, next_state


class CausalCTCHead(nn.Module):
    """Frame-level causal CTC head over continuous codec latents."""

    def __init__(self, latent_dim: int, vocab_size: int) -> None:
        super().__init__()
        self.norm = RMSNorm(latent_dim)
        self.proj = nn.Linear(latent_dim, vocab_size)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.proj(self.norm(z))


class _DecoderResBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.conv1(F.silu(x)))
        h = self.conv2(h)
        return x + h


class CodecDecoder(nn.Module):
    """Transposed-conv vocoder decoder (used in Phase 1, discarded in Phase 3+)."""

    def __init__(self, cfg: CodecConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.in_proj = nn.Linear(cfg.latent_dim, cfg.dec_channels[0])

        rev_strides = list(reversed(cfg.strides))
        up_stages = []
        for i, stride in enumerate(rev_strides):
            in_ch = cfg.dec_channels[i]
            out_ch = cfg.dec_channels[i + 1] if i + 1 < len(cfg.dec_channels) else cfg.dec_channels[-1]
            up_stages.append(
                nn.Sequential(
                    nn.SiLU(),
                    nn.ConvTranspose1d(
                        in_ch,
                        out_ch,
                        kernel_size=2 * stride,
                        stride=stride,
                        padding=stride // 2,
                    ),
                    _DecoderResBlock(out_ch),
                )
            )
        self.up_stages = nn.ModuleList(up_stages)
        self.out_conv = nn.Conv1d(cfg.dec_channels[-1], 1, kernel_size=7, padding=3)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(z).transpose(1, 2)
        for stage in self.up_stages:
            h = stage(h)
        return torch.tanh(self.out_conv(F.silu(h)))


class StreamingContinuousCodec(nn.Module):
    """Phase 1 Causal Streaming Continuous Codec with CTC Head and Decoder."""

    def __init__(self, cfg: Optional[CodecConfig] = None) -> None:
        super().__init__()
        self.cfg = cfg or CodecConfig()
        self.encoder = CausalCodecEncoder(self.cfg)
        self.ctc_head = CausalCTCHead(self.cfg.latent_dim, self.cfg.ctc_vocab_size)
        self.decoder = CodecDecoder(self.cfg)

    def forward(
        self,
        wav: torch.Tensor,
        return_reconstructed: bool = True,
    ) -> Dict[str, Any]:
        z, mu, logvar = self.encoder(wav)
        ctc_logits = self.ctc_head(z)
        recon = self.decoder(z) if return_reconstructed else None
        return {
            "z": z,
            "mu": mu,
            "logvar": logvar,
            "ctc_logits": ctc_logits,
            "recon": recon,
        }

    def stream_encode(
        self,
        wav_chunk: torch.Tensor,
        state: Optional[EncoderState] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, EncoderState]:
        z_chunk, _, _, next_state = self.encoder.forward_step(wav_chunk, state=state)
        ctc_logits_chunk = self.ctc_head(z_chunk)
        return z_chunk, ctc_logits_chunk, next_state
