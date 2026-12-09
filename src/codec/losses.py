from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio


class MultiResolutionSTFTLoss(nn.Module):
    """Multi-resolution STFT spectral convergence + log-magnitude L1 loss."""

    def __init__(
        self,
        fft_sizes: Tuple[int, ...] = (256, 512, 1024, 2048),
        hop_sizes: Tuple[int, ...] = (64, 128, 256, 512),
        win_lengths: Tuple[int, ...] = (256, 512, 1024, 2048),
    ) -> None:
        super().__init__()
        self.fft_sizes = fft_sizes
        self.hop_sizes = hop_sizes
        self.win_lengths = win_lengths
        for i, w_len in enumerate(win_lengths):
            self.register_buffer(f"window_{i}", torch.hann_window(w_len), persistent=False)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_f = pred.squeeze(1).float()
        target_f = target.squeeze(1).float()

        total = pred_f.new_tensor(0.0)
        for i, (n_fft, hop, win_len) in enumerate(
            zip(self.fft_sizes, self.hop_sizes, self.win_lengths)
        ):
            if pred_f.size(-1) < n_fft:
                continue
            window = getattr(self, f"window_{i}").to(device=pred_f.device, dtype=torch.float32)
            pred_stft = torch.stft(
                pred_f, n_fft=n_fft, hop_length=hop, win_length=win_len, window=window, return_complex=True
            )
            tgt_stft = torch.stft(
                target_f, n_fft=n_fft, hop_length=hop, win_length=win_len, window=window, return_complex=True
            )
            pred_mag = torch.sqrt(pred_stft.real.pow(2) + pred_stft.imag.pow(2) + 1e-7)
            tgt_mag = torch.sqrt(tgt_stft.real.pow(2) + tgt_stft.imag.pow(2) + 1e-7)

            sc_loss = torch.norm(tgt_mag - pred_mag, p="fro") / (torch.norm(tgt_mag, p="fro") + 1e-7)
            mag_loss = F.l1_loss(torch.log(pred_mag + 1e-7), torch.log(tgt_mag + 1e-7))
            total = total + sc_loss + mag_loss

        return total / max(1, len(self.fft_sizes))


class MultiScaleMelLoss(nn.Module):
    """Multi-scale log-mel spectrogram L1 reconstruction loss at 16 kHz."""

    def __init__(
        self,
        sample_rate: int = 16000,
        n_ffts: Tuple[int, ...] = (512, 1024, 2048),
        n_mels: Tuple[int, ...] = (64, 80, 128),
    ) -> None:
        super().__init__()
        self.mels = nn.ModuleList(
            [
                torchaudio.transforms.MelSpectrogram(
                    sample_rate=sample_rate,
                    n_fft=n_fft,
                    win_length=n_fft,
                    hop_length=n_fft // 4,
                    n_mels=mels,
                    f_min=0.0,
                    f_max=sample_rate / 2.0,
                    power=1.0,
                )
                for n_fft, mels in zip(n_ffts, n_mels)
            ]
        )

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_f = pred.squeeze(1).float()
        target_f = target.squeeze(1).float()

        total = pred_f.new_tensor(0.0)
        for mel_fn in self.mels:
            mel_fn = mel_fn.to(pred_f.device)
            pred_mel = torch.log(mel_fn(pred_f).clamp(min=1e-5))
            tgt_mel = torch.log(mel_fn(target_f).clamp(min=1e-5))
            total = total + F.l1_loss(pred_mel, tgt_mel)
        return total / len(self.mels)


def kl_divergence_loss(
    mu: torch.Tensor,
    logvar: torch.Tensor,
    free_bits: float = 0.0,
) -> torch.Tensor:
    mu_f = mu.float()
    logvar_f = logvar.float()
    kl = -0.5 * (1.0 + logvar_f - mu_f.pow(2) - torch.exp(logvar_f))
    if free_bits > 0.0:
        kl = torch.clamp(kl, min=free_bits)
    return kl.mean()


class CodecLoss(nn.Module):
    """Combined Stage 1a (Acoustic + KL) and Stage 1b (+ Multilingual CTC) loss."""

    def __init__(
        self,
        sample_rate: int = 16000,
        beta_kl: float = 1e-4,
        lambda_ctc: float = 1.0,
        free_bits: float = 0.0,
    ) -> None:
        super().__init__()
        self.beta_kl = beta_kl
        self.lambda_ctc = lambda_ctc
        self.free_bits = free_bits

        self.stft_loss = MultiResolutionSTFTLoss()
        self.mel_loss = MultiScaleMelLoss(sample_rate=sample_rate)
        self.ctc_loss = nn.CTCLoss(blank=0, zero_infinity=True)

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        target_wav: torch.Tensor,
        stage: str = "1a",
        frame_lengths: Optional[torch.Tensor] = None,
        targets: Optional[torch.Tensor] = None,
        target_lengths: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        recon = outputs["recon"]
        mu = outputs["mu"]
        logvar = outputs["logvar"]

        stft = self.stft_loss(recon, target_wav)
        mel = self.mel_loss(recon, target_wav)
        kl = kl_divergence_loss(mu, logvar, free_bits=self.free_bits)
        total = stft + mel + self.beta_kl * kl

        metrics: Dict[str, float] = {
            "stft": float(stft.detach().item()),
            "mel": float(mel.detach().item()),
            "kl": float(kl.detach().item()),
        }

        if stage == "1b" and self.lambda_ctc > 0.0:
            if targets is None or target_lengths is None or frame_lengths is None:
                raise ValueError("Stage 1b requires frame_lengths, targets, and target_lengths")
            valid_mask = target_lengths > 0
            if valid_mask.any():
                log_probs = F.log_softmax(outputs["ctc_logits"].float(), dim=-1).transpose(0, 1)
                ctc = self.ctc_loss(log_probs, targets, frame_lengths, target_lengths)
                total = total + self.lambda_ctc * ctc
                metrics["ctc"] = float(ctc.detach().item())
            else:
                metrics["ctc"] = 0.0

        metrics["total"] = float(total.detach().item())
        return total, metrics
