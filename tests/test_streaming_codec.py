from __future__ import annotations

from pathlib import Path

import torch

from codec.data import SyntheticDataset, collate_codec_batch
from codec.losses import CodecLoss
from codec.model import CodecConfig, StreamingContinuousCodec
from codec.tokenizer import ByteTokenizer
from codec.train import train_codec, verify_streaming_equivalence


def _small_config() -> CodecConfig:
    return CodecConfig(
        enc_channels=(16, 32, 64, 128),
        d_model=128,
        latent_dim=128,
        num_conformer_layers=2,
        num_heads=4,
        window_frames=24,  # 3 chunks -> tests KV-cache eviction on 10 chunks
        conv_kernel_size=15,
        dec_channels=(128, 64, 32, 16),
    )


def test_streaming_equivalence() -> None:
    torch.manual_seed(0)
    model = StreamingContinuousCodec(_small_config())
    z_diff, ctc_diff = verify_streaming_equivalence(model, num_chunks=10, device="cpu")
    assert z_diff < 1e-4, f"Latent streaming max_diff too large: {z_diff}"
    assert ctc_diff < 1e-4, f"CTC streaming max_diff too large: {ctc_diff}"


def test_strict_chunk_causality() -> None:
    torch.manual_seed(1)
    cfg = _small_config()
    model = StreamingContinuousCodec(cfg)
    model.eval()

    chunk_samples = cfg.chunk_samples
    num_chunks = 6
    wav_a = torch.randn(1, 1, num_chunks * chunk_samples)
    wav_b = wav_a.clone()
    wav_b[:, :, 3 * chunk_samples :] += 5.0

    with torch.no_grad():
        out_a = model(wav_a, return_reconstructed=False)
        out_b = model(wav_b, return_reconstructed=False)

    prefix_frames = 3 * cfg.chunk_frames
    z_diff = (out_a["z"][:, :prefix_frames] - out_b["z"][:, :prefix_frames]).abs().max().item()
    ctc_diff = (
        (out_a["ctc_logits"][:, :prefix_frames] - out_b["ctc_logits"][:, :prefix_frames])
        .abs()
        .max()
        .item()
    )
    assert z_diff < 1e-6, f"Future audio leaked into past z frames: {z_diff}"
    assert ctc_diff < 1e-6, f"Future audio leaked into past ctc frames: {ctc_diff}"


def test_decoder_reconstruction_and_backward() -> None:
    torch.manual_seed(2)
    cfg = _small_config()
    model = StreamingContinuousCodec(cfg)
    criterion = CodecLoss(sample_rate=cfg.sample_rate, beta_kl=1e-4, lambda_ctc=1.0)

    ds = SyntheticDataset(num_samples=4, stage="1b", duration_seconds=1.6)
    batch = collate_codec_batch([ds[0], ds[1]], hop_length=cfg.hop_length)
    wavs = batch["wavs"]

    outputs = model(wavs, return_reconstructed=True)
    assert outputs["recon"].shape == wavs.shape

    loss_1a, metrics_1a = criterion(outputs, wavs, stage="1a")
    assert torch.isfinite(loss_1a)
    assert "stft" in metrics_1a and "mel" in metrics_1a and "kl" in metrics_1a

    loss_1b, metrics_1b = criterion(
        outputs,
        wavs,
        stage="1b",
        frame_lengths=batch["frame_lengths"],
        targets=batch["targets"],
        target_lengths=batch["target_lengths"],
    )
    assert torch.isfinite(loss_1b)
    assert "ctc" in metrics_1b

    model.zero_grad()
    loss_1b.backward()

    enc_grad = any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.encoder.parameters())
    ctc_grad = any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.ctc_head.parameters())
    dec_grad = any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.decoder.parameters())
    assert enc_grad and ctc_grad and dec_grad


def test_byte_tokenizer_multilingual() -> None:
    tok = ByteTokenizer()
    samples = [
        "hello streaming codec",
        "माझा आवाज स्पष्ट आहे",
        "नमस्ते भारत",
        "வணக்கம்",
    ]
    for text in samples:
        ids = tok.encode(text)
        assert all(1 <= i <= 256 for i in ids)
        assert tok.decode_bytes(ids) == text

        # Simulate CTC emission with blanks and repeats
        ctc_seq = [0]
        for idx in ids:
            ctc_seq.extend([idx, idx, 0])
        assert tok.decode_ctc_greedy(ctc_seq) == text
        assert tok.compute_cer(text, text) == 0.0

    assert tok.compute_cer("cat", "cut") == 1.0 / 3.0


def test_training_smoke_step(tmp_path: Path) -> None:
    ckpt_1a = tmp_path / "stage1a"
    ckpt_1b = tmp_path / "stage1b"

    small_codec = {
        "enc_channels": [16, 32, 64, 128],
        "d_model": 128,
        "latent_dim": 128,
        "num_conformer_layers": 2,
        "num_heads": 4,
        "window_frames": 24,
        "dec_channels": [128, 64, 32, 16],
    }

    res_1a = train_codec(
        {
            "stage": "1a",
            "seed": 42,
            "codec": small_codec,
            "data": {"synthetic": True, "synthetic_samples": 8, "crop_seconds": 1.6},
            "train": {
                "checkpoint_dir": str(ckpt_1a),
                "max_steps": 2,
                "batch_size": 2,
                "grad_accum": 1,
                "warmup_steps": 1,
                "log_every": 1,
                "val_every": 2,
                "val_batches": 1,
                "save_every": 2,
                "device": "cpu",
                "amp": "none",
            },
        }
    )
    assert (ckpt_1a / "latest.pt").is_file()
    assert res_1a["metrics"]["val_stream_z_diff"] < 1e-4

    res_1b = train_codec(
        {
            "stage": "1b",
            "seed": 42,
            "codec": small_codec,
            "data": {"synthetic": True, "synthetic_samples": 8, "crop_seconds": 1.6},
            "train": {
                "checkpoint_dir": str(ckpt_1b),
                "init_from": str(ckpt_1a / "latest.pt"),
                "max_steps": 2,
                "batch_size": 2,
                "grad_accum": 1,
                "warmup_steps": 1,
                "log_every": 1,
                "val_every": 2,
                "val_batches": 1,
                "save_every": 2,
                "device": "cpu",
                "amp": "none",
            },
        }
    )
    assert (ckpt_1b / "latest.pt").is_file()
    assert res_1b["metrics"]["val_stream_z_diff"] < 1e-4
    assert "ctc" in res_1b["metrics"]


def test_rolling_checkpoints_and_early_stopping(tmp_path: Path) -> None:
    small_codec = {
        "enc_channels": [16, 32, 64, 128],
        "d_model": 128,
        "latent_dim": 128,
        "num_conformer_layers": 2,
        "num_heads": 4,
        "window_frames": 24,
        "dec_channels": [128, 64, 32, 16],
    }

    ckpt_rolling = tmp_path / "rolling"
    res_rolling = train_codec(
        {
            "stage": "1a",
            "seed": 42,
            "codec": small_codec,
            "data": {"synthetic": True, "synthetic_samples": 8, "crop_seconds": 1.6},
            "train": {
                "checkpoint_dir": str(ckpt_rolling),
                "max_steps": 5,
                "batch_size": 2,
                "grad_accum": 1,
                "warmup_steps": 1,
                "log_every": 1,
                "val_every": 1,
                "val_batches": 1,
                "save_every": 1,
                "keep_last_k": 3,
                "patience_steps": 1000,
                "device": "cpu",
                "amp": "none",
            },
        }
    )
    assert res_rolling["final_step"] == 5
    assert (ckpt_rolling / "latest.pt").is_file()
    assert (ckpt_rolling / "best.pt").is_file()
    step_ckpts = sorted(p.name for p in ckpt_rolling.glob("step_*.pt"))
    assert step_ckpts == ["step_3.pt", "step_4.pt", "step_5.pt"], f"Unexpected rolling ckpts: {step_ckpts}"

    ckpt_es = tmp_path / "early_stop"
    res_es = train_codec(
        {
            "stage": "1a",
            "seed": 42,
            "codec": small_codec,
            "data": {"synthetic": True, "synthetic_samples": 8, "crop_seconds": 1.6},
            "train": {
                "checkpoint_dir": str(ckpt_es),
                "max_steps": 10,
                "batch_size": 2,
                "grad_accum": 1,
                "warmup_steps": 1,
                "log_every": 1,
                "val_every": 1,
                "val_batches": 1,
                "save_every": 1,
                "keep_last_k": 3,
                "patience_steps": 2,
                "min_delta": 1e9,
                "device": "cpu",
                "amp": "none",
            },
        }
    )
    assert res_es["early_stopped"] is True
    assert res_es["final_step"] < 10
