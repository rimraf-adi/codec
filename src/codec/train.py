from __future__ import annotations

import argparse
import copy
import math
import os
import re
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import soundfile as sf
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from codec.data import (
    HFStreamingCodecDataset,
    HFStreamSource,
    ManifestDataset,
    SyntheticDataset,
    collate_codec_batch,
    load_dotenv,
)
from codec.losses import CodecLoss
from codec.model import CodecConfig, StreamingContinuousCodec
from codec.tokenizer import ByteTokenizer

_STEP_CKPT_RE = re.compile(r"^step_(\d+)\.pt$")
_STEP_WAV_RE = re.compile(r"^step_(\d+)_(?:orig|recon)\.wav$")


@torch.no_grad()
def verify_streaming_equivalence(
    model: StreamingContinuousCodec,
    num_chunks: int = 10,
    device: str | torch.device = "cpu",
) -> Tuple[float, float]:
    """Verify chunk-by-chunk streaming matches full-utterance causal forward pass."""
    was_training = model.training
    model.eval()

    chunk_samples = model.cfg.chunk_samples
    total_samples = num_chunks * chunk_samples
    wav = torch.randn(1, 1, total_samples, device=device, dtype=torch.float32)

    full_out = model(wav, return_reconstructed=False)
    full_z = full_out["z"]
    full_ctc = full_out["ctc_logits"]

    stream_zs: List[torch.Tensor] = []
    stream_ctcs: List[torch.Tensor] = []
    state = None
    for i in range(num_chunks):
        chunk = wav[:, :, i * chunk_samples : (i + 1) * chunk_samples]
        z_c, ctc_c, state = model.stream_encode(chunk, state=state)
        stream_zs.append(z_c)
        stream_ctcs.append(ctc_c)

    stream_z = torch.cat(stream_zs, dim=1)
    stream_ctc = torch.cat(stream_ctcs, dim=1)

    z_diff = float((full_z - stream_z).abs().max().item())
    ctc_diff = float((full_ctc - stream_ctc).abs().max().item())

    if was_training:
        model.train()
    return z_diff, ctc_diff


def _resolve_device(device_arg: str) -> torch.device:
    if device_arg != "auto":
        return torch.device(device_arg)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _prune_rolling_checkpoints(ckpt_dir: Path, keep_last_k: int) -> None:
    if keep_last_k <= 0 or not ckpt_dir.is_dir():
        return

    step_files: List[Tuple[int, Path]] = []
    for p in ckpt_dir.iterdir():
        m = _STEP_CKPT_RE.match(p.name)
        if m and p.is_file():
            step_files.append((int(m.group(1)), p))

    step_files.sort(key=lambda x: x[0])
    for _, old_path in step_files[:-keep_last_k]:
        old_path.unlink(missing_ok=True)

    sample_dir = ckpt_dir / "samples"
    if sample_dir.is_dir():
        wav_steps: Dict[int, List[Path]] = {}
        for p in sample_dir.iterdir():
            m = _STEP_WAV_RE.match(p.name)
            if m and p.is_file():
                wav_steps.setdefault(int(m.group(1)), []).append(p)
        sorted_steps = sorted(wav_steps.keys())
        for old_step in sorted_steps[:-keep_last_k]:
            for old_wav in wav_steps[old_step]:
                old_wav.unlink(missing_ok=True)


def _init_hf_repo(hf_repo_id: str, token: Optional[str]) -> bool:
    if not hf_repo_id:
        return False
    if not token:
        print("[hf-sync] Warning: HF_TOKEN not found; disabling HF checkpoint sync.", flush=True)
        return False
    try:
        from huggingface_hub import HfApi

        api = HfApi(token=token)
        api.create_repo(repo_id=hf_repo_id, repo_type="model", private=True, exist_ok=True)
        print(f"[hf-sync] Syncing rolling checkpoints to private repo: {hf_repo_id}", flush=True)
        return True
    except Exception as e:
        print(f"[hf-sync] Warning: Could not initialize repo '{hf_repo_id}' ({e}); disabling sync.", flush=True)
        return False


def _sync_checkpoints_to_hf(
    ckpt_dir: Path,
    hf_repo_id: str,
    hf_subdir: str,
    token: Optional[str],
    step: int,
) -> None:
    try:
        from huggingface_hub import HfApi

        api = HfApi(token=token)
        api.upload_folder(
            folder_path=str(ckpt_dir),
            path_in_repo=hf_subdir,
            repo_id=hf_repo_id,
            repo_type="model",
            commit_message=f"Sync {hf_subdir} at step {step}",
            delete_patterns=["step_*.pt", "samples/step_*.wav"],
        )
    except Exception as e:
        print(f"[hf-sync] Warning: upload failed at step {step}: {e}", flush=True)


def _find_optimal_batch_size(
    model: StreamingContinuousCodec,
    criterion: CodecLoss,
    codec_cfg: CodecConfig,
    stage: str,
    seq_samples: int,
    device: torch.device,
    amp_mode: str,
    fallback_batch_size: int,
    max_vram_frac: float = 0.82,
) -> int:
    if device.type != "cuda":
        return fallback_batch_size

    total_vram = torch.cuda.get_device_properties(device).total_memory
    gpu_name = torch.cuda.get_device_name(device)
    autocast_dtype = (
        torch.bfloat16 if amp_mode == "bf16" else torch.float16 if amp_mode == "fp16" else None
    )

    candidates = [2, 4, 8, 16, 24, 32, 48, 64, 96, 128]
    best_bs = fallback_batch_size
    best_peak_frac = 0.0

    model.train()
    for bs in candidates:
        try:
            model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

            wavs = torch.randn(bs, 1, seq_samples, device=device, dtype=torch.float32)
            num_frames = seq_samples // codec_cfg.hop_length
            frame_lengths = torch.full((bs,), num_frames, device=device, dtype=torch.long)
            target_len = 32
            targets = torch.randint(1, codec_cfg.ctc_vocab_size, (bs * target_len,), device=device)
            target_lengths = torch.full((bs,), target_len, device=device, dtype=torch.long)

            with torch.amp.autocast(
                device_type="cuda",
                dtype=autocast_dtype,
                enabled=autocast_dtype is not None,
            ):
                outputs = model(wavs, return_reconstructed=True)
                loss, _ = criterion(
                    outputs,
                    wavs,
                    stage=stage,
                    frame_lengths=frame_lengths,
                    targets=targets,
                    target_lengths=target_lengths,
                )
            loss.backward()
            model.zero_grad(set_to_none=True)

            peak_mem = torch.cuda.max_memory_allocated(device)
            peak_frac = peak_mem / total_vram
            if peak_frac <= max_vram_frac:
                best_bs = bs
                best_peak_frac = peak_frac
            else:
                break
        except torch.cuda.OutOfMemoryError:
            model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            break

    model.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    print(
        f"[auto-batch] GPU={gpu_name} ({total_vram / 1e9:.1f} GB) | "
        f"selected batch_size={best_bs} (peak VRAM {best_peak_frac * 100:.1f}%)",
        flush=True,
    )
    return best_bs


def _build_dataset(cfg: Dict[str, Any]):
    data_cfg = cfg.get("data", {})
    stage = cfg.get("stage", "1a")
    sample_rate = cfg.get("codec", {}).get("sample_rate", 16000)
    strides = tuple(cfg.get("codec", {}).get("strides", [2, 4, 8, 10]))
    hop_length = math.prod(strides)
    crop_seconds = float(data_cfg.get("crop_seconds", 3.2))
    max_seconds = float(data_cfg.get("max_seconds", 12.0))

    if data_cfg.get("synthetic", False):
        return SyntheticDataset(
            num_samples=int(data_cfg.get("synthetic_samples", 64)),
            stage=stage,
            sample_rate=sample_rate,
            hop_length=hop_length,
            duration_seconds=crop_seconds,
        )

    manifest_path = data_cfg.get("manifest")
    if manifest_path:
        return ManifestDataset(
            manifest_path=manifest_path,
            stage=stage,
            sample_rate=sample_rate,
            hop_length=hop_length,
            crop_seconds=crop_seconds,
            max_seconds=max_seconds,
        )

    hf_sources_raw = data_cfg.get("hf_sources", [])
    if not hf_sources_raw:
        raise ValueError("Provide data.hf_sources, data.manifest, or data.synthetic=true")

    sources = [HFStreamSource(**s) for s in hf_sources_raw]
    return HFStreamingCodecDataset(
        sources=sources,
        stage=stage,
        sample_rate=sample_rate,
        hop_length=hop_length,
        crop_seconds=crop_seconds,
        max_seconds=max_seconds,
        alpha=float(data_cfg.get("alpha", 0.4)),
        shuffle_buffer=int(data_cfg.get("shuffle_buffer", 1)),
        source_chunk_samples=int(data_cfg.get("source_chunk_samples", 128)),
        seed=int(cfg.get("seed", 42)),
    )


def _infinite_batches(loader: DataLoader):
    while True:
        for batch in loader:
            yield batch


def _cosine_lr_lambda(step: int, warmup_steps: int, max_steps: int, min_lr_ratio: float = 0.1) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, max_steps - warmup_steps))
    progress = min(1.0, max(0.0, progress))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr_ratio + (1.0 - min_lr_ratio) * cosine


def _save_checkpoint(
    path: Path,
    model: StreamingContinuousCodec,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: Optional[torch.amp.GradScaler],
    step: int,
    best_val_loss: float,
    best_step: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "step": step,
        "best_val_loss": best_val_loss,
        "best_step": best_step,
        "codec_config": asdict(model.cfg),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
    }
    torch.save(payload, path)


@torch.no_grad()
def _run_validation(
    model: StreamingContinuousCodec,
    criterion: CodecLoss,
    val_batches: List[Dict[str, Any]],
    stage: str,
    device: torch.device,
    out_dir: Path,
    step: int,
) -> Dict[str, float]:
    model.eval()
    tokenizer = ByteTokenizer()
    agg: Dict[str, float] = {}
    cers: List[float] = []
    first_orig = None
    first_recon = None

    for idx, batch in enumerate(val_batches):
        wavs = batch["wavs"].to(device)
        outputs = model(wavs, return_reconstructed=True)
        _, b_metrics = criterion(
            outputs,
            wavs,
            stage=stage,
            frame_lengths=batch["frame_lengths"].to(device),
            targets=batch["targets"].to(device),
            target_lengths=batch["target_lengths"].to(device),
        )
        for k, v in b_metrics.items():
            agg[k] = agg.get(k, 0.0) + v / len(val_batches)

        preds = outputs["ctc_logits"].argmax(dim=-1).cpu().tolist()
        for pred_ids, frame_len, ref in zip(
            preds, batch["frame_lengths"].tolist(), batch["transcripts"]
        ):
            if ref:
                hyp = tokenizer.decode_ctc_greedy(pred_ids[:frame_len])
                cers.append(tokenizer.compute_cer(hyp, ref))

        if idx == 0:
            first_orig = wavs[0, 0].detach().cpu().numpy()
            first_recon = outputs["recon"][0, 0].detach().cpu().numpy()

    agg["cer"] = sum(cers) / len(cers) if cers else 0.0

    z_diff, ctc_diff = verify_streaming_equivalence(model, num_chunks=10, device=device)
    agg["stream_z_diff"] = z_diff
    agg["stream_ctc_diff"] = ctc_diff

    if first_orig is not None and first_recon is not None:
        sample_dir = out_dir / "samples"
        sample_dir.mkdir(parents=True, exist_ok=True)
        sf.write(sample_dir / f"step_{step}_orig.wav", first_orig, model.cfg.sample_rate)
        sf.write(sample_dir / f"step_{step}_recon.wav", first_recon, model.cfg.sample_rate)

    model.train()
    return agg


def train_codec(cfg: Dict[str, Any]) -> Dict[str, Any]:
    load_dotenv()
    torch.manual_seed(int(cfg.get("seed", 42)))

    stage = cfg.get("stage", "1a")
    train_cfg = cfg.get("train", {})
    data_cfg = cfg.get("data", {})
    codec_dict = copy.deepcopy(cfg.get("codec", {}))
    for k in ("strides", "enc_channels", "dec_channels"):
        if k in codec_dict and isinstance(codec_dict[k], list):
            codec_dict[k] = tuple(codec_dict[k])

    codec_cfg = CodecConfig(**codec_dict)
    device = _resolve_device(str(train_cfg.get("device", "auto")))

    amp_mode = str(train_cfg.get("amp", "bf16" if device.type == "cuda" else "none")).lower()
    if device.type != "cuda" and amp_mode in ("bf16", "fp16"):
        amp_mode = "none"

    model = StreamingContinuousCodec(codec_cfg).to(device)
    criterion = CodecLoss(
        sample_rate=codec_cfg.sample_rate,
        beta_kl=float(train_cfg.get("beta_kl", 1e-4)),
        lambda_ctc=float(train_cfg.get("lambda_ctc", 1.0 if stage == "1b" else 0.0)),
        free_bits=float(train_cfg.get("free_bits", 0.0)),
    ).to(device)

    max_steps = int(train_cfg.get("max_steps", 1000000))
    batch_size = int(train_cfg.get("batch_size", 4))
    grad_accum = int(train_cfg.get("grad_accum", 1))
    auto_batch_size = bool(train_cfg.get("auto_batch_size", False))
    lr = float(train_cfg.get("lr", 3e-4))
    warmup_steps = int(train_cfg.get("warmup_steps", 500))
    grad_clip = float(train_cfg.get("grad_clip", 1.0))
    log_every = int(train_cfg.get("log_every", 25))
    val_every = int(train_cfg.get("val_every", 250))
    save_every = int(train_cfg.get("save_every", 500))
    keep_last_k = int(train_cfg.get("keep_last_k", 3))
    patience_steps = int(train_cfg.get("patience_steps", 1000))
    min_delta = float(train_cfg.get("min_delta", 1e-4))
    ckpt_dir = Path(train_cfg.get("checkpoint_dir", f"checkpoints/stage{stage}"))
    hf_repo_id = str(train_cfg.get("hf_repo_id", "") or "").strip()
    hf_token = os.environ.get("HF_TOKEN")
    hf_sync_enabled = _init_hf_repo(hf_repo_id, hf_token) if hf_repo_id else False
    hf_subdir = f"stage{stage}"

    if auto_batch_size and device.type == "cuda":
        seq_seconds = float(
            data_cfg.get("crop_seconds", 3.2) if stage == "1a" else data_cfg.get("max_seconds", 12.0)
        )
        seq_samples = int(round(seq_seconds * codec_cfg.sample_rate / codec_cfg.hop_length)) * codec_cfg.hop_length
        batch_size = _find_optimal_batch_size(
            model=model,
            criterion=criterion,
            codec_cfg=codec_cfg,
            stage=stage,
            seq_samples=seq_samples,
            device=device,
            amp_mode=amp_mode,
            fallback_batch_size=batch_size,
        )
        grad_accum = 1

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        betas=(0.9, 0.98),
        weight_decay=float(train_cfg.get("weight_decay", 1e-2)),
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda s: _cosine_lr_lambda(s, warmup_steps=warmup_steps, max_steps=max_steps),
    )
    scaler = torch.amp.GradScaler("cuda") if amp_mode == "fp16" else None

    start_step = 0
    best_val_loss = float("inf")
    best_step = 0
    resume_path = train_cfg.get("resume")
    init_from_path = train_cfg.get("init_from")

    if not resume_path and not init_from_path and hf_sync_enabled:
        try:
            from huggingface_hub import hf_hub_download

            downloaded = hf_hub_download(
                repo_id=hf_repo_id,
                filename=f"{hf_subdir}/latest.pt",
                repo_type="model",
                token=hf_token,
            )
            resume_path = downloaded
            print(f"[hf-sync] Found existing checkpoint; auto-resuming from {resume_path}", flush=True)
        except Exception:
            pass

    if resume_path and Path(resume_path).is_file():
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        if scaler is not None and ckpt.get("scaler") is not None:
            scaler.load_state_dict(ckpt["scaler"])
        start_step = int(ckpt["step"])
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        best_step = int(ckpt.get("best_step", start_step))
        if patience_steps > 0 and (start_step - best_step) >= patience_steps:
            best_val_loss = float("inf")
            best_step = start_step
            print(f"[resume] Resetting early-stopping baseline at step {start_step}", flush=True)
    elif init_from_path and Path(init_from_path).is_file():
        ckpt = torch.load(init_from_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])

    dataset = _build_dataset(cfg)
    is_iterable = isinstance(dataset, torch.utils.data.IterableDataset)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=not is_iterable,
        num_workers=0,
        collate_fn=lambda b: collate_codec_batch(b, hop_length=codec_cfg.hop_length),
    )
    batch_iter = _infinite_batches(loader)
    val_batches_count = max(1, int(train_cfg.get("val_batches", 8)))
    fixed_val_batches = [next(batch_iter) for _ in range(val_batches_count)]

    autocast_dtype = (
        torch.bfloat16 if amp_mode == "bf16" else torch.float16 if amp_mode == "fp16" else None
    )

    model.train()
    last_metrics: Dict[str, float] = {}
    final_step = start_step
    early_stopped = False

    pbar = tqdm(range(start_step, max_steps), desc=f"Codec Stage {stage}", initial=start_step, total=max_steps)
    for step in pbar:
        optimizer.zero_grad(set_to_none=True)
        accum_metrics: Dict[str, float] = {}

        for _ in range(grad_accum):
            batch = next(batch_iter)
            wavs = batch["wavs"].to(device)
            frame_lengths = batch["frame_lengths"].to(device)
            targets = batch["targets"].to(device)
            target_lengths = batch["target_lengths"].to(device)

            with torch.amp.autocast(
                device_type=device.type,
                dtype=autocast_dtype,
                enabled=autocast_dtype is not None,
            ):
                outputs = model(wavs, return_reconstructed=True)
                loss, metrics = criterion(
                    outputs,
                    wavs,
                    stage=stage,
                    frame_lengths=frame_lengths,
                    targets=targets,
                    target_lengths=target_lengths,
                )
                scaled_loss = loss / grad_accum

            if scaler is not None:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            for k, v in metrics.items():
                accum_metrics[k] = accum_metrics.get(k, 0.0) + v / grad_accum

        if scaler is not None:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        scheduler.step()
        final_step = step + 1
        last_metrics = accum_metrics

        if final_step % log_every == 0 or step == start_step:
            lr_now = scheduler.get_last_lr()[0]
            pbar.set_postfix(
                loss=f"{accum_metrics.get('total', 0.0):.3f}",
                mel=f"{accum_metrics.get('mel', 0.0):.3f}",
                ctc=f"{accum_metrics.get('ctc', 0.0):.3f}",
                lr=f"{lr_now:.2e}",
            )
            print(
                f"[step {final_step}/{max_steps}] bs={batch_size} "
                f"loss={accum_metrics.get('total', 0.0):.4f} "
                f"stft={accum_metrics.get('stft', 0.0):.4f} "
                f"mel={accum_metrics.get('mel', 0.0):.4f} "
                f"kl={accum_metrics.get('kl', 0.0):.4f} "
                f"ctc={accum_metrics.get('ctc', 0.0):.4f} "
                f"lr={lr_now:.2e}",
                flush=True,
            )

        if final_step % val_every == 0:
            val_metrics = _run_validation(
                model, criterion, fixed_val_batches, stage=stage, device=device, out_dir=ckpt_dir, step=final_step
            )
            last_metrics.update({f"val_{k}": v for k, v in val_metrics.items()})
            val_total = val_metrics["total"]
            if val_total < best_val_loss - min_delta:
                best_val_loss = val_total
                best_step = final_step
                _save_checkpoint(
                    ckpt_dir / "best.pt",
                    model,
                    optimizer,
                    scheduler,
                    scaler,
                    final_step,
                    best_val_loss,
                    best_step,
                )
                if hf_sync_enabled:
                    _sync_checkpoints_to_hf(ckpt_dir, hf_repo_id, hf_subdir, hf_token, final_step)
            print(
                f"[val step {final_step}] val_total={val_total:.4f} best={best_val_loss:.4f}@{best_step} "
                f"cer={val_metrics.get('cer', 0.0):.4f} "
                f"stream_z_diff={val_metrics['stream_z_diff']:.2e}",
                flush=True,
            )
            if patience_steps > 0 and (final_step - best_step) >= patience_steps:
                early_stopped = True
                print(
                    f"[early-stop] No improvement for {final_step - best_step} steps "
                    f"(patience={patience_steps}). Stopping at step {final_step}.",
                    flush=True,
                )
                _save_checkpoint(
                    ckpt_dir / "latest.pt",
                    model,
                    optimizer,
                    scheduler,
                    scaler,
                    final_step,
                    best_val_loss,
                    best_step,
                )
                if hf_sync_enabled:
                    _sync_checkpoints_to_hf(ckpt_dir, hf_repo_id, hf_subdir, hf_token, final_step)
                break

        if final_step % save_every == 0 or final_step == max_steps:
            _save_checkpoint(
                ckpt_dir / "latest.pt",
                model,
                optimizer,
                scheduler,
                scaler,
                final_step,
                best_val_loss,
                best_step,
            )
            _save_checkpoint(
                ckpt_dir / f"step_{final_step}.pt",
                model,
                optimizer,
                scheduler,
                scaler,
                final_step,
                best_val_loss,
                best_step,
            )
            _prune_rolling_checkpoints(ckpt_dir, keep_last_k=keep_last_k)
            if hf_sync_enabled:
                _sync_checkpoints_to_hf(ckpt_dir, hf_repo_id, hf_subdir, hf_token, final_step)

    return {
        "final_step": final_step,
        "best_step": best_step,
        "best_val_loss": best_val_loss,
        "early_stopped": early_stopped,
        "batch_size": batch_size,
        "checkpoint_dir": str(ckpt_dir),
        "latest_checkpoint": str(ckpt_dir / "latest.pt"),
        "metrics": last_metrics,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Phase 1 Causal Streaming Continuous Codec")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file")
    parser.add_argument("--stage", type=str, choices=["1a", "1b"], default=None)
    parser.add_argument("--checkpoint-dir", type=str, default=None)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--init-from", type=str, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--amp", type=str, choices=["bf16", "fp16", "none"], default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--latent-dim", type=int, default=None)
    parser.add_argument("--manifest", type=str, default=None)
    parser.add_argument("--patience-steps", type=int, default=None)
    parser.add_argument("--keep-last-k", type=int, default=None)
    parser.add_argument("--val-every", type=int, default=None)
    parser.add_argument("--save-every", type=int, default=None)
    parser.add_argument("--auto-batch-size", dest="auto_batch_size", action="store_true", default=None)
    parser.add_argument("--no-auto-batch-size", dest="auto_batch_size", action="store_false")
    parser.add_argument("--hf-repo-id", type=str, default=None)
    parser.add_argument("--synthetic", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    with Path(args.config).open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    cfg.setdefault("train", {})
    cfg.setdefault("data", {})
    cfg.setdefault("codec", {})

    if args.stage is not None:
        cfg["stage"] = args.stage
    if args.checkpoint_dir is not None:
        cfg["train"]["checkpoint_dir"] = args.checkpoint_dir
    if args.resume is not None:
        cfg["train"]["resume"] = args.resume
    if args.init_from is not None:
        cfg["train"]["init_from"] = args.init_from
    if args.max_steps is not None:
        cfg["train"]["max_steps"] = args.max_steps
    if args.batch_size is not None:
        cfg["train"]["batch_size"] = args.batch_size
    if args.grad_accum is not None:
        cfg["train"]["grad_accum"] = args.grad_accum
    if args.lr is not None:
        cfg["train"]["lr"] = args.lr
    if args.amp is not None:
        cfg["train"]["amp"] = args.amp
    if args.device is not None:
        cfg["train"]["device"] = args.device
    if args.latent_dim is not None:
        cfg["codec"]["latent_dim"] = args.latent_dim
    if args.manifest is not None:
        cfg["data"]["manifest"] = args.manifest
    if args.patience_steps is not None:
        cfg["train"]["patience_steps"] = args.patience_steps
    if args.keep_last_k is not None:
        cfg["train"]["keep_last_k"] = args.keep_last_k
    if args.val_every is not None:
        cfg["train"]["val_every"] = args.val_every
    if args.save_every is not None:
        cfg["train"]["save_every"] = args.save_every
    if args.auto_batch_size is not None:
        cfg["train"]["auto_batch_size"] = args.auto_batch_size
    if args.hf_repo_id is not None:
        cfg["train"]["hf_repo_id"] = args.hf_repo_id
    if args.synthetic:
        cfg["data"]["synthetic"] = True

    result = train_codec(cfg)
    print(f"Training complete at step {result['final_step']}. Latest checkpoint: {result['latest_checkpoint']}")


if __name__ == "__main__":
    main()
