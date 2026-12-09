from __future__ import annotations

import ctypes
import gc
import io
import json
import math
import os
import random
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf
import torch
import torchaudio
from torch.utils.data import Dataset, IterableDataset

from codec.tokenizer import ByteTokenizer

LANGUAGE_FAMILY_MAP: Dict[str, str] = {
    # Indo-Aryan
    "hi": "indo_aryan",
    "hindi": "indo_aryan",
    "mr": "indo_aryan",
    "marathi": "indo_aryan",
    "bn": "indo_aryan",
    "bengali": "indo_aryan",
    "gu": "indo_aryan",
    "gujarati": "indo_aryan",
    "pa": "indo_aryan",
    "punjabi": "indo_aryan",
    "or": "indo_aryan",
    "odia": "indo_aryan",
    "as": "indo_aryan",
    "assamese": "indo_aryan",
    "mai": "indo_aryan",
    "maithili": "indo_aryan",
    "bho": "indo_aryan",
    "bhojpuri": "indo_aryan",
    "hne": "indo_aryan",
    "chhattisgarhi": "indo_aryan",
    "ne": "indo_aryan",
    "nepali": "indo_aryan",
    "ur": "indo_aryan",
    "urdu": "indo_aryan",
    "sa": "indo_aryan",
    "sanskrit": "indo_aryan",
    "kok": "indo_aryan",
    "konkani": "indo_aryan",
    "sd": "indo_aryan",
    "sindhi": "indo_aryan",
    "doi": "indo_aryan",
    "dogri": "indo_aryan",
    # Dravidian
    "ta": "dravidian",
    "tamil": "dravidian",
    "te": "dravidian",
    "telugu": "dravidian",
    "kn": "dravidian",
    "kannada": "dravidian",
    "ml": "dravidian",
    "malayalam": "dravidian",
    "tcy": "dravidian",
    "tulu": "dravidian",
    # Sino-Tibetan
    "mni": "sino_tibetan",
    "manipuri": "sino_tibetan",
    "meitei": "sino_tibetan",
    "brx": "sino_tibetan",
    "bodo": "sino_tibetan",
    "lus": "sino_tibetan",
    "mizo": "sino_tibetan",
    # Austroasiatic
    "sat": "austroasiatic",
    "santali": "austroasiatic",
    # Germanic
    "en": "germanic",
    "en-in": "germanic",
    "english": "germanic",
}


def get_family_id(lang: str) -> str:
    return LANGUAGE_FAMILY_MAP.get(lang.strip().lower(), "other")


def load_dotenv(path: str | Path = ".env") -> None:
    """Populate os.environ from a .env file without overwriting existing variables."""
    env_path = Path(path)
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def normalize_waveform(wav: torch.Tensor, peak: float = 0.95) -> torch.Tensor:
    if wav.dim() == 2:
        wav = wav.mean(dim=0)
    wav = wav.float()
    max_abs = wav.abs().max()
    if max_abs > 1e-6:
        wav = wav * (peak / max_abs)
    return wav


def crop_or_pad_to_length(wav: torch.Tensor, target_len: int) -> torch.Tensor:
    cur_len = wav.numel()
    if cur_len == target_len:
        return wav
    if cur_len > target_len:
        start = random.randint(0, cur_len - target_len)
        return wav[start : start + target_len]
    repeats = math.ceil(target_len / max(1, cur_len))
    return wav.repeat(repeats)[:target_len]


def pad_to_multiple(wav: torch.Tensor, hop_length: int = 640) -> torch.Tensor:
    rem = wav.numel() % hop_length
    if rem == 0:
        return wav
    pad_len = hop_length - rem
    return torch.nn.functional.pad(wav, (0, pad_len))


@dataclass
class HFStreamSource:
    repo_id: str
    name: Optional[str] = None
    split: str = "train"
    lang_id: Optional[str] = None
    weight: float = 1.0
    audio_col: str = "audio"
    text_cols: Tuple[str, ...] = (
        "transcription_v1",
        "transcript",
        "text",
        "sentence",
        "normalized_text",
        "normalized",
        "verbatim",
    )
    lang_col: str = "language"


def _release_memory() -> None:
    gc.collect()
    try:
        import pyarrow as pa

        pa.default_memory_pool().release_unused()
    except Exception:
        pass
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def _fetch_hf_chunk_to_file(payload: Dict[str, Any], out_path: str) -> None:
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("ARROW_DEFAULT_MEMORY_POOL", "system")

    from datasets import Audio, load_dataset

    src = HFStreamSource(**payload["src"])
    stage = payload["stage"]
    sample_rate = int(payload["sample_rate"])
    hop_length = int(payload["hop_length"])
    crop_samples = int(payload["crop_samples"])
    max_samples = int(payload["max_samples"])
    shuffle_buffer = int(payload["shuffle_buffer"])
    source_chunk_samples = int(payload["source_chunk_samples"])
    seed = int(payload["seed"])
    hf_token = payload.get("hf_token") or os.environ.get("HF_TOKEN")

    default_lang = (src.lang_id or src.name or "unknown").strip().lower()
    tokenizer = ByteTokenizer()

    ds = load_dataset(
        src.repo_id,
        src.name,
        split=src.split,
        streaming=True,
        token=hf_token,
    )
    if ds.features:
        for col_name, feat in ds.features.items():
            if isinstance(feat, Audio) or col_name == src.audio_col:
                ds = ds.cast_column(col_name, Audio(decode=False))
    else:
        ds = ds.cast_column(src.audio_col, Audio(decode=False))
    if shuffle_buffer > 0:
        buf = max(1, min(shuffle_buffer, 8))
        ds = ds.shuffle(seed=seed, buffer_size=buf)

    items: List[Dict[str, Any]] = []
    max_rows = source_chunk_samples * 3
    for scanned, row in enumerate(ds, start=1):
        if scanned > max_rows:
            break
        try:
            wav = HFStreamingCodecDataset._extract_audio(row[src.audio_col], sample_rate)
        except Exception:
            continue

        if wav.numel() < hop_length:
            continue

        text, lang = HFStreamingCodecDataset._extract_text_and_lang_static(
            row, text_cols=src.text_cols, default_lang=default_lang
        )
        if stage == "1b" and not text:
            continue

        if stage == "1a":
            wav = crop_or_pad_to_length(wav, crop_samples)
        else:
            if wav.numel() > max_samples:
                wav = wav[:max_samples]
            wav = pad_to_multiple(wav, hop_length)

        target_ids = tokenizer.encode(text) if text else []
        if stage == "1b":
            num_frames = wav.numel() // hop_length
            if not target_ids or len(target_ids) > num_frames:
                continue
        items.append(
            {
                "wav": wav.numpy(),
                "target_ids": target_ids,
                "transcript": text,
                "lang_id": lang,
                "family_id": get_family_id(lang),
            }
        )
        if len(items) >= source_chunk_samples:
            break

    torch.save(items, out_path)


class HFStreamingCodecDataset(IterableDataset):
    """Zero-storage HuggingFace streaming dataset with temperature-balanced mixing."""

    def __init__(
        self,
        sources: Sequence[HFStreamSource],
        stage: str = "1a",
        sample_rate: int = 16000,
        hop_length: int = 640,
        crop_seconds: float = 3.2,
        max_seconds: float = 12.0,
        alpha: float = 0.4,
        shuffle_buffer: int = 1,
        source_chunk_samples: int = 1024,
        seed: int = 42,
        hf_token: Optional[str] = None,
    ) -> None:
        super().__init__()
        if not sources:
            raise ValueError("HFStreamingCodecDataset requires at least one HFStreamSource")
        self.sources = list(sources)
        self.stage = stage
        self.sample_rate = sample_rate
        self.hop_length = hop_length
        self.crop_samples = int(round(crop_seconds * sample_rate / hop_length)) * hop_length
        self.max_samples = int(round(max_seconds * sample_rate / hop_length)) * hop_length
        self.alpha = alpha
        self.shuffle_buffer = shuffle_buffer
        self.source_chunk_samples = max(1, int(source_chunk_samples))
        self.seed = seed
        self.hf_token = hf_token or os.environ.get("HF_TOKEN")
        self.tokenizer = ByteTokenizer()

    @staticmethod
    def _extract_audio(audio_obj: Any, target_sr: int) -> torch.Tensor:
        if isinstance(audio_obj, dict):
            if audio_obj.get("bytes") is not None:
                arr, sr = sf.read(
                    io.BytesIO(audio_obj["bytes"]), dtype="float32", always_2d=False
                )
                wav = torch.from_numpy(np.asarray(arr, dtype=np.float32))
                if wav.dim() == 2:
                    wav = wav.mean(dim=-1)
            elif audio_obj.get("path"):
                arr, sr = sf.read(audio_obj["path"], dtype="float32", always_2d=False)
                wav = torch.from_numpy(np.asarray(arr, dtype=np.float32))
                if wav.dim() == 2:
                    wav = wav.mean(dim=-1)
            elif "array" in audio_obj:
                arr = np.asarray(audio_obj["array"], dtype=np.float32)
                wav = torch.from_numpy(arr)
                sr = int(audio_obj.get("sampling_rate", target_sr))
            else:
                raise TypeError(f"Unsupported audio dict keys: {list(audio_obj.keys())}")
        elif hasattr(audio_obj, "get_all_samples"):
            samples = audio_obj.get_all_samples()
            wav = samples.data.float()
            if wav.dim() == 2:
                wav = wav.mean(dim=0)
            sr = int(samples.sample_rate)
        else:
            raise TypeError(f"Unsupported audio object type: {type(audio_obj)}")

        if sr != target_sr:
            wav = torchaudio.functional.resample(wav, sr, target_sr)
        return normalize_waveform(wav)

    @staticmethod
    def _extract_text_and_lang_static(
        row: Dict[str, Any],
        text_cols: Tuple[str, ...] = (
            "transcription_v1",
            "transcript",
            "text",
            "sentence",
            "normalized_text",
            "normalized",
            "verbatim",
        ),
        default_lang: Optional[str] = None,
    ) -> Tuple[str, str]:
        text = ""
        for col in text_cols:
            val = row.get(col)
            if isinstance(val, str) and val.strip():
                text = val.strip()
                break

        lang = "unknown"
        for col in ("language", "lang_id", "lang", "_source_lang"):
            val = row.get(col)
            if isinstance(val, str) and val.strip():
                lang = val.strip().lower()
                break
        if lang == "unknown" and default_lang:
            lang = default_lang
        return text, lang

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        rng = random.Random(self.seed)
        raw_weights = [max(1e-6, float(src.weight)) ** self.alpha for src in self.sources]
        total_w = sum(raw_weights)
        probs = [w / total_w for w in raw_weights]
        tmp_path = Path(f"/tmp/hf_chunk_{os.getpid()}.pt")

        while True:
            src = rng.choices(self.sources, weights=probs, k=1)[0]
            payload = {
                "src": asdict(src),
                "stage": self.stage,
                "sample_rate": self.sample_rate,
                "hop_length": self.hop_length,
                "crop_samples": self.crop_samples,
                "max_samples": self.max_samples,
                "shuffle_buffer": self.shuffle_buffer,
                "source_chunk_samples": self.source_chunk_samples,
                "seed": rng.randint(0, 10**9),
                "hf_token": self.hf_token,
            }
            tmp_path.unlink(missing_ok=True)
            try:
                res = subprocess.run(
                    [sys.executable, "-m", "codec.data", json.dumps(payload), str(tmp_path)],
                    timeout=180,
                    check=False,
                )
                if res.returncode != 0 or not tmp_path.is_file():
                    print(
                        f"[hf-stream] Warning ({src.repo_id}/{src.name}): worker exited {res.returncode}",
                        flush=True,
                    )
                    continue
                items = torch.load(tmp_path, weights_only=False)
                tmp_path.unlink(missing_ok=True)
                rng.shuffle(items)
                for item in items:
                    item["wav"] = torch.from_numpy(item["wav"])
                    yield item
            except subprocess.TimeoutExpired:
                print(
                    f"[hf-stream] Warning ({src.repo_id}/{src.name}): worker timed out after 180s",
                    flush=True,
                )
            finally:
                tmp_path.unlink(missing_ok=True)
                _release_memory()


class ManifestDataset(Dataset):
    """Local JSONL manifest dataset ({audio_path, duration, transcript, lang_id, family_id})."""

    def __init__(
        self,
        manifest_path: str | Path,
        stage: str = "1a",
        sample_rate: int = 16000,
        hop_length: int = 640,
        crop_seconds: float = 3.2,
        max_seconds: float = 12.0,
    ) -> None:
        super().__init__()
        self.stage = stage
        self.sample_rate = sample_rate
        self.hop_length = hop_length
        self.crop_samples = int(round(crop_seconds * sample_rate / hop_length)) * hop_length
        self.max_samples = int(round(max_seconds * sample_rate / hop_length)) * hop_length
        self.tokenizer = ByteTokenizer()

        self.records: List[Dict[str, Any]] = []
        with Path(manifest_path).open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.records.append(json.loads(line))

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.records[idx]
        data, sr = sf.read(rec["audio_path"], dtype="float32", always_2d=False)
        wav = torch.from_numpy(np.asarray(data, dtype=np.float32))
        if wav.dim() == 2:
            wav = wav.mean(dim=-1)
        if sr != self.sample_rate:
            wav = torchaudio.functional.resample(wav, sr, self.sample_rate)
        wav = normalize_waveform(wav)

        if self.stage == "1a":
            wav = crop_or_pad_to_length(wav, self.crop_samples)
        else:
            if wav.numel() > self.max_samples:
                wav = wav[: self.max_samples]
            wav = pad_to_multiple(wav, self.hop_length)

        text = str(rec.get("transcript", "")).strip()
        lang = str(rec.get("lang_id", "unknown")).strip().lower()
        family = str(rec.get("family_id", get_family_id(lang)))
        return {
            "wav": wav,
            "target_ids": self.tokenizer.encode(text) if text else [],
            "transcript": text,
            "lang_id": lang,
            "family_id": family,
        }


class SyntheticDataset(Dataset):
    """Offline synthetic audio + multilingual transcript dataset for smoke tests."""

    _SAMPLES = [
        ("hello world streaming codec", "en"),
        ("नमस्ते भारत यह एक परीक्षण है", "hi"),
        ("माझा आवाज स्पष्ट आहे", "mr"),
        ("வணக்கம் இது ஒரு சோதனை", "ta"),
    ]

    def __init__(
        self,
        num_samples: int = 32,
        stage: str = "1a",
        sample_rate: int = 16000,
        hop_length: int = 640,
        duration_seconds: float = 3.2,
    ) -> None:
        super().__init__()
        self.num_samples = num_samples
        self.stage = stage
        self.sample_rate = sample_rate
        self.hop_length = hop_length
        self.num_wav_samples = int(round(duration_seconds * sample_rate / hop_length)) * hop_length
        self.tokenizer = ByteTokenizer()

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        g = torch.Generator().manual_seed(idx + 1234)
        t = torch.linspace(0, self.num_wav_samples / self.sample_rate, self.num_wav_samples)
        f1 = 220.0 + (idx % 7) * 55.0
        f2 = 440.0 + (idx % 5) * 80.0
        wav = 0.5 * torch.sin(2 * math.pi * f1 * t) + 0.3 * torch.sin(2 * math.pi * f2 * t)
        wav = wav + 0.02 * torch.randn(self.num_wav_samples, generator=g)
        wav = normalize_waveform(wav)

        text, lang = self._SAMPLES[idx % len(self._SAMPLES)]
        return {
            "wav": wav,
            "target_ids": self.tokenizer.encode(text),
            "transcript": text,
            "lang_id": lang,
            "family_id": get_family_id(lang),
        }


def collate_codec_batch(
    batch: Sequence[Dict[str, Any]],
    hop_length: int = 640,
) -> Dict[str, Any]:
    max_len = max(item["wav"].numel() for item in batch)
    rem = max_len % hop_length
    if rem != 0:
        max_len += hop_length - rem

    B = len(batch)
    wavs = torch.zeros(B, 1, max_len, dtype=torch.float32)
    wav_lengths = torch.zeros(B, dtype=torch.long)

    all_targets: List[int] = []
    target_lengths = torch.zeros(B, dtype=torch.long)
    transcripts: List[str] = []
    lang_ids: List[str] = []
    family_ids: List[str] = []

    for i, item in enumerate(batch):
        w = item["wav"]
        L = w.numel()
        wavs[i, 0, :L] = w
        wav_lengths[i] = L

        t_ids = item["target_ids"]
        all_targets.extend(t_ids)
        target_lengths[i] = len(t_ids)
        transcripts.append(item["transcript"])
        lang_ids.append(item["lang_id"])
        family_ids.append(item["family_id"])

    return {
        "wavs": wavs,
        "wav_lengths": wav_lengths,
        "frame_lengths": wav_lengths // hop_length,
        "targets": torch.tensor(all_targets, dtype=torch.long),
        "target_lengths": target_lengths,
        "transcripts": transcripts,
        "lang_ids": lang_ids,
        "family_ids": family_ids,
    }


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python -m codec.data <payload_json> <out_path>")
    _fetch_hf_chunk_to_file(json.loads(sys.argv[1]), sys.argv[2])
