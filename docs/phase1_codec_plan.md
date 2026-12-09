# Phase 1: Causal Streaming Continuous Codec — Engineering Plan

## Goal
Build and train the **Phase 1 Causal Streaming Continuous Codec** from scratch, pass all **Exit Gate** checks (including strict chunk-by-chunk streaming equivalence `max_diff < 1e-4`), and support Google Colab training with Google Drive checkpointing.

---

## 1. Architecture (`src/codec/modules.py`, `src/codec/model.py`)
- **Input:** 16 kHz mono waveform, right-padded to multiples of `hop_length = 640` (`strides = (2, 4, 8, 10)` → 25 Hz frame rate).
- **Chunk Size:** `320 ms` = `8` frames = `5,120` samples.
- **Encoder (`CausalCodecEncoder`):**
  - Stem `CausalConv1d(1, 64, kernel_size=7, stride=1)`
  - 4 Downsampling Stages: 2× `CausalResBlock1d` (dilations 1 and 3, `RMSNorm`, `SiLU`) + `CausalConv1d(stride=s, kernel_size=2*s)`
  - Linear projection to `d_model = 512`
  - 4× `ChunkCausalConformerBlock`: Macaron FFN (0.5×) → `ChunkCausalSelfAttention` (RoPE, `chunk_size=8`, `window_size=240` frames = `9.6 s` sliding KV-cache) → `CausalConformerConvModule` (GLU + depthwise `CausalConv1d(k=15)` + `RMSNorm`) → Macaron FFN (0.5×) → `RMSNorm`
  - Continuous VAE Bottleneck: `(mu, logvar)` with `logvar` clamped to `[-10.0, 2.0]`, `latent_dim = 512` (or `768` for Matryoshka).
- **Causal CTC Head (`CausalCTCHead`):** `RMSNorm(latent_dim)` → `Linear(latent_dim, 257)` (UTF-8 bytes: `0` = blank, `1..256` = byte + 1).
- **Decoder (`CodecDecoder`):** `Linear(latent_dim, 512)` → 4 upsampling stages (`ConvTranspose1d` with `stride=s, kernel_size=2*s, padding=s//2` + residual conv blocks) → `Conv1d(64, 1, k=7, padding=3)` + `tanh`. Discarded in Phase 3+.

---

## 2. Exact Streaming Equivalence Rules
1. **No `BatchNorm1d`:** Use pointwise `RMSNorm` everywhere.
2. **`CausalConv1d`:**
   - `stride == 1`: `left_pad = (kernel_size - 1) * dilation`.
   - `stride > 1`: `dilation == 1`, `kernel_size >= stride`, `left_pad = kernel_size - stride`.
   - Streaming step caches the last `left_pad` input samples (`state`).
3. **`ChunkCausalSelfAttention`:**
   - Full-sequence mask must match chunk-level KV eviction: query $q$ in chunk $c = \lfloor q / C \rfloor$ attends to key $k$ iff $\max(0, c \cdot C - W) \le k < (c + 1) \cdot C$.
   - Streaming step applies RoPE at `[offset, offset + L)`, attends over `[kv_cache, current_chunk]`, and trims `kv_cache` to the last `W` frames.

---

## 3. Losses & Training (`src/codec/losses.py`, `src/codec/train.py`)
- **Stage 1a (Acoustic Warmup, ~15–20k steps):**
  - Random `3.2 s` (`51,200` samples) crops.
  - Loss: $\mathcal{L}_{\text{MR-STFT}} + \mathcal{L}_{\text{Mel}} + \beta \mathcal{L}_{\text{KL}}$.
- **Stage 1b (Joint Acoustic + Multilingual CTC, ~50–100k steps):**
  - Variable-length labeled utterances padded to multiples of `640` samples.
  - Loss: $\mathcal{L}_{\text{MR-STFT}} + \mathcal{L}_{\text{Mel}} + \beta \mathcal{L}_{\text{KL}} + \lambda \mathcal{L}_{\text{CTC}}$.
- **AMP Safety:** Compute STFT, Mel, `log_softmax`, and `CTCLoss` in `float32` to prevent `fp16` NaNs on Colab T4 GPUs.

---

## 4. Data & Colab Workflow (`src/codec/data.py`, `notebooks/train_codec_colab.ipynb`)
- **Manifest format:** JSONL with `{audio_path, duration, transcript, lang_id, family_id}`.
- **Streaming HuggingFace exporter:** Streams **Vaani** (`ARTPARK-IISc/Vaani`, `ARTPARK-IISc/Vaani-transcription-part`, etc.) into 16 kHz mono WAVs + JSONL manifests without exhausting Colab disk.
- **Colab Notebook:**
  1. Check GPU & mount Google Drive.
  2. Install `codec` (`pip install -e . --no-deps` to preserve Colab CUDA PyTorch).
  3. Run `pytest -v` (Exit Gate #1).
  4. Build/load Vaani manifest.
  5. Run Stage 1a → save checkpoints to Drive.
  6. Run Stage 1b resuming from Stage 1a → save checkpoints to Drive.
  7. Verify Exit Gate: streaming equivalence (`max_diff < 1e-4`), inline audio playback, and CTC CER.

---

## 5. Exit Gate Unit Tests (`tests/test_streaming_codec.py`)
1. `test_streaming_equivalence`: 10 chunks of `320 ms` with `window_frames=24` (tests sliding KV-cache eviction); `max_diff < 1e-4` for both `z` and `ctc_logits`.
2. `test_strict_chunk_causality`: perturbing chunks `>= 3` leaves chunks `0, 1, 2` unchanged (`max_diff < 1e-6`).
3. `test_decoder_reconstruction_and_backward`: exact output shape, finite Stage 1a/1b losses, and non-zero gradients across all modules.
4. `test_byte_tokenizer_multilingual`: UTF-8 roundtrip + CTC greedy decode + CER on English, Marathi (Devanagari), and Tamil.
5. `test_training_smoke_step`: 2 steps of Stage 1a and 2 steps of Stage 1b on synthetic data with checkpoint save/load.
