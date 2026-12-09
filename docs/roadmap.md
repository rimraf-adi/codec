# End-to-End Real-Time Streaming ASR & MoE Roadmap

This document outlines the complete 5-phase roadmap from raw audio and text preparation to live streaming inference and journal ablations.

---

## Phase 0: Data & Taxonomy Prep
1. **Define Language Families:** Group target languages into $F$ families (e.g., *Indo-Aryan*, *Dravidian*, *Sino-Tibetan*, *Austroasiatic*, *Germanic/English*) and assign each utterance a `(lang_id, family_id)`.
2. **Audio Dataset (for Codec + ASR):**
   - Convert all audio to **16 kHz mono**, peak-normalized (e.g. `0.95`).
   - Build JSONL manifests with `(audio_path, duration, transcript, lang_id, family_id)`.
   - Use temperature-balanced sampling ($\alpha \approx 0.3\text{–}0.5$) so high-resource languages don't drown out low-resource ones.
3. **Text-Only Multilingual Dataset (for mT5 Upcycling):**
   - Plain multilingual text covering the same $F$ families (e.g., Sangraha, Vaani transcripts, IndicCorp v2, CulturaX).
4. **Vocabularies:**
   - **Codec CTC vocab:** UTF-8 bytes (`257` classes: `0` = blank, `1..256` = byte + 1) or a small shared `2k–4k` multilingual subword vocab.
   - **mT5 Decoder vocab:** Keep mT5's original SentencePiece (`250,112`).

---

## Phase 1: Train the Causal Streaming Continuous Codec (From Scratch)
- **Architecture:**
  - Causal 1D ResConv (`strides=[2, 4, 8, 10]`, `hop=640`, 25 Hz)
  - 4 Chunk-Causal Conformer blocks (`320 ms` chunks = `8` frames, `8–10s` sliding KV-cache, RMSNorm)
  - Continuous Bottleneck (`d=512`, or Matryoshka `768`)
  - Causal CTC Head + Transposed-Conv Codec Decoder
- **Stage 1a — Acoustic Warmup (~15–20k steps):**
  - Train on random `3–4s` crops with $\mathcal{L}_{\text{MR-STFT/Mel}} + \beta\mathcal{L}_{\text{KL}}$.
  - Stabilizes the continuous latent space and conv filters.
- **Stage 1b — Joint Acoustic + Multilingual CTC (~50–100k steps):**
  - Train on variable-length labeled utterances (right-padded to multiples of `640` samples) with:
    $$\mathcal{L} = \mathcal{L}_{\text{MR-STFT/Mel}} + \beta\mathcal{L}_{\text{KL}} + \lambda\mathcal{L}_{\text{CTC}}$$
- **Exit Gate (Must pass before moving on):**
  1. **Streaming equivalence unit test:** Output of feeding `320 ms` chunks with conv/KV cache matches full-utterance causal forward pass (`max_diff < 1e-4`).
  2. Reconstructed audio is intelligible.
  3. Frozen-codec CTC CER drops cleanly across all language families.

---

## Phase 2: Sparse Upcycling of mT5 (`small` & `base`) into Language-Family MoE
- **Load Base Checkpoint:** `google/mt5-small` (8+8L, `d=512`) and `google/mt5-base` (12+12L, `d=768`).
- **Upcycle FFN → Language-Family MoE:**
  - Replace dense GeGLU FFN layers (either all layers, or only early+late layers keeping middle hub dense) with **$N = F + 1$ experts** ($F$ language-family experts + 1 always-on shared expert).
  - Initialize every expert by copying the pretrained dense FFN weights (Komatsuzaki et al.).
  - Add a Top-1 or Top-2 router per MoE layer.
- **Text-Only Continual Pretraining / Healing (~10–30k steps):**
  - Freeze (or use tiny LR on) the 250k embedding tables so pretrained multilingual representations stay intact.
  - Train with standard mT5 span-corruption + MoE load-balancing loss + **soft family-routing supervision** (encourage family $f$ tokens toward expert $f$ early on, then anneal so the router can handle code-switching).
- **Exit Gate:** Upcycled mT5 MoE matches or beats dense mT5 validation perplexity across all families, and routing heatmaps show clear family specialization.

---

## Phase 3: Wire the Streaming Bridge & Alignment Warmup (Both Paths)
Discard the Codec Decoder; keep the **Causal Codec Encoder + Causal CTC Head**. Build both experimental paths from the same frozen checkpoints:

- **Path A (With mT5 Encoder):**
  - Bypass mT5's input SentencePiece embedding table; feed continuous codec latents $Z \in \mathbb{R}^{T' \times d}$ directly into the mT5 Encoder.
  - Convert mT5 Encoder self-attention to **chunk-causal (`320 ms` chunks) + sliding KV-cache**.
- **Path B (Without mT5 Encoder — Direct Injection):**
  - Drop the mT5 Encoder completely.
  - Feed $Z$ directly as `(K, V)` into the Upcycled MoE mT5 Decoder's cross-attention (for `mT5-base`, add a single `Linear(512→768)` or slice Matryoshka `768`).
  - *(Optional novelty hook: feed attended $Z$ into the decoder's MoE router or HyperLoRA weights.)*
- **Streaming Emission Mechanism:**
  - Train the decoder for live emission using either **CTC-triggered chunk decoding** or **chunk-synchronous `<WAIT>` tokens** (aligned via CTC timestamps so the decoder emits tokens as each 320 ms chunk arrives, then pauses).
- **Alignment Warmup (~5–15k steps):**
  - **Freeze** the Codec Encoder and mT5 MoE weights. Train *only* the cross-attention layers, dimension adapter (if any), and router bridge so random gradients don't corrupt pretrained mT5 weights.

---

## Phase 4: End-to-End Streaming ASR Fine-Tuning
- Unfreeze the Codec Encoder (lower LR, e.g., `5e-5`) and the Upcycled MoE mT5 (e.g., `1e-4`), cosine decay, `bf16`.
- **Joint ASR Loss:**
  $$\mathcal{L}_{\text{ASR}} = \mathcal{L}_{\text{CE}}(\text{mT5 decoder}) + \alpha \mathcal{L}_{\text{CTC}}(\text{codec head}) + \gamma \mathcal{L}_{\text{MoE-aux}}$$
- Apply light **SpecAugment / latent time-masking** on the 25 Hz codec latents and include noisy + code-switched + dialectal audio.
- **Exit Gate:** Streaming WER/CER beats both the standalone CTC head and a dense (non-MoE) mT5 baseline.

---

## Phase 5: Live Real-Time Runtime & Journal Evaluation
1. **Live Inference Loop:**
   ```text
   Mic Stream → 320 ms buffer (5,120 samples)
             → Causal Codec Encoder (conv cache + sliding KV-cache → 8 frames)
             → CTC Trigger / <WAIT> check
             → [Path A: Chunk-Causal mT5 Enc] → Upcycled MoE mT5 Dec (KV-cache)
             → Live Streaming Text Output
   ```
2. **Journal Evaluation Suite (Run on `mT5-small` & `mT5-base`):**
   - **Accuracy:** Per-family WER/CER, low-resource languages, Marathi dialects, code-switching.
   - **Latency:** Real-Time Factor (`RTF < 1.0`), Average Lagging (ms), First-Token Latency, VRAM.
   - **Core Ablations:**
     1. Path A (with mT5 encoder) vs. Path B (direct injection, no encoder).
     2. Continuous codec latents vs. Discrete RVQ codec tokens (same encoder).
     3. Dense mT5 vs. Uniform MoE vs. Language-Family MoE.
