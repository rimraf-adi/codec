# Dataset Plan Across Phases

This document maps primary and complementary datasets to each phase of the roadmap, along with language-family groupings and preprocessing notes.

---

## Language Family Taxonomy (`family_id`)

| Family (`family_id`) | Representative Languages (`lang_id`) |
| :--- | :--- |
| `indo_aryan` | Hindi, Marathi, Bengali, Gujarati, Punjabi, Odia, Assamese, Maithili, Bhojpuri, Chhattisgarhi, Nepali, Urdu, Sanskrit, Konkani, Sindhi, Dogri |
| `dravidian` | Tamil, Telugu, Kannada, Malayalam, Tulu |
| `sino_tibetan` | Manipuri (Meitei), Bodo, Mizo |
| `austroasiatic` | Santali |
| `germanic` | English (`en`, `en-IN`) |

---

## Phase 1: Causal Streaming Codec (Acoustic + Multilingual CTC)

### Core Selection
- **`ARTPARK-IISc/Vaani`** & **`ARTPARK-IISc/Vaani-transcription-part`**: Real-world, spontaneous, multi-district Indian speech with natural background noise.

### Recommended Additions
- **AI4Bharat IndicVoices** (train split): Spontaneous & conversational speech across 22 Indian languages; complements Vaani's district-level recordings.
- **Shrutilipi** (AI4Bharat): ~6,400h of broadcast/clean speech across 12 Indic languages. Mixing clean broadcast audio with noisy Vaani audio prevents the codec decoder from learning to reconstruct baked-in background noise.
- **LibriSpeech / LibriLight / Common Voice (`en`)**: Needed if including the *Germanic/English* family or strong Indian-English / code-switching acoustics.
- **Noise Augmentation:** **`ARTPARK-IISc/Vaani-Noise-Event-Dataset`** + **MUSAN** (for Stage 1b robustness).

### Preprocessing Gotchas
- **Vaani Hindi sample rates:** Some Hindi recordings in Vaani use variable sample rates (not always 16 kHz). Always resample to **16 kHz mono** and peak-normalize (e.g., `0.95`) during manifest ingestion/loading.
- **Temperature-balanced sampling:** Use $\alpha \in [0.3, 0.5]$ so high-resource languages (Hindi/English) don't drown out low-resource languages.

---

## Phase 2: mT5 Upcycling (Text-Only Multilingual + Code-Switching)

### Core Selection
- **Sangraha** (AI4Bharat — verified + synthetic subsets): High-coverage Indic text corpus.
- **Vaani Transcripts**: Spoken-style, conversational Indic phrasing that bridges the domain gap between web text and ASR.

### Recommended Additions
- **IndicCorp v2** (AI4Bharat, 24 languages): Clean monolingual text to fill gaps in lower-resource Dravidian, Indo-Aryan, and Sino-Tibetan languages.
- **FineWeb-2 / CulturaX (English subset)**: Keeps mT5's English representations sharp for the shared expert and English expert.
- **Dakshina** (Google) & **Bhasha-Abhijnaanam**: Native + Romanized Indic text; helps the MoE router handle mixed scripts and colloquial phrasing.
- **Hinglish-TOP / LinCE**: Code-switched Indic–English text so the router learns to switch experts mid-utterance during healing (especially as soft family-routing supervision is annealed).

---

## Phase 3 & Phase 4: Alignment Warmup + End-to-End Streaming ASR

### Core Selection
- **Vaani**: Spontaneous, multi-district speech.
- **RESPIN (`RESPIN-S1.0` / `rimrafadii/respin-iisc`)**: Dialect-rich read speech (38+ dialects across 9 languages, including Marathi, Bhojpuri, Bengali, Chhattisgarhi).
- **Kathbath** (AI4Bharat): Clean read speech across 12+ Indic languages.

### Recommended Additions
- **IndicVoices** (train split): Conversational/spontaneous speech across all 22 scheduled Indian languages.
- **MUCS 2021**: Code-switched Hindi–English, Marathi–English, Bengali–English, Tamil–English, Telugu–English. Crucial for code-switching evaluation and training.
- **SPRING-INX** (IIT Madras): ~10 Indian languages with strong conversational/spontaneous coverage.
- **NPTEL / IITM Indian English**: Indian-accented English + technical code-switching.
- **Mozilla Common Voice (Indic + `en-IN`)**: Extra speaker diversity for Marathi, Tamil, Punjabi, Odia, Urdu.

---

## Phase 5: Strict Held-Out Journal Benchmarks (Do Not Train On)

Keep all of these completely excluded from Phases 1–4 training sets:
- **`ARTPARK-IISc/Vaani-Benchmark-V1.0`**: Human-verified (3 independent annotators) spontaneous benchmark.
- **RESPIN test splits**: Primary **dialect** benchmark (especially Marathi dialects).
- **Kathbath-Hard**: Noisy ASR benchmark.
- **Vistaar** (AI4Bharat): Standard multi-domain Indic ASR benchmark suite for apples-to-apples comparison against Whisper / IndicConformer baselines.
- **Google FLEURS**: Parallel multilingual test set across language families (for per-family WER/CER comparisons).
- **MUCS 2021 test**: Code-switching WER/CER.
