# lilnormalizer-uk

🌐 **English** · [Українська](README.uk.md)

**Pure-neural Ukrainian TTS text normalizer** — 12.69M parameters, trained from scratch, **zero regex/rule preprocessing**, **zero `<unk>` tokens**, **0.00% clean false-positive rate**, running in **~44 ms/sentence on 1 CPU thread** (ONNX) or **100% locally in the browser** via WebAssembly SIMD.

- **Live Browser Demos (100% WASM):** [HF Space (`skypro1111/lilnormalizer`)](https://huggingface.co/spaces/skypro1111/lilnormalizer?lang=uk) · [normalize.skravchenko.dev](https://normalize.skravchenko.dev/)
- **Pretrained Weights (PyTorch + KV-cached ONNX + Stage-1 Encoder):** [huggingface.co/skypro1111/lilnormalizer-uk](https://huggingface.co/skypro1111/lilnormalizer-uk) (`Apache-2.0`)
- **Dataset (Leak-Free Splits, Aux Tables, Synthetic Packs):** [huggingface.co/datasets/skypro1111/lilnormalizer-uk-dataset](https://huggingface.co/datasets/skypro1111/lilnormalizer-uk-dataset) (`CC-BY-4.0`)
- **Code License:** `MIT`

---

## Why This Exists

Standard TTS text normalizers fall into two flawed extremes:
1. **Regex / FST rule engines:** brittle on context-dependent Ukrainian morphology (cases, gender, animacy, ordinals vs cardinals, collectives like *двоє студентів* vs *два студенти*), abbreviations (*м.* = *місто* / *метрів* / *мільярдів*), and unseen English loanwords/URLs.
2. **End-to-end seq2seq LLMs (e.g., 270M+ models):** slow on CPU/edge, expensive to run in browsers, and prone to silently hallucinating or altering ordinary Ukrainian words outside non-standard spans.

`lilnormalizer-uk` solves both problems with a **3-part span-based neural architecture**:
- **Ordinary Ukrainian text never passes through the decoder.** Part 1 tags only non-standard spans (BIOES+CRF); Part 3 verbalizes each detected span independently and splices the result back deterministically right-to-left.
- **Zero preprocessing.** Raw UTF-8 text goes straight into the model (character vocabulary + 256 UTF-8 byte-fallback tokens = zero `<unk>`).
- **21× smaller than Gemma-3 270M while beating it on external zero-overlap benchmarks** (+1.5% on domain benchmark, +10.3% on unseen English transliteration, +27.5% on real-world user feedback).

---

## Quickstart

### Installation

```bash
# Lightweight CPU inference via ONNX Runtime (NO PyTorch required)
pip install "git+https://github.com/skypro1111/lilnormalizer-uk.git#egg=lilnormalizer-uk[onnx]"

# PyTorch inference (CPU / CUDA / MPS, supports beam search)
pip install "git+https://github.com/skypro1111/lilnormalizer-uk.git#egg=lilnormalizer-uk[pytorch]"

# Full development / training environment
git clone https://github.com/skypro1111/lilnormalizer-uk.git
cd lilnormalizer-uk
pip install -e ".[train,export,dev]"
```

### Pure-ONNX Inference (Recommended for CPU / Production)

```python
from lilnormalizer import OnnxNormalizer

norm = OnnxNormalizer.from_pretrained("skypro1111/lilnormalizer-uk", threads=1)

text = "Замовлення №2103-А на суму $150,50 доставлять 12.05.2026 о 14:30 (напруга 220 В / 50 Гц)."
print(norm.normalize(text))
# -> Замовлення номер дві тисячі сто три а на суму сто п'ятдесят доларів п'ятдесят центів
#    доставлять дванадцятого травня дві тисячі двадцять шостого року о чотирнадцятій тридцять
#    (напруга двісті двадцять вольт / п'ятдесят герців).

# Inspect detected spans, semiotic classes, and predicted Ukrainian morphology
res = norm.analyze("Опитування охопило 5 мешканців і 3 бригади.")
for sp in res["spans"]:
    print(sp["raw"], "->", sp["norm"], "|", sp["semiotic_class"], sp["case"], sp["gender"], sp["number"], sp["animacy"])
```

### PyTorch Inference

```python
from lilnormalizer import Normalizer

norm = Normalizer.from_pretrained("skypro1111/lilnormalizer-uk", device="cpu")
print(norm.normalize("Двигун 2.0 TDI витрачає 5,4 л/100 км."))
print(norm.normalize_batch(["Тест 1/250 с.", "PyTorch + HuggingFace"], beam_size=1))
```

### CLI (`lilnorm`)

```bash
# Normalize a single sentence (auto-selects ONNX if installed, else PyTorch)
lilnorm "Купили 2 1/4 кг борошна за 185,50 грн."

# JSON span-by-span analysis
lilnorm --analyze "Гол забили на 90+3-й хв матчу."

# Pipe lines from stdin
cat sentences.txt | lilnorm --backend onnx --threads 4 > normalized.txt
```

### Browser WASM Demo (`web/`)

Try it live at **[normalize.skravchenko.dev](https://normalize.skravchenko.dev/)**, or host the static app locally using the instructions in [web/README.md](web/README.md).

---

## Architecture (`12,693,734` Parameters)

```mermaid
flowchart TD
    IN["Raw UTF-8 Text (Zero Preprocessing)"] --> WIN["Sliding Windows (max 320 chars, 64-char overlap)"]
    WIN --> VOC["Char + UTF-8 Byte-Fallback Vocab (564 tokens, 0 UNK)"]
    VOC --> P1["Part 1: Multi-Scale Depthwise Conv Stem (k=3,5,7) + 6L RoPE Transformer (d=256, 8h, ff=1024) — 5.42M"]
    P1 --> CRF["BIOES Linear-Chain CRF (Viterbi) -> Non-Overlapping Spans"]
    P1 --> CLS["Span Attention Pooler + 28-Class Semiotic Head"]
    P1 --> P2["Part 2: Morphology & Reading-Mode Planner (d=384) — 0.74M<br/>case(8), gender(5), number(3), animacy(3), reading_mode(14)"]
    CLS --> COND["2-Token Conditioning Prefix (soft probs + z_morph)"]
    P2 --> COND
    P1 --> MEM["Span + +-48-Char Context Window with Relative Position Embeddings"]
    COND --> P3["Part 3: 6L RoPE Causal Char Decoder + Cross-Attention + KV Cache — 6.53M"]
    MEM --> P3
    P3 --> SPLICE["Deterministic Right-to-Left Splice into Original Text"]
```

### Design Highlights

| Component | Parameters | Role |
|---|---:|---|
| **Vocabulary** | — | `564` tokens: `4` special (`<pad>`, `<bos>`, `<eos>`, `<mask>`) + `256` UTF-8 bytes + `304` characters. Any unseen Unicode symbol/emoji degrades gracefully to UTF-8 bytes (`0` `<unk>`). |
| **Part 1 — Detector & Encoder** | `5,421,637` (5.42M) | Multi-scale depthwise conv stem (`k=3, 5, 7`) + 6 bidirectional Transformer layers (`d=256`, `8` heads, `ff=1024`, RoPE) + 5-state BIOES CRF + span pooler + 28-class semiotic classifier. |
| **Part 2 — Morphology Planner** | `740,257` (0.74M) | Takes span + boundary context representations and predicts 5 soft categorical distributions (`case`, `gender`, `number`, `animacy`, `reading_mode`) + latent `z_morph`. Trained with **marginal NLL** over valid morphological alternatives (`morph_alts`) so ambiguous spans aren't penalized for valid variants. |
| **Part 3 — Span Verbalizer** | `6,531,840` (6.53M) | 6-layer causal RoPE Transformer decoder with cross-attention over the span plus `±48` characters of surrounding Part 1 context (marked with `in_span`, `rel_start`, `rel_end`, `ctx_dist` embeddings), prefixed by 2 conditioning tokens from Part 1 + Part 2, with weight-tied output head and KV cache. |
| **Train-Time-Only Modules** | `0` at inference | (1) `xlm-roberta-large` contextual feature distillation projector (Stage 1); (2) `WordMorphHead` auxiliary Ukrainian morphology tagger on Part 1 (Stages 2–3). Both are discarded from `best.pt`. |

**Why soft conditioning + teacher-forcing annealing matters:** During training, Part 3 receives a per-span mix of gold and predicted Part 1/Part 2 distributions, linearly annealed to `0%` teacher forcing before training finishes. At inference, Part 3 relies purely on Part 1/Part 2 predictions with zero train/test mismatch.

**Why ONNX is unified with zero weight duplication:** `scripts/export_onnx.py` exports 3 FP32 opset-17 graphs (`encoder.onnx` 20.75 MB, `spans.onnx` 7.76 MB, `decoder_step.onnx` 23.63 MB = **52.15 MB total**). Instead of separate prefill and decode graphs, `decoder_step.onnx` handles `pos=0` (prefix token 0), `pos=1` (prefix token 1), `pos=2` (`<bos>`), and `pos>=3` (autoregressive tokens) via a single graph with `use_prefix` and `past_valid` masks — matching PyTorch to `max_diff <= 4.6e-5` and **29/29 exact string parity**.

---

## Complete Training Journey (`v1` → `v10`)

This model did not appear in a single run. Every iteration diagnosed a specific failure mode on unseen benchmarks and real-world sentences, then solved it systematically at the data, objective, or architecture level:

| Version | Arch (Enc+Dec) | Train Rows | Init / Pretraining | Key Changes & Motivation | Val EM (All) | Val Non-Heldout EN | Val Heldout EN | Val Span F1 | Clean FPR |
|---|---:|---:|---|---|---:|---:|---:|---:|---:|
| **`v1`** | 6+4 (10.3M) | ~210k | Scratch | First end-to-end 3-part prototype (Part 1 BIOES+CRF + Part 2 morph + Part 3 char decoder) built from base Ukrainian normalization corpus + span extraction + LLM-assisted labeling + clean/hard negatives. Proved `0.00%` clean FPR and `>99%` span F1. | ~78.5% | ~94.0% | ~60.0% | ~99.4% | 0.00% |
| **`v2_ft`** | 6+4 (10.3M) | ~246k | Fine-tune from `v1` | Added `synthetic_v2` (+36k rows) targeting real failure modes: long 4–13 digit numbers, mixed Ukrainian+English tech slang, URLs/handles, social media names, non-standard `N°` / `№`, compound measurements. Introduced character-level vocab extension (`init_weights.py`). | ~80.8% | ~95.3% | ~62.5% | ~99.5% | 0.00% |
| **`v3_ft`** | 6+4 (10.3M) | ~263k | Fine-tune from `v2_ft` | Added `synthetic_v3` (+17k multi-domain smart-home/news/medical/aviation rows) + **two train-time-only innovations** (zero inference cost): (1) online augmentation (`augment.py`: `pymorphy3`/VESUM noun-disagreement swaps + typography/currency/apostrophe/parenthesis variants); (2) `WordMorphHead` auxiliary UPOS/case/gender/number loss on every Cyrillic word in Part 1. | ~81.6% | ~95.9% | ~64.0% | ~99.6% | 0.00% |
| **`v4`** | **6+6 (12.69M)** | ~270k | Scratch | Scaled Part 3 decoder from 4→6 layers (`+2.4M` params) after error analysis showed decoder capacity bottlenecks on complex nested units/dates/fractions. Added `synthetic_v4` (cubic meters `м³`/`м3`/`м^3`, complex fractions, edge-case units). | ~82.1% | ~96.2% | ~64.8% | ~99.6% | 0.00% |
| **`v5`** | 6+6 (12.69M) | ~280k | **Stage-1 `xlm-roberta-large` distillation** | **Breakthrough in Ukrainian grammar & case agreement.** Distilled contextual representations from frozen `FacebookAI/xlm-roberta-large` (last 4 layers) into Part 1 on unlabeled Ukrainian Wikipedia + UberText (30k steps, masked feature distillation + char-span MLM, strict eval exclusion). Added `synthetic_v5` (contrastive GEN/ACC, compound adjectives, range prepositions, IT/network tokens, Ukrainian abbreviations). Surpassed Gemma-3 270M on external benchmarks (`testset_domains_v2`: **93.6%** vs 91.8%, `evalslice_feedback2`: **92.6%** vs 63.4%). | 82.73% | 96.51% | 66.43% | 99.69% | 0.00% |
| **`v6`** | 6+6 (12.69M) | 328,428 | Stage-1 `v5` encoder | Massive English G2P + IT lexicon expansion (`synthetic_v6`: +27,800 rows = 23k Bucket A general English built via 54 Haiku shards + CMUdict ARPAbet phoneme-by-phoneme DP aligner + 2 Opus review passes + 4.8k Bucket B IT brands/acronyms/edge fixes, audited across 5 Opus QA rounds). Training from scratch for 70k steps (`21.9` epochs) boosted unseen English transliteration, but slightly under-trained core Ukrainian morphology and introduced 2 subtle label bugs in `v6_edge_fixes` (collectives on `ANIM NOM`, `RANGE` on subtraction). | 82.58% | 96.42% | 66.91% | 99.68% | 0.00% |
| **`v6_ft`** | **6+6 (12.69M)** | **328,428** | **Fine-tune from `v5/best.pt`** | **Best of both worlds.** Surgically fixed the 2 `v6_edge_fixes` bugs (`ANIM NOM` contrast + `MATH/SYMBOL_VERBAL` for subtraction), then fine-tuned from the converged `v5/best.pt` for 30,000 steps (`BATCH=96`, `LR=2e-4`, `WARMUP=500`, `tf 0.10→0.0` at 40%, `WORD_MORPH_WEIGHT=0.10`). Preserved `v5`'s rock-solid Ukrainian morphology while absorbing the entire `v6` English phonetic & IT knowledge — hitting **all-time records** on `val` EM (`83.11%`), `heldout_english` (`67.14%`), `non_heldout_english` (`96.78%`), `span_f1` (`99.71%`), and external unseen English (`86.7%`). | **83.11%** | **96.78%** | **67.14%** | **99.71%** | **0.00%** |
| **`v7`** | **6+6 (12.69M)** | **328,428** | **Fine-tune from `v6_ft/best.pt`** | Fixed two real-world failure modes from `ha-holos-tts` v2.4.0: removed singular `NOM/ACC` slots from `disagree_v3.json` & filtered 1,407 conflicting singular rows from `train.jsonl` (preserving all plural disagreements), and added `synthetic_v7` (+9,187 rows, 4 Opus QA rounds, 0 P0/P1: 4,489 bare ordinals without endings + contrast & 4,698 long English sentences 6–18 words / 39–114 chars). Fine-tuned 25k steps (`BATCH=96`, `LR=2e-4`, `tf 0.10→0.0`). | **82.60%** *(test **83.41%**)* | **96.64%** | **66.20%** *(test **66.15%**)* | **99.65%** *(test **99.70%**)* | **0.00%** |
| **`v10` (Final)** | **6+6 (12.69M)** | **328,428** | **Fine-tune from `v7/best.pt`** | Fixed unit homonymy in `build_v3_tables.py` (all 39 zero-ending masculine units `мегабіт`/`гігабайт`/`децибел`/`ват`/`вольт` marked MASC + GEN + PL, blocking false feminine `вата`/`біта`/`вольта` & `градусу`) + added `synthetic_v8` (+4,799 rows, 5 Opus QA rounds, 0 P0/P1: zero-ending GEN PL units, masculine `ват`/`ватт`, `<full word>. <digit>` sentence boundaries, `градуса`, quantifying prepositions + `...1`, animate ACC `2/3/4` & pluralia tantum `2`). Fine-tuned 20k steps (`BATCH=96`, `LR=2e-4`, `tf 0.10→0.0`). | **83.26%** *(test **83.40%**)* | **96.79%** | **67.44%** *(test **65.69%**)* | **99.67%** *(test **99.71%**)* | **0.00%** |

---

## Benchmarks

### 1. Internal Leak-Free Splits (`val` = 10,646 rows, `test` = 10,664 rows, greedy `beam=1`)

All `val` and `test` splits are **template-grouped** and **English-word held-out** (zero English words in `heldout_english` ever appear in `train.jsonl` or Stage-1 distillation corpora).

| Metric | `val` (`n=10,646`) | `test` (`n=10,664`) |
|---|---:|---:|
| **Sentence Exact Match (All)** | **83.26%** | **83.40%** |
| **Sentence EM — Non-Heldout English** | **96.79%** | **96.69%** |
| **Sentence EM — Held-out Unseen English** | **67.44%** | **65.69%** |
| **Sentence EM — 4–13 Digit Numbers** | **94.98%** | **95.46%** |
| **Sentence EM — Multi-Span Sentences** | **86.38%** | **84.89%** |
| **Big-Number Spans (Digit-Exact)** | **98.60%** | **99.45%** |
| **Span Boundary F1 (Precision / Recall)** | **99.67%** (`99.66%` / `99.68%`) | **99.71%** (`99.70%` / `99.72%`) |
| **Clean Negative FPR (`spans=[]`)** | **0.00%** (`0 / 1,000`) | **0.00%** (`0 / 965`) |
| **Hard Negative FPR** | **0.20%** (`2 / 994`) | **0.10%** (`1 / 1,010`) |
| **Part 2 Gold: Semiotic Class / Case@Inflected** | `94.56%` / `84.51%` | `94.56%` / `85.71%` |
| **Part 2 Gold: Norm on Gold Boundaries** | **95.82%** | **94.66%** |

### 2. External Zero-Overlap Benchmark vs Gemma-3 270M (`overlap = 0`, `clean = 100.0%` on all 7 suites)

Comparison against [`skypro1111/gemma-3-270m-uk-verbalizer`](https://huggingface.co/skypro1111/gemma-3-270m-uk-verbalizer) (~270M params, **21× larger**):

| External Suite | Rows | Gemma-3 270M (Tolerant / Strict) | `lilnormalizer-uk` `v5` (12.7M) | `lilnormalizer-uk` `v10` (12.7M) | Delta vs Gemma-3 |
|---|---:|---:|---:|---:|---:|
| `testset_domains_v2` (multi-domain) | 2,564 | 91.8% / 90.5% | **93.6%** / **92.2%** | **93.1%** / **91.9%** | **+1.3% / +1.4%** |
| `evalslice_translit_v2` (EN translit) | 380 | 76.3% / 75.8% | 85.3% / 85.3% | **90.3% / 90.3%** | **+12.4% / +12.9%** |
| ↳ *Unseen English words subset* | 180 | — | 82.8% | **86.7%** (`156/180`) | **Record** |
| `evalslice_v4` (hard finance/abbr) | 33 | 87.9% / 78.8% | **93.9%** / **93.9%** | **90.9% / 90.9%** | **+3.0% / +12.1%** |
| `evalslice_feedback2` (real user reports) | 175 | 63.4% (v56) | **92.6%** | **93.1% / 92.0%** | **+29.7%** |
| `evalslice_feedback` | 22 | — | — | **77.3% / 72.7%** | — |
| `evalslice_agree2` (agreement)* | 63 | 100.0% | 98.4% | 90.5% | *5/6 diffs are grammatical UK collectives (`двоє/троє студентів`)* |
| `testset_big_v15` | 557 | 98.0% / 90.3% | 94.8% / 88.3% | 90.7% / 84.2% | -7.3% / -6.1% |

### 3. Inference Latency & Footprint

| Runtime | Footprint | Hardware | Avg Latency |
|---|---|---|---|
| **ONNX Runtime (FP32, KV-cached)** | **52.15 MB** (3 graphs) | Apple Silicon CPU (1 thread) | **44.1 ms / sentence** (29-sentence diverse battery) |
| **Browser WASM SIMD (`ort-web 1.20.1`)** | **52.15 MB** | Chromium (4 threads, COOP/COEP) | **~50–260 ms** (180-char 7-span stress sentence = 261 ms) |
| **PyTorch (`best.pt`)** | **48.5 MB** | NVIDIA 24 GB GPU (`bf16`) | ~3–5 ms / sentence (batched) |

---

## Reproducibility & AI Agent Reference

This section gives both human engineers and autonomous coding agents the exact, deterministic steps to reproduce every artifact from scratch.

### Step 0: Environment & Dataset

```bash
git clone https://github.com/skypro1111/lilnormalizer-uk.git
cd lilnormalizer-uk
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[train,export,dev]"

# Download leak-free splits + train-time aux tables from Hugging Face and verify SHA-256 checksums
python3 scripts/download_data.py
```

Verified SHA-256 prefixes (16 hex chars) checked automatically by `scripts/train_gpu.sh`:
- `data/normalizer/train.jsonl` — `5747586af05fa735` (`328,428` rows)
- `data/normalizer/val.jsonl` — `1b8e477f67b0f4a6` (`10,646` rows)
- `data/normalizer/test.jsonl` — `e7863a963ff01d9a` (`10,664` rows)
- `data/normalizer/gold_spans.jsonl` — `bc787055e738750c` (`2,022` gold-audited spans)
- `data/normalizer/heldout_words.json` — `68203b95357ab3f2`
- `data/normalizer/disagree_v3.json` — `b8452c538a8378ff`
- `data/normalizer/word_morph_v3.json` — `a38c42cf99e07986`

### Step 1: Stage-1 Part 1 Encoder Distillation (Optional — Pretrained Weights Provided)

You can either download the released Stage-1 encoder (`pretrain/encoder_xlmr_distill.pt` from [`skypro1111/lilnormalizer-uk`](https://huggingface.co/skypro1111/lilnormalizer-uk)) or distill it yourself from `FacebookAI/xlm-roberta-large` over any clean Ukrainian text corpus (`.txt`, `.jsonl`, or `.jsonl.zst`):

```bash
python3 scripts/pretrain_encoder.py \
    --vocab-file data/normalizer/train.jsonl \
    --train-file data/normalizer/train.jsonl \
    --corpus data/unlabeled_uk.jsonl.zst \
    --exclude-eval data/normalizer/val.jsonl data/normalizer/test.jsonl \
    --heldout data/normalizer/heldout_words.json \
    --teacher FacebookAI/xlm-roberta-large \
    --out runs/enc_distill --device cuda --bf16 --steps 30000 --batch-size 128
```

Output: `runs/enc_distill/encoder.pt` (only Part 1 keys `emb.`, `stem.`, `layers.`, `ln.` + `vocab`).

### Step 2: Joint 3-Part Training (6+6 Architecture, 24 GB GPU)

```bash
GPU=0 STEPS=80000 BATCH=96 LR=6e-4 WARMUP=2000 \
ENC_LAYERS=6 DEC_LAYERS=6 AUGMENT=1 AUG_P_NOUN=0.25 WORD_MORPH_WEIGHT=0.15 \
INIT_ENCODER=runs/enc_distill/encoder.pt \
scripts/train_gpu.sh v6_scratch
```

### Step 3: Fine-Tuning on Expanded Data (`v6_ft` Recipe)

To reproduce fine-tuning from a converged checkpoint (`INIT_WEIGHTS`, character-level vocab extension via `lilnormalizer/init_weights.py`):

```bash
GPU=0 STEPS=30000 BATCH=96 LR=2e-4 WARMUP=500 \
AUGMENT=1 AUG_P_NOUN=0.25 WORD_MORPH_WEIGHT=0.10 \
INIT_WEIGHTS=runs/v5/best.pt \
scripts/train_gpu.sh v6_ft --tf-start 0.10 --tf-end-frac 0.40
```

> **VRAM & Hardware Notes (for AI Agents):**
> - On a 24 GB GPU (RTX 3090 / 4090) with `bf16` and `6+6` layers: `BATCH=96` uses ~14–16 GB VRAM and finishes 30k steps in ~70 minutes (~7.1 steps/s); `BATCH=112` fits comfortably as well.
> - `train.py` writes `last.pt` (includes optimizer + `word_morph_head` for `--resume`) and `best.pt` (inference-only weights, zero train-time auxiliary heads).

### Step 4: Full Evaluation

```bash
python3 scripts/eval.py --ckpt runs/v6_ft/best.pt --split val test --device cuda --beam 1
```

### Step 5: Export KV-Cached ONNX & Verify 29/29 Parity

```bash
python3 scripts/export_onnx.py \
    --ckpt runs/v6_ft/best.pt \
    --out-dir exported_onnx \
    --version v6_ft
```

### Step 6: Unit Tests

```bash
pytest tests/
```

### Repository Map (For Humans & AI Agents)

| Path | Responsibility |
|---|---|
| `lilnormalizer/vocab.py` | 564-token char + UTF-8 byte-fallback codec (`encode`, `decode`, `char_span_to_tokens`, `token_span_to_chars`). Zero PyTorch dependency. |
| `lilnormalizer/taxonomy.py` | 28 `SEMIOTIC_CLASSES`, 5 `ATTRS` (`case`, `gender`, `number`, `animacy`, `reading_mode`), BIOES tag encoding/decoding. Zero PyTorch dependency. |
| `lilnormalizer/windowing.py` | Pure-Python sliding window planner (`MAX_LEN=320`, `OVERLAP=64`), overlap deduplication, right-to-left `splice`. Zero PyTorch dependency. |
| `lilnormalizer/model.py` | `ModelConfig`, `TextNormalizer` (`Part1` + `CRF` + `Part2` + `Part3` with KV cache), `WordMorphHead`, `marginal_nll`. |
| `lilnormalizer/infer.py` | PyTorch `Normalizer` (`from_checkpoint`, `from_pretrained`, greedy & beam decoding). |
| `lilnormalizer/onnx_infer.py` | Pure-ONNX `OnnxNormalizer` (`onnxruntime` + `numpy` only, `from_pretrained`, `normalize`, `analyze`). |
| `lilnormalizer/augment.py` | Train-time-only augmentation (`Augmenter`, `check_row` lossless splice invariant). Never touches `val`/`test`. |
| `lilnormalizer/init_weights.py` | Fine-tune loader with character-level vocabulary remapping (`extend` / `reuse` / `rebuild`). |
| `lilnormalizer/data.py` | Dataset reader, `Encoder`, `WordMorph` alignment, batch `collate`. |
| `lilnormalizer/evaluation.py` | Exact match slices, span F1, negative FPR, digit-exact big numbers, Part 2 gold evaluation. |
| `lilnormalizer/cli.py` | `lilnorm` CLI entrypoint. |
| `scripts/pretrain_encoder.py` | Stage-1 char-span MLM + frozen `xlm-roberta-large` masked feature distillation. |
| `scripts/train.py` | Main training/fine-tuning loop (`bf16`, cosine LR, teacher-forcing annealing, `WordMorphHead`, online augmentation). |
| `scripts/export_onnx.py` | Exports 3 unified KV-cached FP32 ONNX graphs + numerical & 29-sentence string parity check. |
| `scripts/data_pipeline/` | Dataset extraction, labeling, splitting, `pymorphy3` table builder (`build_v3_tables.py`), and CMUdict ARPAbet → Ukrainian phonetic DP aligner (`v6_phon.py`). |
| `web/` | Standalone browser WASM frontend (`index.html`, `worker.js`, `normalizer_core.js`, `examples.js`). |

### Key Invariants (Do Not Break)

1. **Splice Invariant:** For every training row, applying `splice(row["original"], [(s["start"], s["end"], s["norm"]) for s in row["spans"]])` MUST equal `row["verbalized"]` character-for-character (`augment.check_row(row)` enforces this).
2. **Zero Inference Overhead for Aux Heads:** `best.pt` MUST NEVER contain `word_morph_head` or Stage-1 distillation projector keys.
3. **Strict Split Hygiene:** `val.jsonl`, `test.jsonl`, and `heldout_words.json` are frozen. Online augmentation only triggers when `row["split"] == "train"`.
4. **ONNX Tensor Contract (`decoder_step.onnx`):**
   - Inputs: `tok_id (N,) int64`, `prefix_vec (N, 256) f32`, `use_prefix (1,) bool`, `pos (1,) int64`, `past_k (6, N, 8, P, 32) f32`, `past_v (6, N, 8, P, 32) f32`, `past_valid (P,) bool`, `cross_k (6, N, 8, W, 32) f32`, `cross_v (6, N, 8, W, 32) f32`, `mem_mask (N, W) bool`.
   - At `pos=0`, pass dummy `P=1` zeros with `past_valid=[False]` and `use_prefix=[True]`, `prefix_vec=prefix[:, 0, :]`.
   - At `pos=1`, pass `past_k=k0, past_v=v0, past_valid=[True]`, `use_prefix=[True]`, `prefix_vec=prefix[:, 1, :]`.
   - At `pos=2`, pass `tok_id=[BOS]*N`, `use_prefix=[False]`, concatenated `k0..k1`.
   - At `pos>=3`, feed predicted tokens autoregressively until `EOS` (`id=2`).

---

## Credits & Acknowledgments

This project stands on the shoulders of many open-source projects, datasets, and tools:

- **Distillation Teacher:** [`FacebookAI/xlm-roberta-large`](https://huggingface.co/FacebookAI/xlm-roberta-large) — used as a frozen teacher for Stage-1 masked contextual feature distillation into Part 1.
- **Base Ukrainian Normalization Corpora & Baseline:**
  - [`skypro1111/uk-text-normalization`](https://huggingface.co/datasets/skypro1111/uk-text-normalization)
  - [`skypro1111/ubertext-2-news-verbalized`](https://huggingface.co/datasets/skypro1111/ubertext-2-news-verbalized)
  - [`skypro1111/gemma-3-270m-uk-verbalizer`](https://huggingface.co/skypro1111/gemma-3-270m-uk-verbalizer) (270M baseline benchmark)
- **Ukrainian Morphology (Train-Time Only):** [`pymorphy3`](https://github.com/no-plagiarism/pymorphy3) + `pymorphy3-dicts-uk` backed by **VESUM** ([`brown-uk/dict_uk`](https://github.com/brown-uk/dict_uk)) — used to generate `disagree_v3.json` and `word_morph_v3.json` (never required at inference).
- **English Phonetic Lexicon:** **CMU Pronouncing Dictionary** ([`cmusphinx/cmudict`](https://github.com/cmusphinx/cmudict)) — ARPAbet phoneme source for the `v6` English-to-Ukrainian phonetic pack and DP aligner (`v6_phon.py`).
- **Unlabeled Ukrainian Text:** Ukrainian Wikipedia & [UberText 2.0](https://lang.org.ua/en/corpora/) — used for Stage-1 Part 1 distillation and clean negative sentences.
- **Frameworks & Runtimes:** [PyTorch](https://pytorch.org/), [ONNX](https://onnx.ai/), [ONNX Runtime](https://onnxruntime.ai/), and [`onnxruntime-web`](https://www.npmjs.com/package/onnxruntime-web) (WASM SIMD browser execution).
- **AI-Assisted Synthetic Data & QA:** Synthetic English G2P generation, edge-case packs, phonetic audits, and 5-round independent QA were built with **Anthropic Claude** (Haiku & Opus) and **Google DeepMind Antigravity** (Gemini).
- **Sibling Ukrainian Speech & Browser-Inference Projects:**
  - Live Normalizer Demo: [normalize.skravchenko.dev](https://normalize.skravchenko.dev/)
  - Ukrainian Stress / Accentor Demo: [stressor.skravchenko.dev](https://stressor.skravchenko.dev/)
  - Ukrainian TTS Demo & Repo: [tts.skravchenko.dev](https://tts.skravchenko.dev/) · [github.com/skypro1111/liltts](https://github.com/skypro1111/liltts) · [huggingface.co/skypro1111/liltts](https://huggingface.co/skypro1111/liltts)

---

## License

Code is released under the [MIT License](LICENSE). Model weights are released under [Apache-2.0](https://huggingface.co/skypro1111/lilnormalizer-uk), and the dataset under [CC-BY-4.0](https://huggingface.co/datasets/skypro1111/lilnormalizer-uk-dataset).
