#!/usr/bin/env bash
# GPU training launcher for lilnormalizer-uk.
#
# Run from the repository root after downloading the dataset (`python3 scripts/download_data.py`):
#   GPU=0 DEC_LAYERS=6 INIT_ENCODER=runs/enc_distill/encoder.pt scripts/train_gpu.sh v6
#
# Fine-tuning from an existing checkpoint (e.g., reproducing v6_ft from v5):
#   GPU=0 BATCH=96 STEPS=30000 LR=2e-4 WARMUP=500 WORD_MORPH_WEIGHT=0.10 \
#     INIT_WEIGHTS=runs/v5/best.pt scripts/train_gpu.sh v6_ft --tf-start 0.10 --tf-end-frac 0.40
#
# Environment variables:
#   GPU (0), STEPS (80000), BATCH (112; 96 on 24 GB GPU with 6+6 layers), PREFETCH (6),
#   LR (6e-4), WARMUP (2000), ENC_LAYERS (6), DEC_LAYERS (6), AUGMENT (1),
#   AUG_P_NOUN (0.25), WORD_MORPH_WEIGHT (0.15), PY (python3), DATA (data/normalizer),
#   INIT_ENCODER (optional Stage-1 encoder.pt), INIT_WEIGHTS (optional full checkpoint),
#   INIT_VOCAB (extend|reuse|rebuild, default extend), SKIP_HASH_CHECK (0), FORCE (0).
#
# Automatically resumes when runs/RUN/last.pt exists.
set -euo pipefail
cd "$(dirname "$0")/.."
REPO=$PWD
RUN=${1:?usage: scripts/train_gpu.sh RUN [extra train.py args]}
shift

GPU=${GPU:-0}
STEPS=${STEPS:-80000}
BATCH=${BATCH:-96}
PREFETCH=${PREFETCH:-6}
LR=${LR:-6e-4}
WARMUP=${WARMUP:-2000}
ENC_LAYERS=${ENC_LAYERS:-6}
DEC_LAYERS=${DEC_LAYERS:-6}
AUG_P_NOUN=${AUG_P_NOUN:-0.25}
AUGMENT=${AUGMENT:-1}
WORD_MORPH_WEIGHT=${WORD_MORPH_WEIGHT:-0.15}
PY=${PY:-python3}
DATA=${DATA:-data/normalizer}
OUT=runs/$RUN
mkdir -p "$OUT"

if [ "${SKIP_HASH_CHECK:-0}" != "1" ]; then
    check() {
        local f=$1 want=$2 got
        [ -f "$f" ] || { echo "ERROR: missing $f (run scripts/download_data.py first)" >&2; exit 1; }
        got=$(sha256sum "$f" | cut -c1-16)
        [ "$got" = "$want" ] || { echo "ERROR: $f sha256 $got != $want (set SKIP_HASH_CHECK=1 to override)" >&2; exit 1; }
    }
    check "$DATA/train.jsonl" 7f02f39bb189e8d4
    check "$DATA/val.jsonl" 1b8e477f67b0f4a6
    check "$DATA/test.jsonl" e7863a963ff01d9a
    check "$DATA/gold_spans.jsonl" bc787055e738750c
    [ -f "$DATA/heldout_words.json" ] || { echo "ERROR: missing $DATA/heldout_words.json" >&2; exit 1; }
fi

V3=()
if [ "$AUGMENT" = "1" ]; then
    [ "${SKIP_HASH_CHECK:-0}" = "1" ] || check "$DATA/disagree_v3.json" b91a0745926f4182
    V3+=(--augment --disagree-file "$DATA/disagree_v3.json" --aug-p-noun "$AUG_P_NOUN")
fi
if [ "$WORD_MORPH_WEIGHT" != "0" ]; then
    [ "${SKIP_HASH_CHECK:-0}" = "1" ] || check "$DATA/word_morph_v3.json" 59d9030762beb192
    V3+=(--word-morph-weight "$WORD_MORPH_WEIGHT" --word-morph-file "$DATA/word_morph_v3.json")
fi

# Verify GPU is idle unless FORCE=1
if command -v nvidia-smi >/dev/null 2>&1 && [ "${FORCE:-0}" != "1" ]; then
    apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i "$GPU" || true)
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU" || echo 0)
    busy=$(printf '%s\n' "$apps" | grep -c . || true)
    if [ "$busy" != "0" ] || [ "${used// /}" -gt 1024 ]; then
        echo "ERROR: GPU $GPU busy: $busy process(es), ${used} MiB used (set FORCE=1 to override)" >&2
        exit 1
    fi
fi

EXTRA=()
if [ -f "$OUT/last.pt" ]; then
    echo "Resuming $OUT from last.pt"
    EXTRA+=(--resume)
elif [ -n "${INIT_WEIGHTS:-}" ]; then
    [ -z "${INIT_ENCODER:-}" ] || { echo "ERROR: INIT_WEIGHTS and INIT_ENCODER are exclusive" >&2; exit 1; }
    [ -f "$INIT_WEIGHTS" ] || { echo "ERROR: missing $INIT_WEIGHTS" >&2; exit 1; }
    EXTRA+=(--init-weights "$INIT_WEIGHTS" --init-vocab "${INIT_VOCAB:-extend}")
elif [ -n "${INIT_ENCODER:-}" ]; then
    EXTRA+=(--init-encoder "$INIT_ENCODER" --enc-layers "$ENC_LAYERS" --dec-layers "$DEC_LAYERS")
else
    EXTRA+=(--enc-layers "$ENC_LAYERS" --dec-layers "$DEC_LAYERS")
fi

echo "run=$RUN GPU=$GPU steps=$STEPS batch=$BATCH lr=$LR layers=${ENC_LAYERS}+${DEC_LAYERS} init=${INIT_WEIGHTS:-${INIT_ENCODER:-none}} augment=$AUGMENT (p_noun=$AUG_P_NOUN) word_morph=$WORD_MORPH_WEIGHT" | tee -a "$OUT/launch.log"
export CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=4
"$PY" -u "$REPO/scripts/train.py" \
    --train-file "$DATA/train.jsonl" \
    --val-file "$DATA/val.jsonl" \
    --vocab-file "$DATA/train.jsonl" \
    --heldout "$DATA/heldout_words.json" \
    --out "$OUT" --device cuda --bf16 --prefetch "$PREFETCH" \
    --steps "$STEPS" --batch-size "$BATCH" --lr "$LR" --warmup "$WARMUP" \
    --tf-start 0.3 --tf-end-frac 0.6 \
    --eval-every 5000 --eval-rows 2000 --save-every 2000 --log-every 100 \
    "${EXTRA[@]}" "${V3[@]}" "$@" 2>&1 | tee -a "$OUT/train.log"
