#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
export PYTHONPATH="${PYTHONPATH:-}:$(pwd)/src"

MAX_TRAIN_MB="${MAX_TRAIN_MB:-50}"
MAX_EVAL_MB="${MAX_EVAL_MB:-5}"
STEPS="${STEPS:-1000}"
BATCH_SIZE="${BATCH_SIZE:-4}"
GRAD_ACCUM="${GRAD_ACCUM:-8}"
BLOCK_SIZE="${BLOCK_SIZE:-512}"
N_LAYER="${N_LAYER:-8}"
N_HEAD="${N_HEAD:-8}"
N_EMBD="${N_EMBD:-512}"
RUN_TRAIN="${RUN_TRAIN:-1}"
RUN_FANO="${RUN_FANO:-0}"
TRAIN_DATASET="${TRAIN_DATASET:-wikitext103}"
EVAL_DATASETS="${EVAL_DATASETS:-wikitext103 codesearchnet_python gsm8k}"
REBUILD_TOKENIZERS="${REBUILD_TOKENIZERS:-1}"

DATA_DIR="runs/data"
TOK_DIR="runs/tokenizers"
ENC_DIR="runs/encoded"
LM_DIR="runs/lm"
RESULT_DIR="runs/results"
FIG_DIR="runs/figures"

mkdir -p "$RESULT_DIR"

echo "[1/7] prepare datasets"
python -m toklab.prepare_data --out-dir "$DATA_DIR" --max-train-mb "$MAX_TRAIN_MB" --max-eval-mb "$MAX_EVAL_MB"

echo "[2/7] build tokenizers"
if [ "$REBUILD_TOKENIZERS" = "1" ]; then
  rm -rf "$TOK_DIR"
fi
bash scripts/build_all_tokenizers.sh

TOKENIZERS=(
  "$TOK_DIR/bpe_32000"
  "$TOK_DIR/pathpiece_32000"
  "$TOK_DIR/unpacking_16000"
  "$TOK_DIR/adaptbpe_code"
  "$TOK_DIR/zip2zip_code"
  "$TOK_DIR/shorthand_gsm8k"
  "$TOK_DIR/byteflow_coding_rate"
  "$TOK_DIR/byteflow_entropy"
  "$TOK_DIR/byteflow_frequency"
  "$TOK_DIR/byteflow_random"
)

echo "[3/7] compute encoding metrics"
python -m toklab.compute_metrics \
  --tokenizer-dirs "${TOKENIZERS[@]}" \
  --data-manifest "$DATA_DIR/dataset_manifest.json" \
  --splits valid test \
  --out-csv "$RESULT_DIR/tokenizer_metrics.csv"

if [ "$RUN_TRAIN" = "1" ]; then
  echo "[4/7] encode and train controlled LMs"
  read -r -a EVAL_DATASET_ARR <<< "$EVAL_DATASETS"
  rm -f "$RESULT_DIR"/eval_*.csv "$RESULT_DIR"/throughput_*.csv "$RESULT_DIR"/lm_eval.csv "$RESULT_DIR"/throughput.csv
  EVAL_FILES=()
  TH_FILES=()
  for tok in "$TOK_DIR/bpe_32000" "$TOK_DIR/pathpiece_32000" "$TOK_DIR/unpacking_16000"; do
    name="$(basename "$tok")"
    python -m toklab.encode_dataset --tokenizer-dir "$tok" --data-manifest "$DATA_DIR/dataset_manifest.json" --dataset "$TRAIN_DATASET" --out-dir "$ENC_DIR"
    train_manifest="$ENC_DIR/$name/$TRAIN_DATASET/encoded_manifest.json"
    python -m toklab.train_lm \
      --encoded-manifest "$train_manifest" \
      --out-dir "$LM_DIR/$name" \
      --tokenizer-name "$name" \
      --max-steps "$STEPS" \
      --batch-size "$BATCH_SIZE" \
      --grad-accum "$GRAD_ACCUM" \
      --block-size "$BLOCK_SIZE" \
      --n-layer "$N_LAYER" --n-head "$N_HEAD" --n-embd "$N_EMBD" \
      --fp16
    for dataset in "${EVAL_DATASET_ARR[@]}"; do
      python -m toklab.encode_dataset --tokenizer-dir "$tok" --data-manifest "$DATA_DIR/dataset_manifest.json" --dataset "$dataset" --out-dir "$ENC_DIR"
      eval_manifest="$ENC_DIR/$name/$dataset/encoded_manifest.json"
      python -m toklab.evaluate_lm --model-dir "$LM_DIR/$name/model" --encoded-manifest "$eval_manifest" --out-csv "$RESULT_DIR/eval_${name}_${dataset}.csv" --batch-size "$BATCH_SIZE" --block-size "$BLOCK_SIZE"
      EVAL_FILES+=("$RESULT_DIR/eval_${name}_${dataset}.csv")
    done
    python -m toklab.measure_throughput --model-dir "$LM_DIR/$name/model" --encoded-manifest "$train_manifest" --out-csv "$RESULT_DIR/throughput_${name}_${TRAIN_DATASET}.csv" --batch-size "$BATCH_SIZE" --block-size "$BLOCK_SIZE" --fp16
    TH_FILES+=("$RESULT_DIR/throughput_${name}_${TRAIN_DATASET}.csv")
  done
  python - <<'PY'
from pathlib import Path
import pandas as pd
res = Path("runs/results")
pd.concat([pd.read_csv(p) for p in res.glob("eval_*.csv")], ignore_index=True).to_csv(res/"lm_eval.csv", index=False)
pd.concat([pd.read_csv(p) for p in res.glob("throughput_*.csv")], ignore_index=True).to_csv(res/"throughput.csv", index=False)
PY
else
  echo "[4/7] skip LM training (RUN_TRAIN=0)"
fi

if [ "$RUN_FANO" = "1" ]; then
  echo "[5/7] run Fano/MINE diagnostic"
  python -m toklab.fano_mine \
    --tokenizer-dirs "$TOK_DIR/bpe_32000" "$TOK_DIR/pathpiece_32000" "$TOK_DIR/unpacking_16000" "$TOK_DIR/byteflow_coding_rate" \
    --data-manifest "$DATA_DIR/dataset_manifest.json" \
    --samples "${FANO_SAMPLES:-3000}" \
    --mine-steps "${MINE_STEPS:-800}" \
    --classifier-steps "${CLASSIFIER_STEPS:-500}" \
    --out-csv "$RESULT_DIR/fano_mine.csv"
else
  echo "[5/7] skip Fano/MINE (RUN_FANO=0)"
fi

echo "[6/7] make figures and tables"
python -m toklab.plot_results \
  --metrics-csv "$RESULT_DIR/tokenizer_metrics.csv" \
  --eval-csv "$RESULT_DIR/lm_eval.csv" \
  --throughput-csv "$RESULT_DIR/throughput.csv" \
  --fano-csv "$RESULT_DIR/fano_mine.csv" \
  --out-dir "$FIG_DIR"
python -m toklab.make_tables --metrics-csv "$RESULT_DIR/tokenizer_metrics.csv" --eval-csv "$RESULT_DIR/lm_eval.csv" --out-dir runs/tables

echo "[7/7] done"
echo "Figures: $FIG_DIR"
echo "Tables: runs/tables"
