#!/usr/bin/env bash
#SBATCH --job-name=toklab_smoke
#SBATCH --partition=normal
#SBATCH --account=sist
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=slurm_logs/%j_%x.out
#SBATCH --error=slurm_logs/%j_%x.err

set -euo pipefail

echo "=== Job Info ==="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_JOB_NODELIST"
echo "Start: $(date)"

CONDA_ENV_DIR="$HOME/.conda/envs/toklab"
export PATH="${CONDA_ENV_DIR}/bin:$PATH"
export PY="python"
echo "Python: $($PY --version)"
echo ""

$PY -c 'import torch; print("torch", torch.__version__, "cuda", torch.cuda.is_available(), "gpu_count", torch.cuda.device_count())'

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJ_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJ_DIR"
export PYTHONPATH="$PROJ_DIR/src:${PYTHONPATH:-}"

export MAX_TRAIN_MB=20
export MAX_EVAL_MB=2
export STEPS=300
export BATCH_SIZE=4
export GRAD_ACCUM=8
export BLOCK_SIZE=512
export N_LAYER=6
export N_HEAD=8
export N_EMBD=512
export RUN_TRAIN=1
export RUN_FANO=0
export TRAIN_DATASET=wikitext103
export EVAL_DATASETS="wikitext103 codesearchnet_python gsm8k"
export REBUILD_TOKENIZERS=1

echo "=== Config ==="
echo "MAX_TRAIN_MB=$MAX_TRAIN_MB MAX_EVAL_MB=$MAX_EVAL_MB STEPS=$STEPS"
echo "BATCH_SIZE=$BATCH_SIZE GRAD_ACCUM=$GRAD_ACCUM BLOCK_SIZE=$BLOCK_SIZE"
echo "N_LAYER=$N_LAYER N_HEAD=$N_HEAD N_EMBD=$N_EMBD"
echo "TRAIN_DATASET=$TRAIN_DATASET EVAL_DATASETS=$EVAL_DATASETS"
echo ""

DATA_DIR="runs/data"
TOK_DIR="runs/tokenizers"
ENC_DIR="runs/encoded"
LM_DIR="runs/lm"
RESULT_DIR="runs/results"
FIG_DIR="runs/figures"

mkdir -p "$RESULT_DIR"

if [ -f "$DATA_DIR/dataset_manifest.json" ]; then
    echo "[1/7] dataset manifest exists, skip data prep"
else
    echo "[1/7] preparing datasets..."
    $PY -m toklab.prepare_data --out-dir "$DATA_DIR" --max-train-mb "$MAX_TRAIN_MB" --max-eval-mb "$MAX_EVAL_MB"
fi

if [ "${REBUILD_TOKENIZERS:-0}" != "1" ] && [ -d "$TOK_DIR/bpe_32000" ] && [ -d "$TOK_DIR/pathpiece_32000" ] && [ -d "$TOK_DIR/byteflow_random" ]; then
    echo "[2/7] tokenizers exist, skip build"
else
    echo "[2/7] building tokenizers..."
    rm -rf "$TOK_DIR"
    bash scripts/build_all_tokenizers.sh
fi

echo "[3/7] computing encoding metrics..."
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
$PY -m toklab.compute_metrics \
  --tokenizer-dirs "${TOKENIZERS[@]}" \
  --data-manifest "$DATA_DIR/dataset_manifest.json" \
  --splits valid test \
  --out-csv "$RESULT_DIR/tokenizer_metrics.csv"

echo "[4/7] encoding and training controlled LMs..."
read -r -a EVAL_DATASET_ARR <<< "$EVAL_DATASETS"
rm -f "$RESULT_DIR"/eval_*.csv "$RESULT_DIR"/throughput_*.csv "$RESULT_DIR"/lm_eval.csv "$RESULT_DIR"/throughput.csv
EVAL_FILES=()
TH_FILES=()
for tok in "$TOK_DIR/bpe_32000" "$TOK_DIR/pathpiece_32000" "$TOK_DIR/unpacking_16000"; do
  name="$(basename "$tok")"
  echo "  --- $name ---"
  $PY -m toklab.encode_dataset --tokenizer-dir "$tok" --data-manifest "$DATA_DIR/dataset_manifest.json" --dataset "$TRAIN_DATASET" --out-dir "$ENC_DIR"
  train_manifest="$ENC_DIR/$name/$TRAIN_DATASET/encoded_manifest.json"
  $PY -m toklab.train_lm \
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
    $PY -m toklab.encode_dataset --tokenizer-dir "$tok" --data-manifest "$DATA_DIR/dataset_manifest.json" --dataset "$dataset" --out-dir "$ENC_DIR"
    eval_manifest="$ENC_DIR/$name/$dataset/encoded_manifest.json"
    $PY -m toklab.evaluate_lm --model-dir "$LM_DIR/$name/model" --encoded-manifest "$eval_manifest" --out-csv "$RESULT_DIR/eval_${name}_${dataset}.csv" --batch-size "$BATCH_SIZE" --block-size "$BLOCK_SIZE"
    EVAL_FILES+=("$RESULT_DIR/eval_${name}_${dataset}.csv")
  done
  $PY -m toklab.measure_throughput --model-dir "$LM_DIR/$name/model" --encoded-manifest "$train_manifest" --out-csv "$RESULT_DIR/throughput_${name}_${TRAIN_DATASET}.csv" --batch-size "$BATCH_SIZE" --block-size "$BLOCK_SIZE" --fp16
  TH_FILES+=("$RESULT_DIR/throughput_${name}_${TRAIN_DATASET}.csv")
done

$PY - <<'PY'
from pathlib import Path
import pandas as pd
res = Path("runs/results")
pd.concat([pd.read_csv(p) for p in res.glob("eval_*.csv")], ignore_index=True).to_csv(res/"lm_eval.csv", index=False)
pd.concat([pd.read_csv(p) for p in res.glob("throughput_*.csv")], ignore_index=True).to_csv(res/"throughput.csv", index=False)
PY

echo "[5/7] skip Fano/MINE (RUN_FANO=0)"

echo "[6/7] making figures and tables..."
$PY -m toklab.plot_results \
  --metrics-csv "$RESULT_DIR/tokenizer_metrics.csv" \
  --eval-csv "$RESULT_DIR/lm_eval.csv" \
  --throughput-csv "$RESULT_DIR/throughput.csv" \
  --fano-csv "$RESULT_DIR/fano_mine.csv" \
  --out-dir "$FIG_DIR"
$PY -m toklab.make_tables --metrics-csv "$RESULT_DIR/tokenizer_metrics.csv" --eval-csv "$RESULT_DIR/lm_eval.csv" --out-dir runs/tables

echo ""
echo "[7/7] done"
echo "End: $(date)"
echo "Figures: $FIG_DIR"
echo "Tables: runs/tables"
