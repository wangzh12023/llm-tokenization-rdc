#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
export PYTHONPATH="${PYTHONPATH:-}:$(pwd)/src"

DATA_DIR="${DATA_DIR:-runs/data}"
TOK_DIR="${TOK_DIR:-runs/tokenizers}"
VOCAB_MAIN="${VOCAB_MAIN:-32000}"
VOCAB_SMALL="${VOCAB_SMALL:-16000}"
MAX_PHRASES="${MAX_PHRASES:-4096}"
MIN_COUNT="${MIN_COUNT:-5}"
SEED="${SEED:-42}"

TRAIN_WIKI="$DATA_DIR/wikitext103/train.txt"
TRAIN_CODE="$DATA_DIR/codesearchnet_python/train.txt"
TRAIN_GSM="$DATA_DIR/gsm8k/train.txt"

mkdir -p "$TOK_DIR"

python -m toklab.tokenizers --method bpe --train-files "$TRAIN_WIKI" --out-dir "$TOK_DIR/bpe_${VOCAB_MAIN}" --vocab-size "$VOCAB_MAIN" --seed "$SEED"
python -m toklab.tokenizers --method pathpiece --train-files "$TRAIN_WIKI" --base-tokenizer "$TOK_DIR/bpe_${VOCAB_MAIN}" --out-dir "$TOK_DIR/pathpiece_${VOCAB_MAIN}" --vocab-size "$VOCAB_MAIN" --seed "$SEED"
python -m toklab.tokenizers --method unpacking --train-files "$TRAIN_WIKI" --out-dir "$TOK_DIR/unpacking_${VOCAB_SMALL}" --vocab-size "$VOCAB_SMALL" --seed "$SEED"

python -m toklab.tokenizers --method adaptbpe --train-files "$TRAIN_CODE" --base-tokenizer "$TOK_DIR/bpe_${VOCAB_MAIN}" --out-dir "$TOK_DIR/adaptbpe_code" --vocab-size "$VOCAB_MAIN" --max-phrases "$MAX_PHRASES" --min-count "$MIN_COUNT" --seed "$SEED"
python -m toklab.tokenizers --method zip2zip --train-files "$TRAIN_CODE" --base-tokenizer "$TOK_DIR/bpe_${VOCAB_MAIN}" --out-dir "$TOK_DIR/zip2zip_code" --max-phrases "$MAX_PHRASES" --min-count "$MIN_COUNT" --seed "$SEED"
python -m toklab.tokenizers --method shorthand --train-files "$TRAIN_GSM" --base-tokenizer "$TOK_DIR/bpe_${VOCAB_MAIN}" --out-dir "$TOK_DIR/shorthand_gsm8k" --max-phrases "$MAX_PHRASES" --min-count "$MIN_COUNT" --seed "$SEED"

for signal in coding_rate entropy frequency random; do
  python -m toklab.tokenizers --method byteflow --train-files "$TRAIN_WIKI" --out-dir "$TOK_DIR/byteflow_${signal}" --signal "$signal" --max-phrases "$MAX_PHRASES" --min-count "$MIN_COUNT" --seed "$SEED"
done

echo "Tokenizers written under $TOK_DIR"
