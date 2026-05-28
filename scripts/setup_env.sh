#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

ENV_NAME="${ENV_NAME:-toklab}"
CONDA_BASE="${CONDA_BASE:-/data/software/anaconda3}"
CONDA_ENV_DIR="${HOME}/.conda/envs/${ENV_NAME}"

if [ -d "$CONDA_ENV_DIR" ]; then
    echo "Conda env '${ENV_NAME}' already exists, reusing"
else
    echo "Creating conda env '${ENV_NAME}' with Python 3.10"
    conda create -n "$ENV_NAME" python=3.10 -y
fi

PY="${CONDA_ENV_DIR}/bin/python"
PIP="${CONDA_ENV_DIR}/bin/pip"

echo "Using Python: $($PY --version)"

$PIP install --upgrade pip wheel setuptools

echo "Installing PyTorch..."
$PIP install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

echo "Installing requirements..."
$PIP install -r requirements.txt

echo "Installing toklab in editable mode..."
$PIP install -e .

echo ""
echo "Checking installation..."
$PY - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
PY

echo ""
echo "Environment '${ENV_NAME}' is ready."
