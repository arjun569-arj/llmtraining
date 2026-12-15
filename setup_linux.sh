#!/usr/bin/env bash
# MedTune Studio - setup + launch on Linux with an NVIDIA GPU, without Docker.
#   bash setup_linux.sh                 local use (http://127.0.0.1:7860)
#   bash setup_linux.sh --host 0.0.0.0  other machines can connect: add users first, put HTTPS in front
set -euo pipefail
cd "$(dirname "$0")"
CUDA_TAG="${CUDA_TAG:-cu126}"          # cu128 for RTX 50-series / Blackwell
PY="${PYTHON:-python3}"

if [ ! -d .venv ]; then
  "$PY" -m venv .venv
  . .venv/bin/activate
  pip install --upgrade pip
  pip install torch --index-url "https://download.pytorch.org/whl/${CUDA_TAG}"
  pip install -r requirements.txt
else
  . .venv/bin/activate
  pip install -q -r requirements.txt
fi

if ! python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
  if ! command -v nvidia-smi >/dev/null; then
    echo "No NVIDIA driver found (nvidia-smi missing). Install the driver, then run this again."; exit 1
  fi
  echo "PyTorch cannot see the GPU. Installing the CUDA build (${CUDA_TAG})..."
  pip uninstall -y torch
  pip install torch --index-url "https://download.pytorch.org/whl/${CUDA_TAG}"
fi
python -c "import torch; print('PyTorch', torch.__version__, '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"

export GRADIO_ANALYTICS_ENABLED=False HF_HUB_DISABLE_TELEMETRY=1 USE_HUB_KERNELS=0
exec python app.py "$@"
