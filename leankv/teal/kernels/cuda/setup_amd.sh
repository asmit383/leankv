#!/usr/bin/env bash
# One-shot setup for the end-to-end runs on an AMD Instinct box (MI300X / MI350X)
# with ROCm 7.2 already installed (hipcc on PATH). Installs ROCm PyTorch + Triton
# from AMD's wheel index into ./venv-style /root/venv and pulls both Mistral-7B
# models (~27 GB). Python 3.12 wheels; change PYTAG for another interpreter.
set -e
VENV=${VENV:-/root/venv}
ROCM_REL=${ROCM_REL:-7.2}
PYTAG=${PYTAG:-cp312}
R=https://repo.radeon.com/rocm/manylinux/rocm-rel-$ROCM_REL

echo "=== 1/3  venv ==="
python3 -m venv "$VENV" 2>/dev/null || { apt-get update -qq; apt-get install -y -qq python3-venv; python3 -m venv "$VENV"; }
. "$VENV/bin/activate"
# Images can pin torch through a global pip config (Runcrate's sets
# install.constraint to torch==2.11.0); every number here was measured on 2.9.1.
export PIP_CONFIG_FILE=/dev/null
pip install -q -U pip wheel

echo "=== 2/3  ROCm PyTorch + deps ==="
pip install -q \
  "$R/torch-2.9.1%2Brocm7.2.0.lw.git7e1940d4-$PYTAG-$PYTAG-linux_x86_64.whl" \
  "$R/triton-3.5.1%2Brocm7.2.0.gita272dfa8-$PYTAG-$PYTAG-linux_x86_64.whl"
pip install -q "transformers==4.44.2" accelerate sentencepiece protobuf ninja datasets pyyaml scipy hf_transfer
python -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0))"

echo "=== 3/3  Mistral-7B-v0.3 base + Instruct ==="
export HF_HUB_ENABLE_HF_TRANSFER=1
for m in mistralai/Mistral-7B-v0.3 mistralai/Mistral-7B-Instruct-v0.3; do
  huggingface-cli download "$m" --exclude "*.pt" "consolidated.safetensors" > /dev/null
done

echo ""
echo "SETUP DONE. Now run:"
echo "  . $VENV/bin/activate && ./run_amd.sh && ./run_amd_e2e.sh"
