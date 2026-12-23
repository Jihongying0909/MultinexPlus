#!/usr/bin/env bash
# ==============================================================================
# One-Click Offline-Ready GPU Server Pipeline (Linux / AutoDL)
# Dataset (LOL-v1), VGG19 Perceptual Loss weights, and LPIPS AlexNet weights
# are ALL bundled locally inside this folder — zero runtime downloads needed!
# ==============================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
export TORCH_HOME="$SCRIPT_DIR/.torch_cache"
export PYTHONPATH="$SCRIPT_DIR:${PYTHONPATH:-}"

STAGE=${1:-"help"}

case "$STAGE" in
  env)
    echo "[Step 1] Installing lightweight Python dependencies (if missing) & verifying offline bundle..."
    pip install einops natsort addict lpips pytorch_msssim thop piq scikit-image opencv-python pyyaml tqdm scipy lmdb tensorboard yapf requests h5py future
    BASICSR_EXT=0 pip install -e . --no-build-isolation --no-deps
    python verify_local.py
    python smoke_test_plus.py
    ;;

  eval_official)
    echo "[Step 2] Evaluating Official Pretrained Checkpoints on LOL-v1 (100% Offline)..."
    python Enhancement/test.py --opt Options/Multinex_LOL-v1.yaml --weights pretrained_weights/Multinex_LOL-v1.pth --dataset LOL-v1
    python Enhancement/test.py --opt Options/Multinex-Nano_LOL-v1.yaml --weights pretrained_weights/Multinex-Nano_LOL-v1.pth --dataset LOL-v1
    ;;

  train_baseline)
    echo "[Step 3] Training Official Baseline Multinex from scratch on LOL-v1..."
    CUDA_VISIBLE_DEVICES=0 python -m basicsr.train --opt Options/Multinex_LOL-v1.yaml
    ;;

  train_plus)
    echo "[Step 4] Training Improved MultinexPlus (<=45K params) on LOL-v1..."
    CUDA_VISIBLE_DEVICES=0 python -m basicsr.train --opt Options/MultinexPlus_LOL-v1.yaml
    ;;

  train_plus_lolv2)
    echo "[Step 4b] Training Improved MultinexPlus (<=45K params) on LOL-v2-real..."
    CUDA_VISIBLE_DEVICES=0 python -m basicsr.train --opt Options/MultinexPlus_LOL-v2-real.yaml
    ;;

  *)
    echo "Usage: bash run_server_experiments.sh [env | eval_official | train_baseline | train_plus | train_plus_lolv2]"
    echo ""
    echo "Recommended order on GPU server:"
    echo "  1. bash run_server_experiments.sh env             # Install Python libs & verify offline weights"
    echo "  2. bash run_server_experiments.sh eval_official   # Reproduce official Table 1 metrics"
    echo "  3. bash run_server_experiments.sh train_baseline  # Train from-scratch baseline on LOL-v1"
    echo "  4. bash run_server_experiments.sh train_plus      # Train improved MultinexPlus on LOL-v1"
    ;;
esac
