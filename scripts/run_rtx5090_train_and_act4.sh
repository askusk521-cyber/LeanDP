#!/usr/bin/env bash
set -euo pipefail

PY_BIN="/group/software/deepmd-kit-3.1.1/bin/python"
export PYTHONPATH="src:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

echo "=== [1/2] Training & Freezing 4 Calibrated [25, 50, 100] .dp Models on RTX 5090 ==="
"${PY_BIN}" -m leandp.train_frozen_gpu --frozen-dir datasets/frozen

echo "=== [2/2] Running Act IV Multi-Backend Parity, Throughput & 10,000-Step NVE ==="
"${PY_BIN}" -m leandp.gpu_multibackend \
  --frozen-dir datasets/frozen \
  --manifests-dir manifests \
  --steps 10000
