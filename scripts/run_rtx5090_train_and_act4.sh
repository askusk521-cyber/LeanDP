#!/usr/bin/env bash
set -euo pipefail

PY_BIN="/group/software/deepmd-kit-3.1.1/bin/python"
export CUDA_HOME="/group/software/cuda-12.9.1"
export PATH="/group/software/cuda-12.9.1/bin:${PATH}"
export LD_LIBRARY_PATH="/group/software/cuda-12.9.1/lib64:${LD_LIBRARY_PATH:-}"
export XLA_FLAGS="--xla_gpu_cuda_data_dir=/group/software/cuda-12.9.1"
export JAX_PLATFORMS=cpu
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export TF_FORCE_GPU_ALLOW_GROWTH=true
export PYTHONPATH="src:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1

if [[ ! -f datasets/frozen/water_spc_se_e2_a.dp ]]; then
  echo "=== [1/2] Training & Freezing 4 Calibrated [25, 50, 100] .dp Models on RTX 5090 ==="
  "${PY_BIN}" -m leandp.train_frozen_gpu --frozen-dir datasets/frozen
else
  echo "=== [1/2] Using committed frozen .dp models in datasets/frozen/ ==="
fi

echo "=== [2/2] Running Act IV Multi-Backend Parity, Throughput & 10,000-Step NVE ==="
"${PY_BIN}" -m leandp.gpu_multibackend \
  --frozen-dir datasets/frozen \
  --manifests-dir manifests \
  --steps 10000
