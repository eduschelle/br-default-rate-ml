#!/usr/bin/env bash
# Finish the WSL PyTorch install. Root cause of earlier failures: pip staged
# multi-GB CUDA wheels in /tmp, which is tmpfs (RAM-backed, ~3.8G) -> ENOSPC.
# Fix: put pip's TMPDIR and cache on the big ext4 disk (/ has ~950G free), and
# keep the torch wheel there too. Idempotent — safe to re-run.
set -u
source ~/venvs/ml-bacen/bin/activate

mkdir -p ~/wheels ~/piptmp ~/.cache/pip
export TMPDIR="$HOME/piptmp"
export PIP_CACHE_DIR="$HOME/.cache/pip"

# Move the big torch wheel off tmpfs (/tmp) onto the roomy disk, once.
if [ -f /tmp/wheels/torch-2.11.0+cu128-cp314-cp314-manylinux_2_28_x86_64.whl ]; then
  mv -f /tmp/wheels/torch-2.11.0+cu128-cp314-cp314-manylinux_2_28_x86_64.whl ~/wheels/
fi
WHL="$HOME/wheels/torch-2.11.0+cu128-cp314-cp314-manylinux_2_28_x86_64.whl"
IDX=https://download.pytorch.org/whl/cu128

echo "=== free space check ==="
df -h "$HOME" "$TMPDIR"

ok=0
for i in $(seq 1 6); do
  echo "=== torch attempt $i ==="
  if pip install --timeout 180 --retries 15 --index-url "$IDX" "$WHL"; then
    ok=1; break
  fi
  echo "attempt $i failed, retrying in 3s"
  sleep 3
done
echo "torch_install_ok=$ok"
if [ "$ok" != "1" ]; then echo "TORCH INSTALL FAILED"; exit 1; fi

echo "=== project deps ==="
pip install --timeout 180 --retries 15 \
  numpy==2.5.4 pandas==3.0.6 duckdb==1.5.6 pyarrow==22.0.0 requests==2.32.5 \
  scikit-learn==1.9.1 xgboost==3.4.1 statsmodels==0.14.6 shap==0.53.0 matplotlib==3.10.8

echo "=== INSTALLED ==="
pip list | grep -iE "torch|triton|numpy|pandas|duckdb|xgboost|scikit|shap|matplotlib|statsmodels|pyarrow"
