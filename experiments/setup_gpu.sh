#!/usr/bin/env bash
# Intended for a rented NVIDIA machine. Not executed/validated on this CPU host.
set -euo pipefail

GLUCOENV_REPO_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
GLUCOENV_GPU_VENV=${GLUCOENV_GPU_VENV:-/workspace/.venvs/glucoenv-cuda}
GLUCOENV_CACHE_ROOT=${GLUCOENV_CACHE_ROOT:-/workspace/.cache}
GLUCOENV_GPU_VENV=$(readlink -m -- "$GLUCOENV_GPU_VENV")
if [ "$GLUCOENV_GPU_VENV" = "$(readlink -m /workspace/.venvs/glucoenv)" ]; then
  echo 'Choose a separate GPU virtual environment; the CPU development environment must be preserved.' >&2
  exit 1
fi
export UV_CACHE_DIR="$GLUCOENV_CACHE_ROOT/uv"
export UV_PYTHON_INSTALL_DIR=/workspace/.local/share/uv/python
export UV_PYTHON_BIN_DIR=/workspace/.local/bin
export PIP_CACHE_DIR="$GLUCOENV_CACHE_ROOT/pip"
export XDG_CACHE_HOME="$GLUCOENV_CACHE_ROOT"
export MPLCONFIGDIR="$GLUCOENV_CACHE_ROOT/matplotlib"
export TORCHINDUCTOR_CACHE_DIR="$GLUCOENV_CACHE_ROOT/torchinductor"
export TRITON_CACHE_DIR="$GLUCOENV_CACHE_ROOT/triton"
export MPLBACKEND=Agg
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
mkdir -p "$UV_PYTHON_BIN_DIR" "$PIP_CACHE_DIR" "$MPLCONFIGDIR" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"
export PATH="$UV_PYTHON_BIN_DIR:$PATH"

if [ ! -x "$GLUCOENV_GPU_VENV/bin/python" ]; then
  if command -v uv >/dev/null 2>&1; then
    uv python install 3.10.12
    uv venv --python 3.10.12 "$GLUCOENV_GPU_VENV"
    uv pip install --python "$GLUCOENV_GPU_VENV/bin/python" 'pip==25.3'
  elif command -v python3.10 >/dev/null 2>&1; then
    python3.10 -m venv "$GLUCOENV_GPU_VENV"
  else
    echo 'Provide uv or Python 3.10 first. This script does not install system packages or NVIDIA drivers.' >&2
    exit 1
  fi
fi
GLUCOENV_GPU_PYTHON="$GLUCOENV_GPU_VENV/bin/python"
"$GLUCOENV_GPU_PYTHON" -c 'import sys; assert sys.version_info[:2] == (3, 10), sys.version'
"$GLUCOENV_GPU_PYTHON" -m ensurepip --upgrade
"$GLUCOENV_GPU_PYTHON" -m pip install 'pip==25.3' 'setuptools==75.8.2' 'wheel==0.45.1' 'flit_core==3.12.0'

# Official verified CUDA 11.8 wheels, compatible with the declared 2.2.0 pins.
# Keep inherited proxy/CA settings and TLS verification; never add trusted-host.
"$GLUCOENV_GPU_PYTHON" -m pip install --index-url https://download.pytorch.org/whl/cu118 \
  'torch==2.2.0+cu118' 'torchaudio==2.2.0+cu118' 'torchvision==0.17.0+cu118'
"$GLUCOENV_GPU_PYTHON" -m pip install \
  'PyYAML==6.0.1' 'pandas==2.2.1' 'numpy==1.26.3' 'matplotlib==3.8.3' \
  'torchdiffeq==0.2.3' 'scipy==1.15.3' 'pytest==8.3.5' \
  'torchcubicspline @ git+https://github.com/patrick-kidger/torchcubicspline.git@d16c6bf5b63d03dbf2977c70e19a320653b5e4a8'
cd -- "$GLUCOENV_REPO_ROOT"
# All manifest dependencies, including the pinned Git commit, are installed
# above. Avoid redundant resolution and retain the chosen CUDA wheel builds.
"$GLUCOENV_GPU_PYTHON" -m pip install --no-deps --no-build-isolation -e .
"$GLUCOENV_GPU_PYTHON" -m pip check
"$GLUCOENV_GPU_PYTHON" - <<'PY'
import json
import torch
import torchvision
import torchaudio
if not torch.cuda.is_available():
    raise SystemExit('CUDA is unavailable. Check the rented GPU/driver; no driver change was attempted.')
value = torch.ones(16, device='cuda')
torch.cuda.synchronize()
assert value.sum().item() == 16
print(json.dumps({'cuda_preflight': 'passed', 'torch': torch.__version__,
                  'torchvision': torchvision.__version__, 'torchaudio': torchaudio.__version__,
                  'cuda_runtime': torch.version.cuda, 'gpu': torch.cuda.get_device_name(0)}))
PY
{
  printf 'source %q\n' "$GLUCOENV_GPU_VENV/bin/activate"
  for GLUCOENV_EXPORT_NAME in UV_CACHE_DIR UV_PYTHON_INSTALL_DIR UV_PYTHON_BIN_DIR PIP_CACHE_DIR XDG_CACHE_HOME MPLCONFIGDIR TORCHINDUCTOR_CACHE_DIR TRITON_CACHE_DIR MPLBACKEND OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS; do
    printf 'export %s=%q\n' "$GLUCOENV_EXPORT_NAME" "${!GLUCOENV_EXPORT_NAME}"
  done
} > "$GLUCOENV_GPU_VENV/activate_glucoenv.sh"
printf 'Activate and retain writable caches: source %q\n' "$GLUCOENV_GPU_VENV/activate_glucoenv.sh"
printf 'Next: python -m pytest tests/test_cuda.py\nThen: GLUCOENV_TEST_COMPILE=1 python -m pytest tests/test_cuda.py\n'
