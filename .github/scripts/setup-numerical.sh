#!/usr/bin/env bash
# Reusable by hosted CPU CI and explicitly requested, pre-existing CUDA runners.
set -euo pipefail

torch_build=${1:-cpu}
case "$torch_build" in
  cpu) torch_index=https://download.pytorch.org/whl/cpu ;;
  cu118) torch_index=https://download.pytorch.org/whl/cu118 ;;
  *) echo "Expected cpu or cu118" >&2; exit 2 ;;
esac

ci_env_root=${GLUCOENV_CI_ENV_ROOT:-${RUNNER_TEMP:-/tmp}/glucoenv-ci}
python -c 'import sys; assert sys.version_info[:3] == (3, 10, 12), sys.version'
mkdir -p "$ci_env_root"
python -m venv "$ci_env_root/main"
python -m venv "$ci_env_root/reference"
main_python="$ci_env_root/main/bin/python"
reference_python="$ci_env_root/reference/bin/python"
for interpreter in "$main_python" "$reference_python"; do
  "$interpreter" -m pip install pip==25.1.1 setuptools==75.8.2 wheel==0.45.1
done

# The CPU packages avoid an accidental multi-GB CUDA install on hosted runners.
# The CUDA path is invoked only by the manual, labelled self-hosted workflow.
"$main_python" -m pip install --index-url "$torch_index" \
  "torch==2.2.0+$torch_build" "torchvision==0.17.0+$torch_build" "torchaudio==2.2.0+$torch_build"
"$main_python" -m pip install --no-build-isolation -r .github/requirements-runtime.lock
"$main_python" -m pip install --no-deps --no-build-isolation -e .
"$reference_python" -m pip install --no-build-isolation -r benchmarks/requirements-reference.lock
"$main_python" -m pip check
"$reference_python" -m pip check

if [[ -n ${GITHUB_OUTPUT:-} ]]; then
  printf 'main-python=%s\nreference-python=%s\n' "$main_python" "$reference_python" >> "$GITHUB_OUTPUT"
fi
printf 'Main interpreter: %s\nReference interpreter: %s\n' "$main_python" "$reference_python"
