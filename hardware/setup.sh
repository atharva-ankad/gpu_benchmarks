#!/usr/bin/env bash
# Run from a private extraction on Linux or Ubuntu-24.04 in WSL2.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $(uname -sm) != "Linux x86_64" || $PWD == /mnt/* ]]; then
    echo "Use the x86-64 Linux filesystem under your home directory." >&2
    exit 1
fi
if [[ ${1:-} == --existing ]]; then
    py=${2:?Supply the Python executable of the pinned environment}
elif [[ $# == 0 ]]; then
    command -v python3.12 >/dev/null || { echo "Install Python 3.12 and python3.12-venv first."; exit 1; }
    if [[ ! -e .bench-env ]]; then
        python3.12 -m venv .bench-env
    fi
    py=.bench-env/bin/python
    "$py" -m pip --isolated install --no-cache-dir --disable-pip-version-check --only-binary=:all: \
        --no-deps --require-hashes --index-url https://pypi.org/simple -r hardware/wheels.txt
else
    echo "Usage: bash hardware/setup.sh [--existing /path/to/python]" >&2
    exit 1
fi
"$py" -m pip --isolated check
"$py" -B - <<'PY'
from hardware.run import configure
from hardware.protocol import verified_inputs
configure()
print("Verified inputs", verified_inputs())
import torch
if not torch.cuda.is_available():
    raise SystemExit("CUDA unavailable. See hardware/README.md for WSL checks.")
print(torch.__version__, torch.cuda.get_device_name(), "CUDA free/total bytes", torch.cuda.mem_get_info())
PY
printf 'Ready. Run %s -B -m hardware.run\n' "$py"
