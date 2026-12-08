#!/bin/bash
# Build venv-qwen4: vLLM with Qwen4 support (PR vllm-project/vllm#71659, not in a release yet), then qwen4-5090/patches/*.patch.
#
# The wheel comes out of the official image vllm/vllm-openai:qwen4 (fetch_wheel.py), so nothing is compiled here. Its
# Python (3.14) and torch (2.14.0) match this repo's. venv/ (the 0.34 series) is not touched.
#
#   bash qwen4-5090/install.sh [WORKDIR]      WORKDIR [qwen4-5090/.build] keeps the downloaded layer and the wheel
#   PYTHON=/path/to/python3.14           interpreter for the new venv [python3.14]
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK=${1:-$REPO/qwen4-5090/.build}
V=$REPO/venv-qwen4
PYTHON=${PYTHON:-python3.14}
[ -d "$V" ] && { echo "$V exists: delete it first. The patches apply once per install." >&2; exit 1; }
command -v "$PYTHON" >/dev/null || { echo "no $PYTHON. With uv: uv python install 3.14 && PYTHON=\$(uv python find 3.14) bash qwen4-5090/install.sh" >&2; exit 1; }
command -v patch >/dev/null || { echo "no patch command (apt install patch)" >&2; exit 1; }
"$PYTHON" -m venv "$V"
"$V/bin/python" -m pip install -q wheel
WHL=$("$V/bin/python" "$REPO/qwen4-5090/fetch_wheel.py" "$WORK")
"$V/bin/python" -m pip install "$WHL"
# FlashInfer's JIT links -lcudart; the pip CUDA 13 ships only the versioned file.
mkdir -p "$V/lib/cuda-link"
ln -sfn "$(echo "$V"/lib/python3*/site-packages/nvidia/cu13)/lib/libcudart.so.13" "$V/lib/cuda-link/libcudart.so"
bash "$REPO/qwen4-5090/apply.sh"
echo "done. For SPEC=dflash2 run qwen4-5090/precompile_topk.sh next (once, about 14 minutes, CPU only)."
