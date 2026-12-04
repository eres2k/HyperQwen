#!/bin/bash
# Build venv-qwen4: vLLM with Qwen4 support (PR vllm-project/vllm#71659, not in a release yet).
#
# Source: the vLLM wheel inside the official image vllm/vllm-openai:qwen4 (one 252 MB layer,
# digest-checked), so nothing is compiled here. Its Python (3.14) and torch (2.14.0) match this
# repo's. Then qwen4/patches/*.patch. venv/ (the 0.34 series) is not touched.
#
#   bash qwen4/install.sh [WORKDIR]      WORKDIR [/mnt/ai/hq-port/qwen4] keeps the layer and the wheel
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK=${1:-/mnt/ai/hq-port/qwen4}
LAYER=sha256:bd5b5a3d2a3a73eb250041f821be1e681afbba9f113bd66dec26af723556d825
WHL=$WORK/vllm-0.1.dev26393+gf247de72b-cp38-abi3-linux_x86_64.whl
PY=$REPO/venv-qwen4/bin/python
[ -f "$WHL" ] || { echo "no $WHL: fetch layer $LAYER of vllm/vllm-openai:qwen4-x86_64-cu132 and pack its dist-packages/vllm* with 'python -m wheel pack' (scripts in $WORK/scripts)" >&2; exit 1; }
[ -x "$PY" ] || /usr/bin/python3.14 -m venv "$REPO/venv-qwen4"
"$PY" -m pip install "$WHL"
# FlashInfer's JIT links -lcudart; the pip CUDA 13 ships only the versioned file.
mkdir -p "$REPO/venv-qwen4/lib/cuda-link"
ln -sfn "$(echo "$REPO"/venv-qwen4/lib/python3*/site-packages/nvidia/cu13)/lib/libcudart.so.13" "$REPO/venv-qwen4/lib/cuda-link/libcudart.so"
bash "$REPO/qwen4/apply.sh"
