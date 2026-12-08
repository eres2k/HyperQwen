#!/bin/bash
# Apply qwen4-5090/patches/*.patch to the vllm package in venv-qwen4 (stops at the first that fails;
# one already applied fails by name, so this runs once per install).
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PKG=$("$REPO/venv-qwen4/bin/python" -c 'import importlib.util as u; print(u.find_spec("vllm").submodule_search_locations[0])')
cd "$PKG"
for p in "$REPO"/qwen4-5090/patches/*.patch; do
  echo "== $(basename "$p")"
  patch -p1 --forward --fuzz 0 --no-backup-if-mismatch < "$p"
done
