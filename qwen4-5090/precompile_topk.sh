#!/bin/bash
# Build FlashInfer's topk and sampling modules for venv-qwen4. DFlash2 needs both; topk takes ~12 minutes with one job
# (cub_topk.cu alone 8.5), longer than a supervisor may wait for a start. CPU only, one job, memory cap (CAP, 10G): safe beside
# the live engine. Run it after install.sh and whenever venv-qwen4 moves (the cache in venv-qwen4/.cache is path-bound).
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; V=$REPO/venv-qwen4
export XDG_RUNTIME_DIR=${XDG_RUNTIME_DIR:-/run/user/$(id -u)}
export DBUS_SESSION_BUS_ADDRESS=${DBUS_SESSION_BUS_ADDRESS:-unix:path=$XDG_RUNTIME_DIR/bus}
CUDA_HOME=$(echo "$V"/lib/python3*/site-packages/nvidia/cu13); export CUDA_HOME
export MAX_JOBS=1 CUDA_VISIBLE_DEVICES="" FLASHINFER_CUDA_ARCH_LIST=${ARCH:-12.0f} FLASHINFER_WORKSPACE_BASE=$V LIBRARY_PATH=$V/lib/cuda-link
LIMIT=(systemd-run --user --scope --quiet -p MemoryMax="${CAP:-10G}" -p MemorySwapMax=0)
"${LIMIT[@]}" true 2>/dev/null || { echo "no systemd user session: building without the memory cap (needs about 10 GB free)" >&2; LIMIT=(); }
exec "${LIMIT[@]}" nice -n 19 "$V/bin/python" -I -c "
import os, sys, time
from flashinfer.jit import env
from flashinfer.jit.topk import gen_topk_module
from flashinfer.jit.sampling import gen_sampling_module
print('cache', env.FLASHINFER_JIT_DIR, flush=True)
for gen in (gen_sampling_module, gen_topk_module):
    t = time.time(); s = gen()
    if os.environ.get('DRY'): s.write_ninja(); print('ninja', s.ninja_path); continue
    s.build(need_lock=True); print('built', s.name, round(time.time() - t), 's', flush=True)"
