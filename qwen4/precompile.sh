#!/bin/bash
# Build FlashInfer's sm_120 NVFP4 MoE module (cutlass_fused_moe). Only for MOE_BACKEND=auto; b12x does not need it.
#
# DANGER, 2026-12-04 12:38: this build with five jobs (cicc >7 GB EACH and still growing) ran the box out of RAM.
# The kernel killed the live vLLM, Nexus restarted, and systemd-oomd ended the desktop session. The watchdog had
# fired, but ninja puts every job in its own process group, so killing the group left the compilers running.
# Hence: one job only, in a systemd scope with a hard memory cap, and the watchdog kills the whole scope.
# Run it only with the operator's OK and the live engine's RAM needs in mind (97 steps, hours with one job).
[ "${1:-}" = "--yes" ] || { sed -n '2,10p' "$0"; echo "refusing without --yes"; exit 2; }
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; V=$REPO/venv-qwen4
OVERLAY=${OVERLAY:-/mnt/ai/hq-bench/cuda13-overlay}; UNIT=qwen4-precompile-$$
export XDG_RUNTIME_DIR=${XDG_RUNTIME_DIR:-/run/user/$(id -u)}
export DBUS_SESSION_BUS_ADDRESS=${DBUS_SESSION_BUS_ADDRESS:-unix:path=$XDG_RUNTIME_DIR/bus}
MIN_GB=${MIN_GB:-16}; CAP=${CAP:-14G}
avail() { awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo; }
[ "$(avail)" -ge $((MIN_GB + 14)) ] || { echo "only $(avail) GB available, need $((MIN_GB + 14)); not starting"; exit 3; }
export MAX_JOBS=1 CUDA_VISIBLE_DEVICES="" FLASHINFER_CUDA_ARCH_LIST=12.0 LIBRARY_PATH=$OVERLAY/lib64   # pip CUDA 13 lacks libcudart.so
CUDA_HOME=$(echo "$V"/lib/python3*/site-packages/nvidia/cu13); export CUDA_HOME
systemd-run --user --scope --quiet --unit="$UNIT" -p MemoryMax="$CAP" -p MemorySwapMax=0 nice -n 19 "$V/bin/python" -I -c "
from flashinfer.jit.fused_moe import gen_cutlass_fused_moe_sm120_module
spec = gen_cutlass_fused_moe_sm120_module(use_fast_build=False); spec.build(verbose=True); print('built', spec.name)" &
PID=$!; trap 'systemctl --user kill --signal=KILL "$UNIT.scope" 2>/dev/null' EXIT; low=999
while kill -0 $PID 2>/dev/null; do
  a=$(avail); [ "$a" -lt "$low" ] && low=$a
  if [ "$a" -lt "$MIN_GB" ]; then echo "RAM watchdog: ${a} GB available, killing the build scope"; systemctl --user kill --signal=KILL "$UNIT.scope"; break; fi
  sleep 1
done
wait $PID; rc=$?; echo "build exit $rc, lowest MemAvailable ${low} GB"; exit $rc
