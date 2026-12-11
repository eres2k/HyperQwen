#!/bin/bash
# Qwen4-35B-A3B (NVFP4) on one 32 GB card. Counterpart of single-user/start_qwen.sh for the
# Qwen4 architecture, which needs its own vLLM build (venv-qwen4, see qwen4-5090/README.md): the
# patched 0.34 series in venv/ does not know qwen4_moe, and its DFlash2 / split-KV verify /
# head-256 attention patches are for Qwen3.8-27B.
#
# Knobs (environment; defaults in brackets):
#   MODEL          checkpoint directory (required)
#   CONTEXT        128k [128k] or 256k: sets MAX_LEN and KV_MEM together (below). Setting either yourself wins.
#                  One request needs about 1.05 GiB + 10.3 KiB per token of MAX_LEN in the KV pool at fp8 (vLLM's
#                  own figures, measured 2026-12-05): 2.35 GiB for 128k, 3.64 GiB for 256k, 11.4 GiB for the full 1M.
#   MAX_LEN        context window [131072 / 262144]. The model goes to 1M.
#   MAX_SEQS       concurrent requests [8]
#   KV_MEM         KV pool in bytes [3 GiB for 128k, 4 GiB for 256k]; empty = size it from GPU_UTIL.
#                  Each running request reserves about 0.8 GiB however short it is: 3 GiB runs about three at once (calculated).
#   KV_DTYPE       fp8 [fp8] or bfloat16. nvfp4 needs FlashInfer's CAKE sources on sm_120,
#                  which only the vllm-openai:qwen4 image carries.
#   SPEC           mtp [mtp] = the checkpoint's own MTP head; dflash2 = the separate block drafter in
#                  DRAFT_MODEL (needs patch 10); off
#   DRAFT_TOKENS   drafts per step [3 for mtp, 7 for dflash2 (block size 8)]
#   DRAFT_MODEL    dflash2: directory of the draft model
#   DRAFT_KV_DTYPE dflash2: KV dtype of the draft's 5 layers [empty = the target's]
#   DRAFT_ATTN     dflash2: attention backend of the draft [TRITON_ATTN]. Left to itself vLLM picks FLASHINFER for fp8, whose
#                  KV blocks are small; each then occupies a whole 23.6 MB pool block and one request needs 3.8 GiB.
#                  FLASH_ATTN only with DRAFT_KV_DTYPE=bfloat16.
#   DRAFT_SAMPLE   dflash2: greedy or probabilistic [probabilistic]
#   CHUNK          max-num-batched-tokens [4096]
#   PLE            where the 20B-parameter n-gram table lives: ram = pinned host RAM [ram]
#                  (10.7 GiB for the NVFP4 table), disk = read rows from the checkpoint files
#                  through the page cache. disk cannot sleep at level 2 (no weight reload).
#   MOE_BACKEND    kernel for the NVFP4 experts [b12x] = the SM12x kernels in the flashinfer-python
#                  package, which vLLM only uses when asked. auto picks FlashInfer's CUTLASS kernel
#                  on sm_120 and compiles it on first use: 97 nvcc runs of 7 GB each, which ran a
#                  64 GB box out of RAM (see precompile.sh).
#   MXFP8_MARLIN   1 = run MXFP8 layers on Marlin [1]. Applies when MODEL or the DFlash2 DRAFT_MODEL has MXFP8 layers
#                  (the 8-bit build): b12x's MXFP8 kernel segfaults on the first request. Adds nothing when
#                  EXTRA_ARGS already picks a linear_backend_per_quant; 0 leaves the choice to vLLM.
#   EMBED_UVA      1 = token embedding in pinned host RAM, 0.95 GiB less VRAM [1]
#   VISION, MM_IMAGES, VISION_OFFLOAD, REQ_METRICS, PREFIX_CACHE, GPU_UTIL, EXTRA_ARGS,
#   PRINT_ARGV     as in single-user/start_qwen.sh
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(dirname "$DIR")"
cd "$REPO" || exit 1
VENV=${QWEN4_VENV:-$REPO/venv-qwen4}
: "${MODEL:?set MODEL to the checkpoint directory}"

source "$REPO/launcher_common.sh" || { echo "start_qwen4: cannot source launcher_common.sh" >&2; exit 1; }
source "$REPO/resolve_api_key.sh" || { echo "start_qwen4: cannot source resolve_api_key.sh" >&2; exit 1; }
qwen_normalize_extra_args
qwen_check_bool_knobs
resolve_vllm_key
resolve_bind_host

PORT=${PORT:-18020}
case "${CONTEXT:-128k}" in
  128k) CTX_LEN=131072; CTX_KV=3221225472 ;;   # 3 GiB: one 128k request needs 2.35 GiB
  256k) CTX_LEN=262144; CTX_KV=4294967296 ;;   # 4 GiB: one 256k request needs 3.64 GiB
  *) echo "start_qwen4: CONTEXT=$CONTEXT (128k or 256k; or set MAX_LEN and KV_MEM)" >&2; exit 1 ;;
esac
MAX_LEN=${MAX_LEN:-$CTX_LEN}
MAX_SEQS=${MAX_SEQS:-8}
GPU_UTIL=${GPU_UTIL:-0.90}
KV_MEM=${KV_MEM-$CTX_KV}
KV_DTYPE=${KV_DTYPE:-fp8}
CHUNK=${CHUNK:-4096}

# JIT kernels (FlashInfer) need a CUDA 13 nvcc; pip put one in the venv.
CU13=$(echo "$VENV"/lib/python3*/site-packages/nvidia/cu13)
if [ -z "${CUDA_HOME:-}" ] && [ -x "$CU13/bin/nvcc" ]; then export CUDA_HOME=$CU13; fi
# FlashInfer links with -lcudart, but the pip CUDA only has libcudart.so.13; install.sh puts the plain name here.
export LIBRARY_PATH=$VENV/lib/cuda-link${LIBRARY_PATH:+:$LIBRARY_PATH}
export MAX_JOBS=${MAX_JOBS:-1}
# FlashInfer keys its compiled kernels by the paths of the venv that built them. In the shared ~/.cache two venvs with the
# same FlashInfer version rebuild each other's modules at every start; topk alone (DFlash2) takes 12 minutes.
export FLASHINFER_WORKSPACE_BASE=${FLASHINFER_WORKSPACE_BASE:-$VENV}
# Sleep mode (Nexus) does not work with expandable segments.
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:False}
export VLLM_EMBED_UVA=${EMBED_UVA:-1}
export VLLM_PLE_EXACT_PIN=${PLE_EXACT_PIN:-1}   # 0 = torch's pinned allocator, ~7 GiB more RAM

KV_ARGS=(--kv-cache-dtype "$KV_DTYPE")
case "$KV_DTYPE" in
  fp8|nvfp4) KV_ARGS+=(--attention-config.indexer_kv_dtype fp8) ;;
  bfloat16|auto) ;;
  *) echo "start_qwen4: KV_DTYPE=$KV_DTYPE (fp8, nvfp4 or bfloat16)" >&2; exit 1 ;;
esac
[ -n "$KV_MEM" ] && KV_ARGS+=(--kv-cache-memory="$KV_MEM")

case "${PLE:-ram}" in
  ram)  PLE_ARGS=() ;;   # vLLM's default: pinned host memory
  disk) PLE_ARGS=(--engram-config '{"disk_offload":true}') ;;
  *) echo "start_qwen4: PLE=$PLE (ram or disk)" >&2; exit 1 ;;
esac

case "${SPEC:-mtp}" in
  mtp) SPEC_ARGS=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":${DRAFT_TOKENS:-3},\"index_share_for_mtp_iteration\":true}") ;;
  dflash2)
    : "${DRAFT_MODEL:?SPEC=dflash2 needs DRAFT_MODEL, the directory of the draft model}"
    SPEC_JSON="{\"method\":\"dflash\",\"model\":\"$DRAFT_MODEL\",\"num_speculative_tokens\":${DRAFT_TOKENS:-7},\"draft_sample_method\":\"${DRAFT_SAMPLE:-probabilistic}\""
    [ -n "${DRAFT_KV_DTYPE:-}" ] && SPEC_JSON+=",\"kv_cache_dtype\":\"$DRAFT_KV_DTYPE\""
    SPEC_JSON+=",\"attention_backend\":\"${DRAFT_ATTN:-TRITON_ATTN}\""
    SPEC_ARGS=(--speculative-config "$SPEC_JSON}") ;;
  off) SPEC_ARGS=() ;;
  *) echo "start_qwen4: SPEC=$SPEC is not available for Qwen4 (mtp, dflash2 or off)" >&2; exit 1 ;;
esac

MOE_BACKEND=${MOE_BACKEND:-b12x}
MOE_ARGS=(); [ "$MOE_BACKEND" = auto ] || MOE_ARGS=(--moe-backend "$MOE_BACKEND")

# The 8-bit build (build_mx8.py, build_draft_mx8.py) marks its MXFP8 layers as "mxfp8-quantized" in config.json.
has_mxfp8() { [ -n "$1" ] && [ -f "$1/config.json" ] && grep -q '"mxfp8-quantized"' "$1/config.json"; }
case "${MXFP8_MARLIN:-1}" in
  1) if { has_mxfp8 "$MODEL" || { [ "${SPEC:-mtp}" = dflash2 ] && has_mxfp8 "${DRAFT_MODEL:-}"; }; } \
        && [[ "${EXTRA_ARGS:-}" != *linear[_-]backend[_-]per[_-]quant* ]]; then
       EXTRA_ARGS="${EXTRA_ARGS:+$EXTRA_ARGS }--kernel-config.linear_backend_per_quant.mxfp8 marlin"
     fi ;;
  0) ;;
  *) echo "start_qwen4: MXFP8_MARLIN=$MXFP8_MARLIN (1 or 0)" >&2; exit 1 ;;
esac
# vLLM's MTP head shares the target's output matrix and cannot load it quantized ("no parameter lm_head.weight_scale").
if [ "${SPEC:-mtp}" = mtp ] && has_mxfp8 "$MODEL"; then
  echo "start_qwen4: the 8-bit build ($MODEL) does not load with the MTP head. Use SPEC=dflash2 with DRAFT_MODEL, or the BF16-attention download for MTP." >&2
  exit 1
fi

if [ "${PREFIX_CACHE:-1}" = 1 ]; then PC_ARGS=(--enable-prefix-caching); else PC_ARGS=(--no-enable-prefix-caching); fi
qwen_vision_args
qwen_request_metrics_args "${SPEC:-mtp}"

# shellcheck disable=SC2086  # EXTRA_ARGS is word-split on purpose
qwen_exec "$VENV/bin/vllm" serve "$MODEL" \
  --served-model-name "${SERVED_NAME:-qwen4-35b-a3b}" \
  --host "$BIND_HOST" --port "$PORT" \
  --trust-remote-code \
  --gpu-memory-utilization "$GPU_UTIL" \
  --max-model-len "$MAX_LEN" --max-num-seqs "$MAX_SEQS" --max-num-batched-tokens "$CHUNK" \
  --disable-flashinfer-autotune \
  --reasoning-parser qwen4 --enable-auto-tool-choice --tool-call-parser qwen4 \
  --enable-prompt-tokens-details \
  "${KV_ARGS[@]}" "${MOE_ARGS[@]}" "${PLE_ARGS[@]}" "${SPEC_ARGS[@]}" "${PC_ARGS[@]}" "${VISION_ARGS[@]}" "${METRICS_ARGS[@]}" \
  ${EXTRA_ARGS:-}
