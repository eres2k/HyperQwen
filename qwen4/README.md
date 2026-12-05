# Qwen4-35B-A3B (NVFP4) on one 32 GB card

Status 2026-12-05 01:39: the Tricorder fine-tune v1 in the 8-bit build (next section) is live in Nexus as `qwen4-35b-a3b-nvfp4-hyperqwen`,
with a DFlash2 draft. `models/served/...` holds hard links to `models/eval/qwen4-35b-a3b-tricorder-v1-mx8`. The entry before it
(same build, untrained) is in `models/eval/.served-20261205-0137`, the one with attention in BF16 in `models/eval/.served-20261204-2313`.

## The 8-bit build (MXFP8 attention, output matrix and draft)

Experts stay NVFP4 with 16-bit activations. Attention, `lm_head` and the DFlash2 draft go from BF16 to MXFP8
(`/mnt/ai/hq-port/qwen4/shrink/scripts/build_mx8.py`). Needs patch 12, and Marlin for these layers:
`EXTRA_ARGS="--kernel-config.linear_backend_per_quant.mxfp8 marlin"` (the b12x MXFP8 kernel segfaults on the first request).

| 2026-12-04, DFlash2, 7 drafts | BF16 attention | 8-bit build | 8-bit, uncensored |
|---|---|---|---|
| engine VRAM | 27.2 GiB | 25.2 GiB | 25.2 GiB |
| Tricorder cases, of 104 | 87 | 85 | 85 |
| GSM8K, 300 questions | 97.3 % | 97.3 % | 97.3 % |
| long German answer, tok/s | 288 | 333 | 374 |
| 8 requests at once, tok/s in total | 443 | 464 | 511 |
| German answers with a foreign word, of 400 | 56 | 59 | not measured |

`KV_MEM=1879048192` (1.75 GiB) holds 67,238 tokens, one full 65,536-token window. A wake takes about 67 s.

Tried and left out:

- **Calibrated expert weights** (`RadixArk/Qwen4-35B-A3B-NVFP4`): 55 of 400 German answers with a foreign word against 59
  (-1.0 points, 95 %: -5.2 to +3.2), 82 of 104 Tricorder cases, GSM8K 98.0 %. No visible gain.
- **Shorter drafts:** 3 instead of 7 drafts cost 6.10 instead of 6.73 ms per step. Chat gains about 2 % (noise), maths loses 25
  to 37 %, code 11 to 22 %. An adaptive draft length is not worth a patch.

## The variants before it

Measured with b12x, MTP k=3, fp8 KV 2 GiB = 98,304 tokens: weights 23.07 GiB VRAM, engine 27.8 GB after boot and
28.3 GB after a wake, ready in 80-100 s, wake 44-51 s, 10.7 GiB pinned host RAM for the n-gram table.

| 2026-12-04 | W4A4 ordered sum | W4A4 default | W4A16 | live 27B v7 |
|---|---|---|---|---|
| GSM8K, 300 questions | 97.0 % | 98.0 % | 97.3 % | 95.3 % |
| Tricorder cases, of 104 | 84 | 82 | 87 | 93 |
| decode, long answers (median tok/s) | 275 | 265 | 291 | 260 |
| decode after 50,000 tokens | 248 | 267 | 287 | 162 |
| first token, 50,000 new tokens | 2.95 s | 2.31 s | 2.65 s | 5.39 s |
| 8 parallel requests (tok/s each) | 178 | 176 | 186 | 242 |
| German answers with foreign words, of 80 | 5-10 | 10-14 | 9-10 | 0 |
| same request, spread of the first token's probability | 0.00 | 0.68 | 0.09 | not measured |

- **Use W4A16** (`...-NVFP4A16-...`, same weight files): fastest and best of the three.
- **W4A4 only with `B12X_DYNAMIC_DETERMINISTIC_OUTPUT=1`.** By default b12x adds the expert outputs with 16-bit atomics
  in arrival order: the same greedy request gives different answers, and once a tool call turned into an invented answer.
- **Foreign words in German are a flaw of the model**, about 14 % of the answers (`german_many.py`, 400 answers). All variants now
  and then put the right word in the wrong language into German text ("much" for "viel", "几个" for "einige"). Not caused by sleep,
  speculation, the summing order, the activations or the 4-bit experts alone: recomputed on the CPU in fp32 without a quantized
  KV cache, a foreign word is the top choice in 5 of 7 affected greedy answers, and others see it with Qwen's own FP8 weights
  (QwenLM/Qwen4#15). The 80-answer probe swings between 5 and 15 on the same weights; compare builds with `german_many.py`.
- **Greedy is not repeatable with W4A16:** scoring the same 6,890 tokens twice gives the same top word for 95.5 % of them.
  `B12X_DYNAMIC_DETERMINISTIC_OUTPUT` is ignored for W4A16 and works for W4A4 only.

## DFlash2 draft instead of the MTP head

`SPEC=dflash2 DRAFT_MODEL=<RadixArk/Qwen4-35B-A3B-Dflash2>` (790 MB, 7 drafts per step), needs patches 10 and 11 and a run of
`precompile_topk.sh`. Same window, 2026-12-04 17:45, W4A16, one request at a time unless noted, tok/s:

| | DFlash2 | MTP k=3 |
|---|---|---|
| math, English (thinking on / off) | 678 / 620 | 340 / 330 |
| code, English (on / off) | 400 / 510 | 283 / 325 |
| chat, English (on / off) | 289 / 313 | 258 / 268 |
| chat, German (on / off) | 256 / 234 | 238 / 245 |
| long answers, median | 376 | 290 |
| after 50,000 tokens | 256 | 265 |
| 8 parallel requests, each | 310 | 168 |
| agent rounds 2-6 (tool calls of ~30 tokens, 5 requests) | 292 | 502 |
| first token, 50,000 cached tokens | 171 ms | 55 ms |
| GSM8K, 300 questions | 97.3 % | 97.0 % |
| engine VRAM after boot / after a wake | 27.4 / 27.9 GB | 27.8 / 28.3 GB |
| KV pool of 2 GiB holds | 76,600 tokens | 98,304 tokens |

Function checks, images and two sleep/wake rounds pass with both. Not measured with DFlash2: the 104 Tricorder cases.

- The draft reads the target after layers 19, 23, 27, 31, 35. With hyper-connections that is the attention input of the next
  layer (the learned mix), not the mean over the 4 streams: the mean gave 1.64 tokens per step on the German probe, the
  learned mix 2.0 (MTP 2.04).
- `DRAFT_KV_DTYPE=bfloat16` accepts no more than fp8 (2.00 against 2.01).
- The German probe is a hard case for this draft. `domain_probe.py` (see Test) shows the kinds of task one by one.

## What runs here

- Model: `primitive-ai/Qwen4-35B-A3B-NVFP4-PLE-NVFP4` at revision `a53b4d72`, 35.3 GiB. The experts
  are NVFP4 (W4A4); attention, embeddings, MTP head and vision stay as released. 24.57 GiB are GPU
  weights, 10.73 GiB are the n-gram table, which lives in host RAM.
- W4A16 variant: `...-NVFP4A16-PLE-NVFP4` has the same weight files, only its config differs.
- Engine: vLLM with Qwen4 support (vllm-project/vllm#71659, not in a release yet), taken as a built
  wheel from the official image `vllm/vllm-openai:qwen4`. It has its own `venv-qwen4/`. The
  Qwen3.8-27B setup in `venv/` is not touched.

## Files

| File | Purpose |
|---|---|
| `install.sh` | build `venv-qwen4` from the wheel, then `apply.sh` |
| `apply.sh`, `patches/` | 01 token embedding in pinned host RAM (-0.95 GiB VRAM), 02 vision tower offload, 03 version string (Nexus picks the sleep level by it), 04 pin the n-gram table at its real size (torch's pinned allocator rounds up to a power of two, +7 GiB RAM), 05 b12x with the unquantized MTP experts, 06 sleep level 2 keeps the n-gram table in RAM, 07 free cached VRAM after the wake reload, 08 W4A4 experts keep the right half order after a wake (without it the model writes nonsense), 09 free 1,920 MiB of expert scales after a wake, 10 hand out the layer states a DFlash draft needs, 11 QSA ring width for 7 drafts (12 does not divide the block size), 12 quantized output matrix (`lm_head` in MXFP8), 13 thinking controls: `reasoning_effort` medium, minimal and max, and thinking off next to an effort, which Qwen4's encoder answers with an error (needs an engine start) |
| `precompile.sh` | build FlashInfer's sm_120 MoE kernel; needs `--yes`, took the box down on 2026-12-04 (read its header). Not needed for `MOE_BACKEND=b12x` |
| `precompile_topk.sh` | build FlashInfer's `topk` and `sampling` (needed for DFlash2) on the CPU, one job, 10 GB cap, ~14 min. Without it the first DFlash2 start compiles them and runs into the start timeout |
| `start_qwen4.sh` | launcher, knobs in its header. FlashInfer's JIT cache is in `venv-qwen4/.cache`: its build commands contain the venv path, so venvs sharing one cache rebuild each other's modules |
| `profiles/nexus-nvfp4.env` | copy to `<model dir>/hyperqwen.env` for Nexus |

Nexus reaches it through `nexus-vllm`, a local wrapper in the repo root that is not checked in. It sources the model's
`hyperqwen.env` and runs `${LAUNCHER:-single-user/start_qwen.sh}`: `LAUNCHER=qwen4/start_qwen4.sh` selects this launcher.
Without that line nothing changes.

## Limits of this build

- **Through Nexus (8-bit build, tested 2026-12-04 23:15):** ready ~100 s after a start. The engine takes 25.7 GB and 4.5 GB stay
  free. Text, thinking, tools, a 54,000-token prompt and 4 requests at once work.
  - **No speech output with the 1.7B voice while Qwen4 is loaded:** Qwen3-TTS 1.7B needs more than 5 GB and answers "CUDA out of
    memory".
  - **The 0.6B voice works beside it (tested 2026-12-05 02:00):** 42 s of German speech during 4 long answers and a 40,000-token
    prompt. With Whisper on the card too, only 60-135 MiB stay free: 6 s clips work, 40-46 s clips failed in 2 of 3 rounds. The
    engine grew from 25.7 to 26.2 GB during the tests.
  - With BF16 attention (tested 18:37) the engine took 27.3 GB, 27.8 GB after a long prompt, and ~2.2 GB stayed free.
  - Media search (2.1 GB) climbed onto the card between the stop of one model and the start of the next: 35-95 MiB free. Nexus
    now sends it away first and sizes the room by the incoming model (`vllmStartNow`, `tests/vllm-swap-footprint.test.js` in
    the Nexus repo; live since 2026-12-04 18:35): ~2.2 GB free. Test: `/mnt/ai/hq-port/qwen4/run_gateway2.sh`.
  - MTP does not load there: vLLM builds a temporary output matrix (970 MiB) on top of the finished MTP head, so loading needs
    more than running does. With DFlash2 loading stays below the running size.
- The served profile uses DFlash2; `SPEC=mtp`, `DRAFT_TOKENS=3` instead of the two draft lines switches back.
- KV cache is fp8. NVFP4 KV on sm_120 needs FlashInfer's CAKE sources, which the wheel lacks.
- vLLM never picks the `b12x` expert kernels on its own; set `MOE_BACKEND=b12x`. `auto` starts a 97-file
  nvcc build that ran this box out of RAM.
- `PLE=disk` saves ~10.7 GiB RAM but rules out sleep level 2.

## Test

`/mnt/ai/hq-bench/suite/qwen4/qwen4_window.sh --yes q4-a16-b12x [q4-nvfp4-b12x-det q4-nvfp4-b12x]` takes Nexus's GPU
hold, boots each config privately on :8185, runs `german_probe.py`, `checks.py`, the benchmark suite and GSM8K, and
wakes the live engine again. It takes the live model offline and needs the operator's OK.
`CHECKS_ONLY=1` stops after the function checks; `EVAL104=1` adds the 104-case suite.
After the German probe, `accept.py` prints the accepted tokens per step (`ACCEPT_MIN=` ends a config below that) and
`domain_probe.py` measures math, code and chat separately (`DOMAINS=0` skips it).
`compare.py` and `eval104.py` beside it put several runs side by side.
`CONFIG@many,gsm` runs only the named tests of a config; `GERMAN_SEEDS=10` adds the 400-answer German test (~7 min).
