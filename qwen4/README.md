# Qwen4-35B-A3B (NVFP4) on one 32 GB card

Qwen's 35B mixture-of-experts model with NVFP4 experts, an 8-bit KV cache, images, tool calls and the DFlash2 draft, in
27 GiB of VRAM (25 GiB with the [8-bit build](#the-8-bit-build-mxfp8-attention-output-matrix-and-draft)). One request at a time:
300 tok/s in English chat, 530 to 600 in code and maths (8-bit build: 385 and 650 to 760); a 50,000-token prompt is read in
under 3 s.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../docs/media/qwen4-benchmarks-dark.png">
  <img alt="Benchmarks of Qwen4-35B-A3B on one RTX 5090: writing speed by task, reading long prompts, several requests at once, VRAM" src="../docs/media/qwen4-benchmarks-light.png" width="100%">
</picture>

**Tested on one machine:** RTX 5090 (32 GB), driver 595.99, Linux, Python 3.14, 64 GB RAM. `b12x` has kernels for Blackwell only
(RTX 50 series and its workstation cards). Other cards, two cards and a Docker image of this build are untested.

## Quick start

You need about 50 GB of disk (10 GB venv, 36 GB model), 16 GB of free RAM (12 GB of it stay pinned while the model runs), an NVIDIA
driver for CUDA 13 (580 or newer) and Python 3.14.

```bash
git clone https://github.com/eres2k/HyperQwen && cd HyperQwen
bash qwen4/install.sh                # vLLM from the official qwen4 image, then our patches; compiles nothing
bash qwen4/precompile_topk.sh        # once, ~14 minutes, CPU only; needed for the DFlash2 draft

venv-qwen4/bin/hf download primitive-ai/Qwen4-35B-A3B-NVFP4A16-PLE-NVFP4 --local-dir models/qwen4-nvfp4a16
venv-qwen4/bin/hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir models/qwen4-dflash2

MODEL=$PWD/models/qwen4-nvfp4a16 SPEC=dflash2 DRAFT_MODEL=$PWD/models/qwen4-dflash2 VISION=1 bash qwen4/start_qwen4.sh
```

Ready after about 100 s (the first start builds one more kernel, about a minute): an OpenAI-compatible API on `http://127.0.0.1:18020/v1`, model name `qwen4-35b-a3b`. Without an API key it
listens on this machine only; `openssl rand -hex 24 > api_key.txt` sets a key and opens it to the network. All knobs are in the
header of `start_qwen4.sh`.

- **The card should be free.** The engine takes 26 GiB after the start and up to 27 GiB in use. If other programs need the card too, use the
  8-bit build. `KV_MEM` cannot go much lower: the pool has to hold one full window (`MAX_LEN`).
- **Several users:** only two requests run side by side, the others wait, because each one takes almost half of the KV pool however
  short it is. With the 8-bit build there is room for more: `KV_MEM=4294967296` (4 GiB) runs four at once, 940 instead of 630 tok/s in
  total, with 26.8 GiB of VRAM.
- **Measure it yourself:** `python3 qwen4/bench.py` while the server runs (about 2 minutes).
- **Images:** `VISION=1` turns them on, `MM_IMAGES=4` allows four per request instead of one.
- **Without the draft:** leave out `SPEC` and `DRAFT_MODEL` (and `precompile_topk.sh`). The model's own MTP head drafts then:
  slower for code and maths, faster for short tool calls.
- **Thinking:** `"reasoning_effort"` in the request: `none`, `low`, `medium`, `high` or `max`. Qwen4 itself knows off, low, high and
  xhigh; patch 13 maps the rest.
- **Keep `MOE_BACKEND` at `b12x`.** `auto` compiles 97 files with nvcc at 7 GB each and ran a 64 GB machine out of RAM.
- **It puts foreign words into other languages.** About 14 % of the German answers have one ("几个" for "einige"). That is the
  model, not this build: [QwenLM/Qwen4#15](https://github.com/QwenLM/Qwen4/issues/15).

## Numbers behind the picture

Fresh install from this repository on 2026-12-05, commands as above, RTX 5090 at 600 W, `qwen4/bench.py`: temperature 0.7, medians.

| tok/s, one request at a time | maths | code | English chat | German chat |
|---|---|---|---|---|
| standard, thinking off / on | 595 / 649 | 533 / 383 | 303 / 284 | 252 / 240 |
| 8-bit build, thinking off / on | 756 / 829 | 653 / 476 | 385 / 359 | 289 / 296 |

| tok/s in total, requests sent at once | 1 | 2 | 4 | 8 | run side by side | highest engine VRAM |
|---|---|---|---|---|---|---|
| standard, 2 GiB KV pool | 315 | 513 | 518 | 511 | 2 | 27.1 GiB |
| 8-bit build, 1.75 GiB | 395 | 615 | 633 | 632 | 2 | 25.1 GiB |
| 8-bit build, 4 GiB | 408 | 612 | 940 | 917 | 4 to 5 | 26.8 GiB |

First token of a new prompt (8-bit build, 2026-12-04): 0.15 s at 2,059 tokens, 0.44 s at 8,221, 1.13 s at 20,526, 1.79 s at 32,748,
2.76 s at 50,055. The first start took 153 s, later ones about 92 s.

## The 8-bit build (MXFP8 attention, output matrix and draft)

Saves 2 GB. Experts stay NVFP4 with 16-bit activations; attention, `lm_head` and the DFlash2 draft go from BF16 to MXFP8. There is
no download for it, you build it from the files of the quick start (CPU only, under a minute):

```bash
venv-qwen4/bin/python qwen4/build_mx8.py       models/qwen4-nvfp4a16 models/qwen4-mx8
venv-qwen4/bin/python qwen4/build_draft_mx8.py models/qwen4-dflash2  models/qwen4-dflash2-mx8

MODEL=$PWD/models/qwen4-mx8 SPEC=dflash2 DRAFT_MODEL=$PWD/models/qwen4-dflash2-mx8 VISION=1 KV_MEM=1879048192 \
EXTRA_ARGS="--kernel-config.linear_backend_per_quant.mxfp8 marlin" bash qwen4/start_qwen4.sh
```

Do not leave out `EXTRA_ARGS`: these layers must run on Marlin, the b12x MXFP8 kernel segfaults on the first request.

| 2026-12-04, DFlash2, 7 drafts | BF16 attention | 8-bit build |
|---|---|---|
| engine VRAM | 27.2 GiB | 25.2 GiB |
| 104-case task suite (private) | 87 | 85 |
| GSM8K, 300 questions | 97.3 % | 97.3 % |
| long German answer, tok/s | 288 | 333 |
| 8 requests at once, tok/s in total | 443 | 464 |
| German answers with a foreign word, of 400 | 56 | 59 |

`KV_MEM=1879048192` (1.75 GiB) holds 67,238 tokens, one full 65,536-token window. A wake takes about 67 s.

Tried and left out:

- **Calibrated expert weights** (`RadixArk/Qwen4-35B-A3B-NVFP4`): 55 of 400 German answers with a foreign word against 59
  (-1.0 points, 95 %: -5.2 to +3.2), 82 of the 104 tasks, GSM8K 98.0 %. No visible gain.
- **Shorter drafts:** 3 instead of 7 drafts cost 6.10 instead of 6.73 ms per step. Chat gains about 2 % (noise), maths loses 25
  to 37 %, code 11 to 22 %. An adaptive draft length is not worth a patch.

## The NVFP4 variants (BF16 attention)

Measured with b12x, MTP k=3, fp8 KV 2 GiB = 98,304 tokens: weights 23.07 GiB VRAM, engine 27.8 GB after boot and
28.3 GB after a wake, ready in 80-100 s, wake 44-51 s, 10.7 GiB pinned host RAM for the n-gram table.

| 2026-12-04 | W4A4 ordered sum | W4A4 default | W4A16 | Qwen3.8-27B finetune |
|---|---|---|---|---|
| GSM8K, 300 questions | 97.0 % | 98.0 % | 97.3 % | 95.3 % |
| 104-case task suite (private) | 84 | 82 | 87 | 93 |
| decode, long answers (median tok/s) | 275 | 265 | 291 | 260 |
| decode after 50,000 tokens | 248 | 267 | 287 | 162 |
| first token, 50,000 new tokens | 2.95 s | 2.31 s | 2.65 s | 5.39 s |
| 8 parallel requests (tok/s each) | 178 | 176 | 186 | 242 |
| German answers with foreign words, of 80 | 5-10 | 10-14 | 9-10 | 0 |
| same request, spread of the first token's probability | 0.00 | 0.68 | 0.09 | not measured |

- **Use W4A16** (`...-NVFP4A16-...`, same weight files): fastest and best of the three.
- **W4A4 only with `B12X_DYNAMIC_DETERMINISTIC_OUTPUT=1`.** By default b12x adds the expert outputs with 16-bit atomics
  in arrival order: the same greedy request gives different answers, and once a tool call turned into an invented answer.
- **Foreign words in German are a flaw of the model**, about 14 % of the answers (400 answers). All variants now
  and then put the right word in the wrong language into German text ("much" for "viel", "几个" for "einige"). Not caused by sleep,
  speculation, the summing order, the activations or the 4-bit experts alone: recomputed on the CPU in fp32 without a quantized
  KV cache, a foreign word is the top choice in 5 of 7 affected greedy answers, and others see it with Qwen's own FP8 weights
  (QwenLM/Qwen4#15). A probe of 80 answers swings between 5 and 15 on the same weights, so compare builds on 400.
- **Greedy is not repeatable with W4A16:** scoring the same 6,890 tokens twice gives the same top word for 95.5 % of them.
  `B12X_DYNAMIC_DETERMINISTIC_OUTPUT` is ignored for W4A16 and works for W4A4 only.

## DFlash2 draft instead of the MTP head

`SPEC=dflash2 DRAFT_MODEL=<RadixArk/Qwen4-35B-A3B-Dflash2>` (790 MB, 7 drafts per step), needs patches 10 and 11 and a run of
`precompile_topk.sh`. Measured 2026-12-04, W4A16, one request at a time unless noted, tok/s:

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

Function checks, images and two sleep/wake rounds pass with both.

- The draft reads the target after layers 19, 23, 27, 31, 35. With hyper-connections that is the attention input of the next
  layer (the learned mix), not the mean over the 4 streams: the mean gave 1.64 tokens per step on the German probe, the
  learned mix 2.0 (MTP 2.04).
- `DRAFT_KV_DTYPE=bfloat16` accepts no more than fp8 (2.00 against 2.01).
- German text is a hard case for this draft, see the table.

## What runs here

- Model: `primitive-ai/Qwen4-35B-A3B-NVFP4-PLE-NVFP4` at revision `a53b4d72`, 35.3 GiB. The experts are NVFP4 (W4A4); attention, embeddings, MTP head and vision stay as released. 24.57 GiB are GPU
  weights, 10.73 GiB are the n-gram table, which lives in host RAM.
- W4A16 variant (use this one): `...-NVFP4A16-PLE-NVFP4` has the same weight files, only its config differs.
- Engine: vLLM with Qwen4 support (vllm-project/vllm#71659, not in a release yet), taken as a built
  wheel from the official image `vllm/vllm-openai:qwen4`. It has its own `venv-qwen4/`. The
  Qwen3.8-27B setup in `venv/` is not touched.

## Files

| File | Purpose |
|---|---|
| `install.sh`, `fetch_wheel.py` | build `venv-qwen4` from the wheel in the official image, then `apply.sh` |
| `build_mx8.py`, `build_draft_mx8.py` | build the 8-bit checkpoints |
| `bench.py` | the benchmark behind the picture: tasks, reading, parallel requests, function checks |
| `apply.sh`, `patches/` | 01 token embedding in pinned host RAM (-0.95 GiB VRAM), 02 vision tower offload, 03 version string, 04 pin the n-gram table at its real size (torch's pinned allocator rounds up to a power of two, +7 GiB RAM), 05 b12x with the unquantized MTP experts, 06 sleep level 2 keeps the n-gram table in RAM, 07 free cached VRAM after the wake reload, 08 W4A4 experts keep the right half order after a wake (without it the model writes nonsense), 09 free 1,920 MiB of expert scales after a wake, 10 hand out the layer states a DFlash draft needs, 11 QSA ring width for 7 drafts (12 does not divide the block size), 12 quantized output matrix (`lm_head` in MXFP8), 13 thinking controls: `reasoning_effort` medium, minimal and max, and thinking off next to an effort, which Qwen4's encoder answers with an error |
| `precompile.sh` | build FlashInfer's sm_120 MoE kernel; needs `--yes`, took the box down on 2026-12-04 (read its header). Not needed for `MOE_BACKEND=b12x` |
| `precompile_topk.sh` | build FlashInfer's `topk` and `sampling` (needed for DFlash2) on the CPU, one job, 10 GB cap, ~14 min. Without it the first DFlash2 start compiles them |
| `start_qwen4.sh` | launcher, knobs in its header. FlashInfer's JIT cache is in `venv-qwen4/.cache`: its build commands contain the venv path, so venvs sharing one cache rebuild each other's modules |
| `profiles/nexus-nvfp4.env` | the knobs of the 8-bit build as an env file |

## Limits of this build

- **Other models on the same card (8-bit build):** the engine takes 25.7 GB and grew to 26.2 GB in use, so 4 GB stay free. Text,
  thinking, tools, images, a 54,000-token prompt and 4 requests at once work. Qwen3-TTS 0.6B speaks beside it; the 1.7B voice runs
  out of VRAM. With Whisper large-v3-turbo on the card as well only about 100 MB stay free, and long recordings fail.
- **MTP needs more VRAM to load than to run:** vLLM builds a temporary output matrix (970 MiB) on top of the finished MTP head. Beside
  other programs on the card it ran out of memory while loading; DFlash2 loads below its running size.
- KV cache is fp8. NVFP4 KV on sm_120 needs FlashInfer's CAKE sources, which the wheel lacks.
- `PLE=disk` saves ~10.7 GiB RAM but rules out sleep level 2.
