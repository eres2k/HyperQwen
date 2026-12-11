# HyperQwen fork: Qwen4-35B-A3B on one RTX 5090

**[Qwen4-35B-A3B](qwen4-5090/README.md) on a single RTX 5090 (32 GB), writing code 1.8× faster than vLLM with its MTP draft and 2.4× faster than llama.cpp.**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/qwen4-race-dark.svg">
  <img alt="Race in real time: 2,000 tokens of brick-breaker code with Qwen4-35B-A3B on one RTX 5090. HyperQwen 2.5 s (797 tok/s), vLLM with the MTP draft 4.6 s (443 tok/s), llama.cpp with the MTP draft 6.1 s (332 tok/s)" src="docs/media/qwen4-race-light.svg" width="100%">
</picture>

- **Fast:** 650 to 800 tok/s in code and maths, 385 in chat, a 50,000-token prompt read in 2.6 s.
- **Fits one card:** 25 GiB of VRAM with a 128k context (256k optional), so a 32 GB card has room left.
- **Complete:** images, tool calls, thinking levels, OpenAI-compatible API.
- **Nothing to compile:** the installer takes vLLM from the official image and applies the patches in [`qwen4-5090/`](qwen4-5090/).

| One RTX 5090, one request, tok/s (2026-12-11) | game code | maths | code | English chat | 50k-token prompt read in |
|---|---|---|---|---|---|
| **HyperQwen** (8-bit build, DFlash2 draft) | **797** | **757** | **648** | **387** | 2.6 s |
| vLLM, same model with 16-bit attention, MTP draft | 443 | 419 | 388 | 287 | 2.6 s |
| llama.cpp, Q4_K_M GGUF, MTP draft | 332 | 302 | 309 | 227 | 6.5 s |
| llama.cpp, Q4_K_M GGUF, DFlash2 draft | 252 | 327 | 236 | 186 | 5.9 s |

Thinking off; game code at temperature 0, the rest at 0.7 with [`bench.py`](qwen4-5090/bench.py). The vLLM row is this repository's install started without
the DFlash2 draft and the 8-bit build; llama.cpp is master of 2026-12-10 (d317870) with unsloth's UD-Q4_K_M GGUF.

**For Blackwell cards only** (RTX 50 series and its workstation cards): the expert kernels (`b12x`) need sm_120. Tested on one
machine: RTX 5090, driver 595.99, Linux, Python 3.14, 64 GB RAM. Upstream's `qwen4/` folder further down is a different track, made
for a 24 GB RTX 3090.

### Quick start

About 50 GB of disk, 16 GB of free RAM, an NVIDIA driver for CUDA 13 (580 or newer) and Python 3.14.

```bash
git clone https://github.com/eres2k/HyperQwen && cd HyperQwen
bash qwen4-5090/install.sh                # vLLM from the official qwen4 image, then our patches; compiles nothing
bash qwen4-5090/precompile_topk.sh        # once, ~14 minutes, CPU only; needed for the DFlash2 draft

venv-qwen4/bin/hf download primitive-ai/Qwen4-35B-A3B-NVFP4A16-PLE-NVFP4 --local-dir models/qwen4-nvfp4a16
venv-qwen4/bin/hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir models/qwen4-dflash2
venv-qwen4/bin/python qwen4-5090/build_mx8.py       models/qwen4-nvfp4a16 models/qwen4-mx8          # 8-bit build, CPU only
venv-qwen4/bin/python qwen4-5090/build_draft_mx8.py models/qwen4-dflash2  models/qwen4-dflash2-mx8

MODEL=$PWD/models/qwen4-mx8 SPEC=dflash2 DRAFT_MODEL=$PWD/models/qwen4-dflash2-mx8 VISION=1 bash qwen4-5090/start_qwen4.sh
```

An OpenAI-compatible API on `http://127.0.0.1:18020/v1`, model name `qwen4-35b-a3b`. Settings, the two builds, context sizes, several
users and all numbers: [qwen4-5090/README.md](qwen4-5090/README.md).

## Also in this fork: Qwen3.8-27B on the RTX 5090

The fork follows [syv-ai/HyperQwen](https://github.com/syv-ai/HyperQwen)'s `main` (last merged 2026-12-09, so the Qwen3.8
patch series is upstream's own vLLM 0.34.0 port) and runs one Qwen3.8-27B + DFlash2 setup on a single RTX 5090 (W4A16 until
2026-11-29, NVFP4 since). Nothing here is built or published as an image. What the fork adds to upstream's Qwen3.8 track:

| Change | What it does | Measured |
|---|---|---|
| **`MM_IMAGES`** in `launcher_common.sh` | Images per prompt (default 1). At the fixed count of 1, a second image anywhere in the chat history was an HTTP 400. The encoder budget is per token, so a higher count costs no startup VRAM. | — |
| **sm_120 prefill launch** (`sm120-prefill-attn-tiles`, `VLLM_SM120_PREFILL_TILES`, off by default) | With the fp8 pool the 16 head-256 attention layers run Triton unified attention, and on sm_120 prefill got vLLM's decode-shaped default launch (BLOCK_M 16 = 2 query tokens per program at 6 q heads per KV head, 32-token KV tiles); upstream's tuned launch (`tuned_large_head`) is B200-only. `64,32,4,2` keeps the 32-token KV tile, so the online-softmax order and the output are bit-identical. Only batches with ≥ 192 query tokens take it (below that the larger blocks are slower at 6 q heads per KV head); verify steps and split-KV decode keep their launch. | Kernel (24 q / 4 kv heads, fp8 LBNHC pool, 1,792-token chunk): 3.39 / 9.11 / 23.75 → 1.74 / 4.58 / 11.49 ms at 8k / 20k / 50k context (~90 → ~185 TFLOPS), output sha identical. End to end (fp8 KV, 600 W, exclusive GPU): 50k-token prompt 16.79 → 14.21 s (prefill 3,002 → 3,542 tok/s, level with the bf16 pool on `FLASH_ATTN`), 32k −11 %, 20k −8 %, warm 50k −29 %, decode unchanged |
| **Embed UVA for a bf16 table** (`qwen3_5-embed-uva-bf16`, `VLLM_EMBED_UVA_BF16=1` together with `EMBED_UVA=1`) | `EMBED_UVA` only moved a quantized (`weight_packed`) embedding to pinned host RAM. A ModelOpt NVFP4 checkpoint keeps `embed_tokens` in bf16 (248,320 × 5,120 = 2.37 GiB), which made it 2.1 GB larger on the card than the W4A16 build. The opt-in moves that table through the same UVA view. | PCIe Gen3 x16: gathers bit-identical; 11 µs per decode step (8 rows), 60 µs at 64 rows, 2.7 ms per 2,048-token prefill chunk (~2 % of NVFP4 prefill); NVFP4 engine 24.8 → 22.2 GiB on the card (W4A16 build: 22.6 GiB) for 2.4 GB of pinned host RAM |
| **NVFP4 (W4A4) on sm_120** — kernel choice and checkpoint recipe, no extra patch | See [NVFP4 on one RTX 5090](#nvfp4-on-one-rtx-5090). | Prefill 3–4× faster, decode step +7 %, quality held |

Retired in the 2026-12-09 merge: this fork's own vLLM 0.34.0 port of the series, and its fix to
`spec-decode-scratch-within-budget` for fp8 KV with the DFlash2 drafter on `TRITON_ATTN`. Upstream's port sizes
the scratch plan from each builder's own heads, which removes the assertion that fix relaxed.

Two things learned on the way, both about the fp8 pool on this hybrid model:

- fp8 is ~1.7× denser than bf16 here, not 2×: the GDN/Mamba state pages share the
  KV pool and stay unquantised, and the attention block grows from 448 to 896
  tokens to match their page size. Size `KV_MEM` from the measured pool, not
  from half the bf16 figure.
- The checkpoint ships no KV scales (`kv_cache_scheme: null`), so the fp8 cache
  runs at scale 1.0. Quality held on the checks above; calibrated scales would
  remove the risk.

### NVFP4 on one RTX 5090

Measured 2026-11-29 on one RTX 5090 (PCIe Gen3 x16, 600 W, driver 595.99, vLLM 0.34.0 + this series),
every arm booted on an otherwise idle card with the same flags: fp8 KV on `TRITON_ATTN`, DFlash2 k = 7,
bf16 DeltaNet state (`--mamba-ssm-cache-dtype bfloat16`, which also enables the fused CUDA GDN verify
kernel: −3 to −4 % per decode step against fp16), `VLLM_SM120_PREFILL_TILES=64,32,4,2`, 65,536-token window.

**Kernel.** vLLM's own `CutlassNvFp4LinearKernel` has only 128×128×128 tiles for M ≤ 256 on sm_120, so a
DFlash2 verify step (8 rows per sequence) wastes most of each tile: decode steps were 54 % slower than
W4A16 Marlin. FlashInfer's sm_120 CUTLASS FP4 GEMM (`FlashInferCutlassNvFp4LinearKernel`, autotuned
small-M tiles) streams 1,500–1,570 GB/s at M = 8–64 on real weights; it reads the same weight layout and
gives bit-identical outputs. vLLM's auto-selection already picks it on sm_120 (the CuTe-DSL kernel ahead of
it declines, it needs sm_10x; vLLM's own CUTLASS kernel comes after it), as long as its JIT module builds:
see the first trap below. The vLLM CUTLASS column was measured with the FlashInfer FP4 kernels listed in
`VLLM_DISABLED_KERNELS`.

| One MLP layer (gate_up + down), µs | M = 8 | 16 | 32 | 64 | 2048 |
|---|---|---|---|---|---|
| int4 Marlin g128 (W4A16) | 92.3 | 94.5 | 100.3 | 172.4 | ~4,740 |
| vLLM CUTLASS FP4 | 162 | 159 | 150 | 128 | ~550 |
| FlashInfer CUTLASS FP4 | 99.7 | 105.6 | 100.5 | 108.0 | ~850 |

The remaining gap at M = 8 is bytes: NVFP4 stores 4.5 bits per weight (FP8 scale per 16) against 4.125
for int4 with a 16-bit scale per 128.

**Two traps.** FlashInfer JIT-links its sm_120 FP4 module with `-L$CUDA_HOME/lib64 -lcudart`, and the pip
`nvidia/cu13` tree the launcher uses as `CUDA_HOME` has only `lib/libcudart.so.13`: the link fails. Link it
once with `LIBRARY_PATH` pointing at a directory holding `libcudart.so -> …/lib/libcudart.so.13`; the module
is then cached under `~/.cache/flashinfer/<version>/120f/cached_ops/fp4_gemm_cutlass_sm120` and loads on every
boot. And set `MAX_JOBS` for a first boot that JIT-compiles: a launcher started with a clean environment let
ninja run one nvcc per CPU thread (20) next to the model load, which exhausted 61 GB of RAM.

**Checkpoint.** A LoRA finetune (r = 16, attention, GDN `out_proj` and MLP) was merged into its bf16 base
and quantized on the CPU, tensor by tensor, with a re-implementation of ModelOpt 0.47's NVFP4 weight
quantization (global scale `amax × fl32(1/2688)`; one global amax shared by {q, k, v}, {gate, up} and
{in_proj_qkv, in_proj_z}). On the base weights it reproduces the base's public ModelOpt NVFP4 build byte for
byte (984 M packed bytes, 123 M block scales, all 401 global scales); the activation `input_scale`s are
taken from that build. 4.3 minutes, 10 GB of RAM, no GPU.

| Finetune on one RTX 5090 | W4A16 (Marlin) | NVFP4, vLLM CUTLASS¹ | NVFP4, FlashInfer CUTLASS + bf16 embed UVA |
|---|---|---|---|
| Cold time to first token, 2k / 8k / 20k / 50k prompt (s) | 0.49 / 1.99 / 5.20 / 14.21 | 0.13 / 0.56 / 1.64 / 5.45 | 0.14 / 0.57 / 1.61 / 5.38 |
| Prefill at 2k / 8k / 50k (tok/s) | 4,255 / 4,155 / 3,542 | 17,055 / 15,062 / 9,336 | 15,928 / 14,678 / 9,451 |
| Decode time per speculative step, short / mid / long context (ms) | 12.7 / 15.4 / 18.0 | 19.6 / 22.3 / 24.5 | 13.7 / 16.4 / 19.1 |
| Tool-call round of an agent session, time to first token (s) | 0.82 | 0.32 | 0.28 |
| Aggregate decode, 4 / 8 parallel 1k-token requests (tok/s) | 339 / 460 | 302 / 419 | 377 / 721 |
| Engine VRAM, nvidia-smi (GiB) | 22.6 | 24.8 | 22.2 |
| 104-case task suite (private) / GSM8K n = 500 | 88 / 0.954 | — | 91 / 0.944 |

¹ Same quantization of the base model, not the finetune: speed only. Medians of 2–5 runs per cell; the
mid/long decode rows average prompts of 8–20k and 32–50k tokens. Aggregate decode varies ±8 % between
identical runs.

---

<a id="upstream"></a>
## Upstream HyperQwen

Everything from here on is the README of [syv-ai/HyperQwen](https://github.com/syv-ai/HyperQwen) as merged on 2026-12-09. It
describes upstream's own tracks, made for 24 GB cards like the RTX 3090; its badges, Docker image and issue links point there.

<div align="center">

<h1>HyperQwen</h1>

<p><b>Large Qwen models, served fast on the GPUs people actually own.</b></p>

<p>
<a href="#models">Models</a> · <a href="#install"><b>Install</b></a> ·
<a href="#hardware">Hardware</a> · <a href="#tools">Tools</a> ·
<a href="#help">Help</a> · <a href="#support-hyperqwen">Support</a>
</p>

<p>
<a href="https://github.com/syv-ai/HyperQwen/actions/workflows/docker-image.yml"><img alt="docker image" src="https://github.com/syv-ai/HyperQwen/actions/workflows/docker-image.yml/badge.svg"></a>
<a href="https://github.com/syv-ai/HyperQwen/actions/workflows/patch-integrity.yml"><img alt="patch integrity" src="https://github.com/syv-ai/HyperQwen/actions/workflows/patch-integrity.yml/badge.svg"></a>
<a href="https://github.com/syv-ai/HyperQwen/pkgs/container/hyperqwen"><img alt="ghcr.io" src="https://img.shields.io/badge/ghcr.io-syv--ai%2Fhyperqwen-2496ED?logo=docker&logoColor=white"></a>
<a href="https://github.com/vllm-project/vllm"><img alt="vLLM 0.34.0" src="https://img.shields.io/badge/vLLM-0.34.0-5C3EE8"></a>
<a href="LICENSE"><img alt="Apache 2.0" src="https://img.shields.io/github/license/syv-ai/HyperQwen"></a>
<a href="https://github.com/syv-ai/HyperQwen/stargazers"><img alt="stars" src="https://img.shields.io/github/stars/syv-ai/HyperQwen?style=flat"></a>
<a href="https://ko-fi.com/mhenrichsen"><img alt="support on Ko-fi" src="https://img.shields.io/badge/Ko--fi-support%20GPU%20time-FF5E5B?logo=kofi&logoColor=white"></a>
</p>

<a href="docs/media/demo.mp4"><img src="docs/media/demo.avif" alt="HyperQwen on one RTX 3090: one request against stock vLLM, replayed from recorded token arrivals, then 64 requests at once" width="100%"></a>

<sub>One request against stock vLLM, replayed in real time from recorded token arrivals, then 64 at once.
<a href="docs/media/demo.mp4">1080p60 MP4</a> · <a href="bench/demo">how it is made</a></sub>

</div>

**Two Qwen models on one 24 GB consumer GPU, behind an OpenAI-compatible API with key auth.** On an RTX 3090,
Qwen3.8-27B decodes 127 tok/s for one user and ~1,035 tok/s over 64 requests, with up to 240k tokens of context;
Qwen4-35B-A3B decodes 230 tok/s for one user on prose (400 to 650 on code and math) and about 2,820 tok/s over 96 requests. Underneath it is vLLM with a patch series and a model-preparation
pipeline on top.


## Models

<a id="which-setup-do-i-want"></a>

<details open>
<summary><b>Qwen3.8-27B</b> · five setups, up to 240k tokens of context</summary>

| Setup | Made for | Change in `.env` | Start with | On one RTX 3090 at 250 W |
| --- | --- | --- | --- | --- |
| **A · batch** | API backends, pipelines, 8+ requests at once | nothing | `--profile batch` | ~1,035 tok/s aggregate at 64 concurrent |
| **B · single** | one or a few people chatting | nothing | `--profile single` | 127 tok/s single stream, 64k context |
| **C · reproduction** | answers that quote the prompt: code edits, RAG, rewrites, translation | add `DFLASH_TOKENS=15` | `--profile single` | 381 tok/s while quoting, at 4 slots and 56k |
| **D · long context** | prompts up to 150k tokens | `SPEC=mtp` and `CTX=long` | `--profile single` | 150k context, ~95-100 tok/s |
| **E · huge context** | 200k tokens and beyond | add `CTX=huge` | `--profile single` | 240k context, 67 tok/s mixed and 164 while quoting |

[Which setup do I want?](docs/setups.md) · [single-user/](single-user/) · [batch/](batch/) ·
[the numbers behind the table](docs/setups.md#the-numbers-behind-that)

</details>

<details open>
<summary><b>Qwen4-35B-A3B</b> · three modes, its own track on a newer vLLM</summary>

| Mode | Made for | Start with | On one RTX 3090 at 270 W |
| --- | --- | --- | --- |
| **conc** | API backends, pipelines, many requests at once | `MODE=conc` | about 2,820 tok/s over 96 requests |
| **mtp** | one user, the fastest single answer | `MODE=mtp` | 230 tok/s on prose, 400-408 on math and code, 589 on HumanEval problems |
| **dflash** | one user's code, edits and worked math | `MODE=dflash` and a 0.8 GB drafter | 200 tok/s on prose, 393-451 on math and code, 657 on HumanEval problems |
| **long prompts** | prompts of tens of thousands of tokens, one request up to 320k (1M with paging) | `MML=32768 SEQS=4` in front of `conc` or `mtp` | a 26k-token prompt starts to answer after 5 s, then 186 tok/s (conc) or 260 tok/s (mtp); 126k tokens: 24 s, then 180 or 342 tok/s; 320k tokens (conc, `MML=327680 SEQS=1 KVM=3600000000`): 66 s, then 170 tok/s; 1M tokens (conc, `HQ_MOE_MANAGED=1 MML=1048576 SEQS=1 KVM=11600000000`): 14 min, then 27-35 tok/s |

[Qwen4 quick start](qwen4/README.md#quick-start) · [results, and field reports from other cards](qwen4/README.md#results) ·
[how it is built](qwen4/README.md#stack)

</details>

Each model has its own install below; a card runs one model and one mode at a time.

## Install

<a id="quick-start"></a>

### Qwen3.8-27B · Docker

```bash
git clone https://github.com/syv-ai/HyperQwen && cd HyperQwen
cp .env.example .env                      # PowerShell: Copy-Item .env.example .env

docker compose --profile single up -d     # one or a few people chatting
docker compose --profile batch  up -d     # API backend, many concurrent requests
```

First start pulls the image (9.5 GB) and requantizes the model (~20 GB, once,
into `./models`), then serves on `:18020`. One GPU runs one mode at a time.
While the model downloads, compose shows `prepare-1 Waiting` and the server
container stays at `Starting`; on a slow link that is tens of minutes, not a hang.
Follow it with `docker compose logs -f prepare` (then `make logs` for the server).
The model needs one card with 24 GB or more, or two cards together: on 16 GB or smaller cards, see
[docs/multi-gpu.md](docs/multi-gpu.md) before the first start.

- **Before exposing it** — compose publishes the port on `127.0.0.1` only (`BIND` in `.env`, default `127.0.0.1`), so another machine cannot reach it until you set a key and `BIND=0.0.0.0`; outside a container, no key means the server binds `127.0.0.1` only:
  `echo "VLLM_API_KEY=$(openssl rand -hex 24)" >> .env && echo BIND=0.0.0.0 >> .env`
- **Linux** — Docker CE with the NVIDIA Container Toolkit, not the snap Docker;
  `sudo docker run --rm --gpus all ubuntu nvidia-smi` should list your cards first
  ([docs/docker.md](docs/docker.md)). No Docker: [docs/install.md](docs/install.md)
- **Docker Desktop on WSL2** — keep `VLLM_WSL2_ENABLE_PIN_MEMORY=1` in `.env`, or
  the V2 runner aborts with `RuntimeError: UVA is not available`
- **No compose, or no Docker at all** —
  [docs/docker.md](docs/docker.md#plain-docker-no-compose) ·
  [docs/install.md](docs/install.md)

[Full quickstart](docs/quickstart.md) · [Bare-metal venv](docs/install.md) ·
[Native Debian 13](docs/debian-13-native.md) · [Docker details and WSL2](docs/docker.md)

### Qwen4-35B-A3B · Docker

An image of its own: Qwen4 needs a newer vLLM than the one above.

```bash
git clone https://github.com/syv-ai/HyperQwen && cd HyperQwen

docker compose -f qwen4/docker-compose.yml up -d             # API backend, many concurrent requests
MODE=mtp docker compose -f qwen4/docker-compose.yml up -d    # one user, the fastest single answer
```

First start gets the image and the checkpoint (43 GB, once, into `./models`), then serves `qwen4` on
`127.0.0.1:8000`. One GPU runs one mode at a time. What it needs, the third mode, long prompts, how to expose it
and the install into a venv: [Qwen4 quick start](qwen4/README.md#quick-start).

## Hardware

| Supported hardware | Guide |
| --- | --- |
| **RTX 3090 · 24 GB**, the reference card behind every number on this page | [Install](#install) · [native Ubuntu notes](docs/ubuntu-3090.md) |
| **Other cards with 24 GB or more**: RTX 4090, RTX 5090, RTX A5000, L40S, RTX PRO Blackwell | [Results from other hardware](docs/reproductions/README.md#results-from-other-hardware) |
| **Two or four smaller cards**: 2x RTX 3060 12 GB, 4x RTX 3060 Ti 8 GB, 16 GB and 20 GB pairs | [More than one GPU](docs/multi-gpu.md) |
| **RTX 2080 Ti 22 GB** (Turing) | [Turing launcher](docs/turing.md) |
| **Data-centre cards**: A800, H200, CMP 170HX | [Results from other hardware](docs/reproductions/README.md#results-from-other-hardware) |
| **Windows** | Docker Desktop on WSL2: [Quickstart](docs/quickstart.md) · [RTX 4090 under WSL2](docs/wsl2-4090.md) |
| **Qwen4-35B-A3B**: RTX 3090, RTX 3090 Ti, RTX 4090, RTX 5090 | [Qwen4 results and field reports](qwen4/README.md#results) · [other cards and shared cards](qwen4/README.md#on-other-cards-and-shared-cards) |

Set the power limit before you compare numbers: the Qwen3.8-27B rows are an RTX 3090 at 250 W, the Qwen4-35B-A3B
rows one at 270 W.

## Tools

Works with **OpenCode** and with any agent, app or SDK that speaks the OpenAI API. Tool calling is on for both
models.

| | Base URL | Model name |
| --- | --- | --- |
| Qwen3.8-27B | `http://127.0.0.1:18020/v1` | `qwen3.8-27b` |
| Qwen4-35B-A3B | `http://127.0.0.1:8000/v1` | `qwen4` |

[Client setup](docs/clients.md) · [A first request](qwen4/README.md#quick-start)

## Help

<a id="documentation"></a>
<a id="roadmap-more-qwen-models-more-cards"></a>

[All guides](docs/README.md) · [Gotchas](docs/gotchas.md) ·
[Report a field test](https://github.com/syv-ai/HyperQwen/issues/new?template=field-report.yml) ·
[Benchmarks](docs/benchmarks.md) · [Quality](docs/quality.md) · [How it works](docs/optimizations.md) ·
[Patches](PATCHES.md) · [Roadmap](docs/roadmap.md)

## Field tests wanted

Every number above is one RTX 3090. Every row for any other card came from someone else running the harness,
so the ask is a protocol rather than "try it and let us know": about 30 minutes on one GPU, most of it
unattended, then a [field report](https://github.com/syv-ai/HyperQwen/issues/new?template=field-report.yml).
You get the run published in [docs/reproductions/](docs/reproductions/README.md) with your raw output and
credit.

[The protocol and the cards most wanted](docs/field-tests.md)

## Support HyperQwen

One RTX 3090 is the whole hardware budget behind these numbers.
[ko-fi.com/mhenrichsen](https://ko-fi.com/mhenrichsen) buys hours on cards this project does not own, and those
runs get written up like any other reproduction. Rather give hardware? A box we can reach, or credits: open an
issue titled "compute offer".

[Apache-2.0 license](LICENSE)
