<div align="center">

<h1>HyperQwen</h1>

<p><b>Large Qwen models, served fast on the GPUs people actually own.</b></p>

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

**Today:** [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) on a single 24 GB
consumer GPU with vLLM — 150k token context and an OpenAI-compatible API with key
auth, in two ready-made modes. On an RTX 3090 at 250 W: 127 tok/s single-stream
in single-user mode, ~1,035 tok/s aggregate decode at 64 concurrent in batch mode,
and 381 tok/s when the answer quotes its own prompt.

**Where it is going:** more Qwen models, more classes of card. What this repo
really is, under the serving setup, is a patch series against a pinned vLLM plus
a model-preparation pipeline — requantized heads, a calibrated draft vocabulary,
speculation that drafts out of the prompt. Most of that is not specific to one
checkpoint or one card; it is just that one checkpoint and one card are what has
been measured to death. See [Roadmap](#roadmap-more-qwen-models-more-cards) for
what is and is not portable yet, and
[Field tests wanted](#field-tests-wanted) if you have half an hour on a GPU we
have never touched.

## About this fork

This is a personal fork of [syv-ai/HyperQwen](https://github.com/syv-ai/HyperQwen),
based on its `main` of 2026-11-29 (68 commits behind on 2026-12-05; upstream has ported the series to vLLM 0.34 itself since, and this
fork keeps its own port until the two are merged). It runs one Qwen3.8-27B + DFlash2 setup on a
single RTX 5090 (W4A16 until 2026-11-29, NVFP4 since; see below), and since 2026-12-04 [Qwen4-35B-A3B](qwen4-5090/README.md). Everything else in this README describes upstream; the badges,
Docker image and issues links point there too, and nothing here is built or
published as an image. What the fork adds on top:

| Change | What it does | Measured |
|---|---|---|
| **[Qwen4-35B-A3B](qwen4-5090/README.md)** (`qwen4-5090/`, own venv, own patches) | Qwen's 35B mixture-of-experts model on one 32 GB card: NVFP4 experts, fp8 KV cache, DFlash2 draft, images, tool calls, 128k context (`CONTEXT=256k` for 256k). The installer takes vLLM's Qwen4 build from the official image and applies 13 patches, nothing is compiled. [Quick start](qwen4-5090/README.md#quick-start) | One RTX 5090, from a fresh install: 27 GiB VRAM, 303 tok/s in English chat, 533–595 in code and maths (8-bit build: 25 GiB, 385, 653–756), 50,000-token prompt in under 3 s, GSM8K 97.3 %. [Benchmarks](qwen4-5090/README.md#numbers-behind-the-picture) |
| **vLLM 0.34.0 port** of the patch series | 61 patches moved to v0.34.0 (44 clean, 17 resolved), 8 retired because 0.34 no longer needs them (Marlin int8-activation patches and `marlin-tune-table` with W4A8 gone, the V1 sampler patch, `dflash2-prewarm`, two that are upstream now). Qwen3.5 on CUDA moved to `vllm/models/qwen3_5/nvidia/`, so `embed-quant`, `embed-uva` and `mtp-draft-vocab` edit those files too. `INT8_ACT` now stops the launcher; batch mode defaults to W4A16. | One RTX 5090, single-user DFlash2 profile only: [docs/vllm-0.34.md](docs/vllm-0.34.md) |
| **`MM_IMAGES`** in `launcher_common.sh` | Images per prompt (default 1). At the fixed count of 1, a second image anywhere in the chat history was an HTTP 400. The encoder budget is per token, so a higher count costs no startup VRAM. | — |
| **fp8 KV with the DFlash2 drafter on `TRITON_ATTN`** (`spec-decode-scratch-within-budget`) | The fp8 route from [docs/long-context.md](docs/long-context.md) (`--kv-cache-dtype fp8`, `TRITON_ATTN` on target and drafter) died at engine init on 0.34 with `int4 3D scratch plan geometry disagrees with the builder's`: the shared scratch plan uses the target's geometry (4 KV heads × 256), the drafter's builder has 8 × 128. The kernels index the scratch from the layer's own head size, so the check now only requires the plan's rows to be wide enough. | RTX 5090, `KV_MEM=4.6e9`: 92,104-token fp8 pool (bf16 at 7.2 GiB: 91,750) with the engine at 23.2 instead of 26.1 GB; decode time per step equal at 2k and +2–2.5 % at 20k/50k against bf16 on `FLASH_ATTN` (3 clean runs each); GSM8K n=500 0.942 vs 0.948; needle at 55k 3/3 |
| **sm_120 prefill launch** (`sm120-prefill-attn-tiles`, `VLLM_SM120_PREFILL_TILES`, off by default) | With the fp8 pool the 16 head-256 attention layers run Triton unified attention, and on sm_120 prefill got vLLM's decode-shaped default launch (BLOCK_M 16 = 2 query tokens per program at 6 q heads per KV head, 32-token KV tiles); upstream's tuned launch (`tuned_large_head`) is B200-only. `64,32,4,2` keeps the 32-token KV tile, so the online-softmax order and the output are bit-identical. Only batches with ≥ 192 query tokens take it (below that the larger blocks are slower at 6 q heads per KV head); verify steps and split-KV decode keep their launch. | Kernel (24 q / 4 kv heads, fp8 LBNHC pool, 1,792-token chunk): 3.39 / 9.11 / 23.75 → 1.74 / 4.58 / 11.49 ms at 8k / 20k / 50k context (~90 → ~185 TFLOPS), output sha identical. End to end (fp8 KV, 600 W, exclusive GPU): 50k-token prompt 16.79 → 14.21 s (prefill 3,002 → 3,542 tok/s, level with the bf16 pool on `FLASH_ATTN`), 32k −11 %, 20k −8 %, warm 50k −29 %, decode unchanged |
| **Embed UVA for a bf16 table** (`qwen3_5-embed-uva-bf16`, `VLLM_EMBED_UVA_BF16=1` together with `EMBED_UVA=1`) | `EMBED_UVA` only moved a quantized (`weight_packed`) embedding to pinned host RAM. A ModelOpt NVFP4 checkpoint keeps `embed_tokens` in bf16 (248,320 × 5,120 = 2.37 GiB), which made it 2.1 GB larger on the card than the W4A16 build. The opt-in moves that table through the same UVA view. | PCIe Gen3 x16: gathers bit-identical; 11 µs per decode step (8 rows), 60 µs at 64 rows, 2.7 ms per 2,048-token prefill chunk (~2 % of NVFP4 prefill); NVFP4 engine 24.8 → 22.2 GiB on the card (W4A16 build: 22.6 GiB) for 2.4 GB of pinned host RAM |
| **NVFP4 (W4A4) on sm_120** — kernel choice and checkpoint recipe, no extra patch | See [NVFP4 on one RTX 5090](#nvfp4-on-one-rtx-5090). | Prefill 3–4× faster, decode step +7 %, quality held |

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

## Quick start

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

## Which setup do I want?

Three questions, and the answers are the whole of your `.env`.

```mermaid
flowchart TD
  Q1{"Who is sending<br/>the requests?"}
  Q1 -->|"an API backend, a pipeline,<br/>8+ at once"| A["<b>A — batch</b>"]
  Q1 -->|"one or a few<br/>people chatting"| Q2{"Longest prompt<br/>you will send?"}
  Q2 -->|"under 64k tokens"| Q3{"Do the answers quote<br/>the prompt back?"}
  Q2 -->|"up to 150k"| D["<b>D — long context</b>"]
  Q2 -->|"200k and beyond"| E["<b>E — huge context</b>"]
  Q3 -->|"no — normal chat"| B["<b>B — single, default</b>"]
  Q3 -->|"yes — code edits, RAG,<br/>rewrites, translation"| C["<b>C — reproduction</b>"]
```

Starting from the `.env` you copied in Quick start, which already ships **B**:

| | change in `.env` | start with | what you get |
|---|---|---|---|
| **A** | nothing | `--profile batch` | ~1,035 tok/s aggregate at 64 concurrent |
| **B** | nothing | `--profile single` | 127 tok/s single stream, 64k context |
| **C** | add `DFLASH_TOKENS=15` | `--profile single` | 381 tok/s while quoting, at 4 slots and 56k |
| **D** | `SPEC=mtp` and `CTX=long` | `--profile single` | 150k context, ~95-100 tok/s |
| **E** | add `CTX=huge` | `--profile single` | 240k context, 67 tok/s mixed and 164 while quoting |

Torn between B and C: B is the safe default, and C only pays off when the output
really does repeat the input — it trades request slots and context for it. D drops
back to MTP speculation on purpose, because DFlash2 past 64k is worth it only for
reproduction and loses to `SPEC=mtp CTX=long` about 2:1 on everything else; at E
the KVarN cache buys the context instead, so DFlash2 stays on. A needs no edit at
all — batch ignores `SPEC` and says so on startup. Every knob, and what each costs:
[single-user/README.md](single-user/README.md#if-you-are-the-only-user-do-this) ·
[batch/README.md](batch/README.md).

On a compute capability 8.6 GPU (RTX 3090-class), `SPEC=mtp CTX=long` and `SPEC=dflash2 CTX=long` run on an int8 KV cache read by the
[pth-flash-attn](https://github.com/noon-at-cgn/pth-flash-attn) kernel by default (`PTH_FA=1`, source vendored in `pthfa/`): the target and the
drafter on `--attention-backend CUSTOM --kv-cache-dtype int8_per_token_head`. That needs the package installed (the Docker image has it;
`bash pthfa/install.sh` in a venv) and the measured setup ([docs/long-context.md](docs/long-context.md#int8-kv-on-the-pth-flash-attn-kernel-pth_fa1-specmtp-or-specdflash2-with-ctxlong)).
Otherwise the arm keeps its own default, fp8 on FlashInfer on mtp and the FA2 arm below on dflash2, and `PTH_FA=0` restores it. Any other GPU,
`CTX=fast`, `CTX=huge` and batch mode are unchanged. On the native RTX 3090 (TP=1, 250 W, vLLM 0.31.0, two boots per arm, [#345](https://github.com/syv-ai/HyperQwen/pull/345)),
`SPEC=mtp CTX=long` decodes 84.7-84.8 tok/s at ~66k and 78.5 at ~100k against 75.5-75.6 and 68.8-68.9 with `PTH_FA=0` (+12.2% and +14.0%), with the same
cold TTFT at ~66k and a 1.9% smaller KV pool; the ~95-100 tok/s of row D above is the fp8 + FlashInfer arm. Only compute capability 8.6 has been run on a GPU
(3090 and 3080 here), on vLLM 0.31.0, and the kernel is forward only.

Without the kernel (`PTH_FA=0`, or a launch outside its measured setup), `SPEC=dflash2 CTX=long` runs on fp8 KV with the FlashAttention-2 plugin in `fa2/` by default (`FA2_FP8KV=1`) on an RTX 3090-class
GPU (compute capability 8.6); on any other GPU the default stays on int8 + Triton with a note, and `FA2_FP8KV=1` opts in on a 4090;
`FA2_FP8KV=0` restores the int8 + Triton arm. Native installs need `bash fa2/install.sh` once, and the launcher refuses
to start without it rather than fall back (the Docker image has it). `KV_OFFLOAD_GB` turns the default off with a note;
an explicit `FA2_FP8KV=1` refuses it, and refuses any other `SPEC`/`CTX`. The evidence is the T4 battery on the native
3090 ([#153](https://github.com/syv-ai/HyperQwen/issues/153)): on 2026-10-18 (bare metal, 250 W, vLLM 0.31.0) the fp8 + FA2 arm passed every bar against the shipped int8 + Triton arm: GSM8K 0.950 vs 0.955 (n=200), perplexity +0.04%, 0 of 128 residues broken, a 20-minute soak with no restart, decode 54.0 vs 48.2 tok/s at ~66k and 48.2 vs 37.9 tok/s at ~100k (+27%), cold TTFT 75.5 vs 132.3 s and 54.7 vs 130.5 s, and a 3.3% larger pool (140,902 vs 136,429 tokens).

### The numbers behind that

| | **batch** → [batch/](batch/) | **single** → [single-user/](single-user/) |
|---|---|---|
| **best for** | API backends, pipelines, many concurrent requests | one or a few people chatting |
| **64 concurrent** (128 in / 512 out) | **~1,035 tok/s** decode, 948 e2e — ~1,222 with every layer int8 | n/a — 8 slots |
| **single stream** (C1) | 46 tok/s | **127 tok/s** — 121 on the older MTP path |
| **quoting its own prompt** | 46 tok/s | **381 tok/s** at 25k context |
| **prefill**, 1k in | ~1,810 tok/s | ~1,440 — **~1,850-1,940** with `INT8_ACT=int8` |
| **how** | 16-bit recurrent state, int8 tensor-core GEMMs | 7 drafts proposed per pass, 15 tokens verified per step off the context |

Speculation wins below ~8 concurrent users, plain batching above — earlier on long
sessions, where a speculating request reserves recurrent-state pages the pool has
few of ([measurement](docs/long-context.md)). Both modes share one install.
[Full prefill matrix](batch/README.md#prefill) ·
[how each number was won](docs/optimizations.md).

## Roadmap: more Qwen models, more cards

The name changed because the scope did. This started as "Qwen3.8-27B on one RTX
3090" and the README still reflects that, because that is the pair which has been
measured properly. The plan is to widen both axes. Being specific about what
transfers, since "supports N models" is easy to claim and expensive to be wrong
about:

**Portable already — nothing model- or card-specific in it.** The vLLM patch
series (`patches/`, one line each in [PATCHES.md](PATCHES.md)), the
KVarN long-context backend, int8 Marlin GEMM layer selection, the SSE keep-alive,
the engine stall sentinel. These are vLLM fixes that happen to have been written
here.

**Model-specific, and this is the real work.** The int8-QK prefill attention
kernel is gated on this checkpoint's exact geometry — `num_heads == 24`,
`num_kv_heads == 4`, `head_size == 256` — and falls back to FA2 for anything
else, so a new model gets correctness for free and none of the prefill win until
the gate is generalized. The 40k-token draft vocabulary is calibrated on this
model's own output distribution. The DFlash2 drafter is a per-model checkpoint.
`prepare/` assumes a head layout that only just learned to handle heads in
different shards ([#120](https://github.com/syv-ai/HyperQwen/issues/120)).

**Card-specific.** The Marlin tune tables are measured on sm86. sm120 (RTX 5090)
reproduces ([#35](https://github.com/syv-ai/HyperQwen/issues/35)); sm80 runs but
has an open speculation fault at any k
([#98](https://github.com/syv-ai/HyperQwen/issues/98),
[#72](https://github.com/syv-ai/HyperQwen/issues/72)). Multi-GPU works at TP=2
and TP=4; TP=3 and PP=3 are invalid for this model's head count, which is a
property of the checkpoint rather than a missing feature.

**What we want next.** Smaller Qwen checkpoints so 16 GB and 12 GB cards get the
same treatment rather than a shrug; a larger one for 48 GB; the EXL3 route in
[#103](https://github.com/syv-ai/HyperQwen/issues/103) as a second quantization
path. If you want a specific model or card prioritized, say so in an issue — the
order is mostly driven by who turns up with a reproduction.

## Field tests wanted

Every number above is one RTX 3090 at 250 W, shared with training jobs. Every
row for any other card came from someone else running the harness — so the ask
here is a protocol rather than "try it and let us know".

**About 30 minutes on one GPU**, most of it unattended. The harness lives in
the container, so it runs through `compose exec` — on a venv install drop that
prefix and use `python` instead of `venv/bin/python`:

```bash
sudo nvidia-smi -pl 250                 # your card's reference wattage; say which
docker compose --profile single up -d   # first start also prepares the model

docker compose exec single bash bench/run_benchmarks.sh single   # discard: a first run after a start reads 30-50% low
docker compose exec single bash bench/run_benchmarks.sh single   # keep this one — its ROW lines are the report

docker compose exec single venv/bin/hf download openai/gsm8k --repo-type dataset \
  --include "main/test-*" --local-dir bench/quality-data/gsm8k
docker compose exec single venv/bin/pip install pyarrow   # only on images published before 2026-09-21
docker compose exec single venv/bin/python bench/quality_battery.py mycard --gsm-only
```

`mycard` is a label you choose for this run (for example `rtx3090-250w`),
not a model name. Results are saved to `bench/quality-data/result_mycard.json`.
Use your service name in place of `single` when testing another Compose profile.

Then open a
[field report](https://github.com/syv-ai/HyperQwen/issues/new?template=field-report.yml).
The form asks for the six things that make two runs comparable — card, power
cap, driver, OS or container, commit, which setup letter — because without them
a number cannot honestly be put next to the row above it. Ran something
narrower, or with your own client? Post it anyway and say what you skipped; it
gets listed as an independent report instead of a table row, which is what
happened to most of
[docs/reproductions/](docs/reproductions/README.md#results-from-other-hardware).

**Most wanted, in order.** Several of these already have a thread with someone's
hardware in it — check before you duplicate, and add to theirs if it matches:

| | why it is worth your GPU hour |
|---|---|
| **sm90** — H100, H200 | The only architecture here with no datapoint at all. |
| **sm80** — A100, A30, CMP 170HX | Two owners are mid-bisect on a speculation fault that only their cards produce ([#98](https://github.com/syv-ai/HyperQwen/issues/98), [#72](https://github.com/syv-ai/HyperQwen/issues/72)). A third sm80 box would separate the card from the build. |
| **Four Ampere cards** | Four sm120 cards are measured ([#105](https://github.com/syv-ai/HyperQwen/issues/105)); nobody has run four 3090s, and two of them already give *less* aggregate throughput than one ([#135](https://github.com/syv-ai/HyperQwen/issues/135)). |
| **12 GB cards, on the harness** | Two 3060s do serve this model ([#68](https://github.com/syv-ai/HyperQwen/issues/68)), reported with their owners' own clients — so the numbers cannot be set against the rows above. A harness run on that pair is most of what decides whether smaller Qwen checkpoints are worth preparing. |
| **vLLM 0.34.0** ([docs/vllm-0.34.md](docs/vllm-0.34.md); 0.33.0 in [docs/vllm-0.33.md](docs/vllm-0.33.md), 0.32.0 in [docs/vllm-0.32.md](docs/vllm-0.32.md), 0.31.0 in [docs/vllm-0.31.md](docs/vllm-0.31.md), 0.30.0 in [docs/vllm-0.30.md](docs/vllm-0.30.md), 0.29.0 in [docs/vllm-0.29.md](docs/vllm-0.29.md)) | The pin this branch carries. The 0.34 port is measured on one RTX 5090 with the single-user DFlash2 profile only (see its notes); the 3090, 4090 and Turing measurements are 0.33.0's. |

**What you get:** the run published in
[docs/reproductions/](docs/reproductions/README.md) with your raw output and
credit, the gotchas your platform exposes written into
[docs/gotchas.md](docs/gotchas.md), and an honest account of what your hardware
does badly — historically the more useful half.

**Rather give hardware or money than time?** A box we can reach, or credits:
open an issue titled "compute offer". Otherwise
[ko-fi.com/mhenrichsen](https://ko-fi.com/mhenrichsen) buys hours on cards this
project does not own, and those runs get written up here like any other
reproduction.

## Documentation

Everything that used to be in this README, in the folder it belongs to.

**Running it**

| | |
|---|---|
| [batch/](batch/) · [single-user/](single-user/) | The two serving modes: full benchmark tables, every env knob, systemd units. |
| [docs/install.md](docs/install.md) | The bare-metal venv install, for when you are not using the container. |
| [docs/docker.md](docs/docker.md) | The container image, and an independent WSL2 reproduction. |
| [docs/clients.md](docs/clients.md) | Pointing coding agents and OpenAI-protocol clients at the server. |
| [docs/multi-gpu.md](docs/multi-gpu.md) | What transfers to a second card, and which tensor-parallel shapes this model allows. |
| [docs/third-party-checkpoints.md](docs/third-party-checkpoints.md) | Serving a checkpoint other than the base model, and what has to be re-prepared. |

**How it works, and how fast**

| | |
|---|---|
| [docs/optimizations.md](docs/optimizations.md) | Every optimization in full: why it was needed, what it measured, which patch implements it — including what each step buys in tokens per second, the two speculative-decoding modes, and the lookup drafter. |
| [docs/benchmarks.md](docs/benchmarks.md) | The comparison against ninfer-3090, and quality per configuration. |
| [docs/quality.md](docs/quality.md) | IFBench, perplexity and GSM8K per configuration. |
| [docs/long-context.md](docs/long-context.md) | 262k context with the KVarN 4/2-bit KV cache, `CTX=huge` with DFlash2 at 240k, vLLM's own per-token-head KV modes, the int8 KV route on the pth-flash-attn kernel (`PTH_FA=1`, `SPEC=mtp` or `SPEC=dflash2` at `CTX=long`), and the experimental int4 route. |
| [docs/reproductions/](docs/reproductions/README.md) | Other people's hardware running this stack, reports and full write-ups. |
| [docs/gotchas.md](docs/gotchas.md) | Things that each cost us hours — read before debugging something that looks like a vLLM bug. |

**Building it**

| | |
|---|---|
| [PATCHES.md](PATCHES.md) | One line per patch in `patches/`: what it does, its upstream reference, and what retires it. |
| [docs/spec-decode-scratch-token-units.md](docs/spec-decode-scratch-token-units.md) | Why the speculative-decode scratch buffer is sized in tokens, and the int4 MQ-3D verify kernel — the design notes behind two of the patches. |
| [prepare/](prepare/) | The one-time model-preparation scripts (also `docker compose run --rm prepare`). |
| [drafter/](drafter/) | How the draft vocabulary, the int4 drafters and the DFlash2 requantization were built — including what did not work. |
| [kvarn/](kvarn/) | The KVarN 4/2-bit KV cache port. |
| [fa2/](fa2/) | The fp8-KV FlashAttention-2 source port (optional; `bash fa2/install.sh` builds it, `FA2_FP8KV=1` selects it). |
| [pthfa/](pthfa/README.md) | The vendored source of [pth-flash-attn](https://github.com/noon-at-cgn/pth-flash-attn) v0.1.0, the int8-KV attention kernel (optional; `bash pthfa/install.sh` builds it, `PTH_FA=1` selects it, and it is the default for `SPEC=mtp CTX=long` and `SPEC=dflash2 CTX=long` on a compute capability 8.6 GPU). |
| [xgrammar/](xgrammar/) | A source build of xgrammar with the bounded-string fix for Qwen tool calls (`bash xgrammar/install.sh`); without it a tool schema's `maxLength` drops decode to ~7 tok/s under `TOOL_STRICT=parameter`. |

## License

Apache-2.0, same as the model.
