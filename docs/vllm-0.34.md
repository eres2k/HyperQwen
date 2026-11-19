# The vLLM 0.34.0 pin

What the move from 0.33.0 to 0.34.0 changed in this repo, what was re-measured, and what it costs.

[← back to the main README](../README.md)

## Dependencies

`vllm==0.34.0`. torch stays at 2.14.0, Triton at 3.8.0 and transformers at 5.19.0 (0.34.0 accepts below 5.23).
`flashinfer-python` moves from 0.7.2.post1 to 0.7.3, so `flashinfer-cubin` follows it to 0.7.3. 0.34.0 requires
`huggingface_hub>=2.0.0`: `docker/requirements.txt` pins 2.4.0 (it held 1.32.0). The patched xgrammar build
(`xgrammar/install.sh`) builds unchanged.

## The Qwen3.5 model moved (read this first)

On CUDA, 0.34.0 serves Qwen3.5 from a new implementation, `vllm/models/qwen3_5/nvidia/` (#51012: eager modelling
with breakable CUDA graphs and explicit fused kernels, no torch.compile). `vllm/model_executor/models/qwen3_5.py`
and `qwen3_5_mtp.py` are still there, but only ROCm and CPU load them. A patch against those files applies cleanly
and then does nothing on an NVIDIA card. Three did that:

- `qwen3_5-embed-quant`: without its two arguments the embedding is a plain `VocabParallelEmbedding`, and every
  checkpoint this repo prepares (`prepare/quant_embed.py`) refuses to load: "There is no module or parameter named
  'embed_tokens.weight_packed' in Qwen3_5Model". The patch now edits both copies.
- `qwen3_5-embed-uva` and `qwen3_5-mtp-draft-vocab`: the same edits in `nvidia/model.py` and `nvidia/mtp.py`.

`patches/check_vllm_series.sh` and `verify.sh` cannot see this class of problem (the hunks do apply), and
`scripts/port-changed-signatures.py` only checks calls. The first boot is what found it. The GDN layer
(`qwen_gdn_linear_attn.py`), the attention backends, the vision tower and the drafter are still shared with the
new model, so the patches on them take effect.

The launchers' `--compilation-config` still names `custom_ops`; the new model ignores it ("Op 'rms_norm' not
present in model" at boot). It stays for the drafter, which is still compiled.

## Patch series

61 topics (57 in the series, 4 KVarN), rebuilt as one commit per topic on v0.33.0 (the rebuilt branch reproduces
the 0.33 venv's patched files byte for byte), then replayed onto v0.34.0: 44 applied clean, 17 were resolved by
hand and 8 are retired. `scripts/port-changed-signatures.py` reports 0 calls that no longer bind (130 checked) and
`scripts/port-removed-names.py` 0 removed names; both found one problem each before the fixes below.

Retired:

- `marlin-int8-layer-select`, `marlin-int8-negative-scales`, `marlin-int8-asym-zp`: #65542 removed 8-bit
  activations from Marlin ("rely on Humming"), so `VLLM_MARLIN_INPUT_DTYPE` is gone. `INT8_ACT` now stops the
  launcher with a message instead of booting W4A16 while reporting W4A8, and batch mode's default is W4A16.
- `marlin-tune-table`: the sm86 tile table routes through a standalone build of the 0.27.1 Marlin source, whose
  op signature carried the removed activation scales.
- `sampler-small-topk-fast-softmax`: its fast path was gated on the V1 sampler's `top_k_max`; #63373 removed
  Model Runner V1 and its sampler. The V2 runner never passed `k_max`, so it was already a no-op on 0.33.
- `dflash2-prewarm`: #65488 fixed the DFlash input kernel's block at 128, so there is one variant to compile.
- `quant-scale-view-preserve-pages`: 0.34.0 carries the fix (#64141's views are no longer filled).
- `vllm-pr64137-logits-stats-no-specialize`: #64137 is in 0.34.0.

Re-cut where upstream moved code (each patch's `Cut-against` says how):

- `dflash2-lookup-drafting`: #64357 runs the drafter's post-load hook after the quant method has repacked
  `weight_packed` for Marlin, so unpacking the W4A16 K/V rows there would read the Marlin layout (wrong drafts,
  correct output, collapsed speed). `stash_dense_kv_rows()` now unpacks them at the end of `load_weights`, as 0.33
  effectively did. The draft-logit cache is a `DraftLogitsCache` (#63205) and the point-mass kernel indexes its rows;
  `DraftTokensHandler` keeps drafts per request and is sliced to `num_draft`; `VLLM_DFLASH2_GRAPH_BOTH` adds the
  short query length to the graph manager's query-length map.
- `dflash2-ngram-chains`: the chain step reuses `_store_hidden_states` / `_precompute_context_kv`.
- `gdn-ba-pad-small-m`: the padded `in_proj_ba` GEMM runs inside #64425's aux-stream overlap.
- `dflash-context-capacity`: the check moved with the draft config setup to `speculator_config.py`.
- `spec-sampler-prewarm`: the `use_v2_model_runner` gate is gone (every runner is V2); with it, the warm-up
  would have been skipped without a word.
- `marlin-repack-staged-sm80`: the staged repack no longer passes `is_a_8bit`.
- `gdn-multi-prefill-checkpoints`, `terminal-request-progress`, `vllm-pr40371-prompt-progress`,
  `async-mamba-kv-sizing`, `auth-deny-default`, `spec-decode-scratch-within-budget`, and the four KVarN patches:
  re-anchored beside upstream changes, no behaviour change.

## Acceptance

One RTX 5090 (32 GB, driver 595.99), the served Tricorder v7 checkpoint (W4A16, int4 GPTQ lm_head, quantized
embedding), `SPEC=dflash2 CTX=fast VISION=1 MAX_LEN=65536`, `VLLM_DFLASH2_LOOKUP=1`, the Nexus launch flags
(`--enable-sleep-mode --scheduling-policy priority`), both images booted alternately on one port in one session,
2026-11-19. Only this single-user profile was run; batch, `CTX=long/huge`, MTP, LSA and KVarN were not booted.

- **Boot:** first boot 275 s (69 s drafter compile, ~150 s of FlashInfer 0.7.3's managed autotune, both cached
  in `~/.cache`); later boots 90 s against 70-80 s on 0.33.0. KV pool 91,750 tokens on both.
- **Function:** chat, thinking with the `reasoning` field, a streamed-parser tool call with a `maxLength`
  parameter, the vision probe ("NEXUS 42", red), sleep level 1 (4.6 s) and wake (1.3 s, same output after).
- **Speed** (`hq-bench/bench.py`, same window, 0.33.0 → 0.34.0): chat T=0 280.5 → 273.2 tok/s, T=0.6 270.1 →
  278.7 (both inside run-to-run spread), code edit 562 → 562 (DFlash2 lookup: 7.84 tokens per step on both),
  prefill 8k/32k/54k 3992/3676/3397 → 4112/3775/3487 tok/s (+3%), concurrency 4/8 636/879 → 657/919 tok/s
  (+3-5%), TTFT 90 → 100 ms.
- **Numerics:** teacher-forced prompt logprobs over 9,039 tokens of four texts. 0.33.0 against itself on a
  second boot: identical. 0.34.0 against 0.33.0: top-1 agreement 98.6%, mean |Δ logprob| 0.024 nats, max 0.64.
  That is the size of a different kernel order, which #51012's fused Qwen3.5 path is, not a broken layer; but
  greedy text now diverges from 0.33's within a few hundred tokens.
- **LoRA Lab 104-case suite** (temperature 0, thinking on, straight to the engine): 0.33.0 91, 0.34.0 88, twice,
  identical. 5 cases lost and 2 gained; in three of the lost ones the reasoning is coherent but runs past the
  suite's 4,000-token cap (0.33.0 hit the cap on one of them too). 3 of 104 is about one standard deviation of
  this suite.
