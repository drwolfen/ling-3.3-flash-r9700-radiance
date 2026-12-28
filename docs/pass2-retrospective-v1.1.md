# Pass 2 Retrospective (`v1.1.0`) & `v2.0.0` DSpark Blueprint

## Pass 2 Outcomes Summary

1. **Multi-Seq CSA Sparse Prefill Fixed (`bailing_hybrid.cpp` + `bailing_hybrid_arch_test.cpp`):**
   - Lifted the `S_call > 1 && sub > kCsaTileRows (512)` refusal via a deduplicated `TilePlan::csa_cu[]` table (`kMaxCsaCu=16`, `kTileStride=(32*2+16)*4`).
   - Verified with new `S=2` (`seq0=600, seq1=40`) test inside `ling33_csa_dense_sparse_and_tiled_prefill_steps` (**`14,457/14,457`** checks across 23 cases PASS).
2. **Activation Arena Reorder Verified Safe — Why Peak Stayed `4.49 GiB`:**
   - Moved `if (s.has_csa)` before `prefill_decomp` & `output.declare`. CPU parity oracle matched `v1.0.0` bit-for-bit (zero aliasing).
   - Startup log revealed exact arena breakdown:
     - `32 tok`: **`19.66 MiB`** (lends **`7.89 GiB` / `2,088` slots**!)
     - `256 tok`: `682.71 MiB` | `1024 tok`: `1.03 GiB` | `4096 tok`: `2.21 GiB` | `8192 tok`: `3.79 GiB` | `16384 tok`: `4.02 GiB` | `32768 tok` peak: **`4.49 GiB`** (`fixed: 127.00 KiB`)
     - Prefill staging ring (3 levels): `3.41 GiB` + `48.75 MiB` scratch -> `7.95 GiB` charged to budget.
   - Because `16384` tokens already occupies `4.02 GiB` (peak driven by `32K` chunking, not CSA lifetime), `3,190` perm / **`5,989` total decode expert slots/card** remained unchanged. Settled free VRAM (`683.53` / `815.36 MiB` vs `490.39 MiB` target) reflects allocator granularity (`neither pool could address another byte`), leaving no easy slack without shrinking `max-num-batched-tokens` below `32768` (which would hurt prefill!).
3. **Hesitation Calibration (`hes=3@384` Won Decisively):**
   - Adding `content_preview` to `bench_ling32_decisiveness.py` uncovered the true root cause of `arch_tradeoff` scoring `ok=False`:
     - Under `hes=3@384`, **5/5 configs gave decisive PostgreSQL answers with 2 concise reasons** (`"PostgreSQL.\n\n1. ..."` / `"**Recommendation: PostgreSQL.**"`), missing only the literal substring check `("use ", "choose ", "recommend ", "pick ", "go with ")`.
   - Testing `hes=5@768` made things dramatically worse: `4/6` ×4 / `3/6` ×1, wall **`+48% to +76%` slower**, reasoning **`+88% to +191%` longer**, `4/5` `arch_tradeoff` runs hit `finish=length` (`len=0`), and `debug_c` hit `finish=length` on all 5 configs!
   - Decision: keep `RADIANCE_THINK_HESITATION_MAX_NGRAM_REPEAT=3`, `RADIANCE_THINK_HESITATION_MIN_TOK=384`.
4. **Why `1,146`-Token Prompt Reported `warm_cached_tokens=0` (By Design):**
   - `core/mem/prefix.cpp` requires linear-state (KDA + conv) checkpoints on multiples of `checkpoint-interval` (`8192` tokens).
   - Prompts under `checkpoint-interval / 4` (`2,048` tokens) do not trigger a tail checkpoint in `scheduler.cpp`, so `1,146` tokens re-prefills cleanly in `~2.1 s` without spending a pinned `130.45 MiB` checkpoint slot.
5. **`mla_gate_slice_bf16` Selftest Dispatch Note:**
   - `mla_gate_case()` exists in `libr4d/r4d_selftest.cpp:36844`, yet `--case mla_gate_slice_bf16` reports `skip mla_gate_slice_bf16 -- no smoke case` because it is not wired into the `sel("...")` dispatch table. Wiring that single line is a clean low-risk follow-up for `v2.0.0`.
6. **Git Shallow-Clone Lesson:**
   - Forking locally from a shallow repo (`ling32-radiance`) carried a `.git/shallow` boundary (`4392c4f1` -> missing `4d815b69`), blocking push to a fresh empty GitHub repo. Unshallowing from `origin` (`ling-3.2-flash-r9700-radiance`) resolved it cleanly in 33 s.
7. **Tooling Fixes Validated:**
   - `verify_ling33_extended.py` now captures real sysfs `temp2_input` + `power1_average` (`39` samples, `max_power=257.0 W`, peak transient `110.0°C` during sustained `32K` prefill; steady decode `47–56°C`).
   - `bench_ling33.py` sentinel tags updated to `LING33-SIGMA`.
   - Note: `bench_hermes_agentic.py` uses `--json-out`, not `--out`.

---

## `v2.0.0` Blueprint: DSpark Speculative Decoding (`LingV3ForCausalLMDSparkMLA`)

Weights already downloaded and inspected at `/mnt/fast-storage/LLM-Models/Ling-3.3-flash-dspark/` (`12 GiB` BF16, `1,204` tensors, `draft_model.safetensors`, `config.json`, `draft_model.safetensors.index.json`):

- **Architecture:** `LingV3ForCausalLMDSparkMLA` (`dspark_bundle_format: namespaced_safetensors`, v1)
  - `num_hidden_layers: 3`, `target_layer_ids: [55, 63, 71]` (taps the last 3 CSA layers!)
  - `attention_type: mla`, `swa_window_size: 2048`, `q_lora_rank: 1536`, `kv_lora_rank: 512`, `qk_nope_head_dim: 128`, `qk_rope_head_dim: 64`, `v_head_dim: 128`, `num_attention_heads: 64`, `num_key_value_heads: 64`
  - `num_experts: 128`, `num_experts_per_tok: 4`, `moe_intermediate_size: 1280` + 1 shared expert
  - `block_size: 5`, `mask_token_id: 156894`
  - `markov_rank: 256` (`dspark.markov_head.markov_w{1,2}.weight` `[157184, 256]` BF16)
  - `confidence_head_with_markov: true`, `confidence_head_pre_norm: true` (`dspark.confidence_head.proj.{weight,bias}`)
  - `dspark.target_norm.weight` `[4096]`, `dspark.target_proj.weight` `[4096, 12288]`
  - `6.43B` total / `0.58B` active parameters (excluding shared `embed_tokens` + `lm_head`).
- **Official Acceptance Length (AL, `block_size=5`, `t=1.0, p=0.95, k=20`):**
  - GSM8K `4.616`, MATH-500 `4.624`, HumanEval `4.671`, MBPP `4.608`, LiveCodeBench `4.129`, AA-LCR `4.346`, CharXiv `4.289`, MT-Bench `3.334`.
  - Projected Dual-R9700 `c=1` decode: **`~32 tok/s` -> `60–90+ tok/s`**!
- **Integration Plan for `v2.0.0` (Reusing Existing Radiance Primitives):**
  1. **Conversion (`rad-convert --reuse` + `--draft-model`):** Merge `dspark.*` weights into the existing `278.38 GiB` `.rad` via `--reuse` (no need to re-convert 69,632 trunk experts!). Quantize draft experts to `w4nl64` / `mxfp4` (~`1.5 GiB/card` TP=2) and keep `target_proj`, `kv_{a,b}`, `q_{a,b}`, `markov_w{1,2}` at `i8`/`bf16`.
  2. **Block Drafter (`arch/common/rad_block_ling_dspark.h`, modeled on `rad_block_ernie_dspark.h`):**
     - Tap `b_taps` (`[T, 3 * 4096]` BF16 `RAD_BUF_PERSIST`) after CSA layers `55, 63, 71` inside `bailing_hybrid.cpp`.
     - Context pass: `target_proj -> target_norm -> kv_a -> kv_norm -> rope -> write to 2048-tok SWA window cache`.
     - Query pass: `[anchor, 156894 x 4]` through 3 MLA+MoE stages using **windowed non-causal `mla_attn`** (`window=2048 + 5`, existing `r4d_mla` / `r4d_attn_paged_window` pattern) + shared `lm_head`.
     - Markov walk: **reuse existing `dspark_walk_step` (`libr4d/r4d_ds41_walk.hip`)** with `rank=256`, `steps=5`, `form=0`, `succ_sharded=1` (no `multimax`).
     - Optional: wire `confidence_head` (`[1, 4352]`) for adaptive verify depth.
  3. **Verify & Benchmark:** Parity check against HuggingFace/SGLang draft logits, GPU `r4d_selftest` on `dspark_walk_step`, re-run full `v2.0.0` benchmark suite on Dual R9700, confirm `0` `hipError` / `0` timeouts / `0` DMA fallbacks, publish `v2.0.0`.
