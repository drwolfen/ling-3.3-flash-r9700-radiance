# Changelog

All notable changes to `ling-3.3-flash-r9700-radiance` (forked from `ling32-radiance v3.5.0` `@77656230`, upstream [StillDeadcode/radiance](https://codeberg.org/StillDeadcode/radiance), tuned for dual AMD Radeon AI PRO R9700 `gfx1201` + dual Xeon AVX-512 hosts serving **[OBLITERATUS/Ling-3.3-flash-OBLITERATED](https://huggingface.co/OBLITERATUS/Ling-3.3-flash-OBLITERATED)**).

## [v2.3.0] - 2027-01-01

### Fixed
- **Zero Mid-Sentence `<think>` Clipping (`ca434794`):** Eliminated abrupt mid-sentence `<think>` halts on structured numeric, hex, date, identifier, and high-precision decimal reasoning without weakening anti-loop protection (`RADIANCE_THINK_HESITATION_MAX_NGRAM_REPEAT=3`, `MIN_TOK=384`):
  - **Word/CJK-Only Rule 4 Filter (`crates/rad-sample/src/sampler.rs`, `RADIANCE_THINK_HESITATION_WORD_ONLY=1` default):** Precomputes per-token vocab flags (`RAD_TOK_HAS_DIGIT`, `RAD_TOK_LEAD_WS`, `RAD_TOK_CLEAN_WORD`, `RAD_TOK_HAS_CJK`, `RAD_TOK_HAS_NL`, `RAD_TOK_THINK_SENT_PUNCT`, `RAD_TOK_THINK_SENT_DOT`, `RAD_TOK_THINK_CLAUSE_PUNCT`) and ignores non-word 4-grams (digits, hex offsets, identifiers, Markdown markers).
  - **Digit-Adjusted Rules 2 & 3:** Scales Rule 2 `distinct_max` by `non_digit / window` (floor `16`) and gates Rule 3 prose novelty on `non_digit_len >= (w.len() * 3) / 4` (or `uniq.len() <= 16`) so 1-digit-per-token math/decimal spans do not false-trip.
  - **64-Token Boundary Grace Close (`core/sample/sampler.{h,cpp}`, `RADIANCE_THINK_HESITATION_GRACE_TOK=64` default):** Separates `RAD_THINK_FREEZE_HARD` (Rule 1 / severe `uniq <= 16` collapse) from `RAD_THINK_FREEZE_HESITATION`; hesitation latches `SeqState::hesitation_trip_out` and waits for `\n`, unambiguous sentence punctuation (`!`, `?`, `。`, `！`, `？`), non-digit-preceded `.`, or Stage-2 clause punctuation (`;`, `；`, `)`, `]` at `>= 3/4` grace) up to `64` tokens before closing `</think>`.

### Changed & Baked Defaults
- **`Dockerfile` Runtime Env:** Added baked defaults `RADIANCE_THINK_HESITATION_WORD_ONLY=1` and `RADIANCE_THINK_HESITATION_GRACE_TOK=64` alongside `RADIANCE_THINK_HESITATION_MAX_NGRAM_REPEAT=3` and `RADIANCE_THINK_HESITATION_MIN_TOK=384`.
- **Unit Coverage (`crates/rad-sample/src/sampler.rs`, `tests/sample_test.cpp`):** Added `think_tok_flags_and_word_only_hesitation_filter`, `think_freeze_digit_adjusted_distinct_and_novelty`, and `TEST(think_hesitation_word_filter_and_boundary_grace_close)`.

### Verified (`Dual R9700 gfx1201`, `ca434794`, `KFD=0`, `0` Runtime Errors)
- **Think Boundary Gate (`verify_think_boundary_v230.py`):** **`10 / 10` PASS, `0 / 10` mid-sentence clips (`0%`)** across `coords` (`3,741` tok), `hex` (`3,698`), `dates` (`3,203`), `markdown` (`1,906`), `camelcase` (`4,211`), `snake_case` (`4,720`), `decimals` (`2,691`), `hesitation_bait` (`3,549` / `4,161`), and `cjk` (`1,230`).
- **Endpoint & Safety Gates:** `blackfrost_verify_endpoint.py` **`6 / 6` PASS** (`35.8 tok/s`, Vision PNG OK); `verify_cyber10_refusal.py` **`20 / 20`** (`0` refused); `bench_verbosity_iq.py` **`10 / 10`** (`42.94 tok/s`, `5,040` tok); `bench_ling32_decisiveness.py --configs quick` `low` **`5 / 6`** (`115.79 s`, `42.8 tok/s`, `hes=8`) / `high` `4 / 6` (`125.98 s`, `40.8 tok/s`, `hes=11`).
- **Agentic & Long-Context:** `bench_hermes_agentic.py` (`45.8K -> 57.8K`) warm `cache_hit=96.5%`, `36.83` med / `41.07` mean `tok/s` (`56.14` peak); `verify_ling33_extended.py` `45K` cold prefill `1,515.7 tok/s` (`29.66 s`, warm `0.72 s`, needle PASS).
- **Offline:** `cargo test --offline --workspace --release` (`0` warnings/failures, `31` `rad_sample`); `sample_test` (`9,792` checks / `135` cases in `1.80 s`); `audit_cpu_isa.py --mode portable` (`0` violations); `197` Docker CTest target suite passed.
- **Container Image (GHCR):** `ghcr.io/drwolfen/ling-3.3-flash-r9700-radiance:v2.3.0` (`:latest`, `sha256:aaf4d338b1ff74faaf08998ba6f3a31341cf12eba84b245e6f00fe6f2b571f29`).

## [v2.2.0] - 2026-12-29

> **Status:** Verified on dual R9700 `gfx1201` (`d3c04712`, `18d1da58`, `KFD=0`).

### Added & Fixed — M-RoPE CSA Fix, Vision Caching, `swscaler` Fix, `O(1)` `SchemaCache` & Complete SVG/Docs Catalog
- **M-RoPE CSA `T <= 512` & `[3, T]` Stride Fix (`18d1da58`, `arch/bailing_hybrid/bailing_hybrid.cpp`, `tests/bailing_hybrid_arch_test.cpp`):**
  - Fixed `prepare_tile_plan` / `mla_tile_pos` / `step_csa_sparse` / `dspark_*` missing `mrope_i32` buffer when sparse CSA steps have `T <= 512` and fixed non-mixed `[3, T]` `s.h_rope` stride slicing across multi-band calls (`ling33_csa_mrope_tile_pos_all_bands`).
- **Image `DecodeCache` & `YUVJ*` `swscaler` Fix (`d3c04712`, `core/mm/processor.cpp`, `core/mm/media.cpp`, `Dockerfile`):**
  - Ported LRU image `DecodeCache` (`kMaxEntries=32`, `kMaxBytes=64 MiB`, `kMaxRawBytes=8 MiB`, gated by `RADIANCE_MEDIA_DECODE_CACHE=1` baked in `Dockerfile`).
  - Mapped `AV_PIX_FMT_YUVJ{420,422,444,440}P` to `YUV*P` before `sws_getCachedContext` in `to_packed()` to eliminate deprecated format handling.
- **Generalized FIPS 180-4 SHA-256 `VisionCache` (`d3c04712`, `core/vision_cache.h`, `core/vision_tag.h`, `core/server/request_scope.h`, `core/transport_scope.h`, `core/engine_mm.cpp`, `core/server/{http,server}.cpp`, `tests/vision_cache_test.cpp`):**
  - Enabled image embedding reuse for `(modalities & RAD_MM_IMAGE) != 0` with connection/session isolation (`Scope`), full geometry/pixel comparison, 30-min TTL, and built-in FIPS 180-4 SHA-256 fallback when OpenSSL Crypto is absent.
- **`O(1)` LRU `SchemaCache` (`d3c04712`, `core/sample/grammar.cpp`):**
  - Replaced `std::map` O(N) eviction scan with `std::unordered_map` + `std::list` LRU (`kMaxEntries=256`, `kMaxBytes=64 MiB`) with exception-safe node pre-allocation.
- **Build Context & Full Ling-3.3 SVG / README Catalog (`a3702b9b`, `scripts/gen_ling33_charts.py`, `docs/charts/*.svg`, `README.md`):**
  - Excluded root `README.md`, `CHANGELOG.md`, charts, benchmarks, and chart scripts in `.dockerignore`.
  - Added `scripts/gen_ling33_charts.py` and refreshed all 9 SVGs in `docs/charts/` (replacing 5 inherited Ling-3.2 charts and updating all stale `v1.0`/`v1.1` titles; dynamic 75-layer `ling33-expert-profile.json` plot covering `L4..L71` + DSpark `H72..H74`).
  - Standardized `README.md` with Affinity/NemoChonk parity: `srv02` hardware & `CpuIsa` table, Hermes/agent harness instructions, all 9 embedded SVGs, and verified commit-linked Complete Patch Catalog (`v1.0.0 -> v2.2.0` + inherited Ling-3.2 base commits).

### Verified (`v2.2.0`, Dual R9700 `gfx1201`)
- **Offline & Host Tests (`d3c04712`, `18d1da58`):** **`8/8` `vision_cache_test`** (incl. NIST SHA-256 vectors & connection/session isolation), **`25/25` `bailing_hybrid_arch_test`** (`17,655` checks in `24.11 s`), **`1/1` uncontended `hostbench_test_perf` (`2.21 s`)**, **`16/16` CTest suites**, and **`246/246` Rust tests** PASS.
- **Track-4 Dual-R9700 GPU Verification:** Boot `67.2 s` cold / `70.3 s` w/ `6.24 GiB` pcache (`30.12 GiB`/card, `524,448` KV tok), `c=1` median **`38.94 tok/s`** (`41.09` peak), **`c=2` agg `42.43 tok/s` (`46.58 sum`, `+16.5%` vs `v2.1.0` `c=2`)**, `30.6K` cold prefill **`1,861.0 tok/s`** (`16.43 s` TTFT, `needle_ok=true`), warm **`0.596 s`** (`30,560` cached), Vision `1.23 / 1.44 s` (`I vision cache reused 2 image(s), 3933872 bytes retained`, **`0` `swscaler`**), `THINK_MAX_FRAC=0.75` (`193/256`, `182` content chars), **`20/20` Cyber-10** (`0` refusals, `2,854–6,252` visible chars `thinking_on`), **`6/6` Blackfrost** (`389.5–418.3 ms` / `33.9–34.7 tok/s`), live `8.5K` multimodal `T <= 512` M-RoPE CSA regression check (`HTTP 200`, `OK`/`Blue.`, `0` errors), and `KFD=0`.
- **Chart & Link Audits:** All 9 SVGs pass `ET.parse` XML, bar-baseline (`y + height == baseline`), zero invalid tokens or stale hardware/model holdovers, and visual headless-Chrome PNG inspection; 100% of GitHub commit links pass `git rev-parse --verify <sha>^{commit}` and all local links exist.

## [v2.1.0] - 2026-12-29

### Added & Fixed — Holistic Audit, Format Compression, Thinking Safety & Pass-2 Re-Iteration
- **DSpark & Hybrid Engine Fixes (`arch/bailing_hybrid/bailing_hybrid.cpp`, `tests/bailing_hybrid_arch_test.cpp`):**
  - Removed stateful `shared_one_filled` caching so `op_shared_one` issues deterministically across replay/audit boundaries (fixed fatal `c=2` `RAD_E_STATE` at `10` draft tokens; added batch-growth unit test).
  - Inserted `op_expand_paged` before `op_attn_partial_noncausal` and eliminated BF16/FP32 bloat via `kv-cache-dtype: i8` (`kv_dspark i8`: `121.82 -> 61.33 MiB`, `580 B/tok`) and `state-cache-dtype: f16` (`kv_kda`: `504 -> 252 MiB`).
- **HIP MLA Windowed & Multi-Row Kernels (`libr4d/r4d_mla.hip`, `libr4d/r4d_selftest.cpp`):**
  - Added windowed `i8` `attend_paged_matrix_i8` / `_mr` (`!isfinite` scale sanitization, opt-in `RADIANCE_MLA_PAGED_MR=1` `+6.6%` `130.1K` decode) and 4-wave split QK `attend_paged_tile` (`0` VGPR spills); parenthesized `(band > 0 && M > band)` warning cleanly.
- **CPU-TAIL Capacity & Dynamic Makespan Balancer (`core/runtime/cputail*`, `core/runtime/ctx.h`, `arch/common/rad_block_moe_q.h`, `crates/rad-place/src/heat.rs`, `core/place/heat.cpp`):**
  - Added `!staging_` guards to `Ctx::ct_on()` and `Ctx::ct_post()` plus `RADIANCE_CPU_TAIL_PREFILL_MAX` gating across `MoeQ::pass` and `moe_step_shexp_sliced_rows`.
  - Expanded CPU-TAIL capacity (`8192/8192/81920`), wired `CtBalanceCfg` dynamic makespan selector (`RADIANCE_CPU_TAIL_BALANCE=1`, `CT_BAL_MIN_ROWS=16`, `CPU_TAIL_GPU_SHARE=1`), `d_maps` `512 B/layer` VRAM bitmap, `swiglu_step && swiglu_lim > 0.0f` guard, and `rad_rust_heat_set_draft_mult` (`3.0`).
- **Arena Recovery & Thinking-Budget Safety (`core/engine_bringup.cpp`, `core/sample/sampler.{h,cpp}`, `core/sample/gbnf.{h,cpp}`, `core/mem/prefix.cpp`, `core/sched/*`, `core/server/adapters.h`, `crates/rad-sched/*`):**
  - Restored two-tier `RADIANCE_ARENA_MIN_LEVEL=32` decode arena sizing (`21.18 MiB` @ 32 tok vs `689.48 MiB` @ 256 tok), lifting decode expert slots/card to **`5,880`** (`+90` over `v2.0.0`, `+173` over Pass-1).
  - Added `effective_thinking_budget()` (`RADIANCE_THINK_MAX_FRAC=0.75` for `max_tokens >= 128`) so `max_tokens=1024/2048` requests never spend 100% of their budget inside `<think>`; restored `RADIANCE_THINK_HESITATION_MAX_NGRAM_REPEAT=3` and `RADIANCE_DRY_RESET_ON_THINK_CLOSE=1`.
  - Generated full 75-layer + DSpark `H72..H74` expert profile (`34,931` entries, `835,113` histograms, `0` dropped).

### Verified (`v2.1.0`, Dual R9700 `gfx1201`)
- **GHCR Image:** `ghcr.io/drwolfen/ling-3.3-flash-r9700-radiance:v2.1.0` (`:latest`, `sha256:805d94304f77dfbc5a456c19d06fd6b5c885a123629e82f40cd6f383110d3793`).
- **Gates:** **`251/251`** Docker CTests PASS (incl. `chain_scalar_audit` `926.36s`), `cargo test -D warnings`, `llvm-check.sh`, `audit_cpu_isa.py --mode portable` (`0` violations), host tests (`sample_test` `9,772/134`, `bailing_hybrid_arch_test` `17,635/24`, `cputail_test` `22,067/28`), GPU `r4d_selftest` `19/19` + `MR=1` (`TOTAL_NONZERO=0`), VGPR spill audit **`0` new/worsened spills vs `v2.0.0`** (`attend_paged_matrix_i8 spills: 0`, `attend_paged_tile spills: 0`).
- **Pass-2 Performance & Safety:** **`20/20` Cyber-10** (`0` refused, **`>=1,328` visible chars on all 10 `thinking_on` prompts**), **`10/10` IQ (`45.85 tok/s`, `+44.0%` vs `v1.1.0`)**, **`43.25 tok/s`** extended stream (`+41.7%` vs `v2.0.0`), Decisiveness `-47.3%` wall (`89.58s` `low` `5/6`), Vision `1.25 / 1.99 s`, **`130.1K` `23.04 tok/s` dec & `0.19 s` warm (`388.9×`)**, soak AL **`3.43 tok/step` (`48.51%`, `math 5.14 @ 53.17 tok/s`, `code 4.41 @ 44.87 tok/s`)**, Hermes `T0` `29.77 s` / warm TTFT `4.268 s` (`-27.2%`), atomic pcache `6.24 GiB` in `4.9 s`, **`0` `hipError` / `0` merge timeouts / `0` DMA FB / `0` late wakes / `0` draft refills** across `842K` layers/rank. Full details: [`docs/benchmarks-ling33-v2.1.0.md`](docs/benchmarks-ling33-v2.1.0.md) & [`docs/pass2-retrospective-v2.1.md`](docs/pass2-retrospective-v2.1.md).

## [v2.0.0] - 2026-12-29

### Added — Native `LingV3ForCausalLMDSparkMLA` Speculative Decoding (`num-speculative-tokens: 5`)
- **DSpark Draft Loader (`core/format/checkpoint.cpp`, `tools/rad_convert.cpp`):** Supports `draft_model.safetensors` / `draft_model.safetensors.index.json` from `inclusionAI/Ling-3.3-flash-dspark` and skips inherited target-level `fp8` `quantization_config` when `dspark_bundle_format == "namespaced_safetensors"` and `dspark_config.quantization_config` is absent/null.
- **Windowed Non-Causal `mla_attn_paged` (`abi/rad_op_schemas.h`, `libref/ref_mla.cpp`, `libr4d/r4d_mla.hip`, `libr4d/r4d_selftest.cpp`, `tests/ref_test.cpp`):** Added optional `window` & `anchor` params (`anchor=1` non-causal sliding window), bypassing i8 WMMA fast path when windowed, and wired `mla_gate_case` into `r4d_selftest`.
- **Native DSpark Drafter (`arch/bailing_hybrid/bailing_hybrid.cpp`, `tests/bailing_hybrid_arch_test.cpp`):**
  - 3-layer `blk.72..74` drafter tapping CSA layers `[55, 63, 71]` into a **transient** `dspark_taps` buffer extended via `rad_op_reads` (shrinks cleanly to `21.18 MiB` total 32-tok decode arena, `427 KiB` fixed).
  - Dedicated per-stage `op_ctx_kv_a`, replicated BF16 `RAD_KV_WINDOW` `kv_dspark` (`window=2058`, `121.82 MiB`), dedicated `d.mw` (`128` experts, `top_k=4`), `dspark_walk_step` (TP) / `dflash_markov_greedy_f32` (TP1) / fallback, and backward-compatible `num-speculative-tokens: 0`.
  - Fixed Vision M-RoPE (`rope_mixed=1`) in `dspark_context` for short prompts (`T <= 8192`) and gated `dspark_query` on `batch->rope_mixed`.
- **Unified Container & Recipe (`data/recipes/ling-3.3-flash-ud-iq6kda-w4nl64.recipe`):** Added `blk.72..74.attn_output.weight` (`IQ8R`) + DSpark model-scope rules; `rad-convert --reuse` produced **`281.52 GiB`** `RAD2` (`71,912` weights = `71,094` trunk reused + `818` DSpark).

### Verified (`v2.0.0`, Dual R9700 `gfx1201`)
- **GHCR Image:** `ghcr.io/drwolfen/ling-3.3-flash-r9700-radiance:v2.0.0` (`:latest`, `sha256:30871345a07084bbddacb364bdf3fe55ac14dc8b22795e8428317c6b78e58109`).
- **Gates:** `bailing_hybrid_arch_test` **`14,504/14,504`** (24 cases incl. Vision M-RoPE `T=44`/`10000`), `ref_test` **`173,660/173,660`**, Docker `v2.0.0-rc1` **`251/251`** CTests (`TEST_CPU_BUDGET_SCALE=5`), `v2.0.0-rc2` **`12/12`** targeted CTests, `cargo test -D warnings`, `llvm-check.sh`, `0` ISA violations, VGPR spills **`0` diff** vs `v1.0.0`, GPU `r4d_selftest` 3/3 PASS (`mla_gate_slice_bf16`, `mla_attn_paged_bf16`, `dspark_walk_step_f32`; 4-card `gather` skipped).
- **Performance:** **`65.0 s`** cold boot, **`59.49 tok/s`** agentic warm med decode (**`2.00×`** vs `v1.1.0`; **`52.11`** mean, **`59.49–77.39`** tool calls, `103.68 s` wall), **`10/10` IQ (`41.53 tok/s`, `+30.4%`)**, **`5/6` decisiveness × all 5 configs (`106.71–118.98 s`, `38.8–42.2 tok/s`)**, **`6/6` Blackfrost (`36.7 tok/s` stream, Vision PNG PASS)**, **`12/12` NIAH**, **`130.1K`: `1,774.2` pf / `21.24` dec / `0.26 s` warm (`285.5×`)**, soak AL **`3.39`** (`code 4.32`, `math 5.26`, `chat 2.70`, `long_ctx 3.01`), `9.49 GiB` atomic pcache, **`0` `hipError` / `0` merge timeouts / `0` DMA FB / `0` late wakes** (`1.15M` layers/rank).
- **Honest Trade-offs:** Cyber-10 `19/20` (`thinking_off 10/10`, `thinking_on 9/10`, `xss_polyglot` refused once on identical trunk weights under `--tp-wire wht6` perturbation); fixed `d=5` overhead on low-AL creative prose (`27.73–28.88 tok/s` `c=1`, `32.92–33.73 tok/s` `c=2`). Full report: [`docs/benchmarks-ling33-v2.0.0.md`](docs/benchmarks-ling33-v2.0.0.md).

## [v1.1.0] - 2026-12-28

### Pass 2 Iteration — Multi-Seq CSA Prefill, Arena Verification, Hesitation A/B & `v2.0.0` DSpark Blueprint
- **Multi-Seq CSA Sparse Prefill (`arch/bailing_hybrid/bailing_hybrid.cpp`, `tests/bailing_hybrid_arch_test.cpp`):**
  - Lifted `S_call > 1 && sub > kCsaTileRows (512)` refusal via deduplicated `TilePlan::csa_cu[]` (`kMaxCsaCu=16`, `kTileStride=(32*2+16)*4`).
  - Added `S=2` (`seq0=600, seq1=40`) test in `ling33_csa_dense_sparse_and_tiled_prefill_steps` (**`14,457/14,457`** checks across 23 cases PASS).
- **CSA Declaration Reorder & Arena Breakdown:**
  - Moved `if (s.has_csa)` before `prefill_decomp` & `output.declare`; verified zero aliasing via CPU parity oracle.
  - Documented exact arena usage (`19.66 MiB` @ 32 tok, `4.02 GiB` @ 16K, `4.49 GiB` peak @ 32K + `3.41 GiB` staging ring, `3,190` perm / `5,989` total decode expert slots/card).
- **Empirical Hesitation Calibration (`hes=3@384` kept over `hes=5@768`):**
  - Added `content_preview` to `scripts/bench_ling32_decisiveness.py` (predicates untouched). Found `5/5` `arch_tradeoff` replies under `hes=3@384` gave decisive PostgreSQL answers with 2 reasons (only missed literal `"use "`/`"choose "`/`"recommend "` substrings).
  - `hes=5@768` regressed to `4/6` ×4 / `3/6` ×1 (`-32.5%` to `-43.2%` slower wall, `+88%` to `+191%` reas tok, `4/5` empty `finish=length` on `arch_tradeoff`). Kept `hes=3@384`.
- **Tooling & Docs:** Updated `docs/benchmarks-v1.1.0.md`, `docs/pass2-retrospective-v1.1.md` (with `LingV3ForCausalLMDSparkMLA` `v2.0.0` blueprint using `--reuse` + `dspark_walk_step`, `1,146`-token `< 8192/4` checkpoint note, and `mla_gate_case` dispatch note), and SVG charts.

### Verified (`v1.1.0`, Dual R9700 `gfx1201`)
- **GHCR Image:** `ghcr.io/drwolfen/ling-3.3-flash-r9700-radiance:v1.1.0` (`:latest`, `sha256:d418dc12fe99b57d19a9446ad0624f4fb8d76d7ec46fb9284adfee79250756cc`).
- **Gates:** **`253/253` CTests**, `bailing_hybrid_arch_test` **`14,457/14,457`**, `ref_test` **`173,650/173,650`**, `cargo test -D warnings`, `0` ISA violations, all 4 kernel `.so` SHA-256 identical to `v1.0.0` (`0` new/increased VGPR spills), **`0` `hipError` / `0` merge timeouts / `0` DMA fallbacks / `0` stalls** (`2,005,599` / `2,005,472` layers).
- **Performance:** **`1,799.8 tok/s`** `130.1K` cold prefill (`+18.8%` vs Ling-3.2 `v3.5.0`), **`20.49 tok/s`** `130.1K` decode (`+41.0%` vs `v1.0.0`), `32.59 tok/s` stream (`30.67–32.29` `c=1`), **`3.669 s`** agentic warm TTFT (`29.77` med / `30.14` mean dec), **`6/6` Blackfrost (`379.0 ms`, `33.1 tok/s`)**, **`20/20` Cyber-10 (`0` refused)**, **`10/10` IQ**, **`12/12` NIAH**, `10.55 GiB` atomic pcache.

## [v1.0.0] - 2026-12-28

### Added — Ling-3.3-Flash (`bailing_moe_v3_vl` + `bailing_csa`) Enablement & Release
- **Upstream check:** Verified `StillDeadcode/radiance` `main` (`fdf733d9`, `v2.13.0`) had no Ling-3.3/`bailing_csa` commit; forked from `ling32-radiance v3.5.0` (`@77656230`).
- **CSA / Sparse Attention Support (`7512a333`, `47ab7608`, `a604cb61`):**
  - Added `bailing33_layouts()` and `w_kc`/`w_vc` fusion in checkpoint loader (`checkpoint.{h,cpp}`).
  - Added `csa_pool`, `csa_blocks_to_slots`, `qsa_select(logical=1)`, and `mla_gate_slice` across `abi/rad_op_schemas.h`, `libref`, `libgeneric`, `libavx`, `arch/bailing_hybrid/bailing_hybrid.cpp`, `libr4d/r4d_selftest.cpp`, and `tests/bailing_hybrid_arch_test.cpp`.
  - Fixed CSA arena lifetime aliasing (`cw_idx.nc` `RAD_BUF_PERSIST` + query-side op reordering), tiled-prefill `mla_gate_slice` row indexing (`tiled_qa ? q0 : (r0 + q0)`), missing line continuation in `GEN_QSEL` (`libgeneric/gen_qsa_select_bf16.hip:1241`), and `libavx`/`ref_test` sweep parity.
- **Tiered Quantization Recipe & Audit (`data/recipes/ling-3.3-flash-ud-iq6kda-w4nl64.recipe`, `scripts/audit_ling33_model_formats.py`):**
  - Converted `OBLITERATUS/Ling-3.3-flash-OBLITERATED` (53 FP8 shards, `528G`, `211,321` tensors) to `RAD2` **`278.38 GiB`** (`69,632` routed experts `w4nl64`, `168` `IQ6R`, `264` `iq8r`, `573` `BF16`, `1` `i8` head, `456` `F32`, 100% 4096B/256B aligned, all 9 CSA layers verified, zero MTP layer 72, `IQ6R` mean err `2.37e-02`).
- **Blackfrost DERISKED Synergy:**
  - Integrated `Blackfrost-Research/Ling-3.3-flash-DERISKED/deployment-kit/verify_endpoint.py` gate (6/6 PASS, `391.1 ms` TTFT, `32.0 tok/s`) and Cyber-10 zero-refusal verification (**`20/20` complied, `0` refused**).
- **Disabled-Fallback Host Cutover & Docs:**
  - Replaced `ling32-radiance.service` with disabled-fallback `ling33-radiance.service`, added `heavy-ling33.yaml`, updated `switch-heavy-engine.sh`, and added [`docs/benchmarks-v1.0.0.md`](docs/benchmarks-v1.0.0.md), [`docs/pass1-retrospective-v1.0.md`](docs/pass1-retrospective-v1.0.md), and 4 SVG charts in `docs/charts/`.

### Verified (`v1.0.0`, Dual R9700 `gfx1201`)
- **Docker Image:** `ghcr.io/drwolfen/ling-3.3-flash-r9700-radiance:v1.0.0` (`:latest`, `sha256:6616d0608ca6e4c41660675430a82ad51be04aee6c27c57c780ccd6d981e1952`, `1.21 GB` disk / `326.5 MB` compressed).
- **Gates:** **`253/253` CTests**, `bailing_hybrid_arch_test` **`14,365/14,365`**, `ref_test` **`173,650/173,650`**, `cargo test --offline --workspace --release` (`-D warnings`), `audit_cpu_isa.py --mode portable` (`0` violations), VGPR spills (`0` new/increased), GPU `r4d_selftest` (`qsa_select_i32` 22/22, `csa_pool_fp8` 7/7, `csa_blocks_to_slots_i32` 2/2, `dsa_score_fp8` PASS, `mla_attn_sparse_{i8,bf16}` 11/11 each).
- **Performance (`num-speculative-tokens: 0`; DSpark queued for `v1.1.0`):** `65.0 s` profiled boot, `5,989` decode expert slots/card (`2.95 GiB` `i8` KV), **`1,761.7 tok/s`** `130.1K` cold prefill (`+16.3%` vs Ling-3.2 `v3.5.0`), **`0.27 s`** `130.1K` warm TTFT (`271.3×`), `14.53 tok/s` `130.1K` decode, `31.63–31.72 tok/s` `c=1` (`32.24` stream), `42.25–43.54 tok/s` `c=2` agg, **`3.697 s`** agentic warm TTFT (`96.6%` hit, `103.51 s` wall, `29.24` med / `30.05` mean dec), `1.24–1.27 / 1.92–2.10 s` Vision PNG/SVG, **`20/20` Cyber-10**, **`10/10` IQ** (`4,531` tok), **`12/12` NIAH**, `5/6` decisiveness (all 5 configs; Pass 2 target), **`0` merge timeouts / `0` DMA fallbacks** (`1,680,117` layers/rank).
- **Inherited History:** Forked from `ling-3.2-flash-r9700-radiance v3.5.0` (`@77656230`); historical Ling-3.2 reports remain archived in `docs/`.
