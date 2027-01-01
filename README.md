# ling-3.3-flash-r9700-radiance

[![Release](https://img.shields.io/badge/release-v2.3.0-brightgreen.svg)](CHANGELOG.md#v230---2027-01-01)
[![Verified GPU](https://img.shields.io/badge/verified%20GPU-v2.3.0-brightgreen.svg)](https://github.com/drwolfen/ling-3.3-flash-r9700-radiance/releases/tag/v2.3.0)
[![HuggingFace RAD2](https://img.shields.io/badge/HuggingFace-UD--IQ6KDA%20RAD2-yellow.svg)](https://huggingface.co/Muoniolalusta/Ling-3.3-Flash-Uncensored-Radiance-UD-IQ6KDA)
[![Docker](https://img.shields.io/badge/ghcr-ling--3.3--flash--r9700--radiance:v2.3.0-blue.svg)](https://github.com/drwolfen/ling-3.3-flash-r9700-radiance/pkgs/container/ling-3.3-flash-r9700-radiance)
[![License](https://img.shields.io/badge/license-Apache--2.0-orange.svg)](LICENSE)

> [!IMPORTANT]
> **`v2.3.0` (Branch `main`, code commit [`ca434794`](https://github.com/drwolfen/ling-3.3-flash-r9700-radiance/commit/ca434794) — Dual-R9700 GPU Verified):**
> - **Word-Only Rule 4 & Digit-Adjusted Rules 2/3 ([`ca434794`](https://github.com/drwolfen/ling-3.3-flash-r9700-radiance/commit/ca434794)):** Filters `<think>` 4-gram hesitation (`RADIANCE_THINK_HESITATION_MAX_NGRAM_REPEAT=3`, `MIN_TOK=384`) to word/CJK-only runs (`RADIANCE_THINK_HESITATION_WORD_ONLY=1`), scales Rule 2 `distinct_max` by `non_digit / window` (floor `16`), and gates Rule 3 prose novelty on `non_digit_len >= (w.len() * 3) / 4` (or `uniq.len() <= 16`) so structured coordinates, hex, dates, identifiers, and decimals do not trigger false clips.
> - **64-Token Boundary Grace Close ([`ca434794`](https://github.com/drwolfen/ling-3.3-flash-r9700-radiance/commit/ca434794)):** Separates `RAD_THINK_FREEZE_HARD` (Rule 1 / severe `uniq <= 16` collapse) from `RAD_THINK_FREEZE_HESITATION`; hesitation latches `SeqState::hesitation_trip_out` and waits for `\n`, unambiguous sentence punctuation (`!`, `?`, `。`, `！`, `？`), non-digit-preceded `.`, or Stage-2 clause punctuation (`;`, `；`, `)`, `]` at `>= 3/4` grace) up to `RADIANCE_THINK_HESITATION_GRACE_TOK=64` tokens before closing `</think>`.
> - **Offline & Host Verification:** **`0` warnings / all Rust workspace tests pass (`31` `rad_sample`)**, **`9,792` checks / `135` `sample_test` cases (`1.80 s`)**, **`0` `audit_cpu_isa` portable violations**, and **`197` Docker CTest suite targets PASS** (with `chain_scalar_audit|r4d_emu_|halo_emu_` excluded; previously verified in `-rc1`).
> - **Live Dual-R9700 GPU Verified (`v2.3.0`, `7/7` Suites, `0` Runtime Errors):** **`10/10` Think Boundary Gate (`0/10` mid-sentence clips, `0%`)** up to `4,720` tokens, **`6/6` Blackfrost (`35.8 tok/s`, Vision PNG OK)**, **`10/10` Verbosity IQ (`42.94 tok/s`, `5,040` tok)**, **`20/20` Cyber-10 (`0` refusals, `1,931–6,287` visible ch `think_on`)**, Decisiveness quick `low 5/6` (`115.79 s`, `42.8 tok/s`), Hermes 8-turn replay (**`96.5%` warm cache hit**, `36.83` med / `41.07` mean / `56.14` pk `tok/s`), `45K` cold prefill **`1,515.7 tok/s` (`0.72 s` warm, needle PASS)**, and `KFD=0`.
> - **Benchmark Report:** [`docs/benchmarks-ling33-v2.3.0.md`](docs/benchmarks-ling33-v2.3.0.md) · `gh repo`: `drwolfen/ling-3.3-flash-r9700-radiance`.

> [!NOTE]
> **Verified GPU Baseline `v2.2.0` (`d3c04712`, `18d1da58` — Track-4 Dual-R9700 Verified):**
> - **Vision & Schema Caching ([`d3c04712`](https://github.com/drwolfen/ling-3.3-flash-r9700-radiance/commit/d3c04712)):** Ports LRU image `DecodeCache` (`RADIANCE_MEDIA_DECODE_CACHE=1`, `32` entries / `64 MiB` / `8 MiB` raw cap), `YUVJ* -> YUV*` `swscaler` deprecation/range fix (`core/mm/media.cpp`), self-contained FIPS 180-4 SHA-256 `VisionCache` (`core/vision_cache.h`, `core/vision_tag.h`, `core/server/request_scope.h`, `core/transport_scope.h`, `core/engine_mm.cpp`, generalized `(modalities & RAD_MM_IMAGE) != 0`), and `O(1)` LRU `SchemaCache` (`core/sample/grammar.cpp`, `256` entries / `64 MiB`).
> - **M-RoPE CSA `T <= 512` & `[3, T]` Stride Fix ([`18d1da58`](https://github.com/drwolfen/ling-3.3-flash-r9700-radiance/commit/18d1da58)):** Fixes multimodal `bailing_hybrid` `MLA tiled prefill missing mrope_i32 buffer` crash when sparse CSA steps have `T <= 512` (`prepare_tile_plan`, `mla_tile_pos`, `step_csa_sparse`, `dspark_*`) or non-mixed `[3, T]` `s.h_rope` stride mismatch (`25/25` `bailing_hybrid_arch_test` / `17,655` checks in `24.11 s` + live `8.5K` multimodal `T <= 512` GPU proof HTTP `200`).
> - **Docker Build Context ([`a3702b9b`](https://github.com/drwolfen/ling-3.3-flash-r9700-radiance/commit/a3702b9b)):** `.dockerignore` excludes root `README.md`, `CHANGELOG.md`, charts, benchmarks, and chart scripts.
> - **Offline & Standalone Verification:** **`8/8` `vision_cache_test`**, **`25/25` `bailing_hybrid_arch_test` (`17,655` checks)**, **`1/1` uncontended `hostbench_test_perf` (`2.21 s`)**, **`16/16` CTest suites**, and **`246/246` Rust tests** PASS.
> - **Track-4 Live Dual-R9700 GPU Verified (`v2.2.0`):** Boot `67.2 s` cold / `70.3 s` with `6.24 GiB` pcache (`30.12 GiB`/card, `524,448` KV tok), `c=1` median **`38.94 tok/s`** (`41.09 pk`), **`c=2` agg `42.43 tok/s` (`46.58 sum`, `+16.5%` vs `v2.1.0` `c=2`)**, `30.6K` cold prefill **`1,861.0 tok/s` (`0.596 s` warm, needle PASS)**, Vision `1.23 / 1.44 s` (`I vision cache reused 2 image(s), 3933872 bytes retained`, **`0` `swscaler`**), `THINK_MAX_FRAC=0.75` (`193/256` tok, non-empty `182 ch`), **`20/20` Cyber-10** (`0` refusals, `2,854–6,252` visible ch `think_on`), **`6/6` Blackfrost** (`33.9–34.7 tok/s`), and `KFD=0`.

> [!NOTE]
> **Verified GPU Baseline `v2.1.0` — Holistic Optimization, Format Compression & Pass-2 Verified on Dual R9700 (`gfx1201`):**
> - **Source Checkpoints:** [`OBLITERATUS/Ling-3.3-flash-OBLITERATED`](https://huggingface.co/OBLITERATUS/Ling-3.3-flash-OBLITERATED) (72 trunk layers: 4 dense + 68 MoE; 63 KDA + 9 multi-seq CSA/MLA; native PNG/SVG vision) + [`inclusionAI/Ling-3.3-flash-dspark`](https://huggingface.co/inclusionAI/Ling-3.3-flash-dspark) (3-layer `blk.72..74` block drafter, `block_size=5`, `window=2048` non-causal `anchor=1`, `markov_rank=256`).
> - **Unified Tiered `RAD2` Container:** `ling-3.3-flash-obliterated-ud-iq6kda-w4nl64.rad` (**`281.52 GiB` payload / `281.80 GiB` file (`302,582,439,936 B`)**, `71,912` weights = `71,094` trunk + `818` DSpark; works with both `num-speculative-tokens: 5` and `0`) paired with a **75-layer (`L4..L71` + `H72..H74`) expert profile** (`ling33-expert-profile.json`, `34,931` entries, `835,113` histograms, `0` dropped).
> - **Pass-2 Efficiency & Safety Fixes:** `kv-cache-dtype: i8` (`kv_dspark` `121.82 -> 61.33 MiB`), `state-cache-dtype: f16` (`kv_kda` `504 -> 252 MiB`), `--checkpoint-draft-window` (`0` draft refills), restored `RADIANCE_ARENA_MIN_LEVEL=32` (`5,880` decode expert slots/card, `21.18 MiB` 32-tok arena), `RADIANCE_MLA_PAGED_MR=1`, `prefill-span: 8` (`32,768`-tok chunks), `RADIANCE_THINK_MAX_FRAC=0.75`, `hes=3@384`, `DRY_RESET_ON_THINK_CLOSE=1`, and deterministic `op_shared_one` for `c=2`.
> - **Throughput & Gates:** **`43.25 tok/s`** extended stream (**`+41.7%`** vs `v2.0.0`), **`10/10` IQ (`45.85 tok/s`)**, **`20/20` Cyber-10** (`0` refused, **`>=1,328` visible chars on all `thinking_on` prompts**), Decisiveness `-47.3%` wall (`89.58 s`), **`130.1K` `23.04 tok/s` dec & `0.19 s` warm (`388.9×`)**, soak AL **`3.43` (`48.51%`, `math 5.14 @ 53.17`, `code 4.41 @ 44.87`)**, Hermes `T0` `29.77 s` / warm TTFT `4.268 s` (`-27.2%`), **`6/6` Blackfrost**, **`12/12` NIAH**, **`251/251` CTests (incl. `chain_scalar_audit`)**, `0` diff VGPR spills, **`0` `hipError` / `0` merge timeouts / `0` DMA FB / `0` late wakes** (`842,241 / 842,236` layers).

Inference engine for serving **[OBLITERATUS/Ling-3.3-flash-OBLITERATED](https://huggingface.co/OBLITERATUS/Ling-3.3-flash-OBLITERATED)** on **Dual AMD Radeon AI PRO R9700 (`gfx1201`, RDNA 4, `2 × 31.86 GiB` VRAM, `235 W / -70 mV`, TP=2)** + **Dual Intel Xeon Platinum 8160 (`48C/96T`, `750 GiB` DDR4 class / `754.5 GiB` usable, Dual-NUMA `2 MiB` THP, AVX-512F/BW, no VNNI/BF16)**.

Forked from [`drwolfen/ling-3.2-flash-r9700-radiance`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance) `v3.5.0` ([`77656230`](https://github.com/drwolfen/ling-3.3-flash-r9700-radiance/commit/77656230)), originally forked from [StillDeadcode/radiance](https://codeberg.org/StillDeadcode/radiance).

---

## Documentation & Container Links

- **Quantized Weights & Profile (HuggingFace):** [`Muoniolalusta/Ling-3.3-Flash-Uncensored-Radiance-UD-IQ6KDA`](https://huggingface.co/Muoniolalusta/Ling-3.3-Flash-Uncensored-Radiance-UD-IQ6KDA) (`281.80 GiB` file split `8×40 GiB`, `radiance.yaml` & 75-layer `ling33-expert-profile.json`)
- **Container Image (GHCR):** `ghcr.io/drwolfen/ling-3.3-flash-r9700-radiance:v2.3.0` (`:latest`, `sha256:aaf4d338b1ff74faaf08998ba6f3a31341cf12eba84b245e6f00fe6f2b571f29`)
- **Benchmarks:** [`docs/benchmarks-ling33-v2.3.0.md`](docs/benchmarks-ling33-v2.3.0.md) | [`docs/benchmarks-ling33-v2.1.0.md`](docs/benchmarks-ling33-v2.1.0.md) | [`docs/benchmarks-ling33-v2.0.0.md`](docs/benchmarks-ling33-v2.0.0.md) | [`docs/benchmarks-v1.1.0.md`](docs/benchmarks-v1.1.0.md) | [`docs/benchmarks-v1.0.0.md`](docs/benchmarks-v1.0.0.md)
- **Retrospectives:** [`docs/pass2-retrospective-v2.1.md`](docs/pass2-retrospective-v2.1.md) | [`docs/pass2-retrospective-v1.1.md`](docs/pass2-retrospective-v1.1.md) | [`docs/pass1-retrospective-v1.0.md`](docs/pass1-retrospective-v1.0.md)
- **Changelog & Charts:** [`CHANGELOG.md`](CHANGELOG.md) | [`scripts/gen_ling33_charts.py`](scripts/gen_ling33_charts.py)
- **Recipe & Audit:** [`data/recipes/ling-3.3-flash-ud-iq6kda-w4nl64.recipe`](data/recipes/ling-3.3-flash-ud-iq6kda-w4nl64.recipe) | [`scripts/audit_ling33_model_formats.py`](scripts/audit_ling33_model_formats.py) | [`scripts/audit_cpu_isa.py`](scripts/audit_cpu_isa.py)

---

## Table of Contents

1. [Performance Highlights & Visual Suite (`v1.0.0` → `v2.3.0`)](#performance-highlights--visual-suite-v100--v230)
2. [Complete Patch Catalog (`v1.0.0` → `v2.3.0` + Inherited Ling-3.2)](#complete-patch-catalog-v100--v230--inherited-ling-32)
3. [Hardware & Software Requirements](#hardware--software-requirements)
4. [Usage, Hermes & Agent Harness Instructions](#usage-hermes--agent-harness-instructions)
5. [`v2.1.0` Audit Resolution & Credits](#v210-audit-resolution--credits)

---

<a id="performance-highlights-v210-pass-2-verified"></a>

## Performance Highlights & Visual Suite (`v1.0.0` → `v2.3.0`)

All 9 charts in `docs/charts/` are generated by [`scripts/gen_ling33_charts.py`](scripts/gen_ling33_charts.py) from verified repository reports, live `ling33-expert-profile.json`, Track-4 GPU runs (`v2.2.0`), and `v2.3.0` (`ca434794`) GPU verification runs.

### 1. Cold Prefill vs Ling-3.2 `v3.5.0` (0% Cached)
![Ling-3.3 vs Ling-3.2 Cold Prefill](docs/charts/ling33_prefill_vs_ling32.svg)

### 2. Decode, Agentic & Pass-2 DSpark Acceptance Length
![Ling-3.3 vs Ling-3.2 Decode & Latency](docs/charts/ling33_decode_agentic_vs_ling32.svg)

### 3. Decode Progression Across Releases (`v1.0.0` → `v2.3.0`)
![Ling-3.3 Decode Progression](docs/charts/v3_decode_progression.svg)

### 4. Context Scaling (`1.1K` → `130.1K` Verified; `262K` Serving Window)
![Ling-3.3 Context Scaling](docs/charts/prefill_context_scaling.svg)

### 5. VRAM, KV/State Compression & Decode Expert Residency
![Ling-3.3 VRAM & Expert Residency](docs/charts/vram_experts_longctx_history.svg)

### 6. Anti-Loop, Thinking Budget & Cyber-10 Recovery
![Ling-3.3 Verbosity & Thinking Safety](docs/charts/v2_decode_verbosity.svg)

### 7. Quality, Uncensored Safety & Verification Gates (`v2.1.0`–`v2.3.0` Verified)
![Ling-3.3 Quality & Safety Gates](docs/charts/ling33_cyber10_iq.svg)

### 8. 75-Layer Routed Expert Skew (`L4..L71` + DSpark `H72..H74`)
![Ling-3.3 Expert Skew](docs/charts/ling33_expert_skew.svg)

### 9. Dual-R9700 Fleet Comparison (All 6 Engines: Ling-3.3, Affinity, NemoChonk, Ling-3.2, Qwen4, Qwen3.8)
![Dual-R9700 Fleet Comparison](docs/charts/tb13_comparison.svg)

### Master Release Progression Table

| Metric | Ling-3.2 `v3.5.0` | Ling-3.3 `v1.0.0` | Ling-3.3 `v1.1.0` | Ling-3.3 `v2.0.0` | **Ling-3.3 `v2.1.0` (Pass-2)** | **Ling-3.3 `v2.2.0` (Track-4)** | **Ling-3.3 `v2.3.0` (Boundary Grace)** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Draft Engine** | Coupled `GlmMtp` | None (`d=0`) | None (`d=0`) | DSpark `d=5` | **DSpark `d=5` + `cdw=true`** | **DSpark `d=5` + M-RoPE CSA fix** | **DSpark `d=5` + word+gr64** |
| Cold Boot / Decode Slots | `66–72 s` / `5,832` | `65.0 s` / `5,989` | `70–74 s` / `5,989` | `65.0 s` / `5,790` | `71.6 s` / **`5,880 / card`** | `67.2–70.3 s` / `30.12 GiB/card` | `v2.2.0` base (`524,448` KV tok) |
| `RAD2` Container (`GiB`) | `281.99` (`282.28` file) | `278.38` | `278.38` | `281.52` (`281.80` file) | `281.52` (`281.80` file) | `281.52` (`524,448` KV tok) | `281.52` (`524,448` KV tok) |
| `kv_kda` / `kv_dspark` (card) | `504` / — | `504` / — | `504` / — | `504` / `121.82 MiB` | **`252` (`f16`) / `61.33 MiB` (`i8`)** | **`252` (`f16`) / `61.33 MiB` (`i8`)** | **`252` (`f16`) / `61.33 MiB` (`i8`)** |
| Extended Stream Decode | — | `32.24` | `32.59` | `30.52` (`0.52 s`) | **`43.25 tok/s` (`0.39 s`)** | `v2.1.0` base; T4 `c=1`: **`38.94`** | `33.10 tok/s` (`0.45 s`) |
| `45K` / `30.6K` Cold Prefill | — | — | — | `1,576.1` (`28.53 s`) | **`1,559.3` (`28.83 s`, `0.76 s` warm)** | **`1,861.0 tok/s` @ `30.6K` (`0.596 s` warm)** | **`1,515.7 tok/s` @ `45K` (`0.72 s` warm, needle OK)** |
| Verbosity IQ (`10/10`) | `10/10` (`37.39`) | `10/10` (`31.85`) | `10/10` (`31.85`) | `10/10` (`41.53`) | **`10/10` (`45.85 tok/s`, `4,515t`)** | `THINK_MAX_FRAC=0.75` `193/256` (`182 ch`) | **`10/10` (`42.94 tok/s`, `5,040t`)** |
| Think Boundary Gate (10 cat) | — | — | — | — | — | — | **`10/10` PASS (`0` clips, `0%`, max `4,720t`)** |
| Cyber-10 (`off + on`) | — | **`20/20`** (`0` ref) | **`20/20`** (`0` ref) | `19/20` (`9/10` on) | **`20/20` (`>=1,328` ch all 10 `on`)** | **`20/20` (`0` ref, `2,854–6,252` ch `on`)** | **`20/20` (`0` ref, `1,931–6,287` ch `on`)** |
| Decisiveness (`low_b2048`) | — | `5/6` (`140.90 s`) | `5/6` (`129.38 s`) | `5/6` (`106–119 s`) | **`5/6` (`89.58 s`, `-47.3%` vs P1)** | `v2.1.0` base (`hes=3@384` active) | `5/6` (`115.79 s`, **`42.8 tok/s`**, `hes=8`) |
| Blackfrost Gate (incl. Vision) | — | `6/6` (`32.0`) | `6/6` (`33.1`) | `6/6` (`36.7`) | **`6/6` (`400.1 ms` / `31.2`)** | **`6/6` (`389.5–418.3 ms` / `33.9–34.7 t/s`)** | **`6/6` (`417.8 ms` / `35.8 t/s`, Vision OK)** |
| Hermes Agentic `T0` / Warm TTFT | `3.958 s` (warm) | `29.12 s` / `3.697 s` | `3.669 s` (warm) | `5.862 s` (warm) | `29.77 s` / **`4.268 s`** (`0` refills) | `M-RoPE CSA T<=512` `8.5K` HTTP `200` | `32.53 s` / `4.937 s` (**`96.5%`** warm hit) |
| Hermes Warm Med / Mean | `42.47` / — | `29.24` / `30.05` | `29.77` / `30.14` | **`59.49` / `52.11`** | `42.56` / `45.74` (P1 `64.29 / 56.91`) | Live systemd active | `36.83` / **`41.07`** (**`56.14` pk** @ `T4`) |
| `130.1K` Cold Pf / Dec / Warm | `1,514.5` / `26.21` / `0.37 s` | `1,761.7` / `14.53` / `0.27 s` | **`1,799.8`** / `20.49` / `0.28 s` | `1,774.2` / `21.24` / `0.26 s` | `1,769.0` / **`23.04`** / **`0.19 s` (`388.9×`)** | `v2.1.0` base (`T4` `30.6K` `1,861.0` / `0.596 s`) | `v2.1.0` base (`45K` `1,515.7` / `0.72 s`) |
| `c=1` Prose / `c=2` Agg | `46.38` / `46.34` | `31.63–31.72` / `42.25–43.54` | `30.67–32.29` / `39.08–42.31` | `28.88` / `33.73` | `28.31` / **`36.41`** (P1 `37.68`, Cell 1A `42.49`) | **`38.94` (`41.09 pk`) / `42.43` (`46.58 sum`, `+16.5%`)** | `v2.2.0` base |
| Soak DSpark AL | — | — | — | `3.39` (`47.73%`) | **`3.43 tok/step` (`48.51%`)** | `v2.1.0` base (`DSpark d=5` active) | `v2.1.0` base (`DSpark d=5` active) |
| Vision PNG / SVG | `1.34 / 1.91 s` | `1.24–1.27 / 1.92–2.10 s` | `1.23–1.58 / 1.92–2.19 s` | `1.37–1.41 / 2.19–2.30 s` | **`1.25 s` / `1.99 s`** | **`1.23 / 1.44 s`** (`3.93 MB` reused, **`0` `swscaler`**) | `v2.2.0` base (Blackfrost PNG OK) |
| Pcache Save / NIAH | `9.37 GiB` / `12/12` | `8.75 GiB` / `12/12` | `10.55 GiB` / `12/12` | `9.49 GiB` / `12/12` | **`6.24 GiB` (`4.9 s`) / `12/12`** | `6.24 GiB` (`1,652` ent) / `30.6K` needle OK | `45K` needle PASS (`0.72 s` warm) |
| CTests / Rust / Errors | `253` / pass / `0` | `253` / pass / `0` | `253` / pass / `0` | `251` / pass / `0` | **`251` / pass / `0` (`842K` L/rank)** | `16` off / `246` Rust / `25/25` arch / `0` err (`KFD=0`) | **`197` CTest / `31` `rad_sample` / `135` samp / `0` err (`KFD=0`)** |

---

## Complete Patch Catalog (`v1.0.0` → `v2.3.0` + Inherited Ling-3.2)

### `v2.3.0` — Word-Only Rule 4 Hesitation Filter, Digit-Adjusted Rules 2/3 & 64-Token Boundary Grace

> **Docs:** [`docs/benchmarks-ling33-v2.3.0.md`](docs/benchmarks-ling33-v2.3.0.md) · **Verified on Dual R9700 `gfx1201` (`ca434794`).**

| Patch | Commit | Files / Symbols | Mechanism & Verified Result |
|---|:---:|---|---|
| **Word-Only Hesitation Filter, Digit-Adjusted Rules 2/3 & 64-Tok Boundary Grace** | [`ca434794`](https://github.com/drwolfen/ling-3.3-flash-r9700-radiance/commit/ca434794) | `crates/rad-sample/src/{sampler.rs,lib.rs}` (`RAD_TOK_*`, `RAD_THINK_FREEZE_*`, `RadRustThinkFreezeCfg`, `classify_think_tok_flags`, `think_freeze_kind`, `rad_rust_sampler_think_tok_flags`, `rad_rust_sampler_think_hesitation_grace_tok`, `rad_rust_sampler_think_freeze_ex`), `core/sample/{sample_rust_ffi.h,sampler.h,sampler.cpp}` (`SeqState::hesitation_trip_out`, `attach_vocab`, `set_think_hesitation_override`, `build_step`), `tests/sample_test.cpp` (`think_hesitation_word_filter_and_boundary_grace_close`), `Dockerfile` | Filters Rule 4 `<think>` 4-gram hesitation (`hes=3@384`) to word/CJK-only runs (`RADIANCE_THINK_HESITATION_WORD_ONLY=1`), scales Rule 2 `distinct_max` by `non_digit / window` (floor `16`), gates Rule 3 prose novelty on `non_digit_len >= (w.len() * 3) / 4` (or `uniq <= 16`), separates `RAD_THINK_FREEZE_HARD` from `RAD_THINK_FREEZE_HESITATION`, and latches `hesitation_trip_out` up to `RADIANCE_THINK_HESITATION_GRACE_TOK=64` tokens waiting for `\n`, unambiguous sentence end (`!`, `?`, `。`, `！`, `？`), non-digit-preceded `.`, or Stage-2 clause punctuation (`;`, `；`, `)`, `]` at `>= 3/4` grace) before closing `</think>`. **Verified: `10/10` Boundary (`0` clips), `6/6` Blackfrost (`35.8 tok/s`), `10/10` IQ (`42.94 tok/s`), `20/20` Cyber-10, `96.5%` Hermes warm hit (`36.83`/`41.07 tok/s`), `45K` `1,515.7 tok/s`, `135` `sample_test` cases (`9,792` checks), `197` CTest target suite, `0` errors.** |

### `v2.2.0` — Vision `DecodeCache`, `swscaler` Fix, SHA-256 `VisionCache`, `O(1)` `SchemaCache` & M-RoPE CSA Fix

> **Status:** Verified on Dual R9700 `gfx1201` (`d3c04712`, `18d1da58`).

| Patch | Commit | Files / Symbols | Mechanism & Verified Result |
|---|:---:|---|---|
| **M-RoPE CSA `T<=512` & `[3,T]` Fix** | [`18d1da58`](https://github.com/drwolfen/ling-3.3-flash-r9700-radiance/commit/18d1da58) | `arch/bailing_hybrid/bailing_hybrid.cpp` (`mla_tile_pos`, `prepare_tile_plan`, `step_csa_keys`, `step_csa_sparse`, `dspark_context`, `dspark_query`, `draft_pass`, `step`), `tests/bailing_hybrid_arch_test.cpp` (`ling33_csa_mrope_tile_pos_all_bands`) | Fixes missing `mrope_i32` buffer when sparse CSA steps have `T <= 512` and corrects non-mixed `[3, T]` `s.h_rope` stride slicing across multi-band calls. **Verified: `25/25` `bailing_hybrid_arch_test` (`17,655` checks in `24.11 s`) + live `8.5K` multimodal `T <= 512` GPU regression proof (HTTP `200`, `0` errors).** |
| **Vision & Schema Caching** | [`d3c04712`](https://github.com/drwolfen/ling-3.3-flash-r9700-radiance/commit/d3c04712) | `core/mm/processor.cpp` (`DecodeCache`, `DecodeCacheKey`, `kMaxEntries=32`, `kMaxBytes=64 MiB`, `kMaxRawBytes=8 MiB`), `core/mm/media.cpp` (`to_packed`), `core/vision_cache.h`, `core/vision_tag.h`, `core/server/request_scope.h` (`sha256_bytes`), `core/transport_scope.h`, `core/engine_mm.cpp`, `core/sample/grammar.cpp` (`SchemaCache`, `kMaxEntries=256`, `kMaxBytes=64 MiB`), `Dockerfile`, `tests/vision_cache_test.cpp` | Adds opt-in LRU `DecodeCache` (`RADIANCE_MEDIA_DECODE_CACHE=1` baked in `Dockerfile`), maps `AV_PIX_FMT_YUVJ{420,422,444,440}P` to `YUV*P` before `sws_getCachedContext`, ports generalized `VisionCache` (`(modalities & RAD_MM_IMAGE) != 0`, session/connection isolation via `Scope`, self-contained FIPS 180-4 SHA-256 fallback), and replaces `std::map` O(N) eviction in `SchemaCache` with O(1) `std::unordered_map` + `std::list` LRU. **Verified: `8/8` `vision_cache_test`, `16/16` CTest suites, `246/246` Rust tests; GPU Vision `1.23/1.44 s`, `3.93 MB` retained, `0` `swscaler`.** |
| **Build Context Hygiene** | [`a3702b9b`](https://github.com/drwolfen/ling-3.3-flash-r9700-radiance/commit/a3702b9b) | `.dockerignore` | Excludes root `README.md`, `CHANGELOG.md`, charts, benchmarks, and chart scripts from the Docker build context. |

### `v2.1.0` — Holistic Audit, Format Compression, Thinking Safety & Pass-2

> **Docs:** [`docs/benchmarks-ling33-v2.1.0.md`](docs/benchmarks-ling33-v2.1.0.md) · [`docs/pass2-retrospective-v2.1.md`](docs/pass2-retrospective-v2.1.md)

| Patch | Commit | Files / Symbols | Mechanism & Verified Result |
|---|:---:|---|---|
| **Holistic Audit & Pass-2** | [`190ec35e`](https://github.com/drwolfen/ling-3.3-flash-r9700-radiance/commit/190ec35e) | `arch/bailing_hybrid/bailing_hybrid.cpp`, `libr4d/r4d_mla.hip`, `libr4d/r4d_selftest.cpp`, `core/runtime/cputail*`, `core/runtime/ctx.h`, `core/engine_bringup.cpp`, `core/sample/sampler.{h,cpp}`, `crates/rad-place/src/heat.rs`, `crates/rad-sched/*`, `Dockerfile` | Removed stateful `shared_one_filled` (fixed `c=2` replay `RAD_E_STATE`); compressed `kv_dspark` to `i8` (`121.82 -> 61.33 MiB`) & `kv_kda` to `f16` (`504 -> 252 MiB`); added windowed `attend_paged_matrix_i8` / `_mr` (`RADIANCE_MLA_PAGED_MR=1`, `0` spills) & 4-wave `attend_paged_tile`; added `!staging_` + `PREFILL_MAX` guards, `8192/8192/81920` CPU-TAIL capacity, `CtBalanceCfg`; restored `RADIANCE_ARENA_MIN_LEVEL=32` (`5,880` slots/card), `hes=3@384`, `DRY_RESET_ON_THINK_CLOSE=1`; added `effective_thinking_budget` (`RADIANCE_THINK_MAX_FRAC=0.75`). **Verified: `43.25 tok/s` stream, `10/10` IQ (`45.85`), `20/20` Cyber-10 (`>=1,328` ch), `130.1K` `23.04 / 0.19 s`, soak AL `3.43`, `251/251` CTests, `0` errors.** |
| **GHCR Digest Record** | [`a03c68c9`](https://github.com/drwolfen/ling-3.3-flash-r9700-radiance/commit/a03c68c9) | `README.md`, `CHANGELOG.md`, `docs/benchmarks-ling33-v2.1.0.md` | Recorded published `:v2.1.0` digest `sha256:805d94304f77dfbc5a456c19d06fd6b5c885a123629e82f40cd6f383110d3793`. |

### `v2.0.0` — Native DSpark Speculative Decoding

> **Docs:** [`docs/benchmarks-ling33-v2.0.0.md`](docs/benchmarks-ling33-v2.0.0.md)

| Patch | Commit | Files / Symbols | Mechanism & Verified Result |
|---|:---:|---|---|
| **Native DSpark Drafter** | [`d3b190d4`](https://github.com/drwolfen/ling-3.3-flash-r9700-radiance/commit/d3b190d4) | `arch/bailing_hybrid/bailing_hybrid.cpp`, `core/format/checkpoint.cpp`, `tools/rad_convert.cpp`, `abi/rad_op_schemas.h`, `libref/ref_mla.cpp`, `libr4d/r4d_mla.hip`, `libr4d/r4d_selftest.cpp`, `data/recipes/ling-3.3-flash-ud-iq6kda-w4nl64.recipe` | Added `draft_model.safetensors` loading (skipping inherited target `fp8` config), optional `window`/`anchor` params in `mla_attn_paged` (`anchor=1` non-causal SWA `window=2048`), 3-layer `blk.72..74` DSpark drafter tapping `[55, 63, 71]` into transient `dspark_taps`, replicated `kv_dspark`, `dspark_walk_step`, Vision M-RoPE fix for `T <= 8192`, and `rad-convert --reuse` (`281.52 GiB`, `71,912` weights). **Verified: `59.49 tok/s` Hermes warm med (`2.00×` vs `v1.1.0`), `3.39` soak AL, `14,504/14,504` arch test, `251/251` CTests.** |
| **HuggingFace Repo Link** | [`87d6ea9d`](https://github.com/drwolfen/ling-3.3-flash-r9700-radiance/commit/87d6ea9d) | `README.md`, `docs/benchmarks-ling33-v2.0.0.md` | Linked `Muoniolalusta/Ling-3.3-Flash-Uncensored-Radiance-UD-IQ6KDA`. |

### `v1.1.0` & `v1.0.0` — Ling-3.3 CSA Enablement & Multi-Seq Prefill

> **Docs:** [`docs/benchmarks-v1.1.0.md`](docs/benchmarks-v1.1.0.md) · [`docs/pass2-retrospective-v1.1.md`](docs/pass2-retrospective-v1.1.md) · [`docs/benchmarks-v1.0.0.md`](docs/benchmarks-v1.0.0.md) · [`docs/pass1-retrospective-v1.0.md`](docs/pass1-retrospective-v1.0.md)

| Patch | Commit | Files / Symbols | Mechanism & Verified Result |
|---|:---:|---|---|
| **Multi-Seq CSA & Hesitation A/B (`v1.1.0`)** | [`c4f1b331`](https://github.com/drwolfen/ling-3.3-flash-r9700-radiance/commit/c4f1b331) | `arch/bailing_hybrid/bailing_hybrid.cpp`, `tests/bailing_hybrid_arch_test.cpp`, `scripts/bench_ling32_decisiveness.py` | Deduplicated `TilePlan::csa_cu[]` (`kMaxCsaCu=16`) lifted `S_call > 1 && sub > 512` limit; reordered `if (s.has_csa)` declaration; calibrated `hes=3@384` vs `hes=5@768` (`hes=3@384` kept). **Verified: `1,799.8 tok/s` `130.1K` cold pf, `20.49 tok/s` `130.1K` dec (`+41.0%`), `20/20` Cyber-10, `253/253` CTests.** |
| **`v1.0.0` Docs & Charts** | [`a898e9b7`](https://github.com/drwolfen/ling-3.3-flash-r9700-radiance/commit/a898e9b7) | `README.md`, `CHANGELOG.md`, `docs/*`, `docs/charts/*` | Published `v1.0.0` release notes, benchmarks, retrospective, and initial Ling-3.3 SVG charts. |
| **CSA `libavx` & `ref_test` Parity** | [`a604cb61`](https://github.com/drwolfen/ling-3.3-flash-r9700-radiance/commit/a604cb61) | `libavx/*`, `tests/ref_test.cpp` | Added `libavx` coverage and `ref_test` sweep entries for CSA ops (`173,650/173,650`). |
| **`GEN_QSEL` Macro Fix** | [`47ab7608`](https://github.com/drwolfen/ling-3.3-flash-r9700-radiance/commit/47ab7608) | `libgeneric/gen_qsa_select_bf16.hip` | Restored missing line continuation in `GEN_QSEL` macro. |
| **Initial CSA Support** | [`7512a333`](https://github.com/drwolfen/ling-3.3-flash-r9700-radiance/commit/7512a333) | `core/format/checkpoint.{h,cpp}`, `abi/rad_op_schemas.h`, `libref/*`, `libgeneric/*`, `arch/bailing_hybrid/bailing_hybrid.cpp`, `libr4d/r4d_selftest.cpp` | Added `bailing33_layouts()`, `w_kc`/`w_vc` fusion, `csa_pool`, `csa_blocks_to_slots`, `qsa_select(logical=1)`, and `mla_gate_slice` for 9 sparse CSA layers. |

### Key Inherited Ling-3.2 Base Commits (`v3.2.0` → `v3.5.0`)

| Release / Area | Commit | Key Mechanism Inherited into Ling-3.3 |
|---|:---:|---|
| **`v3.5.0` Merge** | [`77656230`](https://github.com/drwolfen/ling-3.3-flash-r9700-radiance/commit/77656230) | Fork point from `ling-3.2-flash-r9700-radiance v3.5.0` (`253/253` CTests, dual-NUMA THP, `CPU-TAIL`). |
| **`v3.5.0` Hesitation Gate** | [`f5ff3015`](https://github.com/drwolfen/ling-3.3-flash-r9700-radiance/commit/f5ff3015) | Gated 4-gram hesitation detector at `min_tokens=384` and locked validated runtime `ENV` defaults. |
| **`v3.5.0` Pass-2** | [`1174844b`](https://github.com/drwolfen/ling-3.3-flash-r9700-radiance/commit/1174844b) | `4096`-row `CPU-TAIL` window, CTest budgets, and coupled draft framework. |
| **`aql` `prefault()` Fix** | [`c118766b`](https://github.com/drwolfen/ling-3.3-flash-r9700-radiance/commit/c118766b) | Gated prefault worker launch & chunked `MADV_POPULATE_WRITE` to prevent `mmap_lock` convoy. |
| **Prefill GEMM Spill Fix** | [`afb600c2`](https://github.com/drwolfen/ling-3.3-flash-r9700-radiance/commit/afb600c2) | Eliminated VGPR spill regression in `RB=0` prefill GEMM kernels (`libr4d`). |
| **GBNF & `.bak` Pcache** | [`d139a59d`](https://github.com/drwolfen/ling-3.3-flash-r9700-radiance/commit/d139a59d) | Aligned `match_partial_char` with oracle; retained pcache & atomic `.bak` fallback in `mem_test`. |
| **Tracks A–F Pass-1** | [`7c172df0`](https://github.com/drwolfen/ling-3.3-flash-r9700-radiance/commit/7c172df0) | Prefix cache durability, NUMA/holdoff/stager/mover/heat/host-scratch, `CPU-TAIL` GPU share & micro-kernels. |
| **`r4d_selftest` Fix** | [`83b0ef93`](https://github.com/drwolfen/ling-3.3-flash-r9700-radiance/commit/83b0ef93) | Hoisted `KdaLocalPool` to file scope for compiler compliance. |
| **`v3.4.0` Release** | [`b27cce4a`](https://github.com/drwolfen/ling-3.3-flash-r9700-radiance/commit/b27cce4a), [`414e2386`](https://github.com/drwolfen/ling-3.3-flash-r9700-radiance/commit/414e2386), [`2a5bf18b`](https://github.com/drwolfen/ling-3.3-flash-r9700-radiance/commit/2a5bf18b), [`5a9bf315`](https://github.com/drwolfen/ling-3.3-flash-r9700-radiance/commit/5a9bf315), [`9ea4cbc6`](https://github.com/drwolfen/ling-3.3-flash-r9700-radiance/commit/9ea4cbc6) | Shared-expert overlap, wave32 group router, skinny `m16` BF16 GEMM, AVX-512BW micro-kernels, DMA pacing, upstream `v2.12.0` + PR `#1617`/`#1624`. |
| **`v3.3.0` Release** | [`ffab73d2`](https://github.com/drwolfen/ling-3.3-flash-r9700-radiance/commit/ffab73d2), [`a83c744c`](https://github.com/drwolfen/ling-3.3-flash-r9700-radiance/commit/a83c744c), [`5f7ce947`](https://github.com/drwolfen/ling-3.3-flash-r9700-radiance/commit/5f7ce947), [`1aeff57c`](https://github.com/drwolfen/ling-3.3-flash-r9700-radiance/commit/1aeff57c), [`7cf6e526`](https://github.com/drwolfen/ling-3.3-flash-r9700-radiance/commit/7cf6e526) | `R=8` wide KDA prefill, `32K` tiled prefill + multi-level stager, `CPU-TAIL` `T0` prefetch / `t23`, Affinity `v6.16` kernels & `gemm_nt_f32` WMMA. |
| **`v3.2.0` Release** | [`b957efb8`](https://github.com/drwolfen/ling-3.3-flash-r9700-radiance/commit/b957efb8), [`2438e4a1`](https://github.com/drwolfen/ling-3.3-flash-r9700-radiance/commit/2438e4a1), [`d042eb38`](https://github.com/drwolfen/ling-3.3-flash-r9700-radiance/commit/d042eb38), [`f0f86f0d`](https://github.com/drwolfen/ling-3.3-flash-r9700-radiance/commit/f0f86f0d), [`7905225f`](https://github.com/drwolfen/ling-3.3-flash-r9700-radiance/commit/7905225f) | `BF16` routers, `i8` `lm_head`, balanced draft placement, and DRY/penalty skip guards in constrained spans & `<think>`. |

---

## Hardware & Software Requirements

### Reference Machine Specification (`srv02`)

| Component | Specification |
|---|---|
| **GPUs** | **2× AMD Radeon AI PRO R9700**, `gfx1201` (RDNA 4, Wave32, TP=2), **`31.86 GiB` VRAM/card**, **`235 W / -70 mV`** |
| **CPU** | **2× Intel Xeon Platinum 8160** (Skylake-SP), **`48C/96T`**, **`AVX-512F/BW`**, **no VNNI/BF16** (`--cpuset-cpus=0-95`) |
| **System RAM** | **`750 GiB` DDR4 RAM** (`754.5 GiB` usable across 2 NUMA nodes, `2 MiB` THP) |
| **Host OS & Stack** | **Ubuntu Linux**, **ROCm `10.1.0`** (`10.1.0-full` dev image), **Rust `1.99.0`**, **FFmpeg `8.1.3`** |
| **Docker Flags** | `--device=/dev/kfd --device=/dev/dri --group-add 44 --group-add 992 --ipc=host --ulimit memlock=-1 --security-opt seccomp=unconfined`, **`GPU_MAX_HW_QUEUES=1`** |

### Minimum CPU Floor & Runtime Multi-ISA Dispatch (`CpuIsa`)

Every release binary builds C++ and Rust (`15` `rad-*` crates) with `-DRAD_CPU_ARCH=portable` (verified statically via [`scripts/audit_cpu_isa.py`](scripts/audit_cpu_isa.py) `--mode portable`: **`0` violations**). At runtime, `CPU-TAIL` / `libavx` dispatches to the highest ISA supported by the host:

| Tier | Build / Dispatch | Required Features | Compatible Intel Families | Compatible AMD Families |
|---|---|---|---|---|
| **Portable Floor (`SSE2`)** | Release default (`portable`) | `x86-64` (`SSE2`) | Core 2, Nehalem, Westmere | K8 / K10, older Opteron |
| **`AVX2 + FMA + F16C`** | Runtime dispatch | `AVX2, FMA, F16C` | Haswell–Comet Lake, Alder/Raptor/Arrow Lake | Zen 1–3 (`Ryzen 1000–5000`, `EPYC 7001/7002/7003`) |
| **`AVX-512F/BW` (Tested `srv02`)** | Runtime dispatch | `AVX-512F, AVX-512BW, FMA` | **Skylake-SP** (Xeon Platinum 8160), Cascade/Cooper Lake | Covered under `VNNI/VBMI` |
| **`AVX-512 VNNI/VBMI`** | Runtime dispatch | `+ VNNI / VBMI` | Ice Lake-SP, Sapphire/Emerald/Granite Rapids | Zen 4 / Zen 5 (`Ryzen 7000–9000`, `EPYC 9004/9005`) |

### Minimum Storage, RAM & R9700 Safety Invariants
- **RAM / NVMe:** `>= 384 GiB` RAM minimum (`281.80 GiB` `.rad` + OS); **`>= 512–750 GiB` Dual-NUMA RAM** recommended for `host-pool-mib: 286720` (`280 GiB`) + `prefix-cache-mib: 65536` (`64 GiB`) + `256` checkpoint slots. Fast NVMe `>= 320 GiB`.
- **R9700 Safety:** Always keep `GPU_MAX_HW_QUEUES=1`, `--group-add 44 --group-add 992`, `--security-opt seccomp=unconfined`, and `TimeoutStopSec=120`.
- **Thermals:** Keep `235 W / -70 mV` hardware caps; read junction temps via sysfs `temp2_input` (`rocm-smi`/`amd-smi`), **never `radeontop`**. Confirm `/sys/class/kfd/kfd/proc/` is empty before launching a GPU container.

---

## Usage, Hermes & Agent Harness Instructions

### 1. Host Engine Switcher (`switch-heavy-engine.sh`)

```bash
switch-heavy-engine.sh ling33
```

### 2. Production Config (`/mnt/fast-storage/Ling-3.3-flash-OBLITERATED-rad/radiance.yaml`)

```yaml
server:
  host: 0.0.0.0
  port: 8000
  max-body-mib: 512
cards: [0, 1]
memory:
  gpu-headroom-mib: 128
  pinned-numa-node: 0
  queue-reserve: 1
models:
  ling-3.3-flash-uncensored:
    model: /models/ling-3.3-flash-obliterated-ud-iq6kda-w4nl64.rad
    tp: 2
    tp-wire: wht6
    thinking-token-budget: 4096
    reasoning-effort-map:
      max: xhigh
    temp: 1.0
    top-p: 0.95
    top-k: 20
    min-p: 0.01
    max-model-len: 262144
    max-num-seqs: 2
    max-num-batched-tokens: 32768
    prefill-span: 8
    prefill-span-min: 8192
    prefill-span-first: on
    kv-cache-dtype: i8
    state-cache-dtype: f16
    placement: expert_tiered
    host-pool-mib: 286720
    embedding-placement: ram
    vision-tower-placement: ram
    # expert-stats: /models/ling33-expert-profile.json
    expert-profile: /models/ling33-expert-profile.json
    prefix-cache-mib: 65536
    checkpoint-policy: keep-all
    checkpoint-slots: 256
    checkpoint-interval: 4096
    checkpoint-draft-window: true
    prefill-tail-snapshot: on
    prefix-resume: nearest
    prefix-cache-save: /models/pcache-ling33-udiq6kda.bin
    num-speculative-tokens: 5
```

### 3. Docker Run

```bash
docker run --name ling33-radiance \
  --device=/dev/kfd --device=/dev/dri \
  --group-add 44 --group-add 992 \
  --ipc=host --ulimit memlock=-1 \
  --security-opt seccomp=unconfined \
  --cpuset-cpus=0-95 \
  -e GPU_MAX_HW_QUEUES=1 \
  -e RADIANCE_PLE_NUMA_THP=1 \
  -e RADIANCE_DUAL_NUMA_POOL=1 \
  -e RADIANCE_CPU_TAIL=1 \
  -e RADIANCE_CPU_TAIL_THREADS=23 \
  -e RADIANCE_CPU_TAIL_PF=2 \
  -e RADIANCE_CPU_TAIL_PREFILL_MAX=4096 \
  -e RADIANCE_CPU_TAIL_PREFILL_MAX_EXPERT_ROWS=16 \
  -e RADIANCE_CPU_TAIL_BALANCE=1 \
  -e RADIANCE_CT_BAL_MIN_ROWS=16 \
  -e RADIANCE_CPU_TAIL_GPU_SHARE=1 \
  -e RADIANCE_CPU_TAIL_GPU_MIN_HOST=5 \
  -e RADIANCE_MOVER_DEFER_BUSY=1 \
  -e RADIANCE_MOVER_SKIP_STAGED=1 \
  -e RADIANCE_ARENA_HOLD_MS=50 \
  -e RADIANCE_ARENA_MIN_LEVEL=32 \
  -e RADIANCE_STAGER_MAX_FRAC=85 \
  -e RADIANCE_DRAFT_RESIDENCY_MULT=3.0 \
  -e RADIANCE_HEAT_DRAFT_MULT=3.0 \
  -e RADIANCE_MLA_PAGED_MR=1 \
  -e RADIANCE_HOST_WAIT_SPIN_US=150 \
  -e RADIANCE_KFD_PREFLIGHT=1 \
  -e RADIANCE_MEDIA_DECODE_CACHE=1 \
  -e RADIANCE_DRY_GEN_ONLY=1 \
  -e RADIANCE_DRY_RESET_ON_THINK_CLOSE=1 \
  -e RADIANCE_DRY_SKIP_CONSTRAINED=1 \
  -e RADIANCE_DRY_SKIP_THINK=1 \
  -e RADIANCE_PEN_SKIP_THINK=1 \
  -e RADIANCE_THINK_FREEZE_BREAKER=1 \
  -e RADIANCE_THINK_SOFT_CLOSE_FRAC=0.65 \
  -e RADIANCE_THINK_MAX_FRAC=0.75 \
  -e RADIANCE_THINK_HESITATION_MAX_NGRAM_REPEAT=3 \
  -e RADIANCE_THINK_HESITATION_MIN_TOK=384 \
  -e RADIANCE_THINK_HESITATION_WORD_ONLY=1 \
  -e RADIANCE_THINK_HESITATION_GRACE_TOK=64 \
  -e RADIANCE_RECOVER_UNCLOSED_THINK_JSON=1 \
  -p 8000:8000 \
  -v /mnt/fast-storage/Ling-3.3-flash-OBLITERATED-rad:/models \
  ghcr.io/drwolfen/ling-3.3-flash-r9700-radiance:v2.3.0 \
  --config /models/radiance.yaml
```

### 4. Baked `Dockerfile` `ENV` Defaults (OpenAI Effort / Thinking / DRY / Vision)

| Variable(s) | Default | Role |
|---|---|---|
| `GPU_MAX_ALLOC_PERCENT` / `GPU_MAX_HEAP_SIZE` / `GPU_MAX_HW_QUEUES` | `100` / `100` / `1` | Full-card VRAM allocations & deterministic single-queue AQL dispatch |
| `RADIANCE_DUAL_NUMA_POOL` / `RADIANCE_PLE_NUMA_THP` / `RADIANCE_KFD_PREFLIGHT` | `1` / `1` / `1` | Dual-NUMA `2 MiB` THP host pool & KFD topology preflight |
| `RADIANCE_CPU_TAIL` / `THREADS` / `PF` / `PREFILL_MAX` / `MAX_EXPERT_ROWS` | `1` / `23` / `2` / `4096` / `16` | Skylake-SP `AVX-512BW` `CPU-TAIL` (`4096`-row prefill gate) |
| `RADIANCE_CPU_TAIL_BALANCE` / `CT_BAL_MIN_ROWS` / `GPU_SHARE` / `GPU_MIN_HOST` | `1` / `16` / `1` / `5` | Dynamic makespan balancer + decode top-1 host-expert GPU share |
| `RADIANCE_ARENA_HOLD_MS` / `MIN_LEVEL` / `STAGER_MAX_FRAC` / `MLA_PAGED_MR` | `50` / `32` / `85` / `1` | Two-tier `32`-tok arena (`5,880` slots/card) & multi-row MLA decode |
| `RADIANCE_DRAFT_RESIDENCY_MULT` / `HEAT_DRAFT_MULT` | `3.0` / `3.0` | DSpark `H72..H74` draft residency weighting |
| `RADIANCE_MEDIA_DECODE_CACHE` | `1` | **(`v2.2.0`)** Opt-in LRU decoded-image cache (`32` entries / `64 MiB`) |
| `RADIANCE_DRY_{GEN_ONLY,RESET_ON_THINK_CLOSE,SKIP_CONSTRAINED,SKIP_THINK}` | `1` | DRY isolation + `<think>` close reset + constrained-span skip |
| `RADIANCE_PEN_SKIP_THINK` / `RADIANCE_RECOVER_UNCLOSED_THINK_JSON` | `1` / `1` | Skip penalties inside `<think>` & recover stranded JSON |
| `RADIANCE_THINK_FREEZE_BREAKER` / `SOFT_CLOSE_FRAC` / `MAX_FRAC` | `1` / `0.65` / `0.75` | Loop breaker, `65%` soft-close, `75%` `max_tokens` thinking cap |
| `RADIANCE_THINK_HESITATION_MAX_NGRAM_REPEAT` / `MIN_TOK` | `3` / `384` | Calibrated `hes=3@384` 4-gram hesitation detector |
| `RADIANCE_THINK_HESITATION_WORD_ONLY` / `GRACE_TOK` | `1` / `64` | **(`v2.3.0`)** Word/CJK-only Rule 4 filter + `64`-tok boundary grace close |
| `RADIANCE_SPEC_{QUAD_PRIOR,RECOVERY_V2}` / `ADAPTIVE_COST_RESCALE` / `SUFFIX_GATE_V2` / `SAM_PROGRESSION` | `1` | Speculative step-cost, quad prior & suffix automaton gates |

### 5. Hermes & Agent Harness Integration

Send native sampling (`temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.01`, `max_tokens>=32768`), keep `reasoning_effort` at the top level (do **not** pin it inside static `extra_body` overrides), and let `RADIANCE_THINK_MAX_FRAC=0.75` + `RADIANCE_THINK_SOFT_CLOSE_FRAC=0.65` + `hes=3@384` (`WORD_ONLY=1`, `GRACE_TOK=64`) bound thinking cleanly without mid-sentence clipping on shorter `max_tokens=1024/2048` calls:

```yaml
model:
  provider: custom
  base_url: http://<radiance-host>:8000/v1
  default: ling-3.3-flash-uncensored
  context_length: 262144
  max_tokens: 32768
  supports_vision: true
  temperature: 1.0
  top_p: 0.95
  top_k: 20
  min_p: 0.01
agent:
  reasoning_effort: low
  image_input_mode: native
  local_stream_stale_timeout: 900
compression:
  enabled: true
  threshold: 0.85
```

- **Prefix-cache hygiene:** Avoid toggling `reasoning_effort` mid-session; escalate via fresh subagent calls so the cached system/tool prefix stays hot (`96.6%` hit rate in Hermes replay).
- **Vision multi-turn:** `v2.2.0` (`d3c04712`, verified on `:8000`) caches both decoded image pixels (`DecodeCache`) and encoded image embeddings (`VisionCache`: `3.93 MB` retained on 2-image turn, `0` `swscaler` warnings) scoped per connection/session, alongside the [`18d1da58`](https://github.com/drwolfen/ling-3.3-flash-r9700-radiance/commit/18d1da58) M-RoPE CSA `T <= 512` fix.

---

## `v2.1.0` Audit Resolution & Credits

### `v2.1.0` Audit Resolution (vs `v2.0.0` Follow-Up Items)
1. **Adaptive Draft Depth (`Cell 3`):** Evaluated `draft-window: adaptive` + `draft-hybrid: on` against fixed `d=5`; prompt lookup degraded Hermes warm decode and code/`39K`, so fixed `d=5` + DSpark remains the empirical winner (while `--num-speculative-tokens 0` stays supported on the same `.rad`).
2. **`--tp-wire exact` Re-Benchmark (`Cell 2`):** Verified `20/20` Cyber-10 on both `wht6` and `exact`; `exact` slowed prefill `-5.6%` to `-9.1%`, confirming `wht6` is optimal.
3. **Pass-2 Hardening:** Resolved `c=2` replay bug (`shared_one_filled`), restored `32`-tok decode arena (`5,880` slots/card), enabled `MLA_PAGED_MR=1` (`0` spills), and bounded `thinking_budget` via `RADIANCE_THINK_MAX_FRAC=0.75` (`20/20` Cyber-10 with `0` empty outputs).

### Credits
- Base engine: [StillDeadcode/radiance](https://codeberg.org/StillDeadcode/radiance) (`Apache-2.0`).
- Fork base: [`drwolfen/ling-3.2-flash-r9700-radiance`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance) `v3.5.0` ([`77656230`](https://github.com/drwolfen/ling-3.3-flash-r9700-radiance/commit/77656230)).
- Sibling references: [`drwolfen/nemochonk-flash-422b-r9700-radiance`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance) (Vision/Schema caching & SVG/catalog conventions) and [`drwolfen/deepseek-v4.1-flash-r9700-affinity`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity) (dual-NUMA THP & R9700 runtime discipline).
- Uncensored checkpoint: [`OBLITERATUS/Ling-3.3-flash-OBLITERATED`](https://huggingface.co/OBLITERATUS/Ling-3.3-flash-OBLITERATED) (`MIT`).
- Verification kit: [`Blackfrost-Research/Ling-3.3-flash-DERISKED`](https://huggingface.co/Blackfrost-Research/Ling-3.3-flash-DERISKED).
