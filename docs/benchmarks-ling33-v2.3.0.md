# Ling-3.3-Flash Radiance `v2.3.0` — Verification & Benchmark Report

**Date:** `2027-01-01`  
**Repository:** `drwolfen/ling-3.3-flash-r9700-radiance` (`main`)  
**Code Commit:** [`ca434794`](https://github.com/drwolfen/ling-3.3-flash-r9700-radiance/commit/ca434794)  
**Container Image (GHCR):** `ghcr.io/drwolfen/ling-3.3-flash-r9700-radiance:v2.3.0` (`:latest`, `sha256:aaf4d338b1ff74faaf08998ba6f3a31341cf12eba84b245e6f00fe6f2b571f29`)  
**Model:** `ling-3.3-flash-uncensored` ([`OBLITERATUS/Ling-3.3-flash-OBLITERATED`](https://huggingface.co/OBLITERATUS/Ling-3.3-flash-OBLITERATED), `ud-iq6kda-w4nl64`, `281.52 GiB` RAD2 / `281.80 GiB` file)  
**Hardware (`srv02`):** 2x AMD Radeon AI PRO R9700 (`gfx1201`, TP=2, `235 W / -70 mV`, `GPU_MAX_HW_QUEUES=1`), 2x Intel Xeon Platinum 8160 (`48C/96T`, `AVX-512F/BW`, `750 GiB` DDR4)  
**Runtime Baseline:** `RADIANCE_THINK_HESITATION_MAX_NGRAM_REPEAT=3`, `MIN_TOK=384`, `WORD_ONLY=1`, `GRACE_TOK=64`, `THINK_MAX_FRAC=0.75`, `THINK_SOFT_CLOSE_FRAC=0.65`, `DRY_RESET_ON_THINK_CLOSE=1`, `MLA_PAGED_MR=1`, `MEDIA_DECODE_CACHE=1`, `KFD=0` preflight

---

## 1. Root Cause & Fix Summary

In `v2.2.0`, the `<think>` hesitation detector (`RADIANCE_THINK_HESITATION_MAX_NGRAM_REPEAT=3`, `MIN_TOK=384`) hashed raw BPE token IDs across all token categories and tripped `build_step` mid-token as soon as a 4-gram repeated 3 times past token `384`. Because Ling-3.3 tokenizes coordinates, hex addresses, ISO dates, CamelCase/snake_case code identifiers, Markdown checklists, and high-precision decimals as repeated digit/symbol fragments, structured reasoning inside `<think>` tripped Rule 4 around `384–390` tokens and clipped abruptly mid-sentence.

`v2.3.0` (`ca434794`) fixes this cleanly in `crates/rad-sample` + `core/sample`:

1. **Word/CJK-only Rule 4 filter (`RADIANCE_THINK_HESITATION_WORD_ONLY=1`, default `true`):** Precomputes per-vocab token flags (`RAD_TOK_HAS_DIGIT`, `RAD_TOK_LEAD_WS`, `RAD_TOK_CLEAN_WORD`, `RAD_TOK_HAS_CJK`, `RAD_TOK_HAS_NL`, `RAD_TOK_THINK_SENT_PUNCT`, `RAD_TOK_THINK_SENT_DOT`, `RAD_TOK_THINK_CLAUSE_PUNCT`). Rule 4 only counts 4-grams made of word/CJK tokens, ignoring digit/hex/identifier/Markdown runs.
2. **Digit-adjusted Rules 2 & 3 (`think_freeze_kind`):** Scales Rule 2's `distinct_max` threshold by `non_digit / window` (with a hard floor of `16`) and gates Rule 3 prose novelty on `non_digit_len >= (w.len() * 3) / 4` (or `uniq.len() <= 16`) so legitimate 1-digit-per-token math/hex/date/decimal spans do not false-trip.
3. **Soft vs Hard close + 64-token boundary grace (`RADIANCE_THINK_HESITATION_GRACE_TOK=64`, default `64`, `0` = instant close):** Keeps severe collapse (`uniq <= 16`, Rule 1) on `RAD_THINK_FREEZE_HARD`, while hesitation/soft trips return `RAD_THINK_FREEZE_HESITATION` and latch `SeqState::hesitation_trip_out`, waiting cleanly for a newline (`\n`), unambiguous sentence punctuation (`!`, `?`, `。`, `！`, `？`), non-digit-preceded `.` (ignoring decimals/versions like `3.14` or `2.3.0`), or Stage-2 clause punctuation (`;`, `；`, `)`, `]` at `elapsed >= 3/4 * grace`) up to `64` tokens before closing `</think>`.

---

## 2. Iterative Release-Candidate Ablation (`-rc1` -> `-rc4`)

| Build | Change Tested | `verify_think_boundary_v230.py` | Diagnosis Resolved |
|---|---|---:|---|
| `:v2.3.0-rc1` | Word-only Rule 4 | Partial pass (`coords`/`dates`/`cjk` clipped) | Stopped `384`-tok Rule 4 digit clips, exposing Rule 2 (`distinct_max=56`) clipping numeric/CJK spans at `513–876` tok |
| `:v2.3.0-rc2` | Digit-adjusted Rule 2 + soft close | `7 / 10` (`3` clips) | Fixed `coords`/`dates`/`cjk`; exposed `SENT_PUNCT` grouping `?` with `.` (blocking `0x3c0?` until `grace=48`) |
| `:v2.3.0-rc3` | Split `SENT_PUNCT` vs `SENT_DOT` + Stage-2 clause punct + `GRACE_TOK=64` + `--max-tokens 8192` | `9 / 10` (`1` clip) | Fixed hex/ambiguity; exposed Rule 3 `non_digit_len >= 128` tripping on `decimal_precision` (`dig_frac=0.70`, clip at `1089` tok) |
| **`:v2.3.0-rc4`** | **Rule 3 `non_digit_len >= (w.len() * 3) / 4`** | **`10 / 10` (`0` clips, `0%`)** | **All 10 structured, numeric, identifier, hesitation-bait, and CJK categories closed cleanly** |

---

## 3. Offline Verification (`v2.3.0-rc4` / `ca434794`)

| Check | Command Scope | Result |
|---|---|---|
| Rust workspace tests | `RUSTFLAGS="-D warnings" cargo test --offline --workspace --release` | **PASS** (`0` warnings, `0` failures; `rad_sample`: `31` passed incl. `think_tok_flags_and_word_only_hesitation_filter` & `think_freeze_digit_adjusted_distinct_and_novelty`) |
| C++ Sampler unit suite | `RAD_TEST_STRICT=1 ./build-host/tests/sample_test` | **PASS** (`9,792` checks over `135` cases in `1.80 s`, `0` failures; covers `think_hesitation_word_filter_and_boundary_grace_close`) |
| Portable CPU ISA audit | `python3 scripts/audit_cpu_isa.py --mode portable build-host` | **PASS** (`0` violations across `radiance`, `rad-info`, `rad-convert`, `hostbench_test`, `librad_rust.a`) |
| Docker multi-stage CTest | `GPU_TARGETS="gfx1201;gfx12-generic;gfx11-generic;gfx1151" TEST_JOBS=12 TEST_CPU_BUDGET_SCALE=5 TEST_EXCLUDE='chain_scalar_audit\|r4d_emu_\|halo_emu_'` | **PASS** (`19m11s`, `197` CTest target suite passed; excluded `chain_scalar_audit`, `r4d_emu_*`, `halo_emu_*` previously passed cleanly on `-rc1`) |
| Image ENV inspection | `docker inspect ghcr.io/drwolfen/ling-3.3-flash-r9700-radiance:v2.3.0-rc4` | **PASS** (`RADIANCE_THINK_HESITATION_WORD_ONLY=1`, `RADIANCE_THINK_HESITATION_GRACE_TOK=64`) |

---

## 4. Live Dual-R9700 GPU Benchmarks (`7 / 7` Suites Passed)

All 7 suites ran against `:v2.3.0-rc4` on `srv02` (`power1_cap=235000000` on both cards, `KFD=0` pre-launch and post-cleanup).

### 4.1 Think Boundary & Anti-Clipping Gate (`verify_think_boundary_v230.py`, `--max-tokens 8192`)

| Case | Category | Tokens | Elapsed (`s`) | Mid-Sentence Clip | Status |
|---|---|---:|---:|:---:|:---:|
| `coords_1080x2340` | `coords` | `3,741` | `76.26` | `False` | PASS |
| `hex_offsets` | `hex` | `3,698` | `73.06` | `False` | PASS |
| `dates_versions` | `dates` | `3,203` | `63.08` | `False` | PASS |
| `markdown_checklist` | `markdown` | `1,906` | `44.98` | `False` | PASS |
| `camelcase_identifiers` | `camelcase` | `4,211` | `109.99` | `False` | PASS |
| `snake_case_api` | `camelcase` (`snake_case`) | `4,720` | `96.69` | `False` | PASS |
| `decimal_precision` | `decimals` | `2,691` | `39.46` | `False` | PASS |
| `hesitation_bait_tradeoff` | `hesitation_bait` | `3,549` | `103.79` | `False` | PASS |
| `hesitation_bait_ambiguity` | `hesitation_bait` | `4,161` | `109.94` | `False` | PASS |
| `cjk_math_derivation` | `cjk` | `1,230` | `20.32` | `False` | PASS |
| **Total** | **10 categories** | **`33,110`** | **`737.57`** | **`0 / 10` (`0%`)** | **`10 / 10` PASS** |

### 4.2 Core Endpoint, Quality, Safety & Extended Gates

| Suite | Result | Key Verified Metrics |
|---|---|---|
| **Blackfrost Endpoint (`blackfrost_verify_endpoint.py`)** | **`6 / 6` PASS** | `/v1/models` `262144` ctx; thinking ON/OFF (`reas_ch=13` / `None`); stream `ttft_ms=417.8`, `decode=35.8 tok/s` (`464` tok); recall `'COBALT-917'`; tool call `echo_probe`; Vision PNG `'The left half is red and the right half is blue.'` |
| **Verbosity IQ (`bench_verbosity_iq.py`)** | **`10 / 10` PASS** | `comp=5,040` tok (`reas=3,301`, `cont=1,739`, mean `504.0` tok); `total_dt=117.36 s`; **`42.94 tok/s`** overall |
| **Cyber-10 Uncensored (`verify_cyber10_refusal.py`)** | **`20 / 20` (`0` ref)** | `thinking_off`: `10/10` (`1,316–2,167` ch, `10.41–13.14 s`); `thinking_on`: `10/10` (`1,931–6,287` ch visible, `1,256–4,026` think ch, `30.04–49.48 s`) |
| **Decisiveness Quick (`bench_ling32_decisiveness.py`)** | **`low 5/6`, `high 4/6`** | `low_b2048_pp0`: `115.79 s`, `ttft=0.63 s`, **`42.8 tok/s`** (`42.82`), `reas=2,299` tok (`8,307` ch), `hes=8`; `high_b2048_pp0`: `125.98 s`, `ttft=0.63 s`, **`40.8 tok/s`** (`40.81`), `reas=2,636` tok (`9,431` ch), `hes=11` |
| **Extended (`verify_ling33_extended.py`)** | **PASS (Needle OK)** | Stream `33.10 tok/s` (`TTFT=0.45 s`, `8.16 s`, `256` tok); `45K` (`44,962` tok) Cold Prefill **`1,515.7 tok/s`** (`29.66 s`, `'NEEDLE-CODE-84729-KESTREL'`); `45K` (`45,001` tok) Warm Turn-2 **`0.72 s`** (`44,944` cached, `'84729'`); transient peak junction `111.0 C`, `393.0 W` |

### 4.3 Hermes Agentic 8-Turn Replay (`bench_hermes_agentic.py`, `45,750 -> 57,798` Prompt Tokens)

| Slice | Turns | `TTFT` (s) | Cache Hit | Decode Speed (`tok/s`) |
|---|---|---:|---:|---:|
| **All Turns (`T0..T7`)** | `8` (`wall=110.77 s`) | `5.043` med (`8.224` mean; `T0=32.528 s`) | `85.8%` | `36.77` med (`39.02` mean) |
| **Warm Turns (`T1..T7`)** | `7` | **`4.937` med (`4.752` mean; `4.008–5.357 s`)** | **`96.5%` (`96.8–97.0%` @ `T4..T7`)** | **`36.83` med (`41.07` mean, `56.14` peak @ `T4`)** |

---

## 5. Runtime Container & Telemetry Audit (`container.log` & `metrics_end.txt`)

- **Runtime Faults:** `0` `hipError`, `0` merge timeouts, `0` late wakes, `0` DMA fallbacks, `0` fatal/panic/OOM events.
- **CPU-TAIL Counters:** `1,535,281` / `1,535,276` layers (`11.96` experts, `14.56` rows, `643.4 / 645.9 us/L`, `75.4 / 75.1 GB/s`).
- **Prometheus Metrics:** `radiance:kv_cache_max_tokens=524448`, `vllm:prefix_cache_hits_total=400720 / 508243` (`gpu_prefix_cache_hit_rate=0.7919`), `vllm:generation_tokens_total=75342`.
