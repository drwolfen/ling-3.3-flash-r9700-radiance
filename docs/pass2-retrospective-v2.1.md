# Pass 2 Retrospective — Holistic Engine Audit & `v2.1.0` Re-Iteration

This retrospective documents the incorrect assumptions and cross-patch defects uncovered while auditing and benchmarking **`ling-3.3-flash-r9700-radiance v2.1.0`** (`-rc1`, `-rc2`, Pass-1, and Pass-2) across all 9 holistic optimization tracks on Dual R9700 (`gfx1201`, TP=2) + Dual Xeon Platinum 8160.

---

## 1. Stateful `shared_one_filled` Broke Determinism on Concurrent Decode (`c=2`)

- **Initial Assumption (`v2.1.0-rc1`):** Skipping `op_shared_one` after `T <= shared_one_filled` inside `arch/bailing_hybrid/bailing_hybrid.cpp` (`DsparkModel`, `Model`, `dspark_query`, `mtp`, `step`) seemed like a harmless micro-optimization.
- **Failure Observed:** In Cell 1 (`ab1_bench`), concurrent `c=2` decode (`10` draft positions) failed immediately with `RAD_E_STATE`:
  `draft pass 1 at 10 tokens issued differently from its recording after 0 plays: stretch 0: kind 0 [0, 25) against [0, 24)`.
  Recording sighting 1 emitted `op_shared_one` and mutated `shared_one_filled = 10`; audit sighting 2 skipped `op_shared_one` and aborted replay.
- **Pass-2 / `-rc2` Fix & Verification:** Removed `shared_one_filled` completely so `op_shared_one` is issued deterministically (~`1 us` on GPU tape) and added a batch-growth determinism unit test in `tests/bailing_hybrid_arch_test.cpp` (`17,635` checks / `24` cases PASS). Concurrent `c=2` passed cleanly in Cells 1A (`42.49 tok/s`), 1B, 2, 3, Pass-1 (`37.00 tok/s`), and Pass-2 (`36.41 tok/s`) with `0` errors.

---

## 2. Staged Prefill + `CPU-TAIL` Contention & DDR4 Saturation at `PREFILL_MAX=8192/24`

- **Initial Assumption:** Raising `RADIANCE_CPU_TAIL_PREFILL_MAX` from `4096` / `16` to `8192` / `24` (`Cell 1B`) would speed up medium prefill and off-load more GPU work during `8.4K`..`32K` steps.
- **Failure Observed (`-rc1` Audit & `Cell 1B`):**
  1. Static audit caught two cross-patch contention paths: `Ctx::ct_on()` (`core/runtime/ctx.h`) and `Ctx::ct_post()` (`core/runtime/cputail.cpp`) did not check `!staging_`, and `moe_step_shexp_sliced_rows` (`arch/bailing_hybrid/bailing_hybrid.cpp`) checked `rows <= 8192` rather than `T <= ct_rmax`, letting CPU-TAIL compete with DMA prefill staging on `8,192–16,384` slices.
  2. Empirically in `Cell 1B`, while `8.4K` cold prefill rose (`742.2 -> 1,062.3 tok/s`), DDR4 dual-socket bandwidth saturated to `59.4 GB/s` / `1,199 us/layer`, slowing Hermes warm median TTFT (`4.144 -> 4.526 s`), `c=1` (`31.13 -> 28.29 tok/s`), and `c=2` (`42.49 -> 34.91 tok/s`).
- **Fix & Verification:** Added `!staging_` guards to `ct_on()`/`ct_post()` and gated both `MoeQ::pass` and `moe_step_shexp_sliced_rows` on `ct_prefill_max` (`cputail_test`: `22,067` checks / `28` cases PASS). Reverted runtime env to `4096 / 16` (`Cell 1A` winner), sustaining `73.2–75.8 GB/s` and `~661 us/layer` across `842K+` Pass-2 layers with `0` merge timeouts and `0` late wakes.

---

## 3. Silent Port Regressions Caught Between Pass-1 and Pass-2

Audit of inherited `Dockerfile` diffs from sibling `nemochonk-radiance` exposed three silent regressions shipped in Pass-1:

1. **`RADIANCE_ARENA_MIN_LEVEL=256` (`core/engine_bringup.cpp`, `Dockerfile`):**
   - A `nemochonk` port removed the `32`-token decode arena tier and hardcoded `min_level = 256`. On Ling-3.3 (`dspark_taps` transient), `32` tokens needs only **`21.18 MiB`** (lending `8.68 GiB`), whereas `256` tokens pins **`689.48 MiB`** (lending `8.02 GiB`) — wasting **`668.30 MiB/card`** (`~173–175` decode expert slots/card).
   - **Pass-2 Fix:** Restored the two-tier `decode_lo` (`default min_level = 32`) + `[256, 1024, 4096, 16384]` ladder in `Engine::probe_arena_levels()`. Recovered **`5,880` decode expert slots/card** (`2,872` slab + `711` KV + `2,297` arena; `+173` vs Pass-1's `5,707` and `+90` vs `v2.0.0`'s `5,790`).
2. **`RADIANCE_THINK_HESITATION_MAX_NGRAM_REPEAT=0` (`Dockerfile`):**
   - Pass-1 accidentally disabled Ling-3.3's calibrated `hes=3@384` 4-gram loop breaker (`0` instead of `3`), contributing to Pass-1 Decisiveness slowing to `160–170 s` and Verbosity IQ bloating to `8,300` completion tokens (`6,652` in `<think>`).
   - **Pass-2 Fix:** Restored `RADIANCE_THINK_HESITATION_MAX_NGRAM_REPEAT=3`. Decisiveness wall dropped **`-47.3%`** (`169.97 -> 89.58 s`) on `low_b2048_pp0` and **`-29.0%`** on `high_b2048_pp0`; Verbosity IQ maintained **`10/10`** while speeding up to **`45.85 tok/s`** (`4,515` comp tokens).
3. **`RADIANCE_DRY_RESET_ON_THINK_CLOSE=0` (`Dockerfile`):**
   - Keeping `DRY_RESET_ON_THINK_CLOSE=0` penalized visible answer tokens against tokens emitted earlier inside `<think>`. Restored `RADIANCE_DRY_RESET_ON_THINK_CLOSE=1` alongside `RADIANCE_PEN_SKIP_THINK=1` and `RADIANCE_DRY_SKIP_THINK=1`.

---

## 4. Unclamped `thinking_budget > max_tokens` Truncating Visible Answers

- **Symptom in Pass-1:** Whenever a caller's `max_tokens` was smaller than or close to `thinking_token_budget` (e.g., `arch_tradeoff` `max_tokens=1024` vs `budget=2048`; `Cyber-10` `max_tokens=2048` vs server default `budget=4096`), `<think>` consumed the entire `max_tokens` window and left **`0` visible content characters** (`finish_reason="length"`).
- **Constraint Discovered:** Mutating `SamplingParams::thinking_budget` at HTTP parse time in `core/server/oai.cpp` would break `tests/server_test.cpp:2183` (`sp.thinking_budget == 64` asserted when `default_max_tokens == 32`).
- **Pass-2 Fix & Verification:** Added `effective_thinking_budget(thinking_budget, max_tokens, max_frac)` in `core/sample/sampler.h` and opt-in `RADIANCE_THINK_MAX_FRAC` (`default 0.0f` in C++, `0.75` in image `ENV`, applied only when `max_tokens >= 128`), scaling both `soft_close` and hard `force_close`.
  - Unit-verified in `tests/sample_test.cpp` (`effective_thinking_budget_clamps_to_max_tokens_fraction_above_128`).
  - GPU-verified in Pass-2: **`Cyber-10 20/20`** (`0` refused) improved from empty `buffer_overflow` (`chars=0`) to **`100%` non-empty visible replies (`1,328–5,798` chars across all 10 `thinking_on` prompts)**, and Decisiveness `arch_tradeoff` went from `ch=0 (length)` -> `ch=359 (stop)`.

---

## 5. Assumed Optimizations Disproved by A/B Data & Trade-Offs Kept Transparently

1. **`--tp-wire exact` (`Cell 2`) Rejected (`wht6` Kept):**
   - `tp-wire exact` slowed long-context prefill by **`-5.6%` to `-9.1%`** (`130.1K` `1,248.7` vs `1,373.8 tok/s` under `32K`-span comparison, `104.2 s` vs `94.7 s`) without changing Cyber-10 safety (**`20/20`** on both). `--tp-wire wht6` won.
2. **`RADIANCE_MLA_PAGED_MR=1` (`Cell 2`) Adopted:**
   - Multi-row paged MLA decode lifted `130.1K` decode (`21.18 -> 22.58 tok/s`, `+6.6%`) and sustained `0` kernel errors (`r4d_selftest TOTAL_NONZERO=0`). Enabled by default in `v2.1.0`.
3. **`draft-window: adaptive` + `draft-hybrid: on` (`Cell 3`) Rejected (`fixed` + `off` Kept):**
   - Prompt lookup hijacked DSpark's 5-token block on repeated JSON tool schemas and NIAH haystacks, slowing Hermes warm decode (`50.36 -> 44.94 tok/s`), `AL:code` (`44.10 -> 39.14`), and `39.1K` decode (`30.48 -> 21.10`). Fixed `d=5` + DSpark won cleanly.
4. **`--prefill-span 8 --prefill-span-min 8192` (`Cell 3`) Adopted:**
   - Restored full `32,768`-token prefill batches (`8 x 4096`), cutting `39.1K` cold TTFT (`35.75 -> 27.45 s`) and Hermes Turn-0 TTFT (`35.57 -> 30.20 s`, `29.77 s` in Pass-2).
5. **Honest `--checkpoint-draft-window` Remainder Trade-Off (`8.4K` / `78.1K` Warm TTFT):**
   - Enabling `checkpoint-draft-window: true` eliminates draft window refills completely (**`draft_refills_total = 0`**, **`0` stale checkpoints**) and cuts Hermes warm TTFT (`5.862 -> 4.268 s`). Because sliding-window KV (`kv_dspark`) snapshots only at step boundaries (`core/mem/kv.cpp:346` disables mid-chunk staging when `window_ck_bytes_ > 0`), prompts whose length leaves a tiny remainder modulo `checkpoint-interval=4096` (`8426 % 4096 = 234`, `78106 % 4096 = 282`) re-run that short tail on warm hit (`1.07–1.30 s`), whereas aligned/larger tails (`19.6K`, `39.1K`, `130.1K`) hit **`0.19–0.51 s`** (`388.9x` warm speedup at `130.1K`).
6. **Unchanged Optimal Artifacts Confirmed (Tracks 8 & 9):**
   - **`OBLITERATUS/Ling-3.3-flash-OBLITERATED`** + **`inclusionAI/Ling-3.3-flash-dspark`** remains the strongest uncensored checkpoint (`20/20` Cyber-10, `10/10` IQ), and the existing **`281.52 GiB` `ud-iq6kda-w4nl64`** `RAD2` file matches dual-R9700 capacity without re-quantizing. Only a new **75-layer (`L4..L71` + DSpark `H72..H74`) expert profile** (`34,931` entries, `835,113` histograms, `0` dropped) was regenerated.
