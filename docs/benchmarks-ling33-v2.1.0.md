# Ling-3.3-Flash R9700 Radiance `v2.1.0` Benchmarks (Holistic Audit & Pass-2)

**Target Model:** [`OBLITERATUS/Ling-3.3-flash-OBLITERATED`](https://huggingface.co/OBLITERATUS/Ling-3.3-flash-OBLITERATED) (`bailing_moe_v3_vl`, 72 trunk layers: 4 dense + 68 MoE; 63 KDA + 9 multi-seq CSA/MLA; native ViT PNG/SVG vision)
**Drafter Model:** [`inclusionAI/Ling-3.3-flash-dspark`](https://huggingface.co/inclusionAI/Ling-3.3-flash-dspark) (`LingV3ForCausalLMDSparkMLA`, 3 layers `blk.72..74`, taps `[55, 63, 71]`, SWA `window=2048` non-causal `anchor=1`, `block_size=5`, `mask_token_id=156894`, `markov_rank=256`)
**Unified Quantized Container (`RAD2`):** `ling-3.3-flash-obliterated-ud-iq6kda-w4nl64.rad` (**`281.52 GiB`**, `71,912` weights) — HuggingFace: [`Muoniolalusta/Ling-3.3-Flash-Uncensored-Radiance-UD-IQ6KDA`](https://huggingface.co/Muoniolalusta/Ling-3.3-Flash-Uncensored-Radiance-UD-IQ6KDA)
**GHCR Image:** `ghcr.io/drwolfen/ling-3.3-flash-r9700-radiance:v2.1.0` (`:latest`, digest `sha256:805d94304f77dfbc5a456c19d06fd6b5c885a123629e82f40cd6f383110d3793`)
**Hardware:** Dual AMD Radeon AI PRO R9700 (`gfx1201`, TP=2, `235 W` / `-70 mV`) + Dual Intel Xeon Platinum 8160 (`48C/96T`, `754.5 GiB` DDR4, Dual-NUMA `2 MiB` THP, AVX-512BW)

---

## Key Upgrades in `v2.1.0`

1. **Format & KV Efficiency:** `--kv-cache-dtype i8` (`kv_dspark i8`: `121.82 -> 61.33 MiB`, `580 B/tok`), `--state-cache-dtype f16` (`kv_kda`: `504 -> 252 MiB`), plus `--checkpoint-draft-window` (`256` pinned host slots x `78.30 MiB/rank`, `0` draft refills on prefix hits, pcache saved `6.24 GiB` in `4.9 s` vs `9.49 GiB`).
2. **VRAM & Decode Arena Recovery:** Restored two-tier `RADIANCE_ARENA_MIN_LEVEL=32` (`32 tok` uses **`21.18 MiB`**, lending `8.68 GiB`) -> **`5,880` decode expert slots/card** (`2,872` slab + `711` KV + `2,297` arena; `+90` over `v2.0.0`, `+173` over Pass-1). Regenerated complete **75-layer (`L4..L71` + DSpark `H72..H74`) expert profile** (`34,931` entries, `835,113` histograms, `0` dropped).
3. **HIP & CPUTAIL Engineering:** Enabled `RADIANCE_MLA_PAGED_MR=1` (with `!isfinite` scale sanitize and `0` VGPR spills on `attend_paged_matrix_i8` / `attend_paged_tile`), removed stateful `shared_one_filled` bug breaking `c=2` replay determinism, added `!staging_` + `PREFILL_MAX` (`4096/16`) guards in CPUTAIL/MoE, and wired dynamic `CtBalanceCfg` makespan balancing (`8192/8192/81920` capacity).
4. **32K Prefill Alignment & Thinking-Budget Safety:** `--prefill-span 8 --prefill-span-min 8192 --checkpoint-interval 4096` restores `32,768`-token prefill chunks; `RADIANCE_THINK_MAX_FRAC=0.75` (`effective_thinking_budget`) + `RADIANCE_THINK_HESITATION_MAX_NGRAM_REPEAT=3` + `RADIANCE_DRY_RESET_ON_THINK_CLOSE=1` eliminates empty `max_tokens`-truncated replies and speeds up IQ/Decisiveness cleanly.

---

## `v2.1.0` vs `v2.0.0` vs `v1.1.0` vs Ling-3.2 `v3.5.0`

| Metric | Ling-3.2 `v3.5.0` | Ling-3.3 `v1.1.0` | Ling-3.3 `v2.0.0` | **Ling-3.3 `v2.1.0` (Pass-2)** | `v2.1.0` vs `v2.0.0` |
|---|---:|---:|---:|---:|---:|
| Cold Boot | `66–72 s` | `70–74 s` | `65.0 s` | `71.6 s` | Profiled `75L` + `256` ckpt |
| Decode Expert Slots / Card | `5,832` | `5,989` | `5,790` | **`5,880`** (`2,872`+`711`+`2,297`) | **`+90` slots/card** |
| `kv_kda` / `kv_dspark` VRAM (card) | `504` / — | `504` / — | `504` / `121.82 MiB` | **`252` / `61.33 MiB`** | **`-50%` state & draft KV** |
| Extended Stream Decode | — | `32.59` | `30.52` (`0.52s`) | **`43.25 tok/s` (`0.39s`)** | **`+41.7%` dec** |
| `45K` (`32K` Ext) Cold / Warm | — | — | `28.53 s (1,576.1)` | **`28.83 s (1,559.3)` / `0.76s`** | `needle_ok=True` |
| **Verbosity IQ (`10/10`)** | `10/10` (`3,018`t) | `10/10` (`31.85`) | `10/10` (`41.53`) | **`10/10` (`45.85 tok/s`, `4,515`t)** | **`+10.4%`** (`+44%` vs `v1.1`) |
| **Decisiveness (`quick` 2 cfgs)** | — | — | `5/6` (`106–119s`) | **`5/6` `low` `89.58s` / `4/6` `high` `113.76s`** | **`-47.3%` wall vs Pass-1** |
| **Cyber-10 (`off + on`)** | — | **`20/20`** | `19/20` (`9/10` on) | **`20/20` (`>=1,328` ch all 10 `on`)** | **`100%` complied, `0` empty** |
| Blackfrost Gate (incl. Vision) | — | `6/6` (`33.1`) | `6/6` (`36.7`) | **`6/6` (`400.1 ms` / `31.2`)** | Pass (`39.0` in Pass-1) |
| Hermes Agentic `T0` / Warm TTFT | `3.958 s` | `3.669 s` | `5.862 s` (warm) | **`29.77 s` `T0` / `4.268 s` warm** | **`-27.2%` warm TTFT** |
| Hermes Agentic Warm Med / Mean* | `42.47` / — | `29.77` / `30.14` | `59.49` / `52.11` | `42.56` / `45.74` (**Pass-1 `64.29` / `56.91`**) | Zero refills (`96.6%` hit) |
| Vision PNG / SVG | `1.34 / 1.91 s` | `1.23 / 1.92 s` | `1.37–1.41 / 2.19–2.30 s` | **`1.25 s` / `1.99 s`** | **`-10%` to `-14%` latency** |
| `8.4K` Cold Prefill / Decode / Warm | `819.1` / — / `0.29s` | `830.2` / — / `0.25s` | `813.3` / `29.52` / `0.38s` | `742.6` / **`30.30`** / `1.30s` (`8.8x`) | Rem `234` (no draft refill) |
| `19.6K` Cold Prefill / Decode / Warm | `1,672.1` / — / `0.33s` | `1,657.2` / — / `0.27s` | `1,616.5` / `22.14` / `0.48s` | `1,594.6` / **`30.57`** / `0.51s` (`24.3x`) | **`+38.1%` dec** |
| `39.1K` Cold Prefill / Decode / Warm | `1,943.8` (`33.9K`) | `1,456.6` / — / `0.43s` | `1,426.7` / `32.67` / `0.33s` | `1,427.2` / `27.52` / **`0.33s` (`82.6x`)** | Pass-1 reached `31.43 / 0.31s` |
| `78.1K` Cold Prefill / Decode / Warm | `1,793.3` (`67.7K`) | `1,700.1` / — / `0.17s` | `1,666.8` / `25.05` / `0.19s` | `1,659.4` / `24.01` / `1.07s` (`44.2x`) | Rem `282` (no draft refill) |
| **`130.1K` Cold Prefill / Decode** | `1,514.5` / `26.21` | `1,799.8` / `20.49` | `1,774.2` / `21.24` | `1,769.0` / **`23.04 tok/s`** | **`+8.5%` dec** (`23.77` Pass-1) |
| **`130.1K` Warm TTFT** | `0.37 s` (`232.2x`) | `0.28 s` (`258.6x`) | `0.26 s` (`285.5x`) | **`0.19 s` (`388.9x`)** | **`-26.9%` warm TTFT** |
| **`c=1` Prose / `c=2` Agg (`d=5`)** | `46.38` / `46.34` | `32.29` / `42.31` | `28.88` / `33.73` | `28.31` / **`36.41`** (Pass-1 `37.68 / 37.00`; Cell 1A `42.49`) | **`+7.9%` to `+26%` `c=2`** |
| **Soak DSpark AL** | — | — | `3.39` (`47.73%`) | **`3.43 tok/step` (`48.51%`)** | **`+0.78 pt` acceptance** |
| Atomic Prefix Cache Save | — | `10.55 GiB` | `9.49 GiB` (`7.6 s`) | **`6.24 GiB` in `4.9 s`** | **`-34.2%` size** |
| NIAH (`12/12`) / Errors | `12/12` / `0` | `12/12` / `0` | `12/12` / `0` | **`12/12` / `0`** (`842K` L/rank) | 100% clean |

*\*Hermes Agentic difference between Pass-1 (`wall=90.52s`, warm `med=64.29 tok/s`, `mean=56.91`, `5` tool-call turns) and Pass-2 (`wall=105.42s`, warm `med=42.56`, `mean=45.74`, `6` full `256`-tok non-tool prose replies) comes from stochastic generation length (`tc=1` `33` tok vs `tc=0` `256` tok).*

---

## DSpark Acceptance Length & Conditional `pos0..pos4` (Pass-2)

| Workload / Metric | Steps | Wall tok/s | Accept Rate | **AL (tok/step)** | Conditional `pos0`..`pos4` |
|---|---:|---:|---:|---:|---|
| **`math`** (`temp=0`, `512` tok) | `100` | **`53.17`** | **`82.80%`** | **`5.14`** | `93.0% / 91.4% / 96.5% / 95.1% / 97.4%` |
| **`code`** (`temp=0`, `512` tok) | `116` | **`44.87`** | **`68.10%`** | **`4.41`** | `90.5% / 90.5% / 84.2% / 81.3% / 76.9%` |
| **`long_ctx`** (`20.3K`, `256` tok) | `86` | `13.05` | `38.84%` | **`2.94`** | `69.8% / 70.0% / 76.2% / 56.3% / 83.3%` |
| **`chat`** (`temp=0`, `512` tok) | `182` | `32.21` | `36.15%` | **`2.81`** | `74.2% / 66.7% / 54.4% / 71.4% / 57.1%` |
| **Pass-2 Full Soak** | **`12,099`** | — | **`48.51%`** (`29,348 / 60,495`) | **`3.43`** | **`78.11% / 74.86% / 76.85% / 76.72% / 77.06%`** |

---

## A/B Matrix Summary (`scratch/results-v2.1.0/`)

| Cell | Tested Change vs `v2.0.0` / Prev | Key Measured Outcome | Verdict |
|---|---|---|---|
| **1A** (`-rc2`) | `state-cache-dtype: f16`, `cdw=true`, `PREFILL_MAX=4096/16`, `span=4`, `MR=0` | `c=2 42.49`, Hermes warm TTFT `4.144s` / med `50.36`, `130.1K 21.18` / warm `0.25s`, Cyber-10 `20/20` | Kept (`f16`, `cdw=true`, `4096/16`) |
| **1B** | `PREFILL_MAX=8192/24` | `8.4K` pf `1,062.3`, but CPU-TAIL `1,199 us/L` (`59.4 GB/s`), `c=1 28.29`, `c=2 34.91`, warm TTFT `4.526s` | Rejected |
| **2** | `tp-wire: exact`, `RADIANCE_MLA_PAGED_MR=1` | `exact` slowed `8.4K -5.6%` & `130.1K -9.1%` (`104.2s`); `MR=1` lifted `130.1K` `22.58 (+6.6%)`, `0` errors | `wht6` kept, **`MR=1` kept** |
| **3** | `span=8 spanmin=8192`, `adaptive+hybrid=on`, `expert-stats` | `span=8` cut `T0` `35.57->30.20s` & `39.1K` `35.75->27.45s`; `hybrid=on` hurt Hermes/code/39K; dumped 75L profile | **`span=8` kept**, `fixed`+`off` kept |
| **Pass-1** | `v2.1.0-rc2` (`span=8`, `wht6`, `cdw=true`, `ARENA_MIN=256`, `hes=0`, `DRY_RESET=0`) | `c=1 37.68`, `AL:code 46.60`, Hermes `90.52s`/`64.29`, `130.1K 23.77`/`0.19s`; exposed 3 port bugs + `max_tokens` clamp | Replaced by Pass-2 |
| **Pass-2** | `v2.1.0` (`ARENA_MIN=32`, `MR=1`, `DRY_RESET=1`, `hes=3@384`, `THINK_MAX_FRAC=0.75`) | **`5,880` slots/card**, **`20/20` Cyber-10 (0 empty)**, **`45.85` IQ**, Decisiveness **`-47.3%`**, AL **`3.43`**, **`0` errors** | **Released `v2.1.0`** |

---

## Verification & Safety Gates (`v2.1.0`)

- **Docker Build & CTests (`:v2.1.0-pass2`):** **`251/251` CTests PASS** (`TEST_CPU_BUDGET_SCALE=3`, `TEST_JOBS=12`, excl. `hostbench_test_perf|kbench_ref`, including **`chain_scalar_audit` (`926.36 s`)**), `cargo test --offline --workspace --release` (`-D warnings`) PASS, `docker/llvm-check.sh` PASS, `audit_cpu_isa.py --mode portable` **`0` violations** across all 7 ELF/archive targets.
- **Host Unit Tests:** `sample_test` (`9,772/134` incl. `effective_thinking_budget`), `bailing_hybrid_arch_test` (`17,635/24` incl. batch-growth determinism), `cputail_test` (`22,067/28`).
- **GPU `r4d_selftest`:** `19/19` PASS + `RADIANCE_MLA_PAGED_MR=1` (`TOTAL_NONZERO=0`).
- **VGPR Spill Audit (`libr4d.so`):** `88` `gfx1201` COs, `9,447` kernels, `861` with spill/scratch — **`0` new or worsened spills vs `v2.0.0`**; `attend_paged_matrix_i8 spills: 0`, `attend_paged_tile spills: 0`.
- **Soak Reliability & Thermals (`pass2_container.log`):** `842,241 / 842,236` CPU-TAIL layers (`11.95` experts/layer, `~661 us/layer`, `73.2–75.8 GB/s`), **`0` `hipError`, `0` merge timeouts, `0` DMA fallbacks, `0` late wakes, `0` prefix cache evictions, `0` draft refills**. Sysfs thermals (`235 W` / `-70 mV`): steady decode `47–60°C`, extended `32K` prefill peak transient `111.0°C` / `244.0 W`.
