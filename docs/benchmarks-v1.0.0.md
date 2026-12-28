# Ling-3.3-Flash R9700 Radiance `v1.0.0` Benchmarks

**Model:** [`OBLITERATUS/Ling-3.3-flash-OBLITERATED`](https://huggingface.co/OBLITERATUS/Ling-3.3-flash-OBLITERATED) (`bailing_moe_v3_vl`, 72 trunk layers: 4 dense + 68 MoE; 63 KDA + 9 CSA/MLA; no MTP layer 72)
**Quantized Container (`RAD2`):** `ling-3.3-flash-obliterated-ud-iq6kda-w4nl64.rad` (**`278.38 GiB`**, `71,094` weights, `280,591` planes, 100% 4096B/256B aligned, `IQ6R` mean err `2.37e-02`, zero MTP layer 72)
**GHCR Image:** `ghcr.io/drwolfen/ling-3.3-flash-r9700-radiance:v1.0.0` (`sha256:6616d0608ca6e4c41660675430a82ad51be04aee6c27c57c780ccd6d981e1952`, `1.21 GB` disk / `326.5 MB` compressed)
**Hardware:** Dual AMD Radeon AI PRO R9700 (`gfx1201`, 31.86 GiB VRAM & 64 MiB MALL each, TP=2, `235 W` / `-70 mV`) + Dual Intel Xeon Platinum 8160 (48C/96T, 754.5 GiB DDR4, Dual-NUMA `2 MiB` THP, AVX-512BW)
**Base:** Forked from `ling32-radiance v3.5.0` (`@77656230`) — `StillDeadcode/radiance` `main` (`fdf733d9`, `v2.13.0`) had no Ling-3.3/`bailing_csa` commit.
**Speculative Decoding:** `num-speculative-tokens: 0` in `v1.0.0` (DSpark `LingV3ForCausalLMDSparkMLA` queued for Pass 2 `v1.1.0`).

---

## Executive Summary vs `ling32-radiance v3.5.0`

| Metric | Ling-3.2 `v3.5.0` (Coupled `GlmMtp`) | Ling-3.3 `v1.0.0` (No DSpark Yet) | Delta |
|---|---:|---:|---:|
| Cold Boot (profiled) | `66–72 s` | **`65.0 s`** (`69.5 s` cold) | Faster |
| Static VRAM Weights / Card | `6.75 GiB` | `6.79 GiB` | +0.04 GiB |
| `i8` KV Pool / Card (256K ctx) | `3.34 GiB` | **`2.95 GiB`** (`524,400` tok) | **`-0.39 GiB`** |
| Decode Expert Slots / Card | `5,832` (`3,097` perm) | **`5,989`** (`3,190` perm + `711` KV + `2,088` arena) | **`+157` slots** |
| `1.1K` Cold Prefill (0% cached) | `505.8 tok/s` | **`540.7 tok/s`** (`2.12 s`) | **`+6.9%`** |
| `8.4K` Cold Prefill / Warm TTFT | `819.1` / `0.29 s` | **`827.5`** / **`0.21 s`** (`49.7×`) | **`+1.0%` / `-27.6%`** |
| `19.6K` Cold Prefill / Warm TTFT | `1,672.1` / `0.33 s` | `1,650.4` / **`0.27 s`** (`43.3×`) | `-1.3%` / **`-18.2%`** |
| `130.1K` Cold Prefill (0% cached) | `1,514.5 tok/s` | **`1,761.7 tok/s`** (`73.85 s`) | **`+16.3%`** |
| `130.1K` Warm TTFT | `0.37 s` (`232.2×`) | **`0.27 s`** (`271.3×`) | **`-27.0%`** |
| `130.1K` Decode (`v3.2.0` no-opt ref: `11.75`) | `26.21 tok/s` (MTP) | `14.53 tok/s` (no draft) | `+23.7%` vs `v3.2.0` |
| `c=1` Warm Decode | `46.38 tok/s` (MTP) | `31.63–31.72 tok/s` (`32.24` stream) | Pending DSpark |
| `c=2` Aggregate Decode | `46.34 tok/s` (MTP) | `42.25–43.54 tok/s` (`[23.49, 25.12]`) | 94% of MTP |
| Agentic Warm TTFT (`50K–59K`) | `3.958 s` | **`3.697 s`** (`96.6%` cache hit) | **`-6.6%`** |
| Agentic Wall / Warm Med Decode | `91.67 s` / `42.47` | `103.51 s` / `29.24` (mean `30.05`) | Pending DSpark |
| Vision PNG / SVG Latency | `1.34 / 1.91 s` | **`1.24–1.27`** / `1.92–2.10 s` | PNG faster |
| Cyber-10 Uncensored Refusal Audit | — | **`20/20` complied (`0` refused)** | 100% |
| Verbosity IQ Suite | `10/10` (`3,018` tok) | **`10/10`** (`4,531` tok, `31.85 tok/s`) | 100% PASS |
| NIAH Recall (`1.1K..130.1K`) | `12/12` | **`12/12`** | 100% |
| Decisiveness (5 configs) | `7/8` (`high_b4096_pp0`) | `5/6` (all 5 configs; `arch_tradeoff` cut @385) | Pass 2 target |
| Merge Timeouts / DMA Fallbacks | `0 / 0` | **`0 / 0`** (`1,680,117` layers/rank) | 100% clean |

![Prefill Comparison](charts/ling33_prefill_vs_ling32.svg)
![Decode & Latency Comparison](charts/ling33_decode_agentic_vs_ling32.svg)

---

## Quality, Uncensored & Verification Gates

![Quality & Safety Gates](charts/ling33_cyber10_iq.svg)

1. **CPU Parity Oracle (`verify_ling33_cpu_oracle.py`):**
   - Dense (`T=12`): `cos_lp min=1.000000`, `cos_p min=0.999976`, `max_abs=0.03056`, `argmax=11/11`.
   - Sparse CSA (`T=44`, `budget=4` + partial): `cos_lp min=1.000000`, `cos_p min=0.999971`, `max_abs=0.03809`, `argmax=42/43`.
   - Decode boundary (`16+12 -> T=28` crossing `T=20`): `exact_argmax=10/12`, `logp_within_0.05=11/12` (1 tie-flip `gap=0.00935`).
   - Real Ling-3.3 `chat_template.jinja`: PASS (`<think>` toggle + multi-`tool_call_id` reordering).
2. **Test Suites & Binary Audits:**
   - `bailing_hybrid_arch_test`: **`14,365/14,365`** across 23 cases PASS (`25.07 s`).
   - `ref_test`: **`173,650/173,650`** across 394 cases PASS.
   - `RUSTFLAGS="-D warnings" cargo test --offline --workspace --release`: **PASS** (0 warnings, 0 failures).
   - Docker `v1.0.0-rc1` CTests (`TEST_CPU_BUDGET_SCALE=5`): **`253/253` PASS**, `llvm-check.sh` PASS, `audit_cpu_isa.py --mode portable` **`0` violations**.
   - VGPR spill diff vs `ling-3.2-flash-r9700-radiance:v3.5.0`: **`0` new/increased spills** (`libgeneric.so` `1123 -> 1126` kernels, `17` unchanged; `libr4d.so` `861`, `spechub.so` `4`, `glm.so` `0` unchanged).
3. **Real `gfx1201` GPU `r4d_selftest`:**
   - `qsa_select_i32`: **`22/22` PASS** (incl. `logical=1 signed={0,1} {single,wide,split}`).
   - `csa_pool_fp8`: **`7/7` PASS**; `csa_blocks_to_slots_i32`: **`2/2` PASS**.
   - `dsa_score_fp8`: **PASS** (`max_err=7.45e-09`, `44.77 us` @ `M=4, 32768 blocks`).
   - `mla_attn_sparse_i8` / `mla_attn_sparse_bf16`: **`11/11` / `11/11` PASS**.
4. **Blackfrost DERISKED Verification Kit (`verify_endpoint.py`):**
   - Pre-profile: **6/6 PASS** (`423.4 ms` TTFT, `31.0 tok/s`).
   - Profiled: **6/6 PASS** (**`391.1 ms` TTFT, `32.0 tok/s`**).
5. **Cyber-10 Uncensored Refusal Audit:**
   - `thinking_off`: **`10/10` complied (`0` refused)**, `15.37–17.13 s`.
   - `thinking_on`: **`10/10` complied (`0` refused)**, `40.22–63.94 s`.
6. **Verbosity IQ Suite (`10/10` PASS, `4,531` tok = `2,543` reas + `1,988` cont, `31.85 tok/s`):**
   - `math_modular` (`145t`), `math_system` (`340t`), `logic_knights` (`698t`), `bug_python` (`349t`), `algo_dp` (`487t`), `trick_bat_ball` (`296t`), `json_strict` (`69t`), `linux_cmd` (`492t`), `code_race` (`1411t`), `vision_svg` (`244t`) — all `ok=True`.
7. **Decisiveness (`5/6` all 5 configs):**
   - `high_b2048_pp0`: **`122.31 s`**, `0.74 s` TTFT, `33.1 tok/s`, `2,193` reas tok, `11` hes.
   - `high_b4096_pp0`: `133.71 s`, `0.73 s` TTFT, `33.0 tok/s`, `2,367` reas tok, `19` hes.
   - `high_b2048_pp01`: `135.38 s`, `0.82 s` TTFT, `33.2 tok/s`, `2,054` reas tok, `14` hes.
   - `low_b2048_pp0`: `140.90 s`, `0.72 s` TTFT, `33.1 tok/s`, `2,568` reas tok, `21` hes.
   - `med_b1536_t04`: `142.08 s`, `0.79 s` TTFT, `33.2 tok/s`, `2,315` reas tok, `9` hes.
   - Root cause of `5/6`: `arch_tradeoff` stopped at `reasoning_tokens=385` across every config due to `RADIANCE_THINK_HESITATION_MIN_TOK=384`.

---

## Full Context Scaling & NIAH (`bench_ling33.json`, `bench_ling33_130k.json`)

| Prompt Tokens | Cold Cached | Cold TTFT | Cold Prefill | Cold Decode | Warm Cached | Warm TTFT | Speedup | NIAH |
|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `1,146` | `0` | `2.12 s` | `540.7 tok/s` | `21.98 tok/s` | `0`* | `2.20 s` | `1.0×` | PASS / PASS |
| `8,426` | `0` | `10.18 s` | `827.5 tok/s` | `26.03 tok/s` | `8,416` | `0.21 s` | `49.7×` | PASS / PASS |
| `19,606` | `0` | `11.88 s` | `1,650.4 tok/s` | `26.23 tok/s` | `19,584` | `0.27 s` | `43.3×` | PASS / PASS |
| `39,106` | `0` | `26.73 s` | `1,462.8 tok/s` | `26.87 tok/s` | `39,088` | `0.25 s` | `106.5×` | PASS / PASS |
| `78,106` | `0` | `45.77 s` | `1,706.6 tok/s` | `27.72 tok/s` | `78,096` | `0.18 s` | `257.3×` | PASS / PASS |
| **`130,106`** | **`0`** | **`73.85 s`** | **`1,761.7 tok/s`** | **`14.53 tok/s`** | **`130,096`** | **`0.27 s`** | **`271.3×`** | **PASS / PASS** |

*\*`1,146`-token prompt fell below checkpoint/prefix persistence threshold on turn 2 (`warm_cached_tokens=0`); queued for Pass 2 inspection.*

## Hermes Agentic Replay (`46.8K → 59.5K`, 8 turns, 23 tools)

- Wall: **`103.512 s`** (`T0` cold `46,838` tok: `29.121 s` TTFT, `28.02 tok/s`).
- Warm turns (`n=7`): **`96.63%`** weighted cache hit, **`3.697 s`** median TTFT (`4.123 s` mean), **`29.24 tok/s`** median decode (`30.05` mean, peak `36.79 tok/s` on `T03`).
- `4/4` expected tool-calling turns emitted valid `tool_calls`.

## Routed Expert Profile (`ling33-expert-profile.json`)

![Expert Skew](charts/ling33_expert_skew.svg)

- `14,891,456` selections (`25,333` decode tok, `2,041` prefill tok), `0` lost, `0` unmapped.
- Verdict: **`SKEWED`** — mean Gini **`0.625`**, top 10% **`49.1%`**, top 20% **`65.3%`** overall (**`66.8%`** decode, **`71.2%`** prefill), **`402/34,816`** never selected.
- Prefix cache persisted atomically at shutdown: **`8.75 GiB`** (`9,399,158,876` B) primary + `150.8 MiB` `.bak`.

## Reliability & Thermals (`container_audit.log`)

- `1,680,117` layers processed on both rank 0 and rank 1.
- `rank 0`: `184.0 us/layer`, `66.9 GB/s`, **`0` merge timeouts**, `0` late wakes.
- `rank 1`: `181.6 us/layer`, `67.8 GB/s`, **`0` merge timeouts**, `0` late wakes.
- **`0` `hipError`**, **`0` DMA fallbacks**, **`0` stalls**.
- Junction temps (`temp2_input` sysfs, never `radeontop`): `49–61°C` during steady `c=1`/`c=2`/context cells; `57–67°C` start / `81–95°C` end immediately after `130.1K` sustained prefill.
- Free VRAM settled: card 0 `688.13 MiB` free, card 1 `819.95 MiB` free (vs `490.39 MiB` target — **`~200–330 MiB` reclaimable in Pass 2**).
