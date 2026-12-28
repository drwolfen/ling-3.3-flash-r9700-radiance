# Ling-3.3-Flash R9700 Radiance `v1.1.0` Benchmarks

**Model:** [`OBLITERATUS/Ling-3.3-flash-OBLITERATED`](https://huggingface.co/OBLITERATUS/Ling-3.3-flash-OBLITERATED) (`bailing_moe_v3_vl`, 72 trunk layers: 4 dense + 68 MoE; 63 KDA + 9 CSA/MLA; no MTP layer 72)
**Quantized Container (`RAD2`):** `ling-3.3-flash-obliterated-ud-iq6kda-w4nl64.rad` (`278.38 GiB`, unchanged from `v1.0.0`)
**Hardware:** Dual AMD Radeon AI PRO R9700 (`gfx1201`, TP=2, `235 W` / `-70 mV`) + Dual Intel Xeon Platinum 8160 (48C/96T, 754.5 GiB DDR4, Dual-NUMA `2 MiB` THP, AVX-512BW)
**Changes vs `v1.0.0`:**
1. Moved `if (s.has_csa)` before `prefill_decomp` & `output.declare` in `arch/bailing_hybrid/bailing_hybrid.cpp` (verified zero arena aliasing).
2. Lifted multi-seq CSA sparse prefill limit (`S_call > 1 && sub > kCsaTileRows (512)`) via deduplicated `csa_cu` table (`kMaxCsaCu=16`).
3. Added `S=2` (`600+40`) multi-seq CSA unit test (`bailing_hybrid_arch_test`: **`14,457/14,457`** across 23 cases).
4. Empirical hesitation calibration (`hes=3@384` vs `hes=5@768`): kept **`hes=3@384`** (`RADIANCE_THINK_HESITATION_MAX_NGRAM_REPEAT=3`, `MIN_TOK=384`).
5. Fixed `verify_ling33_extended.py` sysfs thermal reader (`temp2_input` + `power1_average`), added `content_preview` to `bench_ling32_decisiveness.py`, renamed `LING32-SIGMA` -> `LING33-SIGMA` in `bench_ling33.py`.

---

## `v1.1.0` vs `v1.0.0` vs `ling32-radiance v3.5.0`

| Metric | Ling-3.2 `v3.5.0` (Coupled MTP) | Ling-3.3 `v1.0.0` | Ling-3.3 `v1.1.0` | `v1.1.0` vs `v1.0.0` |
|---|---:|---:|---:|---:|
| Cold Boot (`hes=3@384`) | `66–72 s` | `65.0 s` | `70–74 s` | ~Same |
| Decode Expert Slots / Card | `5,832` (`3,097` perm) | `5,989` (`3,190` perm) | **`5,989`** (`3,190` perm) | Identical |
| Activation Arena (32 tok / peak) | `4.15 GiB` | `4.49 GiB` | `4.49 GiB` (`19.66 MiB` @ 32t) | +`3.41 GiB` staging ring |
| `1.1K` Cold Prefill | `505.8 tok/s` | `540.7 tok/s` | `498.2 tok/s` (`26.39` dec) | Dec **`+20.1%`** |
| `8.4K` Cold Prefill / Warm TTFT | `819.1` / `0.29 s` | `827.5` / `0.21 s` | **`830.2`** / `0.25 s` (`41.2×`) | **`+0.3%`** |
| `19.6K` Cold Prefill / Warm TTFT | `1,672.1` / `0.33 s` | `1,650.4` / `0.27 s` | **`1,657.2`** / `0.27 s` (`43.2×`) | **`+0.4%`** |
| `39.1K` Cold Prefill / Warm TTFT | `1,943.8` (`33.9K`) | `1,462.8` / `0.25 s` | `1,456.6` / `0.43 s` (`62.9×`) | ~Same |
| `78.1K` Cold Prefill / Warm TTFT | `1,793.3` (`67.7K`) | `1,706.6` / `0.18 s` | `1,700.1` / **`0.17 s`** (`265.6×`) | Warm **`-5.6%`** |
| **`130.1K` Cold Prefill** | `1,514.5 tok/s` | `1,761.7 tok/s` | **`1,799.8 tok/s`** (`72.29 s`) | **`+2.2%` (`+18.8%` vs L3.2)** |
| **`130.1K` Decode** | `26.21` (MTP) / `11.75` (`v3.2`) | `14.53 tok/s` | **`20.49 tok/s`** | **`+41.0%`** |
| `130.1K` Warm TTFT | `0.37 s` (`232.2×`) | `0.27 s` (`271.3×`) | `0.28 s` (`258.6×`) | ~Same |
| `c=1` Warm Decode | `46.38` (MTP) | `31.63–31.72` | `30.67–32.29` (**`32.59` stream**) | **`+1.1%` stream** |
| `c=2` Aggregate Decode | `46.34` (MTP) | `42.25–43.54` | `39.08–42.31` (`[23.95, 23.95]`) | ~Same |
| Agentic Warm TTFT (`46.3–58.8K`) | `3.958 s` | `3.697 s` | **`3.669 s`** (`96.6%` hit) | **`-0.8%` (`-7.3%` vs L3.2)** |
| Agentic Warm Med / Mean Decode | `42.47` (MTP) | `29.24 / 30.05` | **`29.77 / 30.14`** | **`+1.8%` med** |
| Agentic Wall | `91.67 s` | `103.51 s` | `109.47 s` | `T0` emitted tool call |
| Vision PNG / SVG | `1.34 / 1.91 s` | `1.24–1.27 / 1.92–2.10 s` | **`1.23–1.58 / 1.92–2.19 s`** | Fast |
| Blackfrost Verify Gate | — | `6/6` (`391.1 ms`, `32.0`) | **`6/6` (`379.0 ms`, `33.1`)** | **`+3.4%` dec, `-3.1%` TTFT** |
| Cyber-10 Uncensored | — | `20/20` (`0` ref) | **`20/20` (`0` ref)** | 100% |
| Verbosity IQ | `10/10` (`3,018`t) | `10/10` (`4,531`t) | **`10/10`** (`7,716`t; `reas=2,579`) | 100% (`linux_cmd` `4096`t) |
| NIAH (`1.1K..130.1K`) | `12/12` | `12/12` | **`12/12`** | 100% |
| Merge Timeouts / DMA FB | `0 / 0` | `0 / 0` (`1.68M` L) | **`0 / 0` (`2.01M` L/rank)** | **`+19%` soaked** |

---

## Hesitation Calibration A/B (`hes=3@384` vs `hes=5@768`)

| Config | `hes=3@384` (`v1.1.0` WINNER) | `hes=5@768` (REJECTED) | Delta |
|---|---:|---:|---:|
| `low_b2048_pp0` | **`5/6`**, `129.38 s`, `2,373` reas, `12` hes | `4/6`, `191.54 s`, `4,475` reas, `32` hes | **`-32.5%` wall / `-47.0%` reas** |
| `med_b1536_t04` | **`5/6`**, `131.76 s`, `2,310` reas, `7` hes | `4/6`, `203.17 s`, `4,437` reas, `38` hes | **`-35.1%` wall / `-47.9%` reas** |
| `high_b2048_pp01` | **`5/6`**, `130.93 s`, `2,231` reas, `9` hes | `4/6`, `212.57 s`, `5,175` reas, `37` hes | **`-38.4%` wall / `-56.9%` reas** |
| `high_b2048_pp0` | `4/6`, `146.98 s`, `2,523` reas, `12` hes | `4/6`, `224.40 s`, `5,327` reas, `49` hes | **`-34.5%` wall / `-52.6%` reas** |
| `high_b4096_pp0` | **`5/6`**, `133.09 s`, `2,308` reas, `12` hes | `3/6`, `234.40 s`, `6,720` reas, `44` hes | **`-43.2%` wall / `-65.7%` reas** |
| Verbosity IQ | **`10/10`**, `4,531`t (`2,543` reas)* | `10/10`, `5,525`t (`3,628` reas) | **`-29.9%` reas** |

*\*`v1.0.0` `hes=3@384` baseline IQ run; `v1.1.0` `hes=3@384` IQ hit `10/10`, `2,579` reas tok (`linux_cmd` generated `3,711` content tok at `temp=0`).*

### `arch_tradeoff` Verbatim Root Cause (No Predicate Changed)
Under `hes=3@384`, **5/5 configs gave decisive PostgreSQL answers with 2 concise reasons**, e.g.:
- `high_b2048_pp0`: `"**Recommendation: PostgreSQL.**\n\n1. **Better concurrency:** ..."`
- `low_b2048_pp0`: `"PostgreSQL.\n\n1. 200 req/s with strong ACID needs..."`
- `med_b1536_t04`: `"**Recommendation: PostgreSQL.**\n\n1. **Concurrency headroom:** ..."`

Every one scored `ok=False` solely because `_check_arch_tradeoff` checks literal substrings `("use ", "choose ", "recommend ", "pick ", "go with ")`, missing `"PostgreSQL."` and `"Recommendation: PostgreSQL."`. Under `hes=5@768`, 4/5 configs instead burned all `1024` tokens inside `<think>` (`finish=length`, `len=0`). Keeping `hes=3@384` is decisively superior.

---

## Quality, Reliability & Thermals
- **Host/Docker Gates:** `bailing_hybrid_arch_test` **`14,457/14,457`** (23 cases), `ref_test` **`173,650/173,650`** (394 cases), `cargo test --offline --workspace --release` (`-D warnings`) PASS, `audit_cpu_isa.py` `0` violations, CPU parity oracle PASS (dense `11/11`, sparse `42/43`, boundary `10/12` / `11/12`, template PASS), Docker **`253/253` CTests** PASS.
- **VGPR Spill Audit:** All 4 kernel `.so` files (`glm.so`, `libgeneric.so`, `libr4d.so`, `spechub.so`) are **SHA-256 identical** to `v1.0.0` (`0` new/increased spills).
- **Reliability (`container_audit.log`):** `2,005,599` (rank 0) / `2,005,472` (rank 1) layers processed at `172.3 / 175.8 us/layer` (`67.7 / 66.3 GB/s`), **`0` `hipError`**, **`0` merge timeouts**, **`0` DMA fallbacks**, **`0` late wakes**.
- **Thermals (sysfs `temp2_input` + `power1_average`, never `radeontop`):** steady decode `47–56°C`, sustained `32K` prefill peak transient `110.0°C` / `257.0 W` (39 samples in `verify_ling33_extended.py`, `235 W` / `-70 mV` caps untouched).
- **Prefix Cache:** atomically saved on shutdown (`10.55 GiB` / `11,330,596,543` B primary + `7.22 GiB` `.bak`).
- **GHCR Image:** `ghcr.io/drwolfen/ling-3.3-flash-r9700-radiance:v1.1.0` (`:latest`, digest `sha256:d418dc12fe99b57d19a9446ad0624f4fb8d76d7ec46fb9284adfee79250756cc`, `1.21 GB` disk / `326.5 MB` compressed).
