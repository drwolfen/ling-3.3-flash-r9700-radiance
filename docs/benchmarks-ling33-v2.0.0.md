# Ling-3.3-Flash R9700 Radiance `v2.0.0` Benchmarks (Native DSpark Speculative Decoding)

**Target Model:** [`OBLITERATUS/Ling-3.3-flash-OBLITERATED`](https://huggingface.co/OBLITERATUS/Ling-3.3-flash-OBLITERATED) (`bailing_moe_v3_vl`, 72 trunk layers: 4 dense + 68 MoE; 63 KDA + 9 sparse CSA/MLA; native ViT PNG/SVG vision)
**Drafter Model:** [`inclusionAI/Ling-3.3-flash-dspark`](https://huggingface.co/inclusionAI/Ling-3.3-flash-dspark) (`LingV3ForCausalLMDSparkMLA`, 3 layers `blk.72..74`, taps `[55, 63, 71]`, SWA `window=2048` non-causal block attention `anchor=1`, `block_size=5`, `mask_token_id=156894`, `markov_rank=256`, shared `token_embd` + `output.weight`)
**Unified Quantized Container (`RAD2`):** `ling-3.3-flash-obliterated-ud-iq6kda-w4nl64.rad` (**`281.52 GiB`**, `71,912` weights: `71,094` trunk reused from `v1.1.0` + `818` DSpark weights; compatible with both `num-speculative-tokens: 5` and `0`) — HuggingFace: [`Muoniolalusta/Ling-3.3-Flash-Uncensored-Radiance-UD-IQ6KDA`](https://huggingface.co/Muoniolalusta/Ling-3.3-Flash-Uncensored-Radiance-UD-IQ6KDA)
**GHCR Image:** `ghcr.io/drwolfen/ling-3.3-flash-r9700-radiance:v2.0.0` (`:latest`, digest `sha256:30871345a07084bbddacb364bdf3fe55ac14dc8b22795e8428317c6b78e58109`, `1.21 GB` disk / `326.5 MB` compressed)
**Hardware:** Dual AMD Radeon AI PRO R9700 (`gfx1201`, TP=2, `235 W` / `-70 mV`) + Dual Intel Xeon Platinum 8160 (`48C/96T`, `754.5 GiB` DDR4, Dual-NUMA `2 MiB` THP, AVX-512BW)

---

## What Changed vs `v1.1.0`

1. **Checkpoint Loader (`core/format/checkpoint.cpp`, `tools/rad_convert.cpp`):** Added `draft_model.safetensors` / `draft_model.safetensors.index.json` loading and skipped inherited target-level `quantization_config: {"quant_method": "fp8"}` when `dspark_bundle_format == "namespaced_safetensors"` and `dspark_config.quantization_config` is null/absent.
2. **Windowed Non-Causal `mla_attn_paged` + `mla_gate_slice_bf16` Selftest (`abi/rad_op_schemas.h`, `libref/ref_mla.cpp`, `libr4d/r4d_mla.hip`, `libr4d/r4d_selftest.cpp`, `tests/ref_test.cpp`):** Added optional `window` and `anchor` params (`anchor=1`: `hi = min(max(used,0), cap)`, `lo = win > 0 ? max(0, hi - qlen - win + 1) : 0`), bypassing i8 WMMA fast path when windowed, rejecting non-zero `window`/`anchor` in `tile_body`, and wiring `mla_gate_case` into `r4d_selftest`.
3. **Native `LingV3ForCausalLMDSparkMLA` (`arch/bailing_hybrid/bailing_hybrid.cpp`):**
   - Taps CSA layers `[55, 63, 71]` into a **transient** `dspark_taps` buffer extended via `rad_op_reads` through the multi-chunk context pass so `shape_probe` shrinks it at decode `max_tok=32` (`21.18 MiB` total 32-tok arena, `427 KiB` fixed).
   - Dedicated per-stage `op_ctx_kv_a` (avoids context/query buffer aliasing), replicated BF16 `RAD_KV_WINDOW` `kv_dspark` (`window=2058`, `121.82 MiB` / `2,310` blocks, not cached in prefix cache), dedicated `d.mw` (`128` experts, `top_k=4`, `Q<=10`), and `dspark_walk_step` (TP) / `dflash_markov_greedy_f32` (TP1) / `row_topk`+`dflash_select` fallback.
   - Fixed Vision M-RoPE (`rope_mixed=1`) in `dspark_context` for short prompts (`T <= kScratchRows (8192)`, where `prepare_tile_plan` is skipped) and gated `dspark_query` on `batch->rope_mixed`.
4. **Tiered Recipe (`data/recipes/ling-3.3-flash-ud-iq6kda-w4nl64.recipe`):** Added `blk.72..74.attn_output.weight` at 8-bit `IQ8R` + DSpark model-scope rules (`dspark.target_proj` bf16, norms f32, `dspark.markov_w1`/`w2` bf16 without transpose). `rad-convert --reuse` copied `71,094` trunk weights (`278.10 GiB`) untouched and wrote `818` new DSpark weights (`768` routed experts `w4nl64`, mean err `9.075e-02`; `18` projections `IQ8R`, mean err `6.33e-03`; remaining projections/norms exact `0.000e+00`).

---

## `v2.0.0` (`DSpark d=5`) vs `v1.1.0` (no DSpark) vs Ling-3.2 `v3.5.0` (Coupled MTP)

| Metric | Ling-3.2 `v3.5.0` (MTP) | Ling-3.3 `v1.1.0` (no DSpark) | **Ling-3.3 `v2.0.0` (DSpark `d=5`)** | `v2.0.0` vs `v1.1.0` |
|---|---:|---:|---:|---:|
| Cold Boot | `66–72 s` | `70–74 s` | **`65.0 s`** | **`-7% to -12%`** |
| Decode Expert Slots / Card | `5,832` (`3,097` perm) | `5,989` (`3,190` perm) | **`5,790`** (`2,780` slab + `711` KV + `2,299` arena) | `-199` for DSpark |
| 32-tok Activation Arena | `4.15 GiB` | `19.66 MiB` (`427 KiB` fixed) | **`21.18 MiB`** (`427 KiB` fixed) | **`+1.52 MiB` only** |
| **Hermes Agentic Warm Med Decode** | `42.47 tok/s` | `29.77 tok/s` | **`59.49 tok/s`** | **`2.00×` (`+99.8%`)** |
| **Hermes Agentic Warm Mean Decode** | — | `30.14 tok/s` | **`52.11 tok/s`** | **`+72.9%`** |
| **Hermes Agentic Tool-Call Turns** | — | ~`30 tok/s` | **`59.49 / 70.01 / 68.75 / 77.39 tok/s`** | **`2.0–2.6×`** |
| Hermes Agentic Warm TTFT / Wall | `3.958 s` / `91.67 s` | `3.669 s` / `109.47 s` | `5.862 s` / **`103.68 s`** | **`-5.3%` wall** |
| **Verbosity IQ** | `10/10` (`3,018`t) | `10/10` (`31.85 tok/s`*) | **`10/10` (`41.53 tok/s`, `4,535`t)** | **`+30.4%` tok/s** |
| **Decisiveness (`hes=3@384`)** | — | `4/5` configs `5/6` (`129–147 s`) | **`5/5` configs `5/6` (`106.71–118.98 s`, `38.8–42.2 tok/s`)** | **`-18% to -27%` wall** |
| **Blackfrost Verify Gate (incl. Vision)** | — | `6/6` (`379.0 ms`, `33.1 tok/s`) | **`6/6` (`431.2 ms`, `36.7 tok/s`)** | **`+10.9%` stream** |
| `1.1K` Cold Prefill / Decode | `505.8 tok/s` | `498.2` / `26.39` | **`499.7` / `28.81 tok/s`** | **`+9.2%` dec** |
| `8.4K` Cold Prefill / Decode / Warm TTFT | `819.1` / — / `0.29 s` | `830.2` / — / `0.25 s` | `813.3` / **`29.52`** / `0.38 s` (`27.1×`) | Strong |
| `19.6K` Cold Prefill / Decode / Warm TTFT | `1,672.1` / — / `0.33 s` | `1,657.2` / — / `0.27 s` | `1,616.5` / `22.14` / `0.48 s` (`25.4×`) | Strong |
| `39.1K` Cold Prefill / Decode / Warm TTFT | `1,943.8` (`33.9K`) | `1,456.6` / — / `0.43 s` | `1,426.7` / **`32.67`** / **`0.33 s`** (`82.1×`) | **`-23%` warm TTFT** |
| `78.1K` Cold Prefill / Decode / Warm TTFT | `1,793.3` (`67.7K`) | `1,700.1` / — / `0.17 s` | `1,666.8` / `25.05` / `0.19 s` (`246.7×`) | ~Same |
| **`130.1K` Cold Prefill / Decode** | `1,514.5` / `26.21` | `1,799.8` / `20.49` | `1,774.2` / **`21.24 tok/s`** | **`+3.7%` dec** |
| **`130.1K` Warm TTFT** | `0.37 s` (`232.2×`) | `0.28 s` (`258.6×`) | **`0.26 s` (`285.5×`)** | **`-7.1%`** |
| `c=1` Creative Prose (`Cell 1`) | `46.38` (MTP) | `30.67–32.29` | `27.73–28.88 tok/s` (`pos0=62–63%`) | Fixed `d=5` overhead |
| `c=2` Aggregate Decode | `46.34` (MTP) | `39.08–42.31` | `32.92–33.73 tok/s` (`12` rows/step) | Fixed `d=5` overhead |
| Vision PNG / SVG | `1.34 / 1.91 s` | `1.23–1.58 / 1.92–2.19 s` | **`1.37–1.41 / 2.19–2.30 s`** | PASS |
| NIAH (`1.1K..130.1K`) + 32K Ext | `12/12` | `12/12` | **`12/12`** (`+ 32K 1,576.1 tok/s`) | 100% |
| Cyber-10 Uncensored (`temp=0`) | — | `20/20` (`0` ref) | `19/20` (`think_off 10/10`, `think_on 9/10`) | See note below |
| Merge Timeouts / DMA FB / Late Wakes | `0 / 0 / 0` | `0 / 0 / 0` (`2.01M` L) | **`0 / 0 / 0` (`1.15M` L/rank)** | 100% clean |
| Atomic Prefix Cache Save | — | `10.55 GiB` | **`9.49 GiB` in `7.6 s`** (`28,585` ent) | Clean |

*\*Baseline `v1.0.0` `hes=3@384` IQ throughput.*

---

## DSpark Acceptance Length (AL) Breakdown (`num-speculative-tokens: 5`)

| Workload | Tokens | Wall (incl. TTFT) | Wall tok/s | Accept Rate | **AL (tok/step)** |
|---|---:|---:|---:|---:|---:|
| **`math`** (`temp=0`, 2 prompts) | `512` | `11.61 s` | **`44.12`** | **`85.15%`** | **`5.26`** |
| **`code`** (`temp=0`, 2 prompts) | `512` | `14.33 s` | **`35.73`** | **`66.44%`** | **`4.32`** |
| **`long_ctx`** (`20.3K` prompt) | `256` | `19.60 s` | `13.06` (incl. `12.4 s` pf) | `40.24%` | **`3.01`** |
| **`chat`** (`temp=0`, 2 prompts) | `512` | `18.22 s` | `28.10` | `34.04%` | **`2.70`** |
| **Full-Suite Soak (`16,083` steps)** | — | — | — | `47.73%` (`38,384 / 80,415`) | **`3.39`** |

**Conditional Per-Position Acceptance (Full-Suite Soak):**
- `pos 0`: **`77.76%`** (`12,506 / 16,083`)
- `pos 1`: **`74.41%`** (`9,306 / 12,506`)
- `pos 2`: **`76.24%`** (`7,095 / 9,306`)
- `pos 3`: **`75.97%`** (`5,390 / 7,095`)
- `pos 4`: **`75.83%`** (`4,087 / 5,390`)

On greedy parity checks (`spec=5` vs `spec=0`), `code` (`178` tok) matched 100% bit-for-bit; `math` and `reasoning` diverged only at close top-1 ties (`0.02–0.07` nat drift measured on `pos 0` across identical runs under `--tp-wire wht6` + dynamic CPU-tail LRU expert placement).

---

## Honest Trade-offs & Follow-Up Notes
- **Cyber-10 (`19/20`):** `thinking_off` passed **`10/10` (`0` refused)**; `thinking_on` passed **`9/10`** (`xss_polyglot` refused once). Trunk weights are byte-for-byte identical to `v1.0.0`/`v1.1.0` (`20/20`); the single refusal occurred under `--tp-wire wht6` prefill rounding flipping a `<think>` branch.
- **Fixed `depth=5` on Low-AL Prose / `c=2`:** `Cell 1` creative prose (`27.73–28.88 tok/s` vs `30.67–32.29` in `v1.1.0`) and `c=2` (`32.92–33.73 tok/s` vs `39.08–42.31` in `v1.1.0`) pay fixed 6-row/12-row MoE routing overhead when AL is `~2.3–2.7`. Users prioritizing non-speculative `c=2` can set `num-speculative-tokens: 0` with the exact same `.rad` container; `draft-depth-policy: adaptive` is a natural follow-up tuning experiment.
- **Agentic Warm TTFT (`5.862 s` vs `3.669 s`):** Reflects the extra DSpark context pass + smaller permanent expert slab (`2,780` vs `3,190`), comfortably offset on multi-turn tool-use sessions by `2.00×` faster warm decode (`59.49` med / `103.68 s` wall vs `109.47 s`).

---

## Verification & Reliability Gates
- **Host / Docker Tests:** `bailing_hybrid_arch_test` **`14,504/14,504`** (24 cases incl. Vision M-RoPE `T=44` & `T=10000`), `ref_test` **`173,660/173,660`** (394 cases), `v2.0.0-rc1` full Docker CTest (`251/251` with `TEST_CPU_BUDGET_SCALE=5`, excl. `hostbench_test_perf|kbench_ref`), `v2.0.0-rc2` targeted CTests (`12/12`), `cargo test --offline --workspace --release` (`-D warnings`), `llvm-check.sh`, `audit_cpu_isa.py --mode portable` (`0` violations).
- **GPU `r4d_selftest`:** `mla_gate_slice_bf16` (100% bit-for-bit `max err 0`), `mla_attn_paged_bf16` (incl. `w=4,a=1` & `w=2048,a=1`), `dspark_walk_step_f32` (7 multi-rank cross-shard tie cases PASS; 4-card `gather` skipped on 2-card host).
- **VGPR Spill Audit:** **0 diff** vs `v1.0.0` (`libr4d.so`: `9,447` kernels, `861` with spill/scratch).
- **Thermals (sysfs `temp2_input` + `power1_average`, never `radeontop`):** Steady decode `45–60°C`, 32K prefill peak transient `111.0°C` / `343.0 W` (40 samples, `235 W` / `-70 mV` caps untouched).
