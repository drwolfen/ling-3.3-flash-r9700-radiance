# Pass 1 Retrospective (`v1.0.0`) & Pass 2 (`v1.1.0`) Plan

## Bugs Caught & Fixed in Pass 1

1. **Stale `libavx.so` schema mismatch (`qsa_select` 6 vs 7 params):**
   - Adding `logical=1` to `qsa_select` broke ABI parity with `libavx/avx_qsa.cpp` until updated and rebuilt.
2. **CSA arena lifetime aliasing (`arch/bailing_hybrid/bailing_hybrid.cpp`):**
   - `idx_wq_b`, `op_idx_q_rope`, and `op_idx_qq` were declared before `op_idx_work`, allowing `cw_idx.query` to overwrite `cw_idx.nc` at runtime.
   - Fix: reordered query-side ops after `op_idx_tail`, marked `cw_idx.nc` `RAD_BUF_PERSIST`, and wired loop-invariant inputs to `op_sparse_gate`.
3. **Tiled-prefill (`T > 8192`) OOB row index (`bailing_hybrid.cpp:1122`):**
   - `mla_gate_slice` received `r0 + q0` instead of `tiled_qa ? q0 : (r0 + q0)`, caught by `ling33_csa_dense_sparse_and_tiled_prefill_steps` before GPU launch.
4. **Missing macro line continuation (`libgeneric/gen_qsa_select_bf16.hip:1241`):**
   - `GEN_QSEL` macro lacked a trailing `\` (fixed in `47ab7608`).
5. **Missing `libavx` / `ref_test` sweep entries (`a604cb61`):**
   - Added `csa_pool`, `csa_blocks_to_slots`, and `mla_gate_slice` coverage (+275/-1 across 7 files).
6. **Hugging Face Xet stall:**
   - `hf download` hung at `51/53` shards (`50:00` frozen CPU). Killed and resumed cleanly with `HF_HUB_DISABLE_XET=1`.

## Wrong Assumptions in Pass 1

| Assumption | Reality | Impact & Fix |
|---|---|---|
| `libquant` `rtn` uses GPU | `lq_grid.cpp` runs `rtn` on CPU only (only trellis GPTQ & GGML IQ2/IQ3 use GPU) | Host `rad-convert` failed (missing `u6` IQ6R plane layout); ran `rad-convert --cpu` inside `v1.0.0-rc1-build` (`3h09m41s`). |
| Full `Dockerfile` BuildKit cache warm | LLVM + FFmpeg rebuild triggered | Created `scratch/Dockerfile.fast` on top of `v3.5.0-pass1-build` (~30 min saved). |
| Exporting `--target build` is fast | 69 GB image took ~17 min via `--load` | Use incremental image layers / bind mounts for Pass 2 builds. |
| `rad-info --tensors` flag exists | Real flag is `rad-info -v` | Updated `scripts/audit_ling33_model_formats.py`. |
| `r4d_selftest` lives in `/opt/radiance/bin` | Lives in `/build/bin/r4d_selftest` inside build stage | Documented exact path for Pass 2. |
| `audit_hip_spills.py` uses `radiance-build` | Hardcoded `qwen4-toolchain:latest` | Patched in `scratch/audit_hip_spills.py`. |
| `verify_ling33_extended.py` thermal reader works | Reported `samples=0` | `bench_ling33.py` sysfs `temp2_input` captured real junction temps (`49–95°C`). |
| `1,146`-token prompt hits prefix cache on turn 2 | `warm_cached_tokens=0` in `bench_ling33.json` | Inspect prefix-cache minimum chunk/save condition in Pass 2. |
| `HESITATION_MIN_TOK=384` safe for Ling-3.3 | Every `decisiveness.json` config soft-closed `arch_tradeoff` at token `385` -> `5/6` | Tune hesitation threshold/detector for Ling-3.3 in Pass 2 to hit `6/6`. |

## Concrete Pass 2 (`v1.1.0`) Targets

1. **DSpark Speculative Decoding (`LingV3ForCausalLMDSparkMLA`):**
   - `/mnt/fast-storage/LLM-Models/Ling-3.3-flash-dspark` (`12G`) is already downloaded (`draft_model.safetensors`, `config.json`, `index.json`).
   - Radiance already contains `dspark_walk_step`. Converting and integrating DSpark targets lifting `c=1` decode from `~32 tok/s` toward `50–70+ tok/s` and cutting `130.1K` decode latency materially.
2. **VRAM Reclaim & Activation Arena Audit:**
   - Card 0 settled at `688.13 MiB` free and card 1 at `819.95 MiB` free vs `490.39 MiB` target (`~200–330 MiB` reclaimable = `+50–85` expert slots/card).
   - Audit `4.49 GiB` activation arena (`7.95 GiB` charged to budget), specifically `csa_score` / `cw_idx` scratch lifetimes.
3. **Decisiveness `5/6 -> 6/6`:**
   - Root cause verified in `results-v1.0.0/decisiveness.json`: `arch_tradeoff` hit `reasoning_tokens=385` on all 5 configs (`RADIANCE_THINK_HESITATION_MIN_TOK=384` triggered early soft-close).
   - Tune `RADIANCE_THINK_HESITATION_MIN_TOK` / `RADIANCE_THINK_HESITATION_MAX_NGRAM_REPEAT` (or Ling-3.3-specific thinking budget/close rule) without regressing IQ `10/10` or verbosity.
4. **Multi-Sequence CSA Prefill:**
   - Fix `bailing_hybrid.cpp:1066` limitation when `S_call > 1 && sub > kCsaTileRows (512)`.
5. **`mla_gate_slice_bf16` Standalone Selftest:**
   - Add dedicated `--case` to `libr4d/r4d_selftest.cpp` (only live-verified in Pass 1).
6. **Prefix Cache Short-Prompt & Minor Tooling Cleanups:**
   - Check why `1,146`-token prompt returned `warm_cached_tokens=0`.
   - Update `LING32-SIGMA` sentinel tag in `scratch/bench_ling33.py`, fix `verify_ling33_extended.py` sysfs `temp2_input` reader, and fix `verify_ling33_gpu.py` `/diagnostics` note.
7. **Post-Pass-2 Re-Verification:**
   - Only run GPU benchmarks when `:8000` + Hermes are idle >= 60 s; always restore `nemochonk-radiance.service` active & boot-default afterwards; ship `v1.1.0` GHCR + GitHub release + updated memories.
