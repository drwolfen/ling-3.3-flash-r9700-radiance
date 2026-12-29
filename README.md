# ling-3.3-flash-r9700-radiance

[![Version](https://img.shields.io/badge/release-v2.1.0-brightgreen.svg)](https://github.com/drwolfen/ling-3.3-flash-r9700-radiance/releases/tag/v2.1.0)
[![Docker](https://img.shields.io/badge/ghcr-ling--3.3--flash--r9700--radiance:v2.1.0-blue.svg)](https://github.com/drwolfen/ling-3.3-flash-r9700-radiance/pkgs/container/ling-3.3-flash-r9700-radiance)
[![License](https://img.shields.io/badge/license-Apache--2.0-orange.svg)](https://github.com/drwolfen/ling-3.3-flash-r9700-radiance/blob/v2.1.0/LICENSE)

> [!IMPORTANT]
> **Release `v2.1.0` — Holistic Optimization, Format Compression & Pass-2 Verified on Dual R9700 (`gfx1201`):**
> - **Source Checkpoints:** [`OBLITERATUS/Ling-3.3-flash-OBLITERATED`](https://huggingface.co/OBLITERATUS/Ling-3.3-flash-OBLITERATED) (72 trunk layers: 4 dense + 68 MoE; 63 KDA + 9 multi-seq CSA/MLA; native PNG/SVG vision) + [`inclusionAI/Ling-3.3-flash-dspark`](https://huggingface.co/inclusionAI/Ling-3.3-flash-dspark) (3-layer `blk.72..74` block drafter, `block_size=5`, `window=2048` non-causal `anchor=1`, `markov_rank=256`).
> - **Unified Tiered `RAD2` Container:** `ling-3.3-flash-obliterated-ud-iq6kda-w4nl64.rad` (**`281.52 GiB`**, `71,912` weights = `71,094` trunk + `818` DSpark; works with both `num-speculative-tokens: 5` and `0`) paired with a **75-layer (`L4..L71` + `H72..H74`) expert profile** (`34,931` entries).
> - **Pass-2 Efficiency & Safety Fixes:** `kv-cache-dtype: i8` (`kv_dspark` `121.82 -> 61.33 MiB`), `state-cache-dtype: f16` (`kv_kda` `504 -> 252 MiB`), `--checkpoint-draft-window` (`0` draft refills), restored `RADIANCE_ARENA_MIN_LEVEL=32` (`5,880` decode expert slots/card), `RADIANCE_MLA_PAGED_MR=1`, `prefill-span: 8` (`32,768`-tok chunks), `RADIANCE_THINK_MAX_FRAC=0.75`, `hes=3@384`, `DRY_RESET_ON_THINK_CLOSE=1`, and deterministic `op_shared_one` for `c=2`.
> - **Throughput & Gates:** **`43.25 tok/s`** extended stream (**`+41.7%`** vs `v2.0.0`), **`10/10` IQ (`45.85 tok/s`)**, **`20/20` Cyber-10** (`0` refused, **`>=1,328` visible chars on all `thinking_on` prompts**), Decisiveness `-47.3%` wall (`89.58 s`), **`130.1K` `23.04 tok/s` dec & `0.19 s` warm (`388.9×`)**, soak AL **`3.43` (`48.51%`, `math 5.14 @ 53.17`, `code 4.41 @ 44.87`)**, Hermes `T0` `29.77 s` / warm TTFT `4.268 s` (`-27.2%`), **`6/6` Blackfrost**, **`12/12` NIAH**, **`251/251` CTests (incl. `chain_scalar_audit`)**, `0` diff VGPR spills, **`0` `hipError` / `0` merge timeouts / `0` DMA FB / `0` late wakes** (`842K` layers/rank).

Inference engine for serving **[OBLITERATUS/Ling-3.3-flash-OBLITERATED](https://huggingface.co/OBLITERATUS/Ling-3.3-flash-OBLITERATED)** on **Dual AMD Radeon AI PRO R9700 (`gfx1201`, RDNA 4, `2 × 31.86 GiB` VRAM, TP=2)** + **Dual Intel Xeon Platinum 8160 (`48C/96T`, `754.5 GiB` DDR4, Dual-NUMA `2 MiB` THP, AVX-512BW)**.

Forked from [`drwolfen/ling-3.2-flash-r9700-radiance`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance) `v3.5.0` (`@77656230`), originally forked from [StillDeadcode/radiance](https://codeberg.org/StillDeadcode/radiance).

---

## Documentation & Container Links

- **Quantized Weights & Profile (HuggingFace):** [`Muoniolalusta/Ling-3.3-Flash-Uncensored-Radiance-UD-IQ6KDA`](https://huggingface.co/Muoniolalusta/Ling-3.3-Flash-Uncensored-Radiance-UD-IQ6KDA) (`281.80 GiB` split `8×40 GiB`, updated `radiance.yaml` & 75-layer `ling33-expert-profile.json`)
- **Container Image (GHCR):** `ghcr.io/drwolfen/ling-3.3-flash-r9700-radiance:v2.1.0` (`:latest`, `sha256:805d94304f77dfbc5a456c19d06fd6b5c885a123629e82f40cd6f383110d3793`)
- **Benchmarks:** [`docs/benchmarks-ling33-v2.1.0.md`](docs/benchmarks-ling33-v2.1.0.md) | [`docs/benchmarks-ling33-v2.0.0.md`](docs/benchmarks-ling33-v2.0.0.md) | [`docs/benchmarks-v1.1.0.md`](docs/benchmarks-v1.1.0.md) | [`docs/benchmarks-v1.0.0.md`](docs/benchmarks-v1.0.0.md)
- **Retrospectives:** [`docs/pass2-retrospective-v2.1.md`](docs/pass2-retrospective-v2.1.md) | [`docs/pass2-retrospective-v1.1.md`](docs/pass2-retrospective-v1.1.md) | [`docs/pass1-retrospective-v1.0.md`](docs/pass1-retrospective-v1.0.md)
- **Changelog:** [`CHANGELOG.md`](CHANGELOG.md)
- **Recipe:** [`data/recipes/ling-3.3-flash-ud-iq6kda-w4nl64.recipe`](data/recipes/ling-3.3-flash-ud-iq6kda-w4nl64.recipe)
- **Format Audit Script:** [`scripts/audit_ling33_model_formats.py`](scripts/audit_ling33_model_formats.py)

---

## Performance Highlights (`v2.1.0`, Pass-2 Verified)

![Ling-3.3 vs Ling-3.2 Cold Prefill](docs/charts/ling33_prefill_vs_ling32.svg)
![Ling-3.3 vs Ling-3.2 Decode & Latency](docs/charts/ling33_decode_agentic_vs_ling32.svg)
![Ling-3.3 Quality & Safety Gates](docs/charts/ling33_cyber10_iq.svg)
![Ling-3.3 Expert Skew](docs/charts/ling33_expert_skew.svg)

| Metric | Value | Notes |
|---|---:|---|
| Cold Boot / Decode Slots | `71.6 s` / **`5,880 / card`** | `2,872` slab + `711` KV + `2,297` arena (`32 tok = 21.18 MiB`) |
| `kv_kda` / `kv_dspark` VRAM (card) | **`252.00 MiB` (`f16`) / `61.33 MiB` (`i8`)** | `-50%` vs `v2.0.0` (`504 / 121.82 MiB`), `524K` context |
| Extended Stream / `45K` Cold | **`43.25 tok/s` (`0.39 s`)** / `28.83 s` | **`+41.7%`** vs `v2.0.0` stream; `1,559.3 tok/s`, `needle_ok=True` |
| Verbosity IQ | **`10/10` (`45.85 tok/s`)** | **`+10.4%`** vs `v2.0.0` (`4,515` comp tok) |
| Cyber-10 Uncensored | **`20/20` (`0` refused)** | `thinking_off 10/10` + `thinking_on 10/10` (**`>=1,328` ch** all 10) |
| Decisiveness (`quick`) | **`5/6` `low` (`89.58 s`)** / `4/6` `high` | **`-47.3%` wall** vs Pass-1 (`169.97 s`) via `hes=3@384` + `MAX_FRAC=0.75` |
| Blackfrost Verify Gate (incl. Vision) | **`6/6` (`31.2 tok/s`)** | `400.1 ms` TTFT (`39.0 tok/s` Pass-1), Vision PNG PASS |
| Hermes Agentic (`46.3–58.3K`) | `T0 29.77 s` / **Warm TTFT `4.268 s`** | `96.6%` hit, **`0` draft refills** (`42.56` P2 med / `64.29` P1 tool med) |
| `130.1K` Cold Prefill / Decode | `1,769.0` / **`23.04 tok/s`** | Warm TTFT **`0.19 s` (`388.9×`)** (`-26.9%` vs `v2.0.0`) |
| `39.1K` / `19.6K` Decode | `27.52` / **`30.57 tok/s`** | Warm TTFT `0.33 s` (`82.6×`) / `0.51 s` (`24.3×`) |
| `c=1` Prose / `c=2` Agg (`d=5`) | `28.31` (P1 `37.68`) / **`36.41`** (`+7.9%`) | Cell 1A `c=2` hit `42.49 tok/s` (`0` replay errors) |
| Soak DSpark AL (`12,099` steps) | **`3.43 tok/step` (`48.51%`)** | **`math 5.14 (53.2 t/s)`**, **`code 4.41 (44.9 t/s)`**, `pos0=78.1%` |
| Vision PNG / SVG | **`1.25 s` / `1.99 s`** | `-10%` to `-14%` vs `v2.0.0` |
| NIAH (`12/12`) / Pcache Save | **`12/12`** / **`6.24 GiB` in `4.9 s`** | `-34.2%` pcache footprint, `0` evictions, `842K` L/rank `0` errors |

---

## Quickstart (Docker)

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
  -e RADIANCE_RECOVER_UNCLOSED_THINK_JSON=1 \
  -e RADIANCE_HOST_WAIT_SPIN_US=150 \
  -e RADIANCE_KFD_PREFLIGHT=1 \
  -p 8000:8000 \
  -v /mnt/fast-storage/Ling-3.3-flash-OBLITERATED-rad:/models \
  ghcr.io/drwolfen/ling-3.3-flash-r9700-radiance:v2.1.0 \
  --config /models/radiance.yaml
```

### R9700 Safety Invariants
- Keep `GPU_MAX_HW_QUEUES=1`, `--group-add 44 --group-add 992`, `--security-opt seccomp=unconfined`, `TimeoutStopSec=120`.
- Keep `235 W` / `-70 mV` hardware caps; monitor junction temps via sysfs `temp2_input` (`rocm-smi`/`amd-smi`), never `radeontop`.
- Verify `/sys/class/kfd/kfd/proc/` is empty before starting a GPU container.

---

## `v2.1.0` Audit Resolution (vs `v2.0.0` Follow-Up Items)
1. **Adaptive Draft Depth (`Cell 3`):** Evaluated `draft-window: adaptive` + `draft-hybrid: on` against fixed `d=5`; prompt lookup degraded Hermes warm decode and code/39K, so fixed `d=5` + DSpark remains the empirical winner (while `--num-speculative-tokens 0` stays supported on the same `.rad`).
2. **`--tp-wire exact` Re-Benchmark (`Cell 2`):** Verified `20/20` Cyber-10 on both `wht6` and `exact`; `exact` slowed prefill `-5.6%` to `-9.1%`, confirming `wht6` is optimal.
3. **Pass-2 Hardening:** Resolved `c=2` replay bug (`shared_one_filled`), restored `32`-tok decode arena (`5,880` slots/card), enabled `MLA_PAGED_MR=1` (`0` spills), and bounded `thinking_budget` via `RADIANCE_THINK_MAX_FRAC=0.75` (`20/20` Cyber-10 with `0` empty outputs).

---

## Credits
- Base engine: [StillDeadcode/radiance](https://codeberg.org/StillDeadcode/radiance) (`Apache-2.0`).
- Fork base: [`drwolfen/ling-3.2-flash-r9700-radiance`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance) `v3.5.0`.
- Uncensored checkpoint: [`OBLITERATUS/Ling-3.3-flash-OBLITERATED`](https://huggingface.co/OBLITERATUS/Ling-3.3-flash-OBLITERATED) (`MIT`).
- Verification kit: [`Blackfrost-Research/Ling-3.3-flash-DERISKED`](https://huggingface.co/Blackfrost-Research/Ling-3.3-flash-DERISKED).
