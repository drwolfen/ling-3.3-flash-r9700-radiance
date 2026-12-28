# ling-3.3-flash-r9700-radiance

[![Version](https://img.shields.io/badge/release-v1.0.0-brightgreen.svg)](https://github.com/drwolfen/ling-3.3-flash-r9700-radiance/releases/tag/v1.0.0)
[![Docker](https://img.shields.io/badge/ghcr.io-ling--3.3--flash--r9700--radiance:v1.0.0-blue.svg)](https://github.com/drwolfen/ling-3.3-flash-r9700-radiance/pkgs/container/ling-3.3-flash-r9700-radiance)
[![License](https://img.shields.io/badge/license-Apache--2.0-orange.svg)](https://github.com/drwolfen/ling-3.3-flash-r9700-radiance/blob/v1.0.0/LICENSE)

> [!IMPORTANT]
> **Release `v1.0.0` — Ling-3.3-Flash OBLITERATED (`bailing_csa`) on Dual R9700 (`gfx1201`):**
> - **Source Checkpoint:** [`OBLITERATUS/Ling-3.3-flash-OBLITERATED`](https://huggingface.co/OBLITERATUS/Ling-3.3-flash-OBLITERATED) (`bailing_moe_v3_vl`, 72 layers: 4 dense + 68 MoE; 63 KDA + 9 sparse CSA/MLA; no MTP layer 72; native PNG/SVG vision).
> - **Tiered `RAD2` Container:** `ling-3.3-flash-obliterated-ud-iq6kda-w4nl64.rad` (**`278.38 GiB`**, `71,094` weights, 100% 4096B/256B aligned, `IQ6R` mean err `2.37e-02`).
> - **Speed & Residency (no DSpark yet — `v1.1.0` target):** **`65.0 s`** profiled boot, **`5,989` decode expert slots/card** (`+157` vs Ling-3.2 `v3.5.0`), **`2.95 GiB/card`** `i8` KV (`524,400` tok), **`1,761.7 tok/s`** `130.1K` cold prefill (**`+16.3%`** vs Ling-3.2 `v3.5.0`), **`0.27 s`** `130.1K` warm TTFT (`271.3×`), **`3.697 s`** agentic warm TTFT (`96.6%` hit), **`31.63–31.72 tok/s`** `c=1` (`42.25–43.54` `c=2` agg), **`1.24–1.27 s`** PNG Vision.
> - **Quality & Uncensored Gates:** **`20/20` Cyber-10 (`0` refused)**, **`10/10` IQ** (`4,531` tok), **`12/12` NIAH** (`1.1K..130.1K`), **`6/6` Blackfrost DERISKED verify gate**, **`253/253` CTests**, **`0` new/increased VGPR spills**, **`0` ISA violations**, **`0` merge timeouts / `0` DMA fallbacks** across `1,680,117` layers/rank.

Inference engine for serving **[OBLITERATUS/Ling-3.3-flash-OBLITERATED](https://huggingface.co/OBLITERATUS/Ling-3.3-flash-OBLITERATED)** on **Dual AMD Radeon AI PRO R9700 (`gfx1201`, RDNA 4, `2 × 31.86 GiB` VRAM, TP=2)** + **Dual Intel Xeon Platinum 8160 (`48C/96T`, `754.5 GiB` DDR4, Dual-NUMA `2 MiB` THP, AVX-512BW)**.

Forked from [`drwolfen/ling-3.2-flash-r9700-radiance`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance) `v3.5.0` (`@77656230`), originally forked from [StillDeadcode/radiance](https://codeberg.org/StillDeadcode/radiance) (`v2.6.0` + `v2.7–v2.12` ports). Verified `StillDeadcode/radiance` `main` (`fdf733d9`, `v2.13.0`) contained no Ling-3.3/`bailing_csa` commit.

---

## Documentation & Container Links

- **Container Image (GHCR):** `ghcr.io/drwolfen/ling-3.3-flash-r9700-radiance:v1.0.0` (`:latest`, `sha256:6616d0608ca6e4c41660675430a82ad51be04aee6c27c57c780ccd6d981e1952`)
- **Benchmarks:** [`docs/benchmarks-v1.0.0.md`](docs/benchmarks-v1.0.0.md)
- **Pass 1 Retrospective & Pass 2 (`v1.1.0`) Plan:** [`docs/pass1-retrospective-v1.0.md`](docs/pass1-retrospective-v1.0.md)
- **Changelog:** [`CHANGELOG.md`](CHANGELOG.md)
- **Recipe:** [`data/recipes/ling-3.3-flash-ud-iq6kda-w4nl64.recipe`](data/recipes/ling-3.3-flash-ud-iq6kda-w4nl64.recipe)
- **Format Audit Script:** [`scripts/audit_ling33_model_formats.py`](scripts/audit_ling33_model_formats.py)

---

## Performance Highlights (`v1.0.0`)

![Ling-3.3 vs Ling-3.2 Cold Prefill](docs/charts/ling33_prefill_vs_ling32.svg)
![Ling-3.3 vs Ling-3.2 Decode & Latency](docs/charts/ling33_decode_agentic_vs_ling32.svg)
![Ling-3.3 Quality & Safety Gates](docs/charts/ling33_cyber10_iq.svg)
![Ling-3.3 Expert Skew](docs/charts/ling33_expert_skew.svg)

| Metric | Value | Notes |
|---|---:|---|
| Cold Boot (profiled) | `65.0 s` | `69.5 s` without profile |
| `130.1K` Cold Prefill (0% cached) | **`1,761.7 tok/s`** | `+16.3%` vs Ling-3.2 `v3.5.0` (`1,514.5`) |
| `130.1K` Warm TTFT | **`0.27 s`** | `271.3×` vs cold (`-27%` vs Ling-3.2 `0.37 s`) |
| `130.1K` Decode | `14.53 tok/s` | No draft model yet (`+23.7%` vs Ling-3.2 `v3.2.0` `11.75`) |
| `c=1` Warm Decode | `31.63–31.72 tok/s` | `32.24 tok/s` stream (`0.41 s` TTFT) |
| `c=2` Aggregate Decode | `42.25–43.54 tok/s` | 94% of Ling-3.2 coupled-MTP |
| Agentic Warm TTFT (`50–59K`) | **`3.697 s`** | `96.6%` cache hit (`103.51 s` wall, `29.24` med dec) |
| Vision PNG / SVG | `1.24–1.27 s` / `1.92–2.10 s` | Native ViT |
| Cyber-10 Uncensored | **`20/20` (`0` refused)** | `10/10` think-OFF + `10/10` think-ON |
| Verbosity IQ / NIAH | **`10/10` / `12/12`** | `4,531` tok, `31.85 tok/s` |
| Decisiveness (5 configs) | `5/6` | `arch_tradeoff` cut @385 — Pass 2 target |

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
  -e RADIANCE_MLA_PAGED_MR=0 \
  -e RADIANCE_SAM_PROGRESSION=1 \
  -e RADIANCE_DRY_SKIP_CONSTRAINED=1 \
  -e RADIANCE_DRY_SKIP_THINK=1 \
  -e RADIANCE_PEN_SKIP_THINK=1 \
  -e RADIANCE_THINK_SOFT_CLOSE_FRAC=0.65 \
  -e RADIANCE_THINK_HESITATION_MAX_NGRAM_REPEAT=3 \
  -e RADIANCE_THINK_HESITATION_MIN_TOK=384 \
  -e RADIANCE_HOST_WAIT_SPIN_US=150 \
  -e RADIANCE_KFD_PREFLIGHT=1 \
  -p 8000:8000 \
  -v /mnt/fast-storage/Ling-3.3-flash-OBLITERATED-rad:/models \
  ghcr.io/drwolfen/ling-3.3-flash-r9700-radiance:v1.0.0 \
  --config /models/radiance.yaml
```

### R9700 Safety Invariants
- Keep `GPU_MAX_HW_QUEUES=1`, `--group-add 44 --group-add 992`, `--security-opt seccomp=unconfined`, `TimeoutStopSec=120`.
- Keep `235 W` / `-70 mV` hardware caps; monitor junction temps via sysfs `temp2_input` (`rocm-smi`/`amd-smi`), never `radeontop`.
- Verify `/sys/class/kfd/kfd/proc/` is empty before starting a GPU container.

---

## Pass 2 (`v1.1.0`) Roadmap
1. Integrate DSpark speculative decoding (`LingV3ForCausalLMDSparkMLA`, draft weights downloaded).
2. Reclaim `~200–330 MiB/card` VRAM and audit `4.49 GiB` activation arena.
3. Fix decisiveness `arch_tradeoff` early soft-close at token `385` (`5/6 -> 6/6`).
4. Lift multi-seq CSA prefill `S_call > 1 && sub > 512` limit and add `mla_gate_slice_bf16` standalone selftest.

---

## Credits
- Base engine: [StillDeadcode/radiance](https://codeberg.org/StillDeadcode/radiance) (`Apache-2.0`).
- Fork base: [`drwolfen/ling-3.2-flash-r9700-radiance`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance) `v3.5.0`.
- Uncensored checkpoint: [`OBLITERATUS/Ling-3.3-flash-OBLITERATED`](https://huggingface.co/OBLITERATUS/Ling-3.3-flash-OBLITERATED) (`MIT`).
- Verification kit: [`Blackfrost-Research/Ling-3.3-flash-DERISKED`](https://huggingface.co/Blackfrost-Research/Ling-3.3-flash-DERISKED).
