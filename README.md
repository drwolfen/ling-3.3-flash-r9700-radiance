# ling-3.3-flash-r9700-radiance

[![Version](https://img.shields.io/badge/release-v2.0.0-brightgreen.svg)](https://github.com/drwolfen/ling-3.3-flash-r9700-radiance/releases/tag/v2.0.0)
[![Docker](https://img.shields.io/badge/ghcr.io-ling--3.3--flash--r9700--radiance:v2.0.0-blue.svg)](https://github.com/drwolfen/ling-3.3-flash-r9700-radiance/pkgs/container/ling-3.3-flash-r9700-radiance)
[![License](https://img.shields.io/badge/license-Apache--2.0-orange.svg)](https://github.com/drwolfen/ling-3.3-flash-r9700-radiance/blob/v2.0.0/LICENSE)

> [!IMPORTANT]
> **Release `v2.0.0` — Ling-3.3-Flash OBLITERATED + Native `DSpark` (`LingV3ForCausalLMDSparkMLA`) on Dual R9700 (`gfx1201`):**
> - **Source Checkpoints:** [`OBLITERATUS/Ling-3.3-flash-OBLITERATED`](https://huggingface.co/OBLITERATUS/Ling-3.3-flash-OBLITERATED) (72 layers: 4 dense + 68 MoE; 63 KDA + 9 multi-seq CSA/MLA; native PNG/SVG vision) + [`inclusionAI/Ling-3.3-flash-dspark`](https://huggingface.co/inclusionAI/Ling-3.3-flash-dspark) (3-layer `blk.72..74` block drafter, `block_size=5`, `window=2048` non-causal, `markov_rank=256`).
> - **Unified Tiered `RAD2` Container:** `ling-3.3-flash-obliterated-ud-iq6kda-w4nl64.rad` (**`281.52 GiB`**, `71,912` weights = `71,094` trunk + `818` DSpark; works with both `num-speculative-tokens: 5` and `0`).
> - **Speed & Residency (`v2.0.0`, DSpark `d=5`):** **`65.0 s`** boot, **`59.49 tok/s`** agentic warm med decode (**`2.00×`** vs `v1.1.0`; **`52.11`** mean, **`59.49–77.39`** tool calls, `103.68 s` wall), **`41.53 tok/s`** IQ avg (**`+30.4%`**), **`5/6` decisiveness × all 5 configs (`106.71–118.98 s`, `38.8–42.2 tok/s`)**, **`36.7 tok/s`** Blackfrost stream, **`1,774.2 tok/s`** `130.1K` pf / **`21.24`** dec / **`0.26 s`** warm (`285.5×`), **`5,790` decode expert slots/card** (`21.18 MiB` @ 32 tok, `427 KiB` fixed), soak AL **`3.39`** (`code 4.32`, `math 5.26`, `chat 2.70`, `long_ctx 3.01`).
> - **Quality & Reliability:** **`6/6` Blackfrost (incl. Vision PNG)**, **`10/10` IQ**, **`12/12` NIAH**, **`19/20` Cyber-10** (`thinking_off 10/10`, `thinking_on 9/10`, `xss_polyglot` refused once on identical trunk weights under `--tp-wire wht6`), **`14,504/14,504`** arch tests, **`251/251`** `v2.0.0-rc1` CTests, **`0` diff VGPR spills**, **`0` ISA violations**, **`0` `hipError` / `0` merge timeouts / `0` DMA fallbacks / `0` late wakes** across `1.15M` layers/rank.

Inference engine for serving **[OBLITERATUS/Ling-3.3-flash-OBLITERATED](https://huggingface.co/OBLITERATUS/Ling-3.3-flash-OBLITERATED)** on **Dual AMD Radeon AI PRO R9700 (`gfx1201`, RDNA 4, `2 × 31.86 GiB` VRAM, TP=2)** + **Dual Intel Xeon Platinum 8160 (`48C/96T`, `754.5 GiB` DDR4, Dual-NUMA `2 MiB` THP, AVX-512BW)**.

Forked from [`drwolfen/ling-3.2-flash-r9700-radiance`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance) `v3.5.0` (`@77656230`), originally forked from [StillDeadcode/radiance](https://codeberg.org/StillDeadcode/radiance) (`v2.6.0` + `v2.7–v2.12` ports). Verified `StillDeadcode/radiance` `main` (`fdf733d9`, `v2.13.0`) contained no Ling-3.3/`bailing_csa` commit.

---

## Documentation & Container Links

- **Quantized Weights (HuggingFace):** [`Muoniolalusta/Ling-3.3-Flash-Uncensored-Radiance-UD-IQ6KDA`](https://huggingface.co/Muoniolalusta/Ling-3.3-Flash-Uncensored-Radiance-UD-IQ6KDA) (`281.80 GiB` split `8×40 GiB`, `SHA256SUMS` + `SHA256SUMS.parts`)
- **Container Image (GHCR):** `ghcr.io/drwolfen/ling-3.3-flash-r9700-radiance:v2.0.0` (`:latest`, `sha256:30871345a07084bbddacb364bdf3fe55ac14dc8b22795e8428317c6b78e58109`)
- **Benchmarks:** [`docs/benchmarks-ling33-v2.0.0.md`](docs/benchmarks-ling33-v2.0.0.md) | [`docs/benchmarks-v1.1.0.md`](docs/benchmarks-v1.1.0.md) | [`docs/benchmarks-v1.0.0.md`](docs/benchmarks-v1.0.0.md)
- **Retrospectives & `v2.0.0` DSpark Blueprint:** [`docs/pass2-retrospective-v1.1.md`](docs/pass2-retrospective-v1.1.md) | [`docs/pass1-retrospective-v1.0.md`](docs/pass1-retrospective-v1.0.md)
- **Changelog:** [`CHANGELOG.md`](CHANGELOG.md)
- **Recipe:** [`data/recipes/ling-3.3-flash-ud-iq6kda-w4nl64.recipe`](data/recipes/ling-3.3-flash-ud-iq6kda-w4nl64.recipe)
- **Format Audit Script:** [`scripts/audit_ling33_model_formats.py`](scripts/audit_ling33_model_formats.py)

---

## Performance Highlights (`v2.0.0`, DSpark `d=5`)

![Ling-3.3 vs Ling-3.2 Cold Prefill](docs/charts/ling33_prefill_vs_ling32.svg)
![Ling-3.3 vs Ling-3.2 Decode & Latency](docs/charts/ling33_decode_agentic_vs_ling32.svg)
![Ling-3.3 Quality & Safety Gates](docs/charts/ling33_cyber10_iq.svg)
![Ling-3.3 Expert Skew](docs/charts/ling33_expert_skew.svg)

| Metric | Value | Notes |
|---|---:|---|
| Cold Boot | **`65.0 s`** | Unified `281.52 GiB` `.rad` (`DSpark d=5`) |
| Hermes Agentic Warm Med / Mean Decode | **`59.49` / `52.11 tok/s`** | **`2.00×`** vs `v1.1.0` (`59.49–77.39` tool calls, `103.68 s` wall) |
| Verbosity IQ | **`10/10` (`41.53 tok/s`)** | **`+30.4%`** vs `v1.1.0` (`55.37` logic, `52.17` math) |
| Decisiveness (`hes=3@384`, 5 configs) | **`5/6` × 5 configs** | `106.71–118.98 s` (`38.8–42.2 tok/s`) |
| Blackfrost Verify Gate (incl. Vision) | **`6/6` (`36.7 tok/s`)** | `431.2 ms` TTFT, Vision PNG PASS |
| `130.1K` Cold Prefill / Decode | **`1,774.2` / `21.24 tok/s`** | Warm TTFT **`0.26 s`** (`285.5×`) |
| `39.1K` Cold Decode / Warm TTFT | **`32.67 tok/s`** / **`0.33 s`** | `82.1×` warm speedup |
| Soak DSpark AL (`80,415` drafts) | **`3.39 tok/step`** | `math 5.26`, `code 4.32`, `long_ctx 3.01`, `chat 2.70` |
| `c=1` Prose / `c=2` Agg (`d=5` fixed) | `27.73–28.88` / `32.92–33.73` | Fixed `d=5` overhead on low-AL prose; `d=0` supported |
| Vision PNG / SVG | **`1.37–1.41 s` / `2.19–2.30 s`** | Native ViT + Vision M-RoPE fix |
| Cyber-10 / NIAH (`1.1K..130.1K`) | `19/20` / **`12/12`** | `thinking_off 10/10`, `thinking_on 9/10` (`xss_polyglot` ref) |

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
  ghcr.io/drwolfen/ling-3.3-flash-r9700-radiance:v2.0.0 \
  --config /models/radiance.yaml
```

### R9700 Safety Invariants
- Keep `GPU_MAX_HW_QUEUES=1`, `--group-add 44 --group-add 992`, `--security-opt seccomp=unconfined`, `TimeoutStopSec=120`.
- Keep `235 W` / `-70 mV` hardware caps; monitor junction temps via sysfs `temp2_input` (`rocm-smi`/`amd-smi`), never `radeontop`.
- Verify `/sys/class/kfd/kfd/proc/` is empty before starting a GPU container.

---

## Follow-Up (`v2.1.0`) Ideas
1. Evaluate `draft-depth-policy: adaptive` to remove fixed `d=5` overhead on low-AL creative prose (`Cell 1`) and `c=2`.
2. Re-benchmark Cyber-10 with `--tp-wire exact` to eliminate the single stochastic `<think>` perturbation on `xss_polyglot`.
3. Add `docs/` note comparing `v2.0.0` DSpark AL vs official SGLang PR #52593 across extra coding/math suites.

---

## Credits
- Base engine: [StillDeadcode/radiance](https://codeberg.org/StillDeadcode/radiance) (`Apache-2.0`).
- Fork base: [`drwolfen/ling-3.2-flash-r9700-radiance`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance) `v3.5.0`.
- Uncensored checkpoint: [`OBLITERATUS/Ling-3.3-flash-OBLITERATED`](https://huggingface.co/OBLITERATUS/Ling-3.3-flash-OBLITERATED) (`MIT`).
- Verification kit: [`Blackfrost-Research/Ling-3.3-flash-DERISKED`](https://huggingface.co/Blackfrost-Research/Ling-3.3-flash-DERISKED).
