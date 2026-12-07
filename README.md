# Strata + Runtime Expert Pruning (Dynamic Expert Pool)

English | [日本語](README.ja.md)

**An experimental fork of [Strata](https://github.com/Niko1221/Strata) exploring prompt-adaptive runtime expert pruning (Dynamic Expert Pool) as a way to run large Mixture-of-Experts models in memory-constrained environments.**

Instead of permanently deleting experts offline, this method keeps only a prompt-adapted subset of experts resident at inference time to balance memory footprint and general capability. As a concrete evaluation, this approach ran [`Qwen3.8-Flash-Next-GSQ-RCO`](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) (`IQ3_XXS`, normally `50.15 GiB`) within a **32 GiB budget (`30.70 GiB` total, `27.15 GiB VRAM`, `0 SSD offload` — a 38.8% reduction)** with `0–4.6 pt` (`0–6.2%` relative) drop vs. the base `GSQ-RCO IQ3_XXS`, while avoiding the multilingual and general-knowledge drop seen in the statically pruned [`Qwen3.8-Flash-Next-GSQ-RCO-Coder`](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF) (`IQ1_M`).

> **Note on terminology & prior work:** While conceptually inspired by Microsoft Research's **DEP** (*Dynamic Expert Pruning for Multi-Agent Systems*, [arXiv:2610.02951](https://arxiv.org/abs/2610.02951)) and other prior studies ([References](#prior-work-and-references)), this fork does **not** implement Microsoft's trained-predictor DEP method. To avoid misattribution, this README refers to our zero-training approach as **this method / Dynamic Pool** (internal CLI flags and paths such as `--dep-select`, `--dep-recover`, and `bench/dep/` keep the `dep` prefix for implementation compatibility).

---

## Models compared

- **`GSQ-RCO IQ3_XXS`** — [`ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) (`IQ3_XXS`, all 512 experts/layer, no runtime pruning)
- **`GSQ-RCO IQ3_XXS + Dynamic Pool 50%`** — same `GSQ-RCO IQ3_XXS` weights, dynamically keeping 256/512 experts/layer resident via this method
- **`GSQ-RCO IQ3_XXS + Dynamic Pool 37.5%`** — same `GSQ-RCO IQ3_XXS` weights, dynamically keeping 192/512 experts/layer resident via this method
- **`GSQ-RCO-Coder IQ1_M`** — [`ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF) (`IQ1_M`, 256/512 experts/layer permanently pruned for code/tool use)
- **`qwen3.8-flash` (Experiential Labs)** — hosted API reference provided by Experiential Labs

---

## Accuracy and memory results (summary)

### Measured results

| Metric | `GSQ-RCO IQ3_XXS` | **`+ Dynamic Pool 50%`** | **`+ Dynamic Pool 37.5%`** | `GSQ-RCO-Coder IQ1_M` |
|---|---:|---:|---:|---:|
| **Total footprint** (VRAM + RAM + SSD) | 50.15 GiB *(spills to RAM/SSD)* | **30.70 GiB** *(27.15 GiB VRAM, 0 SSD)* | **25.71 GiB** *(22.16 GiB VRAM, 0 SSD)* | 33.96 GiB *(40.41 GiB as run)* |
| **BFCL v3 Multi-Turn** (100-task subset) | 47 / 100 | **48 / 100** | **45 / 100** | 50 / 100 |
| **Aider Polyglot pass@2** (48-task subset) | 39 / 48 (81.3%) | **37 / 48 (77.1%)** | **33 / 48 (68.8%)** | 30 / 48 (62.5%) |
| **Global-MMLU Lite** (800-item subset, 8 langs) | 595 / 800 (74.4%) | **558 / 800 (69.8%)** | **505 / 800 (63.1%)** | 419 / 800 (52.4%) |
| **MGSM** (660-item subset, 11 langs) | 630 / 660 (95.5%) | **636 / 660 (96.4%)** | **624 / 660 (94.5%)** | 528 / 660 (80.0%) |

### Difference vs. base (`GSQ-RCO IQ3_XXS`)

| Metric | **`+ Dynamic Pool 50%`** | **`+ Dynamic Pool 37.5%`** | `GSQ-RCO-Coder IQ1_M` |
|---|---:|---:|---:|
| **Total footprint** | **−38.8% (−19.45 GiB)** | **−48.7% (−24.44 GiB)** | −32.3% (−16.19 GiB) *(−19.4% as run)* |
| **BFCL v3 Multi-Turn** (100-task subset) | **+1 pt** | **−2 pt** | +3 pt |
| **Aider Polyglot pass@2** (48-task subset) | **−4.2 pt (−5.1% rel)** | **−12.5 pt (−15.4% rel)** | −18.8 pt (−23.1% rel) |
| **Global-MMLU Lite** (800-item subset) | **−4.6 pt (−6.2% rel)** | **−11.3 pt (−15.1% rel)** | −22.0 pt (−29.6% rel) |
| **MGSM** (660-item subset) | **+0.9 pt (+1.0% rel)** | **−0.9 pt (−1.0% rel)** | −15.5 pt (−16.2% rel) |

> **Measurement conditions:** Every score is from a **single trial on fixed-seed subsets** (BFCL 100-task subset, Aider 48-task subset, Global-MMLU Lite 800-item subset, MGSM 660-item subset). Base `GSQ-RCO IQ3_XXS` BFCL/Aider ran on **Modal A100-80GB**; Dynamic Pool, `GSQ-RCO-Coder IQ1_M`, and all multilingual/memory runs ran locally on an **AMD Radeon Pro V620 32 GiB**. See [Limitations](#limitations) and [`docs/dep/BENCHMARKS.md`](docs/dep/BENCHMARKS.md).

---

## What is this method (Dynamic Expert Pool)?

Mixture-of-Experts (MoE) models hold hundreds of experts per layer (512 in `Qwen3.8-Flash-Next`) while activating only a tiny handful per token (10). Even so, keeping all 512 experts in memory takes **>50 GiB** for `GSQ-RCO IQ3_XXS`, overflowing a 32 GiB GPU into RAM and SSD.

**Static domain pruning** (such as `GSQ-RCO-Coder IQ1_M`) reduces memory by permanently deleting half the experts offline for a target domain (code/tool use). The trade-off is steep degradation outside that domain (**−22.0 pt** on Global-MMLU Lite, **−15.5 pt** on MGSM).

Koo et al. (Microsoft Research Asia & POSTECH) introduced **DEP** ([arXiv:2610.02951](https://arxiv.org/abs/2610.02951)), demonstrating that prompts carry enough signal to select per-request expert masks dynamically. Whereas original DEP trains a lightweight predictor on workflow transcripts, **this fork's method** aims for a **zero-training runtime mechanism**: it keeps all experts untouched on disk and uses the model's own router activations at prefill time to dynamically swap which experts stay resident on GPU.

### How it works

```text
[Offline preparation]
  1. Select a prompt-independent foundation set ("Core") with REAP (no weights deleted)

[At inference time, per request]
  2. Probe the prompt
       └─ Observe router preferences during prefill and pick prompt-specific extra experts ("Dynamic")
  3. Main pass (prefill + decode)
       └─ Keep only "Core + Dynamic" resident on GPU to generate the answer (e.g. 256 of 512)
  4. Loop detection & recovery (optional)
       └─ If generation enters a loop, stop, estimate missing critical ("Super Expert"-like) experts
          from router activity during the loop, swap part of Dynamic, and rewind to prefill & retry
```

1. **Select a shared foundation (`Core`) offline**  
   Using **REAP** ([arXiv:2510.13999](https://arxiv.org/abs/2510.13999)), rank and pick a prompt-independent set of broadly useful experts (`Core`) in advance.
2. **Select prompt-specific experts (`Dynamic`) on the fly**  
   When a prompt arrives, run a quick probe pass and observe which experts the router wants during prefill to select an additional prompt-specific set (`Dynamic`). On multi-turn continuations with high KV-cache reuse, reselection is skipped to stay fast.
3. **Run prefill + decode with `Core + Dynamic`**  
   Hold only `Core + Dynamic` resident on GPU (e.g., 128 Core + 128 Dynamic = 256/512 experts for Dynamic Pool 50%) and run normal generation within a 32 GiB budget.
4. **Recover from pruning-induced loops (optional)**  
   Prior work on **Super Experts** ([arXiv:2507.23279](https://arxiv.org/abs/2507.23279)) showed that pruning even a few critical experts can trigger repetitive or collapsed output. If generation enters a loop, this method stops decoding, estimates missing high-impact experts from router activity around the loop, swaps a bounded slice of `Dynamic`, and rewinds to prefill and retries.

Exact CLI flags, frozen-plan JSON schema, Stage-3 jitter detector details, and hybrid streaming recovery (`RecoveryStream`): [`docs/dep/HOW_IT_WORKS.md`](docs/dep/HOW_IT_WORKS.md).

---

## Building and usage

### 1. Build from source

Building from source uses the exact same CMake workflow as upstream Strata with no extra external dependencies (see [`docs/SOURCE_INSTALL.md`](docs/SOURCE_INSTALL.md) and [`docs/AMD_HIP.md`](docs/AMD_HIP.md)). Both **NVIDIA CUDA** and **AMD wave32 HIP (RDNA2/3/4)** are supported:

```sh
# NVIDIA CUDA (adjust 86 to your GPU compute capability: 80=A100, 86=RTX 30, 89=RTX 40, 120=RTX 50)
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build --target strata -j8

# AMD ROCm wave32 HIP (adjust gfx1030 to your GPU arch: e.g. gfx1030 / gfx1100 / gfx1201)
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_HIP=ON -DCMAKE_HIP_PLATFORM=amd -DCMAKE_HIP_ARCHITECTURES=gfx1030 \
  -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ -DCMAKE_PREFIX_PATH=/opt/rocm
cmake --build build --target strata -j8
```

To build and run inside Docker / Podman:

- **NVIDIA CUDA:** use the root [`Dockerfile`](Dockerfile) (`docker build -t strata-dep:cuda --build-arg CUDA_ARCHITECTURES=86 .`).
- **AMD ROCm:** use [`Dockerfile.rocm`](Dockerfile.rocm):

```sh
# Build AMD ROCm container image (set HIP_ARCHITECTURES for your AMD GPU)
podman build -f Dockerfile.rocm -t strata-dep:rocm \
  --build-arg HIP_ARCHITECTURES=gfx1030 .

# Run container (set "exe": "/usr/local/bin/strata" inside strata.json)
podman run --rm -it --device /dev/kfd --device /dev/dri --group-add keep-groups \
  --shm-size 4g --stop-timeout 120 -p 127.0.0.1:8080:8080 \
  -v /path/to/models:/models:ro -v /path/to/packs:/packs:ro \
  -v /path/to/strata.json:/config/strata.json:ro \
  strata-dep:rocm \
  --engine strata --config /config/strata.json --dynamic-pool 50% \
  --offline --host 0.0.0.0 --port 8080
```

> **Note:** Running `./setup.sh` alone may download a prebuilt upstream engine binary. To use runtime expert pruning, point your config's `"exe"` at the `strata` binary built from this checkout (or use `Dockerfile` / `Dockerfile.rocm`). Runtime expert pruning supports **NVIDIA CUDA** (smoke-tested on A100-80GB) and **AMD wave32 HIP** (RDNA2/3/4, benchmarked on Radeon Pro V620 32 GiB); wave64 (`gfx906`), SYCL, and Metal are not supported. On NVIDIA CUDA, you only need `CUDA_VISIBLE_DEVICES` and `STRATA_REQUEST_LINES=1` in `"env"` (omit the ROCm-specific variables from the example config).

### 2. Start the server (`--dynamic-pool`)

Prepare your `Qwen3.8-Flash-Next-GSQ-RCO-GGUF` (`IQ3_XXS`) pack and `strata.json` (see starter template [`docs/dep/strata-dynamic-pool.example.json`](docs/dep/strata-dynamic-pool.example.json); set `"exe"` to `build/strata` for direct host builds), then enable the full Dynamic Expert Pool stack with a single flag:

```sh
# 50% pool (recommended for 32 GiB GPUs: ~30.7 GiB total)
python3 -m serve.server --engine strata --config strata.json --dynamic-pool 50%

# 37.5% pool (lower memory: ~25.7 GiB total)
python3 -m serve.server --engine strata --config strata.json --dynamic-pool 37.5%

# Or supply a custom plan JSON
python3 -m serve.server --engine strata --config strata.json --dynamic-pool /path/to/plan.json
```

You can also set `"dynamic_pool": "50%"` inside `strata.json`. `--dynamic-pool` automatically:
- Stages the shipped REAP plan JSON (`bench/dep/assets/`) with its `"model"` field matched to your `--native` GGUF filename
- Enables `--frozen-resident-ram` and sets the preset's recommended `--expert-cache` (`14000` for `50%`, `10000` for `37.5%`) when `--expert-cache` is unset or `auto`
- Enables prompt-conditioned selection (`--dep-select`, window `4096`, reuse threshold `0.5`) and bounded loop recovery (`--dep-recover`, max `3` retries)
- Enables `dep_recover_default: true` so standard OpenAI clients automatically receive hybrid streaming recovery

### 3. Practical tips

- **Using with coding agents (`pi`, OpenCode, etc.):** With `--dynamic-pool`, clients do not need custom request fields—hybrid streaming recovery is active automatically (reasoning and prose stream live while tool calls and fenced code blocks buffer until closed). Set `"dep_recover_default": false` in `strata.json` to turn off default recovery.
- **MTP & serving constraints:** Requires a single GPU and serial execution (no `--parallel` / `--batch`). When using MTP, pass `--spec >= 2` (`DFlash2` and `STRATA_MTP_ROOM_MIN` are unsupported with frozen-pool plans).
- **Low-level flags:** For custom benchmark sweeps using `--frozen-pool-plan`, `--dep-select-*`, and `--dep-recover-*` directly, see [`docs/dep/HOW_IT_WORKS.md`](docs/dep/HOW_IT_WORKS.md).

---

## Benchmark results — Strata (`GSQ-RCO IQ3_XXS` & `GSQ-RCO-Coder IQ1_M`)

> **Measurement conditions:** Every suite is a fixed-seed **subset** measured once: **BFCL v3 Multi-Turn** (100-task subset: 25 × 4 categories), **Aider Polyglot** (48-task subset: 8 × 6 languages), **Global-MMLU Lite** (800-item subset: 8 languages × 100), and **MGSM** (660-item subset: 11 languages × 60). Base `GSQ-RCO IQ3_XXS` BFCL/Aider ran on **Modal A100-80GB**; Dynamic Pool, `GSQ-RCO-Coder IQ1_M`, and all multilingual/memory runs ran locally on an **AMD Radeon Pro V620 32 GiB** (serial, non-streaming). `qwen3.8-flash` (Experiential Labs) used the hosted API provided by Experiential Labs.

### Equal-memory footprint (same-procedure 0.5 s sampling)

| Model / Configuration | VRAM peak | Resident RAM | SSD experts | **Counted total** |
|---|---:|---:|---:|---:|
| `GSQ-RCO IQ3_XXS + Dynamic Pool 37.5%` (Core 96 + Dynamic 96) | 22.16 GiB | 3.55 GiB | 0 | **25.71 GiB** |
| `GSQ-RCO IQ3_XXS + Dynamic Pool 50%` (Core 128 + Dynamic 128) | 27.15 GiB | 3.55 GiB | 0 | **30.70 GiB** |
| `GSQ-RCO-Coder IQ1_M` (256 experts) | 29.85 GiB | 4.11 GiB* | 0 | **33.96 GiB*** (**40.41 GiB as run**) |
| `GSQ-RCO IQ3_XXS` (512 experts, no runtime pruning) | 31.20 GiB | 15.95 GiB | 3.00 GiB | **50.15 GiB** |

*\*As run with engine defaults, `GSQ-RCO-Coder IQ1_M` used 10.56 GiB RAM (`40.41 GiB` total), including a 6.45 GiB auto-sized lend-region copy not needed to hold experts. The primary footprint subtracts that copy (`33.96 GiB`).*

### Headline scores

| Model / Configuration | BFCL v3 Multi-Turn (100-task subset) | Aider Polyglot pass@2 (48-task subset) | Global-MMLU Lite (800-item subset) | MGSM (660-item subset) |
|---|---:|---:|---:|---:|
| GSQ-RCO IQ3_XXS | 47 | 39 | 595 (74.4%) | 630 (95.5%) |
| GSQ-RCO IQ3_XXS + Dynamic Pool 50% | 48 | 37 | 558 (69.8%) | 636 (96.4%) |
| GSQ-RCO IQ3_XXS + Dynamic Pool 37.5% | 45 | 33 | 505 (63.1%) | 624 (94.5%) |
| GSQ-RCO-Coder IQ1_M | 50 | 30 | 419 (52.4%) | 528 (80.0%) |
| qwen3.8-flash (Experiential Labs) | 47 | 41 | — | — |

- **Tool use (BFCL 100-task subset):** All pruned models are statistically indistinguishable from `qwen3.8-flash` (Experiential Labs) on paired exact sign tests (Dynamic Pool 50% `p=1.00`; Dynamic Pool 37.5% `p=0.87`; `GSQ-RCO-Coder IQ1_M` `p=0.72`).
- **Coding (Aider 48-task subset):** `GSQ-RCO IQ3_XXS + Dynamic Pool 50%` outperforms `GSQ-RCO-Coder IQ1_M` at pass@2 (`37/48` vs `30/48`, `7/0` discordant tasks, `p=0.016`), though pass@1 is close (`14` vs `12`, `p=0.79`).
- **Multilingual & math (Global-MMLU 800 / MGSM 660 subsets):** `GSQ-RCO IQ3_XXS + Dynamic Pool 50%` beats `GSQ-RCO-Coder IQ1_M` by **+17.4 pt** on Global-MMLU (`182/43`, `p<0.0001`) and **+16.4 pt** on MGSM (`117/9`, `p<0.0001`), while matching base `GSQ-RCO IQ3_XXS` on MGSM (`636` vs `630`, `p=0.405`).

### Latency trade-off on cold short requests

Reselecting Dynamic experts on cold requests adds a pool-switch cost (median switch `4.7 s` on Global-MMLU, `1.9 s` on MGSM for Dynamic Pool 50%), which dominates very short one-shot answers but amortizes over long generations and multi-turn KV-reusing sessions:

| Median seconds per request | Global-MMLU Lite (800-item subset) | MGSM (660-item subset) |
|---|---:|---:|
| GSQ-RCO IQ3_XXS | 1.0 | 5.4 |
| GSQ-RCO IQ3_XXS + Dynamic Pool 50% | 5.9 | 6.4 |
| GSQ-RCO IQ3_XXS + Dynamic Pool 37.5% | 5.0 | 6.0 |
| GSQ-RCO-Coder IQ1_M | 0.7 | 4.3 |

Full per-category, per-language, paired sign-test, memory, and subset-construction details: [`docs/dep/BENCHMARKS.md`](docs/dep/BENCHMARKS.md) | [`docs/dep/BENCHMARKS.ja.md`](docs/dep/BENCHMARKS.ja.md).

---

## Limitations

- **Small subsets & single trial:** No multi-seed variance estimate and no multiple-comparison adjustment.
- **Cold-request latency & KV reuse:** Frequent plan switches add seconds on short cold prompts and invalidate KV prefixes when the pool changes.
- **Serving constraints:** Recovery runs on the serial engine path and rejects forced tool choice, structured `response_format`, MCP, and `stop` sequences when explicitly requested. Streaming recovery on `main` cannot erase already-sent reasoning/prose tokens (it appends retry output while buffering tool calls and fenced code blocks). All benchmark runs were serial and non-streaming.
- **Confounders across models:** `GSQ-RCO-Coder IQ1_M` is a separate quantization (~3.5 bpw on retained experts vs. ~3.0 bpw for `GSQ-RCO IQ3_XXS`) and was not re-measured without its 6.45 GiB lend-region copy; base `GSQ-RCO IQ3_XXS` BFCL/Aider ran on Modal A100-80GB rather than the local V620.
- **Heavier pruning cut-offs:** At Dynamic Pool 37.5%, Global-MMLU 64-token output cap hits rose to `98/800` (vs. `34` base `GSQ-RCO IQ3_XXS`, `44` Dynamic Pool 50%).
- **Hardware scope:** The frozen-pool implementation targets **NVIDIA CUDA** (smoke-tested on A100-80GB) and **AMD wave32 HIP** (RDNA2/3/4, benchmarked on Radeon Pro V620 32 GiB) for `Qwen3.8-Flash-Next` (48 layers × 512 experts, top-10); wave64 (`gfx906`), SYCL, and Metal are not supported.

Detailed limitations and engine caveats (11 items): [`docs/dep/LIMITATIONS.md`](docs/dep/LIMITATIONS.md).

---

## Reproducibility and verification

Frozen task subsets, sanitized raw responses/trajectories, per-task scores, memory logs, plans/profiles, and runnable scripts are packaged under [`bench/dep/`](bench/dep/) (guide: [`bench/dep/README.md`](bench/dep/README.md)).

Verify every headline number, breakdown, paired p-value, memory figure, and SHA-256 checksum **without a GPU**:

```sh
python3 bench/dep/scripts/verify_results.py
```

---

## Prior work and references

This fork builds directly on ideas and open-source foundations from:

- **DEP**: Jabin Koo, Soheil Abbasloo, Sungjae Lee, Jungseul Ok, *Dynamic Expert Pruning for Multi-Agent Systems* (Microsoft Research Asia & POSTECH, 2026), [arXiv:2610.02951](https://arxiv.org/abs/2610.02951) — conceptual inspiration for prompt-conditioned per-request expert selection.
- **REAP**: *REAP the Experts: Why Pruning Prevails for One-Shot MoE Compression* (2025), [arXiv:2510.13999](https://arxiv.org/abs/2510.13999) — offline saliency ordering used to select the shared `Core` expert set.
- **Super Experts**: Su et al., *Unveiling Super Experts in Mixture-of-Experts Large Language Models* (2025), [arXiv:2507.23279](https://arxiv.org/abs/2507.23279) — insight that pruning even a few critical experts triggers repetitive/collapsed outputs, motivating our loop-triggered expert swap recovery.
- **Strata**: [Niko1221/Strata](https://github.com/Niko1221/Strata) — the upstream inference engine on which this fork is built.
- **GSQ-RCO models**: `Qwen3.8-Flash-Next-GSQ-RCO-GGUF` and `Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF` released by [ISTA-DASLab](https://huggingface.co/ISTA-DASLab).

---

## Upstream attribution and license

This repository is a fork of [Niko1221/Strata](https://github.com/Niko1221/Strata) under the [MIT License](LICENSE). The original upstream README is preserved in [`README.upstream.md`](README.upstream.md) (with email contact lines pointed to the upstream GitHub page). Runtime pruning changes and benchmark results are specific to this fork and are not claims about upstream Strata.
