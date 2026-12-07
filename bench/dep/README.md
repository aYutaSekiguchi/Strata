# DEP benchmark and verification package

This directory contains the frozen benchmark inputs, sanitized answers and request records, per-task scores, expert plans, memory summaries and samples, scripts, and hashes for the DEP report. The authoritative result narrative is in [`docs/dep/BENCHMARKS.md`](../../docs/dep/BENCHMARKS.md). No benchmark is launched by the verification command.

## Verify without a GPU

From the repository root, run:

```sh
python3 bench/dep/scripts/verify_results.py
```

The verifier uses only the Python standard library. It checks packaged task hashes and counts; derives BFCL and Aider totals and their category/language breakdowns from per-item outcomes; joins paired outcomes and recomputes two-sided exact sign tests; reads multilingual raw rows and recomputes totals, language totals, cultural-label totals, cap-hit counts and pair tests; recomputes request-time medians; checks the memory sums against the memory JSON files; and checks the published Markdown rows against those derived values. It reads no model weights, contacts no service, and does not start a GPU process.

The BFCL `score.json` files record the results of the official multi-turn checker. The matching `result/*_result.json` trajectories are included for independent rescoring with the BFCL package and its benchmark data. Aider `exercise_results.json` rows preserve both test outcomes per exercise. Multilingual result rows carry the task ID, answer, expected value and grading result. Run the verifier after changing any published result or result table; a mismatch is a failure, not a warning.

## Models, revisions, and engine settings

The scored local artifacts were from these exact Hugging Face model revisions:

| Model repo | Revision | Artifact used |
|---|---|---|
| `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF` | `ed59f92082b1e93c0e96d60a8b11aab089b52f09` | `IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` |
| `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF` | `bba88856f8c3c0c9e40e45f82d05e228b814ac43` | `IQ1_M/Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf` |

The hosted reference was `qwen3.8-flash` on the Experiential Labs hosted API; its provider-side revision was unavailable. The Aider container used `localhost/aider-benchmark:5dc9490`. The recorded Strata engine was `localhost/strata-dep:q38-thinking-recover`, image ID `2058ee4d06cb`, built from fork commit `b22e70429` per the run notes. These references identify the measured artifacts; obtaining model weights and that engine image is separate from this source package.

Before a local rerun, provide model paths in the environment. Keep the model files and packs on storage available to Podman:

```sh
export STRATA_PACK_DIR=/path/to/strata-qwen38-pack
export STRATA_MODEL_HUB=/path/to/model-hub
export STRATA_MODEL_GGUF=/path/to/model-hub/models--ISTA-DASLab--Qwen3.8-Flash-Next-GSQ-RCO-GGUF/snapshots/ed59f92082b1e93c0e96d60a8b11aab089b52f09/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
export STRATA_MTP_DIR=/path/to/strata-mtp-pack
export STRATA_EXPERT_PROFILE="$PWD/bench/dep/assets/strata-expert-profile.bin"
export STRATA_DEP_SELECT_ORDER="$PWD/bench/dep/assets/core_order.json"
export STRATA_DEP_IMAGE=localhost/strata-dep:q38-thinking-recover
```

Use the profile variant supplied with the artifact: `strata-expert-profile-256.bin` is included for the Coder artifact. The 37.5% and 50% plans are in `assets/reap_k192.json` and `assets/reap_k256_c128.json`. They are engine-ready JSON; their benchmark-builder metadata was removed because the engine rejects unknown plan keys. The included order file must match the plan's protected Core.

The measured native engine options were:

```text
--prefill auto:16384 --spec 4 --spec-min-p 0.5 --mtp
--kv int8 --kv-resident 65536 --max-context 131072 --pool-workers 11
```

DEP adds:

```text
--frozen-pool-plan <plan.json> --frozen-plan-dir <plan-directory>
--dep-select --dep-select-window 4096 --dep-select-reuse-below 0.5
--dep-select-order <core_order.json> --dep-recover --dep-recover-max 3
```

The same selection options are passed to `serve.server`; recovery is enabled as an engine capability and opted into for an individual non-streaming request by `strata_frozen_recover: true`. `--dep-recover-max` is per request (default 3, server-validated range 1–16). The benchmarks used one request at a time. See [`docs/dep/HOW_IT_WORKS.md`](../../docs/dep/HOW_IT_WORKS.md) for precise support and plan-schema details.

## Re-run the suites

These commands launch real inference and are **not** part of verification. They are provided for a machine with the model files, a compatible wave32 HIP engine, Podman, and the required external benchmark packages. Do not start more than one local arm at a time.

### BFCL

Install the BFCL evaluation package and its data, then run one local arm. Choose one of the packaged slices; `slice100.json` is the union used for the final 100-task report.

```sh
python3 bench/dep/scripts/bfcl_q38.py run \
  --arm local --name dep50-recheck --ids bench/dep/tasks/bfcl/slice100.json \
  --samples unsloth --pack "$STRATA_PACK_DIR" --gguf "$STRATA_MODEL_GGUF" \
  --plan bench/dep/assets/reap_k256_c128.json --profile "$STRATA_EXPERT_PROFILE" \
  --expert-cache 14000
python3 bench/dep/scripts/bfcl_q38.py score --name dep50-recheck
```

For 37.5%, use `reap_k192.json` and `--expert-cache 10000`; for the Coder artifact, use `--plan none`, its IQ1_M GGUF, its profile, and `--expert-cache 14000`; for unpruned, use `--plan unpruned`. A hosted-reference rerun is optional and requires a user-provided endpoint and `STRATA_REFERENCE_API_KEY`; do not commit that credential.

### Aider Polyglot

Provide a local checkout of the Aider benchmark repository at the recorded harness revision and set `AIDER_BENCH_ROOT` to the checkout's `aider` directory. The frozen exercise list is `tasks/aider/aider_polyglot_48.txt`.

```sh
export AIDER_BENCH_ROOT=/path/to/aider-benchmark/aider
python3 bench/dep/scripts/aider_q38.py \
  --name dep50-recheck --pack "$STRATA_PACK_DIR" --gguf "$STRATA_MODEL_GGUF" \
  --plan bench/dep/assets/reap_k256_c128.json --profile "$STRATA_EXPERT_PROFILE" \
  --expert-cache 14000 --max-tokens 32768 --seed 0
```

The driver uses one thread, two tries, `diff`, no repo map, the frozen list, and a 3,600-second client timeout. The unpruned local model was run on Modal in the report; a local rerun is a different hardware condition. The hosted Aider reference also used a separate external driver and serving stack; it is not recreated by the local Strata command above.

### Multilingual quality suite

The supplied task rows are the frozen inputs. `--check` runs only the suite-input and gold-answer integrity checks; a full run launches the model.

```sh
export DEP_PUBBENCH_ROOT=/path/to/pubbench
python3 bench/dep/scripts/run_ml_suite.py --check
python3 bench/dep/scripts/run_ml_suite.py \
  --name dep50-recheck --pack "$STRATA_PACK_DIR" --gguf "$STRATA_MODEL_GGUF" \
  --plan bench/dep/assets/reap_k256_c128.json --profile "$STRATA_EXPERT_PROFILE" \
  --expert-cache 14000
```

For 37.5%, use `reap_k192.json` and cache `10000`; for Coder, use its model/profile and `--plan none`; for unpruned, use `--plan unpruned`. The output is written to a new name under `results/multilingual/runs/` so the released records are not overwritten.

The optional `build_ml_suite.py` rebuilds selections from locally supplied source data. It requires `GLOBAL_MMLU_PARQUET_DIR`, `DEP_EXPERIMENT_ROOT`, and `MGSM_DEV_IDS_PATH`; the latter two provide the MGSM source rows and the list of development items to exclude. The exact frozen rows and their hashes are already included, so rebuilding is not needed to verify the report.

### Memory

The measurement script samples the local GPU and the serving container every 0.5 seconds and launches 40 short requests plus one long prompt. It requires a working GPU and Podman. Choose a new run name:

```sh
python3 bench/dep/scripts/measure_mem.py \
  --name dep50-recheck --pack "$STRATA_PACK_DIR" --gguf "$STRATA_MODEL_GGUF" \
  --plan bench/dep/assets/reap_k256_c128.json --profile "$STRATA_EXPERT_PROFILE" \
  --expert-cache 14000 --short 40 --long 100000
```

## Package layout

- `tasks/bfcl/`: 4-, 40-, 60-, and 100-task input ID files.
- `tasks/aider/`: the 48 exercise IDs.
- `tasks/multilingual/`: exact Global-MMLU Lite and MGSM prompt rows plus selection manifest.
- `assets/`: engine-ready frozen plans, selector order, two expert profiles, and SHA-256 list.
- `results/bfcl/`: five arms, each with merged score/summary, sanitized API response journal, and four model-trajectory files.
- `results/aider/`: five arms, per-exercise pass data, sanitized request journals, and captured exercise conversation histories.
- `results/multilingual/`: four arms, response rows and summaries.
- `results/memory/`: four `memory.json` summaries, sampling traces, and a combined table.
- `scripts/`: runner copies with configurable paths and the offline result verifier.

Raw prompts and model outputs were sanitized before packaging. The sanitizer removed personal filesystem roots, endpoint and credential material, and contact addresses. BFCL response journals preserve the request's task ID, request index, messages, model response, tool calls, usage, finish reason, and DEP selection/recovery receipts. For local Aider, the original request logger retained a message digest but not the exact HTTP request body; the captured exercise histories are included as the prompt/answer record, while the separate request journal retains model responses, usage, and digests. No earlier internal trivial multilingual probe is included.
