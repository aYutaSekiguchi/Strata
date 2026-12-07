# DEP benchmark results

**Practitioner report, 6 December 2026.** These are small-sample, single-trial measurements. Every weakness known to the authors is listed in [LIMITATIONS.md](LIMITATIONS.md). The raw captures and per-task outputs are included under [`bench/dep/results/`](../../bench/dep/results/), subject to the sanitization notes below.

## Evaluated subsets and conditions

Every reported benchmark is a seeded **subset**, with one trial per arm:

| Suite | Evaluated subset |
|---|---:|
| BFCL v3 Multi-Turn | 100 tasks: 25 in each of four categories |
| Aider Polyglot | 48 exercises: 8 in each of C++, Go, Java, JavaScript, Python, and Rust |
| Global-MMLU Lite | 800 items: 100 in each of eight languages |
| MGSM | 660 items: 60 in each of eleven languages |

The unpruned BFCL and Aider model arms ran on **Modal A100-80GB**. The DEP/Coder model arms and all multilingual runs ran locally on an **AMD Radeon Pro V620 32 GiB**. Hosted-reference rows used the Experiential Labs hosted API (`qwen3.8-flash`). Local runs were serial and non-streaming. These are not identical serving conditions.

## Arms and artifacts

| Arm | Artifact and expert policy |
|---|---|
| `GSQ-RCO IQ3_XXS` | [`ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF), `IQ3_XXS`, all 512 experts/layer (no DEP); revision `ed59f92082b1e93c0e96d60a8b11aab089b52f09` |
| `GSQ-RCO IQ3_XXS + Dynamic Pool 50%` | Same `IQ3_XXS` revision; 128 Core + 128 Dynamic = 256 experts/layer; `reap_k256_c128.json` |
| `GSQ-RCO IQ3_XXS + Dynamic Pool 37.5%` | Same `IQ3_XXS` revision; 96 Core + 96 Dynamic = 192 experts/layer; `reap_k192.json` |
| `GSQ-RCO-Coder IQ1_M` | [`ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF), `IQ1_M`, 256 experts/layer (permanently pruned for code/tool use); revision `bba88856f8c3c0c9e40e45f82d05e228b814ac43` |
| `qwen3.8-flash` (Experiential Labs) | Hosted `qwen3.8-flash` via Experiential Labs API; provider-side model revision and serving details were not available to this report |

The IQ3_XXS files are about 3 bits/parameter, with a measured 1.67 MiB per expert. The released Coder artifact is a different quantization: its model card describes RCO expert removal calibrated toward code, agentic tool use, and vision, and says degradation outside those targets is an accepted cost. Its retained experts are about 3.5 bits/parameter (measured 1.95 MiB per expert). Thus Coder has more bits per retained expert; quantization was not equalized because the comparison axis is footprint. DEP plans come from a REAP-derived order; Coder's released selection uses RCO.

The recorded engine image was `localhost/strata-dep:q38-thinking-recover`, image ID `2058ee4d06cb`, built from fork commit `b22e70429` per the Phase 19 run notes. It used the serial native engine with `--prefill auto:16384 --spec 4 --spec-min-p 0.5 --mtp --kv int8 --kv-resident 65536 --max-context 131072 --pool-workers 11`. DEP arms added `--dep-select --dep-select-window 4096 --dep-select-reuse-below 0.5 --dep-select-order core_order.json --dep-recover --dep-recover-max 3` and the appropriate frozen plan. `--expert-cache` was `14000` for DEP 50%, Coder and unpruned; it was `10000` for DEP 37.5%. The image predates this public-release branch; a rebuild from this checkout is not the identical binary.

## Memory accounting

Footprint is **peak VRAM + peak resident RAM + experts read from SSD**. Included are dense weights, shared experts, int8 KV cache (65,536 of 131,072 cells resident, the remainder spilled to RAM), the MTP draft layer, and work buffers. The n-gram table and OS page cache are excluded. VRAM (`mem_info_vram_used`, idle baseline subtracted) and container cgroup anonymous-plus-shmem RAM were sampled every 0.5 seconds while idle, answering 40 short requests, and answering one 96,472-token request. The GPU had 32 GiB. Adding separately observed component peaks can combine maxima from different samples.

| Model / Configuration | VRAM peak | RAM peak used in table | SSD experts | **Counted total** |
|---|---:|---:|---:|---:|
| GSQ-RCO IQ3_XXS + Dynamic Pool 37.5% | 22.16 GiB | 3.55 GiB | 0 | **25.71 GiB** |
| GSQ-RCO IQ3_XXS + Dynamic Pool 50% | 27.15 GiB | 3.55 GiB | 0 | **30.70 GiB** |
| GSQ-RCO-Coder IQ1_M | 29.85 GiB | 4.11 GiB* | 0 | **33.96 GiB*** |
| GSQ-RCO IQ3_XXS | 31.20 GiB | 15.95 GiB | 3.00 GiB | **50.15 GiB** |

*The Coder arm, as run with engine defaults, used 10.56 GiB resident RAM: `29.85 + 10.56 = 40.41 GiB`. Of that RAM, 6.45 GiB was an automatically sized copy for the prompt path's “lend region.” All 12,288 retained experts were in the VRAM cache, so the copy was not needed to hold the model. The primary table subtracts it (`10.56 − 6.45 = 4.11 GiB`); Coder was not re-measured without the copy, and its effect on long-prompt speed was not measured. DEP had no lend-region copy in the frozen-pool serving mode; this is a mode side effect, not counted as a method advantage. The unpruned arm's 11.9 GiB RAM expert copy is a real expert tier and remains counted. Of DEP's 3.55 GiB RAM, 1.55 GiB is KV spill, about 0.3 GiB is mapped token embedding, and about 1.7 GiB is unattributed. No arm's peak rose by more than 0.1 GiB between idle, short-request, and long-request phases.

Raw per-arm measurements: [unpruned](../../bench/dep/results/memory/unpruned/memory.json), [DEP 50%](../../bench/dep/results/memory/dep50/memory.json), [DEP 37.5%](../../bench/dep/results/memory/dep375/memory.json), [Coder](../../bench/dep/results/memory/coder/memory.json), [compressed 0.5-second samples](../../bench/dep/results/memory/), and [memory table](../../bench/dep/results/memory/memory_table.md).

## BFCL v3 Multi-Turn — 100-task subset

BFCL is used as a proxy for tool use spanning multiple turns; it is not a terminal or software-engineering agent benchmark. Scores are tasks passed out of 100; category columns are out of 25.

| Model / Configuration | Total | Base | Miss function | Miss parameter | Long context | Median decode tok/s |
|---|---:|---:|---:|---:|---:|---:|
| qwen3.8-flash (Experiential Labs) | 47 | 13 | 9 | 12 | 13 | — |
| GSQ-RCO IQ3_XXS (**Modal A100-80GB**) | 47 | 12 | 8 | 10 | 17 | 95.3 |
| GSQ-RCO IQ3_XXS + Dynamic Pool 50% | 48 | 17 | 8 | 7 | 16 | 64.4 |
| GSQ-RCO IQ3_XXS + Dynamic Pool 37.5% | 45 | 15 | 6 | 9 | 15 | 66.8 |
| GSQ-RCO-Coder IQ1_M | 50 | 15 | 9 | 8 | 18 | 72.2 |

Paired two-sided exact sign tests (A-only / B-only discordant tasks) show no arm differs detectably from the hosted reference: DEP 50% `15/14`, `p=1.0000`; DEP 37.5% `17/19`, `p=0.8679`; Coder `17/14`, `p=0.7201`. DEP 50% vs Coder is `13/15`, `p=0.8506`. On this slice the arms are indistinguishable and Coder is nominally highest. All pruned arms score 7–9/25 on miss-parameter, below the unpruned arms' 10–12/25; with 25 examples per category, the difference is uncertain. Unpruned IQ3_XXS vs hosted reference is `12/12`, `p=1.0000`.

Captured per-request responses and receipts, official-format model trajectories, and merged score files are in [`results/bfcl/`](../../bench/dep/results/bfcl/): [unpruned](../../bench/dep/results/bfcl/unpruned/), [DEP 50%](../../bench/dep/results/bfcl/dep50/), [DEP 37.5%](../../bench/dep/results/bfcl/dep375/), [Coder](../../bench/dep/results/bfcl/coder/), and [hosted reference](../../bench/dep/results/bfcl/hosted_ref/).

## Aider Polyglot — 48-exercise subset

The subset has eight exercises in each of C++, Go, Java, JavaScript, Python, and Rust. The harness used `diff` edits, two tries, thinking `xhigh`, `max_tokens=32768`, `max_context=131072`, temperature 1, and seed 0. `pass@2` means either try passed.

| Model / Configuration | pass@2 | pass@1 | C++ | Go | Java | JavaScript | Python | Rust |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| qwen3.8-flash (Experiential Labs) | 41/48 | 20 | 7/8 | 7/8 | 6/8 | 8/8 | 7/8 | 6/8 |
| GSQ-RCO IQ3_XXS (**Modal A100-80GB**) | 39/48 | 11 | 8/8 | 7/8 | 5/8 | 7/8 | 7/8 | 5/8 |
| GSQ-RCO IQ3_XXS + Dynamic Pool 50% | 37/48 | 14 | 7/8 | 7/8 | 5/8 | 7/8 | 8/8 | 3/8 |
| GSQ-RCO IQ3_XXS + Dynamic Pool 37.5% | 33/48 | 11 | 5/8 | 5/8 | 3/8 | 8/8 | 7/8 | 5/8 |
| GSQ-RCO-Coder IQ1_M | 30/48 | 12 | 6/8 | 3/8 | 5/8 | 7/8 | 7/8 | 2/8 |

Paired tests on pass@2 (A-only / B-only, exact two-sided sign test):

| Comparison | A-only / B-only | p |
|---|---:|---:|
| DEP 50% vs Coder | 7 / 0 | 0.0156 |
| DEP 37.5% vs Coder | 7 / 4 | 0.5488 |
| DEP 37.5% vs DEP 50% | 3 / 7 | 0.3438 |
| DEP 50% vs Unpruned | 1 / 3 | 0.6250 |
| DEP 37.5% vs Unpruned | 3 / 9 | 0.1460 |
| Coder vs Unpruned | 1 / 10 | 0.0117 |

The 50% DEP vs Coder pass@2 difference rests on seven tasks. At pass@1, the result is 14 vs 12 (8 vs 6 discordant tasks, `p=0.7905`); the pass@2 gap appears only after the second try, when the model has seen failing test output. At 37.5%, DEP's 33 vs 30 lead is not significant, though it uses about 8 GiB less counted memory. The study does not separate weaker repair from test feedback from lower overall coding ability. The unpruned local arm also has a large pass@1-to-pass@2 change (11 to 39).

Per-arm raw records: [exercise-level results](../../bench/dep/results/aider/) and sanitized [request journals and conversation histories](../../bench/dep/results/aider/). Local request journals contain message hashes rather than exact request bodies; the companion histories preserve captured exercise conversations and are not byte-for-byte reconstructions of the HTTP messages. Hosted-reference requests include captured message bodies. The pass scores are derived from per-exercise `tests_outcomes`.

## Multilingual — Global-MMLU Lite and MGSM

All four arms ran locally on the same machine, non-thinking, temperature 0. Output limits were 64 tokens for multiple choice and 768 tokens for MGSM. Every language received the same underlying questions.

| Model / Configuration | Global-MMLU Lite (800-item subset) | Culturally sensitive (400) | Culturally agnostic (400) | MGSM (660-item subset) |
|---|---:|---:|---:|---:|
| GSQ-RCO IQ3_XXS | 595 (74.4%) | 273 | 322 | 630 (95.5%) |
| GSQ-RCO IQ3_XXS + Dynamic Pool 50% | 558 (69.8%) | 250 | 308 | 636 (96.4%) |
| GSQ-RCO IQ3_XXS + Dynamic Pool 37.5% | 505 (63.1%) | 227 | 278 | 624 (94.5%) |
| GSQ-RCO-Coder IQ1_M | 419 (52.4%) | 188 | 231 | 528 (80.0%) |

Global-MMLU Lite correct answers by language, each out of 100:

| Model / Configuration | en | ja | zh | ko | ar | hi | bn | sw |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GSQ-RCO IQ3_XXS | 85 | 74 | 74 | 73 | 76 | 69 | 74 | 70 |
| GSQ-RCO IQ3_XXS + Dynamic Pool 50% | 83 | 70 | 72 | 70 | 72 | 63 | 71 | 57 |
| GSQ-RCO IQ3_XXS + Dynamic Pool 37.5% | 82 | 68 | 67 | 58 | 72 | 51 | 58 | 49 |
| GSQ-RCO-Coder IQ1_M | 67 | 51 | 65 | 52 | 54 | 50 | 49 | 31 |

MGSM correct answers by language, each out of 60:

| Model / Configuration | en | de | es | fr | ru | zh | ja | th | bn | sw | te |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GSQ-RCO IQ3_XXS | 60 | 60 | 59 | 59 | 55 | 58 | 59 | 57 | 54 | 57 | 52 |
| GSQ-RCO IQ3_XXS + Dynamic Pool 50% | 60 | 60 | 58 | 59 | 57 | 58 | 57 | 58 | 54 | 57 | 58 |
| GSQ-RCO IQ3_XXS + Dynamic Pool 37.5% | 58 | 59 | 59 | 57 | 59 | 59 | 56 | 59 | 55 | 51 | 52 |
| GSQ-RCO-Coder IQ1_M | 59 | 56 | 59 | 56 | 56 | 57 | 48 | 53 | 41 | 7 | 36 |

Paired two-sided exact sign tests below use A-only / B-only correct items and are unadjusted:

| Comparison | Global-MMLU Lite | MGSM |
|---|---:|---:|
| DEP 50% vs Coder | 182 / 43, `p<0.0001` | 117 / 9, `p<0.0001` |
| DEP 37.5% vs Coder | 160 / 74, `p<0.0001` | 107 / 11, `p<0.0001` |
| DEP 50% vs Unpruned | 8 / 45, `p<0.0001` | 21 / 15, `p=0.4050` |
| DEP 37.5% vs Unpruned | 18 / 108, `p<0.0001` | 18 / 24, `p=0.4408` |
| Coder vs Unpruned | 38 / 214, `p<0.0001` | 9 / 111, `p<0.0001` |

Coder is lower on general and multilingual items, including English Global-MMLU Lite (67 vs 85), and has very low MGSM counts in Swahili (7/60), Telugu (36/60), and Bengali (41/60). This is consistent with the Coder artifact's stated specialization; it is not presented as an unexpected defect. DEP remains closer to unpruned on MGSM but is not lossless: Global-MMLU Lite is 4.6 percentage points lower at 50% and 11 points lower at 37.5%, with the largest differences in Swahili, Hindi, and Korean. The loss is present in both cultural-label groups.

**Instruction-following cut-offs.** Some multiple-choice responses began reasoning and reached the 64-token cap before emitting a letter. Those answers were scored wrong; none of the cap-hit answers was correct. Global-MMLU Lite cap hits: unpruned 34, DEP 50% 44, DEP 37.5% 98, Coder 34. MGSM cap hits at 768 tokens: 26, 15, 14, and 82, respectively. If every DEP 37.5% multiple-choice cut-off were hypothetically correct, its score would be 603; the unpruned upper bound would be 629. This is a bound, not a rescoring. Recovery detects repetition loops and is not designed to address this failure. In the DEP 50% multilingual run every request had exactly two engine passes (probe + answer), so recovery did not regenerate; the other DEP run was not checked for this.

## Request latency

Median seconds per request from the per-item raw outputs (Global-MMLU Lite responses averaged about two output tokens; MGSM about 280):

| Model / Configuration | Global-MMLU Lite | MGSM |
|---|---:|---:|
| GSQ-RCO IQ3_XXS | 1.0 | 5.4 |
| GSQ-RCO IQ3_XXS + Dynamic Pool 50% | 5.9 | 6.4 |
| GSQ-RCO IQ3_XXS + Dynamic Pool 37.5% | 5.0 | 6.0 |
| GSQ-RCO-Coder IQ1_M | 0.7 | 4.3 |

For DEP 50%, engine logs over 1,460 requests report a probe pass of about 0.5 seconds plus a pool switch; median switch time was 4.7 seconds on Global-MMLU Lite and 1.9 seconds on MGSM, correlated with changed slots at 0.88. For long reasoning, an earlier Phase 17 Aider run (different quantization, DEP 37.5%) measured probe + scoring + switch at 1.9% of wall time; this report's Aider runs were not analyzed that way. MTP speculative decoding was enabled for every local model arm.

## Subset construction and checksums

- **BFCL v3 Multi-Turn, 100 tasks:** `slice10.json` contains 40 tasks (10/category, seed 18, SHA-256 `85efbcfc3cd9dacd91ecda8a5c073f147963c8028b34e07b65c4cd02d89c486a`). `slice15_ext.json` contains 60 (15/category, seed 1802, SHA-256 `13431320c357ecd8c6eba252aac942ed29f2cf132c49230148687ff4f2acdca4`). The slices are disjoint from one another and from the four-task smoke slice. `slice100.json` is their union (SHA-256 `81a78d007457517573ec1c5b507d9847e4fa62f607fea3b6a8a4b0b61b3c027b`). The scorer is BFCL's multi-turn checker with a separate tool namespace for each trajectory. Sampling: temperature 1, top-p 0.95, top-k 20, `max_tokens=4096`, thinking `xhigh`.
- **Aider Polyglot, 48 exercises:** `aider_polyglot_48.txt`, 8 per language, SHA-256 `0ce8391d9519ba7c8fe9e3a5c7a9b05c4f4fbff875b3a2486ce2e66871a2927e`. The list was sampled with `random.Random(17)` from the practice exercises and sorted within language. Harness: `aider-benchmark`, `diff`, two tries, thinking `xhigh`, temperature 1, `max_tokens=32768`, client timeout 3,600 seconds, seed 0.
- **Global-MMLU Lite, 800 items:** `CohereLabs/Global-MMLU-Lite`, Apache-2.0, test split. Select 100 IDs (50 culturally sensitive + 50 culturally agnostic, seed 20261205) from 400 and use the same IDs in eight languages. Some `zh` and `ko` rows have different questions under the same `sample_id` (7 and 5 of 400). Eight IDs with differing answer letters across languages were excluded before sampling. Task file SHA-256: `57d3d4727cae679812a26438ce6b5ee6e74ca8949adc8f9cdee0ca9cd43fcfed`.
- **MGSM, 660 items:** MGSM-Rev2, CC BY-SA 4.0. Select 60 item indices with seed 20261206 and use the same items in eleven languages; exclude items used in the internal development set. Task file SHA-256: `06de920315958d4a92bc10f864825f2ec900ebf5cc7c502c8407e5ac5b498a0f`.
- The multilingual manifest containing seeds, source descriptions, sampled IDs/indices, and input-file hashes has SHA-256 `8a5427cf0be701eb8e84916ad5dc1f2034dda88070d543e743da94a66817dace`. Exact input files are in [`bench/dep/tasks/`](../../bench/dep/tasks/); `bench/dep/assets/SHA256SUMS.txt` covers packaged inputs and assets.
- These sizes were chosen because time and compute were limited, not because they are sufficient.

## Raw-data index

Every per-arm result directory contains sanitized records, task scores, and summaries. BFCL also includes model trajectory JSON files accepted by the official scorer. Aider contains per-exercise outcomes and response journals; captured full conversation histories are included where available. Multilingual raw files include prompts, answers, grading fields, and usage. Memory directories include `memory.json` summaries alongside compressed 0.5-second sampling traces (`samples.jsonl.gz`).

| Benchmark | Package paths |
|---|---|
| BFCL all five arms | [`results/bfcl/`](../../bench/dep/results/bfcl/) — `score.json`, `summary.json`, `responses.jsonl.gz`, `result/*_result.json` |
| Aider all five arms | [`results/aider/`](../../bench/dep/results/aider/) — `exercise_results.json`, `requests.jsonl.gz`, `conversation_history.jsonl.gz` |
| Multilingual four arms | [`results/multilingual/`](../../bench/dep/results/multilingual/) — `summary.json`, `gmmlu_results.jsonl.gz`, `mgsm_results.jsonl.gz` |
| Memory four arms | [`results/memory/`](../../bench/dep/results/memory/) — per-arm `memory.json`, compressed `samples.jsonl.gz` traces, and `memory_table.md` |

The earlier internal trivial multilingual probe (`probe_ml` / `confirm_r3c`) is intentionally not part of this package.
