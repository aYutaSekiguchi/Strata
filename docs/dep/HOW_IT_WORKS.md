# How Dynamic Expert Pruning works

DEP is an opt-in Qwen3.8-Flash-Next serving path in this Strata fork. It does not change model weights. A frozen pool plan sets the allowed expert pool for each layer and marks a protected Core; online selection chooses the remaining Dynamic slots from prompt-conditioned router activity. A separate bounded recovery path can change the served pool after a generation loop is detected.

> **High-level entry point:** For ordinary serving, pass `--dynamic-pool 50%` (or `37.5%`, or a custom plan JSON path; also `"dynamic_pool"` in `strata.json` — see [`strata-dynamic-pool.example.json`](strata-dynamic-pool.example.json)) to `serve.server`. It expands automatically into `--frozen-resident-ram`, a staged `--frozen-pool-plan` / `--frozen-plan-dir` (with `"model"` matched to `--native`), preset `--expert-cache`, `--dep-select`, `--dep-recover`, and `dep_recover_default: true`. The sections below document the underlying low-level flags and internals.

```text
request ─► eligibility + reuse check ─► bounded prompt probe ─► per-layer expert votes
    │                                                               │
    │                                  protected Core + selected Dynamic slots
    │                                                               │
    └──────────────────────────── answer pass ◄──── switch plan ◄──┘
                                      │
                          loop detector (periodic / n-gram / Stage 3)
                                      ├─ no trigger: return answer
                                      └─ trigger: rewind + bounded swap + retry
```

## 1. Frozen pool plan

The engine option `--frozen-pool-plan FILE` loads one Qwen3.8 per-layer plan. `--frozen-plan-dir DIR` registers named plans so the resident pool can be switched between requests. A frozen pool plan is a restriction on router choices, not a physical rewrite of the GGUF weights. The code path supports the **NVIDIA CUDA** and **AMD wave32 HIP** engines (32-lane warp/wavefront); wave64 HIP (`gfx906`), SYCL, and Metal are not supported.

The current engine schema is `frozen-pool-plan/v1`:

```json
{
  "format": "frozen-pool-plan/v1",
  "n_layer": 48,
  "n_expert": 512,
  "n_expert_used": 10,
  "topk_mode": "masked_fixed_k",
  "gate_scale_mode": "renorm",
  "active_top_k_max": 10,
  "model": "first-model-shard.gguf",
  "layers": [
    {
      "il": 0,
      "allowed_experts": [0, 1, 2],
      "pool_size": 3,
      "active_top_k_max": 10,
      "core_experts": [0]
    }
  ]
}
```

The example shows the field shape only; a real plan has all 48 layers and valid expert IDs in `0..511`. `allowed_experts` must be unique and include the Core. `pool_size` must match that array. `core_experts` is optional to the low-level reader but required for DEP selection/recovery; for those operations the Core must be nonempty and smaller than the allowed pool. If `model` is present, it names the first GGUF shard, not a path. The current reader accepts the `masked_fixed_k` / `renorm` modes and `n_expert_used=10`.

The checked-in benchmark plans are derived from a REAP order. Builder-only metadata is not accepted by the engine reader and is omitted from the distributable engine-ready plan JSON. The plan's expert IDs, model artifact, and Core/Dynamic split are unchanged.

## 2. Prompt-conditioned selection

`--dep-select` enables selection in the engine. The server has the corresponding `serve.server` option and passes it through to the engine configuration. An example server invocation is:

```sh
python3 -m serve.server --engine strata --config strata.json \
  --dep-select --dep-select-window 4096 --dep-select-reuse-below 0.5 \
  --dep-select-order bench/dep/assets/core_order.json
```

The engine options are:

| Option | Current behavior |
|---|---|
| `--dep-select` | Enables resident Core + Dynamic selection for low-reuse text chat requests. |
| `--dep-select-window N` | Cold probe window in tokens. Default `256`; valid engine range `1..4096`. The benchmark used `4096`. |
| `--dep-select-reuse-below R` | Reselect when reused prompt tokens / prompt tokens is below `R`. Default `0.5`; accepted range is `(0,1]`. |
| `--dep-select-order PATH` | Teacher order JSON used to break zero-vote ties while preserving the Core. |

Selection is skipped for non-Strata engines, disabled selection, an explicitly requested frozen plan, image/embedding requests, or requests the server cannot turn into text chat. A configured engine that does not advertise selection support fails rather than silently claiming selection occurred.

For eligible requests, the server constructs a bounded probe from the normalized text messages. If the prompt is longer than the window, the probe water-fills message content so all turns remain represented; it does not reuse an image payload. During the probe, the engine records each layer's top-10 router experts and their normalized probability mass. The ranking uses usage counts plus a small mass term; stable teacher order resolves zero-score ties. The final layer contributes its final probe position, matching the engine implementation. The protected Core remains selected; remaining slots are filled up to the plan's pool size. The answer pass then runs with that selected plan.

`--dep-select-order` expects JSON with an `order` array of 48 rows, each a permutation of all 512 expert IDs. In each row, the first `core_count` IDs must exactly match the protected Core. The input file is limited to 1 MiB. The shipped `core_order.json` also carries metadata fields; the selector reads its `order` field.

## 3. Core and Dynamic sizing

The model has 512 experts per layer and activates at most 10 per token. For the reported arms:

| Pool | Core | Dynamic slots | Allowed experts per layer | Share of 512 |
|---|---:|---:|---:|---:|
| DEP 50% | 128 | 128 | 256 | 50% |
| DEP 37.5% | 96 | 96 | 192 | 37.5% |

Core membership is protected during ordinary selection and recovery. Dynamic slots are eligible for prompt-conditioned selection and, under recovery, bounded replacement. The 10-expert active top-k is not the same quantity as the resident pool size.

## 4. Loop recovery and Stage 3

`--dep-recover` enables the engine capability. `--dep-recover-max N` sets the per-HTTP-request retry limit: default `3`; the server validates `1..16`. A client can opt a request into the recovery path with the boolean request field `strata_frozen_recover: true`, or an operator can enable `--dep-recover-default` (`"dep_recover_default": true` in server config) so eligible text chat requests that omit the field automatically receive recovery. Recovery needs either a registered frozen plan or the plan selected for that request and requires engine capability support.

The server rejects explicit recovery requests with forced tool selection, structured output, MCP tools, or `stop`/`stop_sequences` (under `--dep-recover-default`, ineligible requests silently skip recovery). On streaming chat (`stream: true`), `RecoveryStream` streams reasoning and ordinary prose live while buffering fragile zones (tool calls, Markdown fenced code blocks, partial tags, and split UTF-8 characters) until their zone closes; if a loop triggers mid-stream, the engine rewinds and swaps experts internally, discards any unemitted fragile buffer, clamps rewind past `</think>` once emitted, and appends only the newly generated retry tokens without erasing already-sent text. All reported benchmark runs used the serial, non-streaming path. Recovery is not a loop-prevention mechanism; it costs additional generation and can still exhaust its retry budget.

The detector combines three checks over accepted output token IDs:

1. **Periodic tail:** periods up to 40 tokens are checked against a match window of at least 32 tokens and at least four repetitions per period.
2. **Near-repeat n-gram:** a 256-token tail is checked for repeated 8-grams; a low unique-gram ratio can indicate paraphrased repetition.
3. **Stage-3 reasoning-only jitter:** after at least 256 contiguous reasoning tokens (and excluding tool-call regions), 256-token windows are checked every 16 tokens. The full window's unique-token and unique-adjacent-pair ratios must be at most `0.105` and `0.165`. The onset finder then requires consecutive low-diversity 64-token subwindows and a 16-token vote dominated by the sustained jitter vocabulary. This detector is intentionally gated to unambiguous reasoning text; it is not applied inside tool calls.

On a trigger, the server uses the frozen plan plus a router trace around the onset to nominate and replace up to six experts per layer, protecting Core and prior recovery replacements. It rewinds to the detected onset; later retries rewind farther. Retries share one request budget, use a derived seed, and apply repetition penalty `1.05` over the last `64` tokens. These details are implementation parameters, not a guarantee that every loop can be repaired.

## 5. Benchmark configuration

The completed report used the native serial engine with MTP, `--prefill auto:16384`, `--spec 4 --spec-min-p 0.5`, int8 KV with `--kv-resident 65536`, `--max-context 131072`, and `--pool-workers 11`. DEP arms additionally used selection window `4096`, reuse threshold `0.5`, the matching frozen pool plan, recovery enabled, and retry maximum `3`. Expert cache was `14000` for DEP 50%, Coder, and unpruned, and `10000` for DEP 37.5%. Exact model revisions and run caveats are in [BENCHMARKS.md](BENCHMARKS.md); runnable script options are in [bench/dep/README.md](../../bench/dep/README.md).
