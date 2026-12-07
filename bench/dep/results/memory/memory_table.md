# Memory footprint per arm (GiB) — public multilingual / Phase 19 arms

Measured 2026-12-06 with `measure_mem.py` (same procedure for every arm: start, idle, 40 short suite requests,
one ~96k-token request). VRAM = sysfs `mem_info_vram_used` minus idle baseline (peak, 0.5 s sampling);
RAM = container cgroup `memory.stat` anon + shmem (peak). Experts read from the SSD are added; the n-gram
shard (read from disk) is excluded; page cache is excluded.

| arm | VRAM peak | RAM resident peak | experts from SSD | **total (main value)** | fits 32 GiB VRAM |
|---|---:|---:|---:|---:|---|
| DEP 37.5% (192/96, IQ3_XXS) | 22.16 | 3.55 | 0 | **25.71** | yes |
| DEP 50% (256/128, IQ3_XXS) | 27.15 | 3.55 | 0 | **30.70** | yes |
| GSQ-RCO-Coder static 50% (IQ1_M) | 29.85 | 4.11 (*) | 0 | **33.96** (*) | yes |
| Unpruned (IQ3_XXS, 512/512) | 31.20 | 15.95 | 3.0 | **50.15** | marginal (0.8 GiB free) |

(*) Coder main value excludes the 6.45 GiB RAM copy that the engine builds for the prompt path's "lend
region" (`FileExpertSource: 3169 of 3169 lendable slots keep their experts in RAM too (6.45 GiB)`), because all
12,288 experts are already in the VRAM cache; the copy is a default (auto-sized from free RAM) and not needed to
hold the model. As measured, with the copy: RAM 10.56, total 40.41. The subtraction uses the engine's own log
line; Coder was not re-measured without the copy, and the copy's effect on long-prompt speed is untested.
The unpruned arm's 11.9 GiB RAM copy is a real expert tier (experts that do not fit VRAM), not a lend copy,
and stays counted. DEP arms run the frozen-pool mode, which builds no RAM copy (0.00 GiB in the log).

**Note on Coder RAM (disclosed as measured).** As run with the engine's default settings, the Coder arm needed
**10.56 GiB of resident RAM** (6.45 GiB of it the lend-region expert copy); the main value above excludes that
copy only because all experts already sit in the VRAM cache. The DEP arms do not carry this copy (0.00 GiB in the
log), but that is a **side effect of the frozen-pool serving mode they run in** (`--frozen-resident-ram`,
`--resident-budget-gib 45`, plan from DEP), not a memory advantage of the method: the Coder arm has no plan
and therefore runs with the default automatic RAM copy. A Coder run in a mode without the copy was not measured.

DEP RAM 3.55 GiB: 1.55 GiB is the KV spill (`--kv-resident 65536` of 131072 context) and ~0.3 GiB the mapped
token embedding; the remaining ~1.7 GiB is not attributed. The DEP 50% row was measured before the SSD-expert
column existed in the script; its value is 0 because every selected expert is in the VRAM cache.
