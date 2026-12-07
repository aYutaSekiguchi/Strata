#!/usr/bin/env python3
"""Measure peak VRAM + RAM of one serving arm, with the same procedure for every arm.

Procedure (identical for all arms): start the arm exactly like run_ml_suite.py (bfcl_q38.start_server),
sample every 0.5 s while it (1) idles after load, (2) answers N short suite requests (Global-MMLU +
MGSM prompts, round-robin over languages), (3) answers one long-context request (~LONG tokens of prompt).

  VRAM  = /sys/class/drm/card0/device/mem_info_vram_used (whole GPU; idle baseline is subtracted and reported)
  RAM   = the container cgroup (read with `podman exec`): memory.stat anon + shmem (resident, non-reclaimable),
          and memory.peak (includes file/page cache; reported for reference only)
The n-gram shard is read from disk and is therefore not counted (its pages only appear in memory.peak).
"""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import urllib.request

HERE = Path(__file__).resolve().parents[1]
PUBBENCH_ROOT = os.environ.get("DEP_PUBBENCH_ROOT", "")
if PUBBENCH_ROOT:
    sys.path.insert(0, PUBBENCH_ROOT)
sys.path.insert(0, str(HERE / "scripts"))
VRAM = "/sys/class/drm/card0/device/mem_info_vram_used"
GIB = 1 << 30


def vram_used():
    return int(Path(VRAM).read_text())


def cg(name, field):
    out = subprocess.run(["podman", "exec", name, "cat", field], capture_output=True, text=True, timeout=10).stdout
    return out


def cg_sample(name):
    stat = dict(l.split() for l in cg(name, "/sys/fs/cgroup/memory.stat").splitlines() if l.strip())
    cur = cg(name, "/sys/fs/cgroup/memory.current").strip()
    peak = cg(name, "/sys/fs/cgroup/memory.peak").strip()
    return dict(anon=int(stat.get("anon", 0)), shmem=int(stat.get("shmem", 0)), file=int(stat.get("file", 0)),
                current=int(cur or 0), peak=int(peak or 0))


class Sampler(threading.Thread):
    def __init__(self, name):
        super().__init__(daemon=True)
        self.name_, self.stop, self.phase, self.rows = name, False, "load", []

    def run(self):
        while not self.stop:
            try:
                s = cg_sample(self.name_)
                self.rows.append(dict(t=time.time(), phase=self.phase, vram=vram_used(), **s))
            except Exception:  # noqa: BLE001 - container may not be up yet
                pass
            time.sleep(0.5)


def chat(base, prompt, max_tokens, recover):
    body = {"model": "bfcl", "messages": [{"role": "user", "content": prompt}], "temperature": 0.0, "seed": 5,
            "max_tokens": max_tokens, "stream": False, "chat_template_kwargs": {"enable_thinking": False}}
    if recover:
        body["strata_frozen_recover"] = True
    req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.loads(r.read())


def short_prompts(n):
    per = defaultdict(list)
    for suite in ("gmmlu_lite_sub", "mgsm_sub"):
        for l in (HERE / "tasks" / "multilingual" / f"{suite}.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(l)
            per[(suite, r["language_tag"])].append(r["prompt"])
    out, i = [], 0
    while len(out) < n:
        for lst in per.values():
            if i < len(lst) and len(out) < n:
                out.append(lst[i])
        i += 1
    return out


def long_prompt(tokens):
    para = ("The quick brown fox jumps over the lazy dog while the committee reviews quarterly infrastructure "
            "budgets for river bridges, harbour dredging and rural broadband. ")
    reps = int(tokens / 28) + 1   # ~28 tokens per paragraph
    return (para * reps) + "\n\nIn one word, what animal jumps over the dog in the text above?"


def main():
    ap = argparse.ArgumentParser()
    for f in ("name", "pack", "gguf", "plan", "profile"):
        ap.add_argument(f"--{f}", required=True)
    ap.add_argument("--expert-cache", type=int, default=14000)
    ap.add_argument("--port", type=int, default=8199)
    ap.add_argument("--short", type=int, default=40)
    ap.add_argument("--long", type=int, default=100000)
    a = ap.parse_args()
    import bfcl_q38 as B

    out = HERE / "results" / "memory" / "runs" / a.name
    out.mkdir(parents=True, exist_ok=True)
    recover = str(a.plan).lower() not in ("none", "unpruned")
    baseline = vram_used()
    smp = Sampler("bfcl-strata")
    cid = None
    try:
        smp.start()
        cid = B.start_server(out, a.port, pack=a.pack, gguf=a.gguf, start_plan=a.plan,
                             expert_cache=a.expert_cache, profile=a.profile)
        base = f"http://127.0.0.1:{a.port}"
        smp.phase = "idle"
        time.sleep(10)
        smp.phase = "short"
        for p in short_prompts(a.short):
            chat(base, p, 64, recover)
        smp.phase = "long"
        t0 = time.time()
        resp = chat(base, long_prompt(a.long), 16, recover)
        long_wall = time.time() - t0
        usage = resp.get("usage", {})
        smp.phase = "after"
        time.sleep(5)
    finally:
        smp.stop = True
        smp.join(timeout=5)
        if cid:
            B.stop_server()
    res = dict(arm=a.name, vram_total_bytes=34342961152, vram_baseline_bytes=baseline, long_prompt_tokens=usage.get("prompt_tokens"),
               long_wall_s=round(long_wall, 1), by_phase={})
    for ph in ("load", "idle", "short", "long", "after"):
        rows = [r for r in smp.rows if r["phase"] == ph]
        if not rows:
            continue
        res["by_phase"][ph] = dict(
            samples=len(rows),
            vram_peak_gib=round((max(r["vram"] for r in rows) - baseline) / GIB, 2),
            ram_resident_peak_gib=round(max(r["anon"] + r["shmem"] for r in rows) / GIB, 2),
            cgroup_current_peak_gib=round(max(r["current"] for r in rows) / GIB, 2),
            cgroup_memory_peak_gib=round(max(r["peak"] for r in rows) / GIB, 2),
            cache_peak_gib=round(max(r["file"] for r in rows) / GIB, 2))
    allr = smp.rows
    res["overall"] = dict(vram_peak_gib=round((max(r["vram"] for r in allr) - baseline) / GIB, 2),
                          ram_resident_peak_gib=round(max(r["anon"] + r["shmem"] for r in allr) / GIB, 2),
                          total_resident_peak_gib=round(max((r["vram"] - baseline) + r["anon"] + r["shmem"] for r in allr) / GIB, 2),
                          cgroup_memory_peak_gib=round(max(r["peak"] for r in allr) / GIB, 2))
    # Experts that do not fit VRAM+RAM are read from the SSD (file tier). Per the reporting rule they are added to the
    # footprint (n-gram shard stays excluded). The engine prints the split only when a file tier exists.
    import re
    file_tier = 0.0
    log = out / "engine.log"
    if log.exists():
        m = re.search(r"prefill plan inputs: ([\d.]+) GiB experts, ([\d.]+) GiB in the GPU caches, ([\d.]+) GiB RAM copy.*?file tier ([\d.]+) GiB",
                      log.read_text(errors="replace"))
        if m:
            file_tier = float(m[4])
            res["expert_split_gib"] = dict(experts=float(m[1]), gpu_cache=float(m[2]), ram_copy=float(m[3]), file_tier=file_tier)
    res["overall"]["expert_file_tier_gib"] = file_tier
    res["overall"]["footprint_incl_ssd_experts_gib"] = round(res["overall"]["total_resident_peak_gib"] + file_tier, 2)
    (out / "memory.json").write_text(json.dumps(res, indent=1) + "\n")
    (out / "samples.jsonl").write_text("\n".join(json.dumps(r) for r in allr) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
