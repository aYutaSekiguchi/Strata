#!/usr/bin/env python3
"""Run the public multilingual suite (Global-MMLU Lite subset + MGSM subset) against one Strata arm.

Same serving path as the Phase 19 arms (bfcl_q38.start_server: image, MTP, int8 KV, serving env), serial,
non-streaming, thinking off, temperature 0, seed 5. Full responses are stored (not truncated) so the raw
outputs can be published. Resumable: rows already in <out>/<suite>_results.jsonl are skipped.

  run_ml_suite.py --name ml-gsq-iq3-50 --pack ... --gguf ... --plan .../reap_k256_c128.json --profile ...
  run_ml_suite.py --name ml-gsq-coder --plan none ...
   run_ml_suite.py --check            # grader / suite-file integrity only, no server

The same serial path means one engine at a time: never run two arms concurrently on the local GPU.
"""
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import urllib.request

HERE = Path(__file__).resolve().parents[1]
PUBBENCH_ROOT = os.environ.get("DEP_PUBBENCH_ROOT", "")
if PUBBENCH_ROOT:
    sys.path.insert(0, PUBBENCH_ROOT)
sys.path.insert(0, str(HERE / "scripts"))

SUITES = {"gmmlu_lite_sub": 64, "mgsm_sub": 768}   # max_tokens per suite (pubbench MGSM setting; MC letter)
SEED = 5


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_tasks(suite):
    path = HERE / "tasks" / "multilingual" / f"{suite}.jsonl"
    man = json.loads((HERE / "tasks/multilingual/ml_suite_manifest.json").read_text())
    if sha(path) != man["sha256"][f"{suite}.jsonl"]:
        raise SystemExit(f"{path.name} differs from ml_suite_manifest.json; rebuild or restore it")
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def chat(base_url, prompt, max_tokens, recover):
    body = {"model": "bfcl", "messages": [{"role": "user", "content": prompt}], "temperature": 0.0, "seed": SEED,
            "max_tokens": max_tokens, "stream": False, "chat_template_kwargs": {"enable_thinking": False}}
    if recover:
        body["strata_frozen_recover"] = True
    req = urllib.request.Request(base_url + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=600) as r:
        data = json.loads(r.read())
    ch = data["choices"][0]
    return ch["message"].get("content") or "", ch.get("finish_reason"), time.monotonic() - t0, data.get("usage") or {}


def summarize(rows):
    by = defaultdict(lambda: [0, 0])
    for r in rows:
        by[r["language_tag"]][1] += 1
        by[r["language_tag"]][0] += bool(r["ok"])
    return {k: {"correct": v[0], "total": v[1]} for k, v in sorted(by.items())}


def check():
    import graders as PG
    for suite in SUITES:
        rows = load_tasks(suite)
        good = sum(PG.grade_task(r, f"Answer: {r['expected'].get('letter') or r['expected'].get('answer')}")[0]
                   for r in rows)
        print(f"{suite}: {len(rows)} tasks, gold passes {good}")
        if good != len(rows):
            raise SystemExit("grader rejects gold answers")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--name")
    ap.add_argument("--pack")
    ap.add_argument("--gguf")
    ap.add_argument("--plan")
    ap.add_argument("--profile")
    ap.add_argument("--expert-cache", type=int, default=14000)
    ap.add_argument("--port", type=int, default=8199)
    ap.add_argument("--suites", default=",".join(SUITES))
    ap.add_argument("--limit", type=int, default=0, help="smoke only: first N tasks of each suite, interleaved over languages")
    a = ap.parse_args()
    if a.check:
        return check()
    for f in ("name", "pack", "gguf", "plan", "profile"):
        if not getattr(a, f):
            ap.error(f"--{f} is required")
    import bfcl_q38 as B
    import graders as PG

    out = HERE / "results" / "multilingual" / "runs" / a.name
    out.mkdir(parents=True, exist_ok=True)
    recover = str(a.plan).lower() not in ("none", "unpruned")
    (out / "arm.json").write_text(json.dumps(dict(vars(a), recover=recover, seed=SEED, max_tokens=SUITES,
                                                  manifest_sha256=sha(HERE / "tasks/multilingual/ml_suite_manifest.json")),
                                             indent=1))
    suites = [s for s in a.suites.split(",") if s]
    todo = {s: load_tasks(s) for s in suites}
    if a.limit:   # smoke: N tasks per suite, taken round-robin over languages so every language is exercised
        for s, rows in todo.items():
            per = defaultdict(list)
            for r in rows:
                per[r["language_tag"]].append(r)
            todo[s] = [r for i in range(a.limit) for lst in per.values() for r in lst[i:i + 1]]
    cid = None
    try:
        cid = B.start_server(out, a.port, pack=a.pack, gguf=a.gguf, start_plan=a.plan,
                             expert_cache=a.expert_cache, profile=a.profile)
        base_url = f"http://127.0.0.1:{a.port}"
        summary = {}
        for suite, tasks in todo.items():
            rpath = out / f"{suite}_results.jsonl"
            done = {}
            if rpath.exists():
                done = {r["task_id"]: r for r in map(json.loads, rpath.read_text().splitlines()) if r.get("error") is None}
            t0 = time.monotonic()
            with rpath.open("w", encoding="utf-8") as fh:
                for r in done.values():
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                for i, task in enumerate(tasks, 1):
                    if task["task_id"] in done:
                        continue
                    try:
                        text, fin, wall, usage = chat(base_url, task["prompt"], SUITES[suite], recover)
                        ok, info = PG.grade_task(task, text)
                        err = None
                    except Exception as exc:  # noqa: BLE001 - recorded, row is retried on resume
                        text, fin, wall, usage, ok, info, err = "", None, 0.0, {}, False, "", repr(exc)
                    row = dict(task_id=task["task_id"], domain=task["domain"], language_tag=task["language_tag"],
                               cultural=task.get("cultural"), ok=bool(ok), info=info, finish_reason=fin,
                               wall_s=round(wall, 3), usage=usage, response=text, expected=task["expected"], error=err)
                    done[task["task_id"]] = row
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                    fh.flush()
                    if i % 50 == 0 or i == len(tasks):
                        n = sum(r["ok"] for r in done.values())
                        print(f"[{a.name}] {suite}: {i}/{len(tasks)} pass={n} ({time.monotonic() - t0:.0f}s)", flush=True)
            rows = list(done.values())
            summary[suite] = dict(correct=sum(r["ok"] for r in rows), total=len(rows),
                                  errors=sum(1 for r in rows if r["error"]),
                                  length_stops=sum(1 for r in rows if r["finish_reason"] == "length"),
                                  wall_s=round(time.monotonic() - t0, 1), by_language=summarize(rows))
            if suite.startswith("gmmlu"):
                cult = defaultdict(lambda: [0, 0])
                for r in rows:
                    cult[r["cultural"]][1] += 1
                    cult[r["cultural"]][0] += bool(r["ok"])
                summary[suite]["by_cultural_label"] = {k: {"correct": v[0], "total": v[1]} for k, v in cult.items()}
        (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n")
        print(json.dumps(summary, indent=1, ensure_ascii=False), flush=True)
    finally:
        if cid:
            B.stop_server()


if __name__ == "__main__":
    main()
