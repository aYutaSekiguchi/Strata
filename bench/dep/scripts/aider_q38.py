#!/usr/bin/env python3
"""Run Aider Polyglot 48-task coding benchmark against any Phase 19 Strata model/plan.

Reuses bfcl_q38.start_server / stop_server and matches Phase 17's exact Aider Polyglot settings
(48 tasks across 6 languages, diff edit format, max_tokens=32768, max_context=131072, kv=int8).
"""
import argparse
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import threading
import time
import urllib.error
import urllib.request

import bfcl_q38 as B

BUNDLE = Path(__file__).resolve().parents[1]
AIDER_ROOT = os.environ.get("AIDER_BENCH_ROOT")
AIDER = Path(AIDER_ROOT) if AIDER_ROOT else None
AIDER_IMAGE = os.environ.get("AIDER_BENCH_IMAGE", "localhost/aider-benchmark:5dc9490")
TASKS_48 = BUNDLE / "tasks" / "aider" / "aider_polyglot_48.txt"
RESULTS_DIR = BUNDLE / "results" / "aider" / "runs"
MODEL = "openai/q38-dep-bench"
PINNED = dict(
    stream=False, temperature=1.0, top_p=0.95, top_k=20, min_p=0,
    repetition_penalty=1, presence_penalty=0, frequency_penalty=0,
    reasoning_effort="xhigh", chat_template_kwargs={"enable_thinking": True},
)


def make_relay(upstream, journal, max_tokens, seed, recover=False):
    lock = threading.Lock()
    seen = {}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            with urllib.request.urlopen(upstream + self.path, timeout=30) as r:
                data = r.read()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            body = json.loads(raw)
            sent = {k: body.get(k) for k in ("temperature", "top_p", "max_tokens", "max_completion_tokens",
                                             "stream", "reasoning_effort", "seed", "stop") if k in body}
            digest = sha256(json.dumps(body.get("messages"), sort_keys=True).encode()).hexdigest()
            with lock:
                attempt = seen[digest] = seen.get(digest, 0) + 1
            body.pop("max_completion_tokens", None)
            body.update(PINNED, max_tokens=max_tokens,
                        seed=(int(digest[:8], 16) + seed + attempt - 1) % 2**31 or 1)
            if recover:
                body["strata_frozen_recover"] = True
            request = urllib.request.Request(upstream + self.path, json.dumps(body).encode(),
                                             {"Content-Type": "application/json"})
            start, status = time.monotonic(), 200
            try:
                with urllib.request.urlopen(request, timeout=3600) as r:
                    data = r.read()
            except urllib.error.HTTPError as e:
                status, data = e.code, e.read()
            wall = time.monotonic() - start
            try:
                response = json.loads(data)
            except ValueError:
                response = {"raw": data.decode("utf-8", "replace")[:2000]}
            with lock:
                journal.write(json.dumps(dict(
                    t=time.time(), wall_s=wall, status=status, harness_sent=sent,
                    messages_sha256=digest, attempt=attempt,
                    n_messages=len(body.get("messages", [])),
                    response=response,
                )) + "\n")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--pack", default=B.PACK)
    ap.add_argument("--gguf", default=B.MODEL_GGUF)
    ap.add_argument("--plan", default=B.START_PLAN)
    ap.add_argument("--profile", default=B.PROFILE)
    ap.add_argument("--expert-cache", type=int, default=14000)
    ap.add_argument("--port", type=int, default=18271)
    ap.add_argument("--keywords", default=None)
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    if AIDER is None:
        ap.error("set AIDER_BENCH_ROOT to a local Aider benchmark checkout")
    out = (RESULTS_DIR / a.name).resolve()
    out.mkdir(parents=True, exist_ok=True)
    keywords = a.keywords or ",".join(
        line.strip() for line in TASKS_48.read_text().splitlines() if line.strip()
    )
    run_name = f"{time.strftime('%Y-%m-%d-%H-%M-%S')}--{a.name}"
    settings = AIDER / "tmp.benchmarks" / f"{a.name}.model.yml"
    settings.write_text(json.dumps([dict(
        name=MODEL, edit_format="diff", use_repo_map=False,
        use_temperature=1.0, streaming=False, extra_params={"timeout": 3600},
    )]))
    (AIDER / ".aider.model.metadata.json").write_text(json.dumps({MODEL: dict(
        max_input_tokens=131072 - 2048, max_tokens=a.max_tokens, max_output_tokens=a.max_tokens,
        input_cost_per_token=0, output_cost_per_token=0, litellm_provider="openai", mode="chat",
    )}))

    use_recover = bool(a.plan and str(a.plan).lower() not in ("none", "unpruned"))
    cmd = [
        "podman", "run", "--rm", "--name", f"aider-bench-{a.name}", "--pull=never", "--network", "host",
        "--memory", "8g", "--memory-swap", "8g",
        "-v", f"{AIDER}:/aider", "-v", f"{AIDER}/tmp.benchmarks:/benchmarks",
        "-e", f"OPENAI_API_BASE=http://127.0.0.1:{a.port + 1}/v1", "-e", "OPENAI_API_KEY=local",
        "-e", "AIDER_DOCKER=1", "-e", "AIDER_BENCHMARK_DIR=/benchmarks", "-e", "AIDER_ANALYTICS=false",
        "-e", "AIDER_CHECK_UPDATE=false", "-e", "LITELLM_LOCAL_MODEL_COST_MAP=True",
        AIDER_IMAGE, "./benchmark/benchmark.py", run_name, "--model", MODEL,
        "--edit-format", "diff", "--threads", "1", "--tries", "2", "--exercises-dir", "polyglot-benchmark",
        "--read-model-settings", f"/benchmarks/{settings.name}", "--new",
        "--keywords", keywords,
    ]
    (out / "meta.json").write_text(json.dumps(dict(
        name=a.name, run_name=run_name, pack=a.pack, gguf=a.gguf, plan=a.plan,
        profile=a.profile, expert_cache=a.expert_cache, recover=use_recover,
        started=time.strftime("%Y-%m-%dT%H:%M:%S"),
    ), indent=1))

    cid = None
    try:
        cid = B.start_server(out, a.port, pack=a.pack, gguf=a.gguf, start_plan=a.plan,
                             expert_cache=a.expert_cache, profile=a.profile)
        upstream = f"http://127.0.0.1:{a.port}"
        with (out / "requests.jsonl").open("a", buffering=1) as journal:
            httpd = ThreadingHTTPServer(("127.0.0.1", a.port + 1),
                                        make_relay(upstream, journal, a.max_tokens, a.seed, recover=use_recover))
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            start = time.monotonic()
            with (out / "harness.log").open("w") as logf:
                rc = subprocess.run(cmd, stdout=logf, stderr=subprocess.STDOUT).returncode
            httpd.shutdown()
            print(f"aider rc={rc} wall={time.monotonic() - start:.0f}s run_name={run_name} out={out}", flush=True)
    finally:
        if cid:
            B.stop_server()
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
