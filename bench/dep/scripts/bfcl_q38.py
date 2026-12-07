#!/usr/bin/env python3
"""Phase 18: BFCL v3 multi-turn against Strata dyn_online (local) or Experimental Labs qwen3.8-flash.

  slice --per 25 --out tasks/slice25.json
  run   --arm local  --name smoke4-local  --ids tasks/smoke4.json --samples unsloth,bfcl
  run   --arm remote --name smoke4-remote --ids tasks/smoke4.json --samples unsloth
  score --name smoke4-local               # official checker over every sample dir

Local arm starts localhost/strata-dep:q38-thinking-recover with the prefill-speedup
  switches from a local serving configuration, dyn_online
(Core 96 + Dyn 96), --prefill auto:16384, --kv-resident 65536.
Both arms go through a logging relay that pins sampling and records engine receipts.
"""
import argparse
import json
import os
import random
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
BUNDLE = HERE.parent
TASKS_DIR = BUNDLE / "tasks" / "bfcl"
RESULTS_DIR = BUNDLE / "results" / "bfcl"
PACK = os.environ.get("STRATA_PACK_DIR", "")
MTP = os.environ.get("STRATA_MTP_DIR", "")
HUB = os.environ.get("STRATA_MODEL_HUB", "")
MODEL_GGUF = os.environ.get("STRATA_MODEL_GGUF", "")
PROFILE = os.environ.get("STRATA_EXPERT_PROFILE", str(BUNDLE / "assets/strata-expert-profile.bin"))
START_PLAN = os.environ.get("STRATA_FROZEN_PLAN", str(BUNDLE / "assets/reap_k192.json"))
ORDER = os.environ.get("STRATA_DEP_SELECT_ORDER", str(BUNDLE / "assets/core_order.json"))
IMAGE = os.environ.get("STRATA_DEP_IMAGE", "localhost/strata-dep:q38-thinking-recover")
CGROUP_PARENT = os.environ.get("STRATA_CGROUP_PARENT", "")
REMOTE_BASE = os.environ.get("STRATA_REFERENCE_BASE_URL", "")
REMOTE_MODEL = "qwen3.8-flash"
TARGET = "bfcl-target-FC"  # "-FC" makes BFCL use function-calling; relay swaps the id
CATEGORIES = ["multi_turn_base", "multi_turn_miss_func", "multi_turn_miss_param", "multi_turn_long_context"]

_COMMON = dict(max_tokens=4096, top_p=0.95, top_k=20, min_p=0, repetition_penalty=1, presence_penalty=0,
               frequency_penalty=0, reasoning_effort="xhigh",
               chat_template_kwargs={"enable_thinking": True})
SAMPLING = {"unsloth": dict(temperature=1.0, **_COMMON), "bfcl": dict(temperature=0.001, **_COMMON)}
# Hosted gateway rejects unknown fields (400 unsupported_parameter).
ALLOWED = {"model", "messages", "temperature", "top_p", "top_k", "min_p", "max_tokens", "stream", "stop",
           "seed", "reasoning_effort", "chat_template_kwargs", "repetition_penalty", "presence_penalty",
           "frequency_penalty", "tools", "tool_choice", "response_format", "n"}

# Serving environment used by the measured local runs; provide local paths through environment variables.
ENGINE_ENV = {
    "HIP_VISIBLE_DEVICES": "0", "STRATA_REQUEST_LINES": "1",
    "STRATA_REMOTE_ZEROCOPY": "0", "STRATA_IQ_MT_MIN": "1", "STRATA_PREFILL_MMQ": "1",
    "STRATA_HIP_PROMPT_F16": "1", "STRATA_ROCBLAS_TUNING": "/opt/strata-dep/tools/hip",
    "STRATA_HC_PERSIST": "1", "STRATA_MTP_HIP_PRIO": "1", "STRATA_RESIDENT_PIN": "0",
    "STRATA_SELECT_SIMT": "1", "STRATA_PREFILL_CPU_SHARE": "auto",
    "STRATA_ADAPT_OVERLAP_RESIDENT": "1",
}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- relay
class Relay:
    def __init__(self, upstream, journal, sampling, api_key=None, model=None, local_recover=False):
        self.upstream, self.journal, self.sampling, self.api_key = upstream.rstrip("/"), journal, sampling, api_key
        self.model = model  # overrides the harness model id upstream (BFCL sends our placeholder name)
        self.local_recover = local_recover
        self.lock = threading.Lock()

    def serve(self):
        relay = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def _upstream_url(self):
                from urllib.parse import urlsplit
                u = urlsplit(relay.upstream)
                base = f"{u.scheme}://{u.netloc}"
                tail = u.path.rstrip("/")
                path = self.path
                if tail.endswith("/v1") and path.startswith("/v1"):
                    path = path[3:]
                return base + tail + path

            def _send(self, code, body):
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                req = urllib.request.Request(self._upstream_url())
                if relay.api_key:
                    req.add_header("Authorization", "Bearer" + " " + relay.api_key)
                try:
                    with urllib.request.urlopen(req, timeout=60) as r:
                        self._send(r.status, r.read())
                except Exception as e:
                    self._send(502, json.dumps({"error": str(e)}).encode())

            def do_POST(self):
                raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                body = json.loads(raw or b"{}")
                t0 = time.time()
                rec = {"t": t0, "messages": body.get("messages", []),
                       "harness_sent": {k: body.get(k) for k in ("temperature", "top_p", "top_k", "min_p",
                                                                  "tools", "reasoning_effort") if k in body},
                       "n_tools": len(body.get("tools") or []),
                       "n_messages": len(body.get("messages") or [])}
                fwd = {k: v for k, v in body.items() if k in ALLOWED}
                if fwd.get("tools"):
                    # BFCL multi-turn docs carry a non-OpenAPI "response" field; the hosted gateway 400s on it.
                    fwd["tools"] = [{**t, "function": {k: v for k, v in t["function"].items() if k != "response"}}
                                    for t in fwd["tools"]]
                    rec["dropped_tool_response_fields"] = sum(1 for t in body["tools"] if "response" in t["function"])
                fwd.update(relay.sampling)
                if relay.local_recover:
                    fwd["strata_frozen_recover"] = True
                if relay.model:
                    fwd["model"] = relay.model
                fwd["seed"] = int(sha256(json.dumps(body.get("messages"), sort_keys=True).encode()).hexdigest()[:8], 16)
                rec["seed"] = fwd["seed"]
                data = json.dumps(fwd).encode()
                req = urllib.request.Request(self._upstream_url(), data=data, method="POST")
                req.add_header("Content-Type", "application/json")
                if relay.api_key:
                    req.add_header("Authorization", "Bearer" + " " + relay.api_key)
                try:
                    with urllib.request.urlopen(req, timeout=1800) as r:
                        payload = r.read()
                        code = r.status
                except urllib.error.HTTPError as e:
                    payload, code = e.read(), e.code
                except Exception as e:
                    payload, code = json.dumps({"error": str(e)}).encode(), 599
                rec["wall_s"] = round(time.time() - t0, 2)
                rec["status"] = code
                try:
                    resp = json.loads(payload)
                    rec["response"] = resp
                    ch = (resp.get("choices") or [{}])[0]
                    msg = ch.get("message") or {}
                    rec["finish_reason"] = ch.get("finish_reason")
                    rec["tool_calls"] = [tc.get("function", {}).get("name") for tc in (msg.get("tool_calls") or [])]
                except Exception:
                    rec["response_text"] = payload.decode("utf-8", "replace")
                with relay.lock, open(relay.journal, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                if code != 200:
                    log(f"relay {code}: {payload[:300]!r}")
                self._send(code, payload)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.httpd.daemon_threads = True
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        return f"http://127.0.0.1:{self.httpd.server_address[1]}"


# ---------------------------------------------------------------- local server
def mem_cap_gib():
    if not CGROUP_PARENT:
        return int(os.environ.get("STRATA_MEM_CAP_GIB", "56"))
    try:
        out = subprocess.run(["systemctl", "--user", "show", CGROUP_PARENT, "-p", "MemoryMax"],
                             capture_output=True, text=True, timeout=10).stdout.strip()
        val = out.split("=")[1]
        return int(val) // 2**30 if val.isdigit() and int(val) > 0 else 56
    except Exception:
        return 56


def engine_args(run_dir, cap, pack=PACK, gguf=MODEL_GGUF, start_plan=START_PLAN, expert_cache=6000, profile=PROFILE):
    if not all((pack, gguf, MTP, HUB, profile, ORDER)):
        raise SystemExit("local runs need STRATA_PACK_DIR, STRATA_MODEL_GGUF, STRATA_MTP_DIR, STRATA_MODEL_HUB, STRATA_EXPERT_PROFILE, and STRATA_DEP_SELECT_ORDER")
    base = [
        "--serve", "--pack", pack, "--native", gguf,
        "--expert-profile", profile, "--expert-cache", str(expert_cache),
        "--prefill", "auto:16384", "--spec", "4", "--spec-min-p", "0.5", "--mtp", MTP,
        "--prompt-cache", "2", "--prompt-cache-every", "0", "--prompt-cache-root", "0",
        "--conversation-cache-mib", "0", "--max-context", "131072", "--kv", "int8",
        "--kv-resident", "65536", "--pool-workers", "11", "--adapt-every", "0", "--adapt-swaps", "0",
        "--pcie-frac", "0", "--memory-limit-mib", str(cap * 1024), "--vram-reserve-mib", "1024",
        "--turn-token", "248045", "--expert-tier-stats",
    ]
    mode = str(start_plan or "none").lower()
    if mode == "none":
        return base + ["--expert-cache-per-layer"]
    if mode == "unpruned":
        return base + ["--resident-budget-gib", "45"]
    # Plans live outside run_dir, which is the only non-data host dir bind-mounted.
    import shutil
    plan_dir = run_dir / "plan"
    plan_dir.mkdir(exist_ok=True)
    # dyn_online needs core < pool; if a static plan ships all allowed as core (e.g. reap_k192), split 50/50.
    keep = ("format", "n_layer", "n_expert", "n_expert_used", "model", "layers")
    plan = json.loads(Path(start_plan).read_text())
    plan = {k: plan[k] for k in keep}
    plan["model"] = Path(gguf).name
    for layer in plan["layers"]:
        if len(layer.get("core_experts") or []) >= len(layer["allowed_experts"]):
            layer["core_experts"] = layer["allowed_experts"][:len(layer["allowed_experts"]) // 2]
    plan_path = plan_dir / Path(start_plan).name
    plan_path.write_text(json.dumps(plan))
    order_dir = run_dir / "order"
    order_dir.mkdir(exist_ok=True)
    shutil.copy2(ORDER, order_dir / "core_order.json")
    return base + [
        "--resident-budget-gib", "45", "--frozen-resident-ram",
        "--frozen-pool-plan", str(plan_path), "--frozen-plan-dir", str(plan_dir),
        "--dep-select", "--dep-select-window", "4096", "--dep-select-reuse-below", "0.5",
        "--dep-select-order", str(order_dir / "core_order.json"), "--dep-recover", "--dep-recover-max", "3",
    ]


def start_server(run_dir, port, pack=PACK, gguf=MODEL_GGUF, start_plan=START_PLAN, expert_cache=6000, profile=PROFILE):
    cap = mem_cap_gib()
    cfg = dict(exe="/opt/strata-dep/build-dep/strata",
               args=engine_args(run_dir, cap, pack=pack, gguf=gguf, start_plan=start_plan,
                                expert_cache=expert_cache, profile=profile),
               cwd=str(run_dir), log=str(run_dir / "engine.log"), tokenizer=f"{pack}/tokenizer",
               arch="qwen4exp", model_name="bfcl", drafting="mtp", reasoning_effort="none",
               env=dict(ENGINE_ENV, STRATA_MANIFEST=str(run_dir / "manifest.json")))
    (run_dir / "server.json").write_text(json.dumps(cfg, indent=1))
    name = "bfcl-strata"
    subprocess.run(["podman", "rm", "-f", name], capture_output=True)
    cmd = ["podman", "run", "--rm", "-d", "--name", name, "--pull=never",
           *(["--cgroup-parent", CGROUP_PARENT] if CGROUP_PARENT else []),
           "--memory", f"{cap}g", "--memory-swap", f"{cap}g",
           "--cpus", "12", "--shm-size", "4g", "--userns=keep-id", "--group-add", "keep-groups",
           "--device", "/dev/kfd", "--device", "/dev/dri",
           "-v", f"{HUB}:{HUB}:ro", "-v", f"{pack}:{pack}:ro", "-v", f"{profile}:{profile}:ro",
           "-v", f"{MTP}:{MTP}:ro", "-v", f"{run_dir}:{run_dir}:rw",
           "-p", f"127.0.0.1:{port}:8094", "-w", "/opt/strata-dep",
           "--entrypoint", "python3", IMAGE,
           "-u", "-m", "serve.server", "--engine", "strata", "--config", str(run_dir / "server.json"),
           "--offline", "--host", "0.0.0.0", "--port", "8094"]
    cid = subprocess.run(cmd, capture_output=True, text=True).stdout.strip()
    log(f"container {cid[:12]} starting (cap {cap}G)")
    deadline = time.time() + 1200
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
                if json.loads(r.read()).get("status") == "ok":
                    log(f"server ready in {1200 - (deadline - time.time()):.0f}s")
                    return cid
        except Exception:
            time.sleep(5)
    raise SystemExit("server did not become ready; see engine.log")


def stop_server():
    subprocess.run(["podman", "stop", "-t", "20", "bfcl-strata"], capture_output=True)
    log("container stopped")


# ---------------------------------------------------------------- bfcl
def register(relay_url, timeout_s=1800):
    from openai import OpenAI
    from bfcl_eval.constants.model_config import MODEL_CONFIG_MAPPING, ModelConfig
    from bfcl_eval.model_handler.api_inference.openai_completion import OpenAICompletionsHandler

    class Handler(OpenAICompletionsHandler):
        def __init__(self, model_name, temperature):
            super().__init__(model_name, temperature)
            self.client = OpenAI(base_url=relay_url + "/v1", api_key="EMPTY",
                                 timeout=timeout_s, max_retries=2)

    MODEL_CONFIG_MAPPING[TARGET] = ModelConfig(
        model_name=TARGET, display_name=TARGET, url="local", org="dep-engine",
        license="n/a", model_handler=Handler, is_fc_model=True)


def generate(result_dir, sample, ids_by_cat):
    from bfcl_eval._llm_response_generation import main
    args = SimpleNamespace(
        model=[TARGET], test_category=sorted(ids_by_cat), temperature=SAMPLING[sample]["temperature"],
        include_input_log=False, exclude_state_log=True, num_gpus=1, num_threads=1,
        gpu_memory_utilization=0.9, backend="vllm", skip_server_setup=False, local_model_path=None,
        result_dir=str(result_dir), allow_overwrite=True, run_ids=True)
    log(f"generate sample={sample} temp={SAMPLE_TEMP[sample]} -> {result_dir}")
    main(args)


SAMPLE_TEMP = {k: v["temperature"] for k, v in SAMPLING.items()}


def cmd_run(a):
    run_dir = RESULTS_DIR / a.name
    run_dir.mkdir(parents=True, exist_ok=True)
    ids_by_cat = json.loads(Path(a.ids).read_text())
    missing = [c for c in ids_by_cat if c not in CATEGORIES]
    if missing:
        raise SystemExit(f"unknown categories: {missing}")
    (run_dir / "test_case_ids_to_generate.json").write_text(json.dumps(ids_by_cat))
    (run_dir / "meta.json").write_text(json.dumps(
        {"arm": a.arm, "ids": a.ids, "ids_sha256": sha256(Path(a.ids).read_bytes()).hexdigest(),
         "samples": a.samples, "image": IMAGE if a.arm == "local" else None,
         "pack": a.pack if a.arm == "local" else None,
         "gguf": a.gguf if a.arm == "local" else None,
         "plan": a.plan if a.arm == "local" else None,
         "expert_cache": a.expert_cache if a.arm == "local" else None,
         "started": time.strftime("%Y-%m-%dT%H:%M:%S")}, indent=1))

    cid = None
    try:
        if a.arm == "local":
            cid = start_server(run_dir, a.port, pack=a.pack, gguf=a.gguf, start_plan=a.plan,
                               expert_cache=a.expert_cache, profile=a.profile)
            upstream = f"http://127.0.0.1:{a.port}"
            use_recover = bool(a.plan and str(a.plan).lower() not in ("none", "unpruned"))
            relay = Relay(upstream, run_dir / "requests.jsonl", SAMPLING[a.samples.split(",")[0].strip()],
                          local_recover=use_recover)
        else:
            key = os.environ.get("STRATA_REFERENCE_API_KEY")
            if not key or not REMOTE_BASE:
                raise SystemExit("set STRATA_REFERENCE_BASE_URL and STRATA_REFERENCE_API_KEY in the environment for a hosted-reference run")
            relay = Relay(REMOTE_BASE, run_dir / "requests.jsonl", SAMPLING[a.samples.split(",")[0].strip()],
                          api_key=key, model=REMOTE_MODEL)
        base = relay.serve()
        os.environ["OPENAI_API_KEY"] = "EMPTY"
        os.environ["OPENAI_BASE_URL"] = base + "/v1"
        register(base)
        for sample in [s.strip() for s in a.samples.split(",") if s.strip()]:
            relay.sampling = SAMPLING[sample]
            relay.journal = run_dir / sample / "requests.jsonl"
            relay.journal.parent.mkdir(parents=True, exist_ok=True)
            t0 = time.time()
            generate(run_dir / sample / "result", sample, ids_by_cat)
            log(f"sample={sample} done in {time.time() - t0:.0f}s")
    finally:
        if cid:
            stop_server()
    summarize(run_dir)
    log("run complete")


def summarize(run_dir):
    out = {}
    for j in sorted(run_dir.glob("*/requests.jsonl")):
        rows = [json.loads(line) for line in j.read_text().splitlines() if line.strip()]
        ok = [r for r in rows if r.get("status") == 200]
        prefill = [r["response"]["timings"]["prompt_per_second"] for r in ok
                   if isinstance(r.get("response"), dict) and (r["response"].get("timings") or {}).get("prompt_per_second")]
        decode = [r["response"]["timings"]["predicted_per_second"] for r in ok
                  if isinstance(r.get("response"), dict) and (r["response"].get("timings") or {}).get("predicted_per_second")]
        ctok = [r["response"]["usage"]["completion_tokens"] for r in ok
                if isinstance(r.get("response"), dict) and (r["response"].get("usage") or {}).get("completion_tokens")]
        dep = [r["response"].get("strata_dep_select") for r in ok if isinstance(r.get("response"), dict)]
        rec_meta = [r["response"].get("dep_recovery") for r in ok
                    if isinstance(r.get("response"), dict) and r["response"].get("dep_recovery")]
        out[j.parent.name] = {
            "requests": len(rows), "ok": len(ok),
            "wall_s": round(sum(r.get("wall_s", 0) for r in rows), 1),
            "mean_wall_s": round(sum(r.get("wall_s", 0) for r in rows) / max(len(rows), 1), 1),
            "prefill_tok_s_median": round(sorted(prefill)[len(prefill) // 2], 1) if prefill else None,
            "decode_tok_s_median": round(sorted(decode)[len(decode) // 2], 1) if decode else None,
            "completion_tokens_median": sorted(ctok)[len(ctok) // 2] if ctok else None,
            "completion_tokens_max": max(ctok) if ctok else None,
            "capped_at_cap": sum(1 for c in ctok if c >= 4096),
            "tool_calls": sum(len(r.get("tool_calls") or []) for r in ok),
            "empty_tool_calls": sum(1 for r in ok if not r.get("tool_calls")),
            "dep_select_reasons": sorted({d.get("reason") for d in dep if d}),
            "dep_select_first": next((d for d in dep if d), None),
            "dep_recovery_receipts": len(rec_meta),
            "dep_recovery_missing_receipts": len(ok) - len(rec_meta),
            "dep_recovery_triggered": sum(1 for m in rec_meta if m.get("triggered")),
            "dep_recovery_outcomes": sorted({m.get("outcome") for m in rec_meta if m.get("triggered")}),
            "finish_reasons": sorted({r.get("finish_reason") for r in ok}),
            "errors": [r.get("response_text", "")[:200] for r in rows if r.get("status") != 200][:3],
        }
    (run_dir / "summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def cmd_score(a):
    import copy
    run_dir = RESULTS_DIR / a.name
    os.environ["BFCL_PROJECT_ROOT"] = str(run_dir)
    from bfcl_eval.constants.eval_config import PROMPT_PATH, POSSIBLE_ANSWER_PATH
    from bfcl_eval.eval_checker.eval_runner import is_empty_execute_response
    from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker import multi_turn_checker
    from bfcl_eval.model_handler.api_inference.openai_completion import OpenAICompletionsHandler

    os.environ.setdefault("OPENAI_API_KEY", "EMPTY")
    handler = OpenAICompletionsHandler(TARGET, 0.001)
    handler.is_fc_model = True
    prompts = {c: [json.loads(x) for x in (PROMPT_PATH / f"BFCL_v3_{c}.json").read_text().splitlines() if x.strip()]
               for c in CATEGORIES}
    answers = {c: [json.loads(x) for x in (POSSIBLE_ANSWER_PATH / f"BFCL_v3_{c}.json").read_text().splitlines() if x.strip()]
               for c in CATEGORIES}
    report = {}
    sample_dirs = sorted(p for p in run_dir.iterdir() if (p / "result").is_dir())
    if getattr(a, "reverse", False):
        sample_dirs = list(reversed(sample_dirs))
    for sample_dir in sample_dirs:
        per_cat, results = {}, []
        for cat in CATEGORIES:
            rf = sample_dir / "result" / TARGET / f"BFCL_v3_{cat}_result.json"
            if not rf.exists():
                continue
            lines = [ln for ln in rf.read_text().splitlines() if ln.strip()]
            entries = [json.loads(ln) for ln in lines]
            by_id = {p["id"]: p for p in prompts[cat]}
            gt = {x["id"]: x["ground_truth"] for x in answers[cat]}
            good = 0
            for e in entries:
                test_entry = by_id[e["id"]]
                turns = []
                for turn in e["result"]:
                    dec = []
                    for item in turn:
                        try:
                            d = handler.decode_execute(item)
                            if is_empty_execute_response(d):
                                continue
                            dec.append(d)
                        except Exception:
                            continue
                    turns.append(dec)
                if len(turns) != len(gt[e["id"]]):
                    check = {"valid": False, "error_type": "multi_turn:force_terminated",
                             "error": f"{len(turns)} of {len(gt[e['id']])} turns"}
                else:
                    # Isolate BFCL's module-global tool-instance cache per scored trajectory (shared across its turns).
                    iso_name = f"{TARGET}__{sample_dir.name}__{cat}__{e['id']}"
                    check = multi_turn_checker(turns, copy.deepcopy(gt[e["id"]]), copy.deepcopy(test_entry),
                                               cat, iso_name)
                if os.environ.get("BFCL_DEBUG"):
                    print("DBG", e["id"], json.dumps(turns)[:300], check.get("valid"), str(check.get("error"))[:150])
                good += bool(check["valid"])
                results.append({"id": e["id"], "valid": bool(check["valid"]),
                                "error_type": check.get("error_type"),
                                "error": str(check.get("error_message") or check.get("error"))[:300],
                                "turns": len(turns)})
            per_cat[cat] = {"correct": good, "total": len(entries)}
        report[sample_dir.name] = {"per_category": per_cat, "results": results}
        (sample_dir / "score.json").write_text(json.dumps(report[sample_dir.name], indent=1))
    print(json.dumps({k: {"per_category": v["per_category"],
                          "failed": [r["id"] for r in v["results"] if not r["valid"]]}
                      for k, v in report.items()}, indent=1))


def cmd_slice(a):
    rng = random.Random(a.seed)
    out = {}
    for cat in CATEGORIES:
        data = [json.loads(x) for x in
                (PACKAGE_PROMPT(cat)).read_text().splitlines() if x.strip()]
        ids = sorted(rng.sample([d["id"] for d in data], a.per))
        out[cat] = ids
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    log(f"wrote {sum(len(v) for v in out.values())} ids to {a.out}")


def PACKAGE_PROMPT(cat):
    from bfcl_eval.constants.eval_config import PROMPT_PATH
    return PROMPT_PATH / f"BFCL_v3_{cat}.json"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--arm", choices=["local", "remote"], required=True)
    r.add_argument("--name", required=True)
    r.add_argument("--ids", default=str(TASKS_DIR / "smoke4.json"))
    r.add_argument("--samples", default="unsloth")
    r.add_argument("--port", type=int, default=8199)
    r.add_argument("--pack", default=PACK)
    r.add_argument("--gguf", default=MODEL_GGUF)
    r.add_argument("--plan", default=START_PLAN)
    r.add_argument("--expert-cache", type=int, default=6000)
    r.add_argument("--profile", default=PROFILE)
    s = sub.add_parser("score")
    s.add_argument("--name", required=True)
    s.add_argument("--reverse", action="store_true")
    sl = sub.add_parser("slice")
    sl.add_argument("--per", type=int, default=25)
    sl.add_argument("--seed", type=int, default=18)
    sl.add_argument("--out", default=str(TASKS_DIR / "slice25.json"))
    args = ap.parse_args()
    if args.cmd == "run":
        os.environ["BFCL_PROJECT_ROOT"] = str(RESULTS_DIR / args.name)
        cmd_run(args)
    elif args.cmd == "score":
        cmd_score(args)
    else:
        os.environ.setdefault("BFCL_PROJECT_ROOT", str(RESULTS_DIR))
        cmd_slice(args)
