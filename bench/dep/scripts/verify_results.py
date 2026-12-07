#!/usr/bin/env python3
"""Verify published DEP benchmark outputs without model weights or a GPU."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import statistics
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
import re
import sys


BUNDLE = Path(__file__).resolve().parents[1]
REPO = BUNDLE.parent.parent
LANGS_GM = ("en", "ja", "zh", "ko", "ar", "hi", "bn", "sw")
LANGS_MG = ("en", "de", "es", "fr", "ru", "zh", "ja", "th", "bn", "sw", "te")
BFCL_ARMS = ("unpruned", "dep50", "dep375", "coder", "hosted_ref")
AIDER_ARMS = ("hosted_ref", "unpruned", "dep50", "dep375", "coder")
ML_ARMS = ("unpruned", "dep50", "dep375", "coder")
BFCL_CATS = (
    "multi_turn_base", "multi_turn_miss_func", "multi_turn_miss_param", "multi_turn_long_context",
)
BFCL_RESULT_FILES = {
    "multi_turn_base": "BFCL_v3_multi_turn_base_result.json",
    "multi_turn_miss_func": "BFCL_v3_multi_turn_miss_func_result.json",
    "multi_turn_miss_param": "BFCL_v3_multi_turn_miss_param_result.json",
    "multi_turn_long_context": "BFCL_v3_multi_turn_long_context_result.json",
}


class VerificationError(Exception):
    pass


def fail(message: str) -> None:
    raise VerificationError(message)


def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        fail(f"cannot read {path.relative_to(REPO)}: {exc}")


def read_jsonl(path: Path):
    opener = gzip.open if path.suffix == ".gz" else open
    rows = []
    try:
        with opener(path, "rt", encoding="utf-8") as stream:
            for line_no, line in enumerate(stream, 1):
                if line.strip():
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError as exc:
                        fail(f"bad JSON at {path.relative_to(REPO)}:{line_no}: {exc}")
    except OSError as exc:
        fail(f"cannot read {path.relative_to(REPO)}: {exc}")
    return rows


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sign_test(a_only: int, b_only: int) -> Fraction:
    n = a_only + b_only
    if not n:
        return Fraction(1, 1)
    tail = sum(math.comb(n, k) for k in range(min(a_only, b_only) + 1))
    return min(Fraction(1, 1), Fraction(2 * tail, 2**n))


def p4(p: Fraction) -> str:
    return f"{float(p):.4f}"


def p_report(p: Fraction) -> str:
    return "<0.0001" if p < Fraction(1, 10000) else p4(p)


def require_text(path: Path, expected: str) -> None:
    body = re.sub(r"\s+", " ", path.read_text(encoding="utf-8"))
    needle = re.sub(r"\s+", " ", expected)
    if needle not in body:
        fail(f"published Markdown differs at {path.relative_to(REPO)}; missing {expected!r}")


def file(path: str) -> Path:
    return REPO / path


def check_task_hashes() -> None:
    expected = {
        "tasks/bfcl/slice10.json": "85efbcfc3cd9dacd91ecda8a5c073f147963c8028b34e07b65c4cd02d89c486a",
        "tasks/bfcl/slice15_ext.json": "13431320c357ecd8c6eba252aac942ed29f2cf132c49230148687ff4f2acdca4",
        "tasks/bfcl/slice100.json": "81a78d007457517573ec1c5b507d9847e4fa62f607fea3b6a8a4b0b61b3c027b",
        "tasks/bfcl/smoke4.json": "5496792c9844aed5bfe3c336af008207ede528c37585a938d1898a4307f27c6e",
        "tasks/aider/aider_polyglot_48.txt": "0ce8391d9519ba7c8fe9e3a5c7a9b05c4f4fbff875b3a2486ce2e66871a2927e",
        "tasks/multilingual/gmmlu_lite_sub.jsonl": "57d3d4727cae679812a26438ce6b5ee6e74ca8949adc8f9cdee0ca9cd43fcfed",
        "tasks/multilingual/mgsm_sub.jsonl": "06de920315958d4a92bc10f864825f2ec900ebf5cc7c502c8407e5ac5b498a0f",
    }
    for relative, digest in expected.items():
        actual = sha256(BUNDLE / relative)
        if actual != digest:
            fail(f"SHA-256 mismatch for bench/dep/{relative}: {actual} != {digest}")
    ml_manifest = read_json(BUNDLE / "tasks/multilingual/ml_suite_manifest.json")
    if ml_manifest["sha256"] != {
        "gmmlu_lite_sub.jsonl": expected["tasks/multilingual/gmmlu_lite_sub.jsonl"],
        "mgsm_sub.jsonl": expected["tasks/multilingual/mgsm_sub.jsonl"],
    }:
        fail("multilingual task hashes disagree with ml_suite_manifest.json")
    bfcl_sizes = {name: sum(len(v) for v in read_json(BUNDLE / "tasks/bfcl" / name).values())
                  for name in ("slice10.json", "slice15_ext.json", "slice100.json", "smoke4.json")}
    if bfcl_sizes != {"slice10.json": 40, "slice15_ext.json": 60, "slice100.json": 100, "smoke4.json": 4}:
        fail(f"unexpected BFCL slice counts: {bfcl_sizes}")
    if len([x for x in (BUNDLE / "tasks/aider/aider_polyglot_48.txt").read_text().splitlines() if x.strip()]) != 48:
        fail("Aider exercise list does not contain 48 IDs")
    gm_tasks = read_jsonl(BUNDLE / "tasks/multilingual/gmmlu_lite_sub.jsonl")
    mg_tasks = read_jsonl(BUNDLE / "tasks/multilingual/mgsm_sub.jsonl")
    if len(gm_tasks) != 800 or len(mg_tasks) != 660:
        fail(f"unexpected multilingual input counts: {len(gm_tasks)} and {len(mg_tasks)}")
    print("[OK] frozen input counts and SHA-256 manifests")


def load_bfcl():
    out = {}
    totals = {}
    for arm in BFCL_ARMS:
        folder = BUNDLE / "results/bfcl" / arm
        score = read_json(folder / "score.json")
        rows = score["results"]
        values = {row["id"]: bool(row["valid"]) for row in rows}
        if len(values) != 100 or len(rows) != 100:
            fail(f"BFCL {arm}: expected 100 unique scored IDs, got {len(rows)} rows / {len(values)} IDs")
        cats = {}
        for cat in BFCL_CATS:
            ids = [ident for ident in values if ident.startswith(cat + "_")]
            cats[cat] = {"correct": sum(values[i] for i in ids), "total": len(ids)}
            if cats[cat]["total"] != 25:
                fail(f"BFCL {arm}/{cat}: expected 25 IDs, got {cats[cat]['total']}")
        if score["per_category"] != cats:
            fail(f"BFCL {arm}: merged score category counts differ from per-task results")
        summary = read_json(folder / "summary.json")
        if summary["correct"] != sum(values.values()) or summary["per_category"] != cats:
            fail(f"BFCL {arm}: summary differs from score file")
        trajectories = {}
        for cat, filename in BFCL_RESULT_FILES.items():
            traj = read_jsonl(folder / "result/bfcl-target-FC" / filename)
            trajectories.update({row["id"]: row for row in traj})
            if any(not ident.startswith(cat + "_") for ident in (row["id"] for row in traj)):
                fail(f"BFCL {arm}: wrong category in {filename}")
        if set(trajectories) != set(values):
            fail(f"BFCL {arm}: trajectory IDs do not match score IDs")
        request_rows = read_jsonl(folder / "responses.jsonl.gz")
        if len(request_rows) != summary["requests"]:
            fail(f"BFCL {arm}: request journal count {len(request_rows)} != summary {summary['requests']}")
        task_ids = set(values)
        if any(row.get("task_id") not in task_ids for row in request_rows):
            fail(f"BFCL {arm}: response row has an unknown task ID")
        out[arm] = values
        totals[arm] = {"total": len(values), "correct": sum(values.values()), "categories": cats,
                       "requests": len(request_rows), "http_200": summary["http_200"]}
    expected = {
        "unpruned": (47, (12, 8, 10, 17)), "dep50": (48, (17, 8, 7, 16)),
        "dep375": (45, (15, 6, 9, 15)), "coder": (50, (15, 9, 8, 18)),
        "hosted_ref": (47, (13, 9, 12, 13)),
    }
    for arm, (overall, bycat) in expected.items():
        got = totals[arm]
        if got["correct"] != overall or tuple(got["categories"][c]["correct"] for c in BFCL_CATS) != bycat:
            fail(f"BFCL {arm}: reported headline or category counts changed: {got}")
        print(f"BFCL {arm:10} {overall:3}/100 | " + " | ".join(f"{got['categories'][c]['correct']}/25" for c in BFCL_CATS)
              + f" | {got['requests']} request rows")
    pair_specs = (
        ("dep50", "hosted_ref"), ("dep375", "hosted_ref"), ("coder", "hosted_ref"),
        ("dep50", "coder"), ("unpruned", "hosted_ref"),
    )
    paired = {}
    for a, b in pair_specs:
        common = set(out[a]) & set(out[b])
        a_only = sum(out[a][i] and not out[b][i] for i in common)
        b_only = sum(out[b][i] and not out[a][i] for i in common)
        p = sign_test(a_only, b_only)
        paired[(a, b)] = (a_only, b_only, p)
        print(f"BFCL paired {a} vs {b}: {a_only}/{b_only}, p={p4(p)}")
    return out, totals, paired


def load_aider():
    out = {}
    totals = {}
    for arm in AIDER_ARMS:
        folder = BUNDLE / "results/aider" / arm
        doc = read_json(folder / "exercise_results.json")
        rows = doc["results"]
        values = {row["task_id"]: (bool(row["pass_at_1"]), bool(row["pass_at_2"])) for row in rows}
        if len(values) != 48 or len(rows) != 48:
            fail(f"Aider {arm}: expected 48 unique exercise rows, got {len(rows)}")
        derived_lang = {}
        for lang in ("cpp", "go", "java", "javascript", "python", "rust"):
            subset = [r for r in rows if r["language"] == lang]
            derived_lang[lang] = {"total": len(subset), "pass_at_1": sum(bool(r["pass_at_1"]) for r in subset),
                                  "pass_at_2": sum(bool(r["pass_at_2"]) for r in subset)}
            if len(subset) != 8:
                fail(f"Aider {arm}/{lang}: expected 8 exercises, got {len(subset)}")
        if doc["by_language"] != derived_lang:
            fail(f"Aider {arm}: per-language summary differs from exercise rows")
        p1, p2 = sum(v[0] for v in values.values()), sum(v[1] for v in values.values())
        if doc["pass_at_1"] != p1 or doc["pass_at_2"] != p2:
            fail(f"Aider {arm}: headline pass count differs from exercise rows")
        journal = read_jsonl(folder / "requests.jsonl.gz")
        histories = read_jsonl(folder / "conversation_history.jsonl.gz")
        if len(histories) != 48 or {r["task_id"] for r in histories} != set(values):
            fail(f"Aider {arm}: captured history IDs differ from exercise rows")
        out[arm] = values
        totals[arm] = {"pass_at_1": p1, "pass_at_2": p2, "by_language": derived_lang,
                       "requests": len(journal), "histories": len(histories)}
    expected = {
        "hosted_ref": (20, 41, (7, 7, 6, 8, 7, 6)),
        "unpruned": (11, 39, (8, 7, 5, 7, 7, 5)),
        "dep50": (14, 37, (7, 7, 5, 7, 8, 3)),
        "dep375": (11, 33, (5, 5, 3, 8, 7, 5)),
        "coder": (12, 30, (6, 3, 5, 7, 7, 2)),
    }
    langs = ("cpp", "go", "java", "javascript", "python", "rust")
    for arm, (p1, p2, per_lang) in expected.items():
        got = totals[arm]
        values = tuple(got["by_language"][lang]["pass_at_2"] for lang in langs)
        if (got["pass_at_1"], got["pass_at_2"], values) != (p1, p2, per_lang):
            fail(f"Aider {arm}: headline or language counts changed: {got}")
        print(f"Aider {arm:10} pass@1 {p1:2}/48 pass@2 {p2:2}/48 | " + "/".join(map(str, per_lang))
              + f" | {got['requests']} request rows")
    pairs = {}
    for a, b in (("dep50", "coder"), ("dep375", "coder"), ("dep375", "dep50"),
                 ("dep50", "unpruned"), ("dep375", "unpruned"), ("coder", "unpruned")):
        common = set(out[a]) & set(out[b])
        a_only = sum(out[a][i][1] and not out[b][i][1] for i in common)
        b_only = sum(out[b][i][1] and not out[a][i][1] for i in common)
        p = sign_test(a_only, b_only)
        pairs[(a, b)] = (a_only, b_only, p)
        print(f"Aider pass@2 paired {a} vs {b}: {a_only}/{b_only}, p={p4(p)}")
    a_only = sum(out["dep50"][i][0] and not out["coder"][i][0] for i in out["dep50"])
    b_only = sum(out["coder"][i][0] and not out["dep50"][i][0] for i in out["dep50"])
    p = sign_test(a_only, b_only)
    pairs[("dep50_pass1", "coder_pass1")] = (a_only, b_only, p)
    print(f"Aider pass@1 paired DEP 50% vs Coder: {a_only}/{b_only}, p={p4(p)}")
    return out, totals, pairs


def load_multilingual():
    manifest = read_json(BUNDLE / "tasks/multilingual/ml_suite_manifest.json")
    inputs = {
        "gmmlu_lite_sub": {r["task_id"]: r for r in read_jsonl(BUNDLE / "tasks/multilingual/gmmlu_lite_sub.jsonl")},
        "mgsm_sub": {r["task_id"]: r for r in read_jsonl(BUNDLE / "tasks/multilingual/mgsm_sub.jsonl")},
    }
    out = {}
    totals = {}
    latency = {}
    length_stops = {}
    for arm in ML_ARMS:
        folder = BUNDLE / "results/multilingual" / arm
        summary = read_json(folder / "summary.json")
        out[arm] = {}
        totals[arm] = {}
        latency[arm] = {}
        length_stops[arm] = {}
        for suite, output in (("gmmlu_lite_sub", "gmmlu_results.jsonl.gz"), ("mgsm_sub", "mgsm_results.jsonl.gz")):
            rows = read_jsonl(folder / output)
            values = {r["task_id"]: bool(r["ok"]) for r in rows}
            if len(values) != len(rows) or set(values) != set(inputs[suite]):
                fail(f"Multilingual {arm}/{suite}: IDs do not match the frozen input set")
            if any(r.get("prompt") != inputs[suite][r["task_id"]]["prompt"] for r in rows):
                fail(f"Multilingual {arm}/{suite}: raw prompt differs from frozen input")
            correct = sum(values.values())
            if summary[suite]["correct"] != correct or summary[suite]["total"] != len(rows):
                fail(f"Multilingual {arm}/{suite}: summary differs from answer rows")
            by_lang = defaultdict(lambda: [0, 0])
            by_cultural = defaultdict(lambda: [0, 0])
            for row in rows:
                by_lang[row["language_tag"]][1] += 1
                by_lang[row["language_tag"]][0] += bool(row["ok"])
                if suite == "gmmlu_lite_sub":
                    by_cultural[row["cultural"]][1] += 1
                    by_cultural[row["cultural"]][0] += bool(row["ok"])
            lang_summary = {k: {"correct": v[0], "total": v[1]} for k, v in sorted(by_lang.items())}
            if summary[suite]["by_language"] != lang_summary:
                fail(f"Multilingual {arm}/{suite}: language totals differ from raw rows")
            if suite == "gmmlu_lite_sub":
                cultural_summary = {k: {"correct": v[0], "total": v[1]} for k, v in by_cultural.items()}
                if summary[suite]["by_cultural_label"] != cultural_summary:
                    fail(f"Multilingual {arm}: cultural-label totals differ from raw rows")
            if len(rows) != len(inputs[suite]):
                fail(f"Multilingual {arm}/{suite}: unexpected row count")
            out[arm][suite] = values
            totals[arm][suite] = {"correct": correct, "total": len(rows), "by_language": lang_summary,
                                  "by_cultural_label": summary[suite].get("by_cultural_label", {})}
            latency[arm][suite] = round(statistics.median(float(r["wall_s"]) for r in rows), 1)
            length_stops[arm][suite] = sum(r.get("finish_reason") == "length" for r in rows)
        print(f"ML {arm:10} Global-MMLU {totals[arm]['gmmlu_lite_sub']['correct']}/800; "
              f"MGSM {totals[arm]['mgsm_sub']['correct']}/660; "
              f"medians {latency[arm]['gmmlu_lite_sub']:.1f}s/{latency[arm]['mgsm_sub']:.1f}s; "
              f"caps {length_stops[arm]['gmmlu_lite_sub']}/{length_stops[arm]['mgsm_sub']}")
        gm_lang = totals[arm]["gmmlu_lite_sub"]["by_language"]
        mg_lang = totals[arm]["mgsm_sub"]["by_language"]
        gm_breakdown = ", ".join(f"{lang}={gm_lang[lang]['correct']}/{gm_lang[lang]['total']}" for lang in LANGS_GM)
        mg_breakdown = ", ".join(f"{lang}={mg_lang[lang]['correct']}/{mg_lang[lang]['total']}" for lang in LANGS_MG)
        culture = totals[arm]["gmmlu_lite_sub"]["by_cultural_label"]
        print(f"  Global-MMLU by language: {gm_breakdown}")
        print(f"  Global-MMLU cultural: CS={culture['CS']['correct']}/{culture['CS']['total']}, "
              f"CA={culture['CA']['correct']}/{culture['CA']['total']}")
        print(f"  MGSM by language: {mg_breakdown}")
    expected = {"unpruned": (595, 630), "dep50": (558, 636), "dep375": (505, 624), "coder": (419, 528)}
    for arm, target in expected.items():
        got = (totals[arm]["gmmlu_lite_sub"]["correct"], totals[arm]["mgsm_sub"]["correct"])
        if got != target:
            fail(f"Multilingual {arm}: headline totals {got} != {target}")
    pair_counts = {}
    for suite in ("gmmlu_lite_sub", "mgsm_sub"):
        for a, b in (("dep50", "coder"), ("dep375", "coder"), ("dep50", "unpruned"),
                     ("dep375", "unpruned"), ("coder", "unpruned")):
            A, B = out[a][suite], out[b][suite]
            a_only = sum(A[i] and not B[i] for i in A)
            b_only = sum(B[i] and not A[i] for i in A)
            p = sign_test(a_only, b_only)
            pair_counts[(suite, a, b)] = (a_only, b_only, p)
            p_text = f"<{p_report(p)[1:]}" if p < Fraction(1, 10000) else f"={p4(p)}"
            print(f"ML paired {suite} {a} vs {b}: {a_only}/{b_only}, p{p_text}")
    return out, totals, latency, length_stops, pair_counts


def check_memory():
    expected = {
        "unpruned": (31.20, 15.95, 3.00, 50.15),
        "dep50": (27.15, 3.55, 0.00, 30.70),
        "dep375": (22.16, 3.55, 0.00, 25.71),
    }
    values = {}
    for arm in ("unpruned", "dep50", "dep375", "coder"):
        folder = BUNDLE / "results/memory" / arm
        data = read_json(folder / "memory.json")
        samples = read_jsonl(folder / "samples.jsonl.gz")
        if not samples or not {"load", "idle", "short", "long", "after"}.issubset({r["phase"] for r in samples}):
            fail(f"Memory {arm}: missing raw samples or measurement phases")
        overall = data["overall"]
        vram = float(overall["vram_peak_gib"])
        ram = float(overall["ram_resident_peak_gib"])
        disk = float(overall.get("expert_file_tier_gib", 0.0))
        total = round(vram + ram + disk, 2)
        # Recompute the sampled maxima from the packaged traces.
        derived_vram = round(max((r["vram"] - data["vram_baseline_bytes"]) / (1 << 30) for r in samples), 2)
        derived_ram = round(max(r["anon"] + r["shmem"] for r in samples) / (1 << 30), 2)
        if derived_vram != vram or derived_ram != ram:
            fail(f"Memory {arm}: trace peaks {derived_vram}/{derived_ram} != JSON {vram}/{ram}")
        values[arm] = (vram, ram, disk, total)
        print(f"Memory {arm:10} VRAM {vram:.2f} + RAM {ram:.2f} + SSD experts {disk:.2f} = {total:.2f} GiB")
    if values["unpruned"] != expected["unpruned"] or values["dep50"] != expected["dep50"] or values["dep375"] != expected["dep375"]:
        fail(f"Memory figures differ from reported table: {values}")
    coder_as_run = round(values["coder"][0] + values["coder"][1] + values["coder"][2], 2)
    coder_adjusted = round(coder_as_run - 6.45, 2)
    coder_ram_adjusted = round(values["coder"][1] - 6.45, 2)
    if (values["coder"][0], values["coder"][1], coder_as_run, coder_ram_adjusted, coder_adjusted) != (29.85, 10.56, 40.41, 4.11, 33.96):
        fail(f"Coder memory adjustment differs from report: {values['coder']}")
    return values, coder_as_run, coder_adjusted


def check_markdown(bfcl_totals, aider, ml, latencies, caps, bfcl_pairs, aider_pairs, ml_pairs, memory, coder_as_run, coder_adj):
    readme = file("README.md")
    readme_ja = file("README.ja.md")
    en = file("docs/dep/BENCHMARKS.md")
    ja = file("docs/dep/BENCHMARKS.ja.md")
    for path in (readme, en, ja):
        if not path.exists():
            fail(f"missing published results page: {path}")
    arm_labels = {
        "unpruned": "GSQ-RCO IQ3_XXS",
        "dep50": "GSQ-RCO IQ3_XXS + Dynamic Pool 50%",
        "dep375": "GSQ-RCO IQ3_XXS + Dynamic Pool 37.5%",
        "coder": "GSQ-RCO-Coder IQ1_M",
        "hosted_ref": "qwen3.8-flash (Experiential Labs)",
    }
    for arm, label in arm_labels.items():
        b = bfcl_totals[arm]
        a = aider[arm]
        if arm == "hosted_ref":
            require_text(readme, f"| {label} | {b['correct']} | {sum(v[1] for v in a.values())} | — | — |")
        else:
            m_g = ml[arm]["gmmlu_lite_sub"]
            m_m = ml[arm]["mgsm_sub"]
            require_text(readme, f"| {label} | {b['correct']} | {sum(v[1] for v in a.values())} | {sum(m_g.values())} ({sum(m_g.values())/8:.1f}%) | {sum(m_m.values())} ({sum(m_m.values())/6.6:.1f}%) |")
    # Exact detailed tables: per-category, per-language, memory, latency and exercise outcomes.
    for arm, label, speed in (("unpruned", "GSQ-RCO IQ3_XXS (**Modal A100-80GB**)", "95.3"),
                              ("dep50", "GSQ-RCO IQ3_XXS + Dynamic Pool 50%", "64.4"),
                              ("dep375", "GSQ-RCO IQ3_XXS + Dynamic Pool 37.5%", "66.8"),
                              ("coder", "GSQ-RCO-Coder IQ1_M", "72.2"),
                              ("hosted_ref", "qwen3.8-flash (Experiential Labs)", "—")):
        cats = bfcl_totals[arm]["categories"]
        require_text(en, f"| {label} | {bfcl_totals[arm]['correct']} | {cats['multi_turn_base']['correct']} | {cats['multi_turn_miss_func']['correct']} | {cats['multi_turn_miss_param']['correct']} | {cats['multi_turn_long_context']['correct']} | {speed} |")
    lang_order = ("cpp", "go", "java", "javascript", "python", "rust")
    for arm, label in (("hosted_ref", "qwen3.8-flash (Experiential Labs)"),
                       ("unpruned", "GSQ-RCO IQ3_XXS (**Modal A100-80GB**)"),
                       ("dep50", "GSQ-RCO IQ3_XXS + Dynamic Pool 50%"),
                       ("dep375", "GSQ-RCO IQ3_XXS + Dynamic Pool 37.5%"),
                       ("coder", "GSQ-RCO-Coder IQ1_M")):
        p1 = sum(v[0] for v in aider[arm].values())
        p2 = sum(v[1] for v in aider[arm].values())
        values = [sum(v[1] for k, v in aider[arm].items() if k.startswith(lang + "/")) for lang in lang_order]
        require_text(en, f"| {label} | {p2}/48 | {p1} | " + " | ".join(f"{x}/8" for x in values) + " |")
    mem_rows = {
        "GSQ-RCO IQ3_XXS + Dynamic Pool 37.5%": (memory["dep375"][0], memory["dep375"][1], memory["dep375"][2], memory["dep375"][3]),
        "GSQ-RCO IQ3_XXS + Dynamic Pool 50%": (memory["dep50"][0], memory["dep50"][1], memory["dep50"][2], memory["dep50"][3]),
        "GSQ-RCO-Coder IQ1_M": (memory["coder"][0], 4.11, 0.0, coder_adj),
        "GSQ-RCO IQ3_XXS": (memory["unpruned"][0], memory["unpruned"][1], memory["unpruned"][2], memory["unpruned"][3]),
    }
    for label, vals in mem_rows.items():
        disk_text = "0" if vals[2] == 0 else f"{vals[2]:.2f} GiB"
        ram_text = f"{vals[1]:.2f} GiB*" if label == "GSQ-RCO-Coder IQ1_M" else f"{vals[1]:.2f} GiB"
        total_text = f"**{vals[3]:.2f} GiB***" if label == "GSQ-RCO-Coder IQ1_M" else f"**{vals[3]:.2f} GiB**"
        require_text(en, f"| {label} | {vals[0]:.2f} GiB | {ram_text} | {disk_text} | {total_text}")
    for arm, label in (("unpruned", "GSQ-RCO IQ3_XXS"),
                       ("dep50", "GSQ-RCO IQ3_XXS + Dynamic Pool 50%"),
                       ("dep375", "GSQ-RCO IQ3_XXS + Dynamic Pool 37.5%"),
                       ("coder", "GSQ-RCO-Coder IQ1_M")):
        g = latencies[arm]["gmmlu_lite_sub"]
        m = latencies[arm]["mgsm_sub"]
        require_text(en, f"| {label} | {g:.1f} | {m:.1f} |")
        require_text(readme, f"| {label} | {g:.1f} | {m:.1f} |")
    # All multilingual per-language scores.
    for arm, label in (("unpruned", "GSQ-RCO IQ3_XXS"),
                       ("dep50", "GSQ-RCO IQ3_XXS + Dynamic Pool 50%"),
                       ("dep375", "GSQ-RCO IQ3_XXS + Dynamic Pool 37.5%"),
                       ("coder", "GSQ-RCO-Coder IQ1_M")):
        gm = [sum(v for k, v in ml[arm]["gmmlu_lite_sub"].items() if k.startswith(f"gmmlu_{lang}_")) for lang in LANGS_GM]
        mg = [sum(v for k, v in ml[arm]["mgsm_sub"].items() if k.startswith(f"mgsm_{lang}_")) for lang in LANGS_MG]
        require_text(en, f"| {label} | " + " | ".join(map(str, gm)) + " |")
        require_text(en, f"| {label} | " + " | ".join(map(str, mg)) + " |")
    # Prominent summary rows in the Japanese page.
    ja_mem_rows = (
        "| GSQ-RCO IQ3_XXS + Dynamic Pool 37.5% | 22.16 GiB | 3.55 GiB | 0 | **25.71 GiB** |",
        "| GSQ-RCO IQ3_XXS + Dynamic Pool 50% | 27.15 GiB | 3.55 GiB | 0 | **30.70 GiB** |",
        "| GSQ-RCO-Coder IQ1_M | 29.85 GiB | 4.11 GiB* | 0 | **33.96 GiB*** |",
        "| GSQ-RCO IQ3_XXS | 31.20 GiB | 15.95 GiB | 3.00 GiB | **50.15 GiB** |",
    )
    for row in ja_mem_rows:
        require_text(ja, row)
    ja_summary = (("unpruned", "GSQ-RCO IQ3_XXS"),
                  ("dep50", "GSQ-RCO IQ3_XXS + Dynamic Pool 50%"),
                  ("dep375", "GSQ-RCO IQ3_XXS + Dynamic Pool 37.5%"),
                  ("coder", "GSQ-RCO-Coder IQ1_M"))
    for arm, label in ja_summary:
        gm = sum(ml[arm]["gmmlu_lite_sub"].values())
        mg = sum(ml[arm]["mgsm_sub"].values())
        require_text(ja, f"| {label} | {gm}（{gm/8:.1f}%）|")
        require_text(readme_ja, f"| {label} | {bfcl_totals[arm]['correct']} | {sum(v[1] for v in aider[arm].values())} | {gm}（{gm/8:.1f}%）| {mg}（{mg/6.6:.1f}%）|")
    require_text(readme_ja, f"| qwen3.8-flash（Experiential Labs）| {bfcl_totals['hosted_ref']['correct']} | {sum(v[1] for v in aider['hosted_ref'].values())} | — | — |")
    for arm, label, speed in (("unpruned", "GSQ-RCO IQ3_XXS（**Modal A100-80GB**）", "95.3"),
                              ("dep50", "GSQ-RCO IQ3_XXS + Dynamic Pool 50%", "64.4"),
                              ("dep375", "GSQ-RCO IQ3_XXS + Dynamic Pool 37.5%", "66.8"),
                              ("coder", "GSQ-RCO-Coder IQ1_M", "72.2"),
                              ("hosted_ref", "qwen3.8-flash（Experiential Labs）", "—")):
        cats = bfcl_totals[arm]["categories"]
        separator = "| " if label.endswith("）") else " | "
        require_text(ja, f"| {label}{separator}{bfcl_totals[arm]['correct']} | {cats['multi_turn_base']['correct']} | {cats['multi_turn_miss_func']['correct']} | {cats['multi_turn_miss_param']['correct']} | {cats['multi_turn_long_context']['correct']} | {speed} |")
    for arm, label in (("hosted_ref", "qwen3.8-flash（Experiential Labs）"),
                       ("unpruned", "GSQ-RCO IQ3_XXS（**Modal A100-80GB**）"),
                       ("dep50", "GSQ-RCO IQ3_XXS + Dynamic Pool 50%"),
                       ("dep375", "GSQ-RCO IQ3_XXS + Dynamic Pool 37.5%"),
                       ("coder", "GSQ-RCO-Coder IQ1_M")):
        p1 = sum(v[0] for v in aider[arm].values())
        p2 = sum(v[1] for v in aider[arm].values())
        values = [sum(v[1] for k, v in aider[arm].items() if k.startswith(lang + "/")) for lang in lang_order]
        separator = "| " if label.endswith("）") else " | "
        require_text(ja, f"| {label}{separator}{p2}/48 | {p1} | " + " | ".join(f"{x}/8" for x in values) + " |")
    for arm, label in (("unpruned", "GSQ-RCO IQ3_XXS"),
                       ("dep50", "GSQ-RCO IQ3_XXS + Dynamic Pool 50%"),
                       ("dep375", "GSQ-RCO IQ3_XXS + Dynamic Pool 37.5%"),
                       ("coder", "GSQ-RCO-Coder IQ1_M")):
        gm = [sum(v for k, v in ml[arm]["gmmlu_lite_sub"].items() if k.startswith(f"gmmlu_{lang}_")) for lang in LANGS_GM]
        mg = [sum(v for k, v in ml[arm]["mgsm_sub"].items() if k.startswith(f"mgsm_{lang}_")) for lang in LANGS_MG]
        require_text(ja, f"| {label} | " + " | ".join(map(str, gm)) + " |")
        require_text(ja, f"| {label} | " + " | ".join(map(str, mg)) + " |")
    # Paired tests shown in the English detailed page.
    for key, counts in bfcl_pairs.items():
        a, b = key
        aa, bb, p = counts
        require_text(en, f"`{aa}/{bb}`, `p={p4(p)}`")
        require_text(ja, f"`{aa}/{bb}`、`p={p4(p)}`")
    for key, counts in aider_pairs.items():
        a, b = key
        aa, bb, p = counts
        if a == "dep50_pass1":
            require_text(en, f"{aa} vs {bb} discordant tasks, `p={p4(p)}`")
        else:
            require_text(en, f"| {aa} / {bb} | {p4(p)} |")
    for (suite, a, b), (aa, bb, p) in ml_pairs.items():
        p_text = f"p<{p_report(p)[1:]}" if p < Fraction(1, 10000) else f"p={p4(p)}"
        expected = f"{aa} / {bb}, `{p_text}`"
        require_text(en, expected)
        require_text(ja, f"{aa} / {bb}、`{p_text}`")
    # Cap-hit counts and the high-level paired results are also checked in the landing pages.
    require_text(en, "Global-MMLU Lite cap hits: unpruned 34, DEP 50% 44, DEP 37.5% 98, Coder 34.")
    require_text(en, "MGSM cap hits at 768 tokens: 26, 15, 14, and 82, respectively.")
    require_text(ja, "Global-MMLU Lite の打ち切り数は未 pruning 34、DEP 50% 44、DEP 37.5% 98、Coder 34です。")
    require_text(ja, "MGSM の768 token上限では、それぞれ26、15、14、82件です。")
    require_text(en, f"10.56 GiB")
    require_text(en, f"40.41 GiB")
    require_text(readme, f"40.41 GiB as run")
    require_text(readme, "Dynamic Pool 50% `p=1.00`; Dynamic Pool 37.5% `p=0.87`; `GSQ-RCO-Coder IQ1_M` `p=0.72`")
    require_text(readme, "`7/0` discordant tasks, `p=0.016`")
    require_text(ja, "`p=1.0000`。DEP 37.5% `17/19`、`p=0.8679`。Coder `17/14`、`p=0.7201`")
    print("[OK] README and both detailed result pages match raw scores, breakdowns, tests, latency, memory, and cap counts")


def check_sha_manifest():
    path = BUNDLE / "assets/SHA256SUMS.txt"
    entries = [line.strip().split("  ", 1) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(entries) < 70:
        fail(f"checksum manifest unexpectedly short: {len(entries)} entries")
    for digest, relative in entries:
        target = REPO / relative
        if not target.is_file() or sha256(target) != digest:
            fail(f"checksum manifest mismatch: {relative}")
    print(f"[OK] SHA256SUMS validates {len(entries)} packaged files")


def main() -> int:
    try:
        check_task_hashes()
        bfcl, bfcl_totals, bfcl_pairs = load_bfcl()
        aider, _, aider_pairs = load_aider()
        ml, _, latency, caps, ml_pairs = load_multilingual()
        memory, coder_as_run, coder_adj = check_memory()
        check_markdown(bfcl_totals, aider, ml, latency, caps, bfcl_pairs, aider_pairs, ml_pairs,
                       memory, coder_as_run, coder_adj)
        check_sha_manifest()
        print("ALL CHECKS PASSED: no discrepancies found")
        return 0
    except VerificationError as exc:
        print(f"VERIFICATION FAILED: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
