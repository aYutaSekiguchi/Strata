#!/usr/bin/env python3
"""Build the public multilingual suite (Global-MMLU Lite subset + MGSM subset), seeded and hashed.

Outputs (experiments/public_bench/tasks/):
  gmmlu_lite_sub.jsonl  8 languages x 100 items; the SAME 100 sample_ids in every language (50 CS + 50 CA)
  mgsm_sub.jsonl        11 languages x 60 items; the SAME 60 item indices in every language,
                        disjoint from the internal dev100 ids
  ml_suite_manifest.json  seeds, source revisions, ids, sha256 of each task file
Task rows use the pubbench schema (task_id, domain, language_tag, prompt, grader, expected) so that
pubbench/graders.grade_task grades them: Global-MMLU -> `mc5` (letters A-D), MGSM -> `num_exact`.
"""
import hashlib
import json
import os
from pathlib import Path
import random
import sys

import pandas as pd

HERE = Path(__file__).resolve().parents[1]
DEP_ROOT_VALUE = os.environ.get("DEP_EXPERIMENT_ROOT", "")
GM_DATA_VALUE = os.environ.get("GLOBAL_MMLU_PARQUET_DIR", "")
MGSM_DEV_VALUE = os.environ.get("MGSM_DEV_IDS_PATH", "")
DEP_V7 = Path(DEP_ROOT_VALUE) if DEP_ROOT_VALUE else None
GM_DATA = Path(GM_DATA_VALUE) if GM_DATA_VALUE else None
MGSM_DEV_IDS = Path(MGSM_DEV_VALUE) if MGSM_DEV_VALUE else None
OUT = Path(os.environ.get("DEP_TASKS_DIR", str(HERE / "tasks" / "multilingual")))
if DEP_V7 is not None:
    sys.path.insert(0, str(DEP_V7))
    import pubbench_local as PBL  # noqa: E402
else:
    PBL = None

SEED_GM, SEED_MG = 20261205, 20261206
GM_LANGS = ["en", "ja", "zh", "ko", "ar", "hi", "bn", "sw"]
GM_PER_LANG, MG_PER_LANG = 100, 60


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_gmmlu():
    if GM_DATA is None:
        raise SystemExit("set GLOBAL_MMLU_PARQUET_DIR to the extracted dataset directory")
    frames = {l: pd.read_parquet(GM_DATA / l / "test-00000-of-00001.parquet").set_index("sample_id")
              for l in GM_LANGS}
    base = frames["en"]
    for l, f in frames.items():
        if set(f.index) != set(base.index) or len(f) != 400:
            raise SystemExit(f"{l}: sample_ids differ from en")
        if (f.cultural_sensitivity_label != base.cultural_sensitivity_label).any():
            raise SystemExit(f"{l}: cultural labels differ from en")
    # Some zh/ko rows carry a different question under the same sample_id (dataset inconsistency, found
    # 2026-12-05: zh 7, ko 5 of 400). Any id whose answer letter differs between languages is excluded.
    bad = set()
    for l, f in frames.items():
        bad |= set(f.index[f.answer != base.answer])
    rng = random.Random(SEED_GM)
    ids = []
    for label in ("CS", "CA"):
        pool = sorted(i for i in base.index[base.cultural_sensitivity_label == label] if i not in bad)
        ids += rng.sample(pool, GM_PER_LANG // 2)
    rows = []
    for l in GM_LANGS:
        for sid in ids:
            r = frames[l].loc[sid]
            prompt = (f"{r.question}\nA. {r.option_a}\nB. {r.option_b}\nC. {r.option_c}\nD. {r.option_d}\n"
                      "Answer with a single letter A-D.")
            rows.append(dict(task_id=f"gmmlu_{l}_{sid.replace('/', '_')}", src_task_id=sid, domain="gmmlu_lite",
                             language_tag=l, cultural=str(base.loc[sid].cultural_sensitivity_label), prompt=prompt,
                             prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(), grader="mc5",
                             expected={"letter": str(r.answer)}))
    return rows, ids, sorted(bad)


def build_mgsm():
    if PBL is None or DEP_V7 is None or MGSM_DEV_IDS is None:
        raise SystemExit("set DEP_EXPERIMENT_ROOT and MGSM_DEV_IDS_PATH to source rows and the development-item exclusion manifest")
    rows = PBL.pub_frozen_tasks("mgsm")
    tier = json.loads(MGSM_DEV_IDS.read_text(encoding="utf-8"))
    dev = set(tier["ids"]["mgsm"])
    by_lang = {}
    for r in rows:
        by_lang.setdefault(r["language_tag"], {})[int(r["task_id"].rsplit("_", 1)[1])] = r
    langs = sorted(by_lang)
    idx_all = sorted(set.intersection(*[set(v) for v in by_lang.values()]))
    # exclude an item index if ANY language's copy was in dev100 (same underlying problem)
    used = {int(t.rsplit("_", 1)[1]) for t in dev}
    pool = [i for i in idx_all if i not in used]
    picks = sorted(random.Random(SEED_MG).sample(pool, MG_PER_LANG))
    out = [by_lang[l][i] for l in langs for i in picks]
    return out, langs, picks, len(pool)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    gm, gm_ids, gm_bad = build_gmmlu()
    mg, mg_langs, mg_idx, pool = build_mgsm()
    for name, rows in (("gmmlu_lite_sub.jsonl", gm), ("mgsm_sub.jsonl", mg)):
        (OUT / name).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    manifest = dict(
        seeds=dict(gmmlu=SEED_GM, mgsm=SEED_MG),
        sources=dict(gmmlu="CohereLabs/Global-MMLU-Lite (apache-2.0), test split",
                     mgsm="pubbench/tasks/mgsm.jsonl (google-research-datasets/MGSM-Rev2, CC BY-SA 4.0)"),
        gmmlu=dict(languages=GM_LANGS, per_language=GM_PER_LANG, sample_ids=gm_ids, n=len(gm), excluded_inconsistent_ids=gm_bad),
        mgsm=dict(languages=mg_langs, per_language=MG_PER_LANG, item_indices=mg_idx, pool_after_dev100_exclusion=pool,
                  n=len(mg)),
        sha256={n: sha(OUT / n) for n in ("gmmlu_lite_sub.jsonl", "mgsm_sub.jsonl")})
    (OUT / "ml_suite_manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({k: manifest[k] for k in ("sha256",)}, indent=1), "gmmlu", len(gm), "mgsm", len(mg), "pool", pool)


if __name__ == "__main__":
    main()
