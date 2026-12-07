import io
import json
import os
import time
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from serve import dep_recovery as r
from serve.frontend import THINK_END, OutputParser
from serve.server import (BASE_KEY, Detokenizer, EngineDied, HOLD_KEY, OutputParser, REASONING_WRAP_UP,
                          RECOVERY_PARSER_KEY, RECOVERY_STOP_IDS_KEY, RecoveryStream, StrataEngine,
                          apply_dynamic_pool_config, dep_probe_ids, dep_recover_request, openai_chunks,
                          openai_collect, thinking_budget)


class FakeTok:
    """A tokenizer stub whose ids decode to text: the parser the hold uses reads text, not ids."""
    def __init__(self, table):
        self.table = table

    def decode(self, ids):
        return "".join(self.table.get(i, "tok") for i in ids)

    def encode(self, text, parse_special=False, plain=()):
        return [900 + ord(c) for c in text]


def plan(core=26):
    return dict(n_layer=48, n_expert=512, n_expert_used=10, model="model.gguf",
                layers=[dict(il=l, pool_size=32, core_experts=list(range(core)),
                             allowed_experts=list(range(32))) for l in range(48)])


def rows(start, onset):
    stop = start + onset + r.VOTE_WINDOW
    records = [r.HEADER.pack(b"DEPR", 1, 48, 512, start, stop)]
    for l in range(48):
        for p in range(start, stop):
            raw = [float(-e) for e in range(512)]
            if p - start < onset:
                raw[31] = 100
                raw[510] = 99
            else:
                raw[509] = 100
                raw[511] = 99
            records.append(r.ROW.pack(l, p, *raw))
    return b"".join(records)


class Detector(unittest.TestCase):
    def test_period_and_onset(self):
        tach = r.PeriodicTail()
        seen = []
        for tok in [98, 99] + [1, 2] * 17:
            seen.append(tok)
            match = tach.update(seen)
            if match:
                break
        self.assertEqual((len(seen), match), (36, (2, 2)))
        detector = r.PeriodicTail()
        self.assertTrue(all(detector.update(list(range(i))) is None for i in range(1, 200)))

    def test_retained_depth_and_signed_baseline(self):
        trace = rows(17, 2)
        target, nominees, victims = r.replacement(plan(), io.BytesIO(trace), 17, 2)
        self.assertEqual(nominees, [[32, 33, 34, 35, 509, 511]] * 48)
        self.assertEqual(victims, [[26, 27, 28, 29, 30, 31]] * 48)
        self.assertNotEqual(r.fingerprint(plan()), r.fingerprint(target))
        for bad in (trace[:-1], trace + b"x", trace[:r.HEADER.size] + trace[r.HEADER.size + r.ROW.size:]):
            with self.assertRaises(ValueError):
                r.replacement(plan(), io.BytesIO(bad), 17, 2)


class RetryPolicy(unittest.TestCase):
    def test_retry_seed_is_deterministic_distinct_and_nonzero(self):
        self.assertEqual(r.retry_seed(7, 1), ((7 ^ 0x9E3779B9) + 1) & 0xFFFFFFFF)
        self.assertNotEqual(r.retry_seed(7, 1), 7)
        self.assertNotEqual(r.retry_seed(7, 1), r.retry_seed(7, 2))
        self.assertNotEqual(r.retry_seed(0, 0), 0)

    def test_locked_swap_in_is_never_swapped_out_again(self):
        trace = rows(17, 2)
        _, _, victims = r.replacement(plan(), io.BytesIO(trace), 17, 2)
        locked = {il: set(victims[il]) for il in range(48)}
        _, _, again = r.replacement(plan(), io.BytesIO(trace), 17, 2, locked=locked)
        self.assertTrue(all(not set(again[il]) & locked[il] for il in range(48)))


class SerialWorkflow(unittest.TestCase):
    def test_switch_retry_restore_and_untriggered_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "A.json").write_text(json.dumps(plan()))
            e = StrataEngine.__new__(StrataEngine)
            e.info = dict(dep_recovery=1, dep_select=1, dep_plan_default="A", dep_plan_ids="A")
            e.spawn = (None, ["--frozen-plan-dir", str(root)], root)
            e.batch = 0
            calls = []
            planned = [70, 71] + [777] * 33 + [778]
            bad_leg = None
            loops = [0]    # the next retries that repeat themselves (a fresh loop each time)

            def raw(ids, count, sampling, cancel, *args, private_keys=""):
                calls.append((ids[:], count, private_keys, sampling))
                if "recovery_trace=" in private_keys:
                    kv = dict(s.split("=") for s in private_keys.split())
                    Path(kv["recovery_trace"]).write_bytes(rows(2, 2))
                    out = [1]
                elif private_keys == " recovery_retry=1":
                    if bad_leg == "retry":
                        raise ValueError("injected retry failure")
                    looping = loops[0] > 0
                    loops[0] -= 1 if looping else 0
                    out = ([*(retry_head or []), *([700] * count)] if looping else [700 + i for i in range(count)])[:count]
                else:
                    out = planned[:count]
                done = 0
                try:
                    for t in out:
                        done += 1
                        yield t
                finally:
                    reused = 1 if not private_keys or (bad_leg == "replay" and "recovery_trace=" in private_keys) else 0
                    e._parse_done(f"DONE {done} {len(ids)} 42 10 length 0 0 {reused} 0 0 0 0 0 "
                                  f"{len(ids) - reused} 0 prefix_invalidation=none")
            e._generate = raw
            controls = []
            def control(command, expected, h):
                controls.append((command.split()[0], expected, h))
                return 0.5
            e._recovery_control = control
            req = {r.FIELD: True, "temperature": 0}
            cancel = threading.Event()
            with patch.dict("os.environ", {}, clear=True):
                baseline = list(e.generate([1, 2], 2, {"temperature": 0}, cancel))
                prefix = e.last["prefix_reuse"]
                calls.clear()
                self.assertEqual(list(e.generate([1, 2], 2, req, cancel)), [70, 71])
                self.assertEqual(baseline, [70, 71])
                self.assertEqual(e.last["prefix_reuse"], prefix)
                self.assertEqual((e.last["reused"], e.last["prompt_read"]), (1, 1))
                self.assertFalse(e.last["dep_recovery"]["triggered"])
                self.assertEqual(len(calls), 1)
                self.assertNotIn("strata_checkpoint", calls[0][3])
                self.assertEqual(controls, [])
                calls.clear()
                out = list(e.generate([1, 2], 36, req, cancel))
            self.assertEqual(out, [70, 71] + [700 + i for i in range(34)])
            self.assertEqual([c[0] for c in controls], ["DEP_RECOVERY_APPLY", "DEP_RECOVERY_RESTORE"])
            self.assertEqual(e.last["dep_recovery"]["attempts"][0]["fire_at"], 35)
            self.assertEqual(e.last["dep_recovery"]["retries_used"], 1)
            self.assertEqual(e.last["dep_recovery"]["attempts"][0]["fire_at"]
                             - e.last["dep_recovery"]["attempts"][0]["t0"], 33)
            self.assertEqual(calls[2][0], [1, 2, 70, 71])
            self.assertEqual(calls[2][3]["repetition_penalty"], 1.05)
            self.assertTrue(calls[2][3][r.FIELD])
            self.assertEqual(e.last["decode_ms"], 30)
            self.assertEqual((e.last["reused"], e.last["prompt_read"]), (1, 1))
            report = e.last["dep_recovery"]
            self.assertEqual([report[key]["reused"] for key in ("initial", "replay", "retry")], [1, 0, 0])
            self.assertEqual([call[3].get("strata_checkpoint") for call in calls], [None, False, False])
            self.assertEqual(e.last["prefix_reuse"], dict(reused_tokens=1, newly_prefilled_tokens=1,
                                                          invalidated=True, invalidation_reason="recovery",
                                                          start_invalidation_reason=None))
            controls.clear()
            bad_leg = "replay"
            with patch.dict("os.environ", {}, clear=True), self.assertRaisesRegex(EngineDied, "cold DEP router replay"):
                list(e.generate([1, 2], 36, req, cancel))
            self.assertEqual(controls, [])
            bad_leg = "retry"
            with patch.dict("os.environ", {}, clear=True), self.assertRaisesRegex(ValueError, "injected retry failure"):
                list(e.generate([1, 2], 36, req, cancel))
            self.assertEqual([c[0] for c in controls], ["DEP_RECOVERY_APPLY", "DEP_RECOVERY_RESTORE"])

    def test_chat_serialization(self):
        from serve.server import openai_collect
        meta = {"triggered": True}
        tiers = {"plan_hash": "b", "gpu_hits": 3, "ram_blobs": 1}
        prefix = {"reused_tokens": 0, "newly_prefilled_tokens": 10, "invalidated": True,
                  "invalidation_reason": "recovery"}
        chunk = dict(id="x", created=1, model="m", usage={}, choices=[dict(delta={}, finish_reason="length")],
                     dep_recovery=meta, strata_tiers=tiers, strata_prefix_reuse=prefix)
        self.assertEqual(openai_collect([chunk])["dep_recovery"], meta)
        self.assertEqual(openai_collect([chunk])["strata_tiers"], tiers)
        self.assertEqual(openai_collect([chunk])["strata_prefix_reuse"], prefix)

    def test_prefix_receipts_are_request_local(self):
        e = StrataEngine.__new__(StrataEngine)
        for why in ("plan_switch", "recovery"):
            e._parse_done(f"DONE 5 12 4 6 length 3 4 0 0 0 0 0 0 12 0 prefix_invalidation={why}")
            self.assertEqual(e.last["prefix_reuse"], dict(reused_tokens=0, newly_prefilled_tokens=12,
                                                          invalidated=True, invalidation_reason=why))
        e._parse_done("DONE 5 19 4 6 length 3 4 12 0 0 0 0 0 7 0 prefix_invalidation=none")
        self.assertEqual(e.last["prefix_reuse"], dict(reused_tokens=12, newly_prefilled_tokens=7,
                                                      invalidated=False, invalidation_reason=None))
        e._parse_done("DONE 5 3 4 6 length 3 4 0")
        self.assertNotIn("prefix_reuse", e.last)

    def test_tiers_attach_to_the_completed_decode(self):
        e = StrataEngine.__new__(StrataEngine)
        e.info = {"tier_mode": "gpu-ram", "tier_gpu_bytes": 128, "tier_gpu_allocated_bytes": 256,
                  "tier_ram_bytes": 64, "tier_file_only_bytes": 1024, "mtp_expert_vram_bytes": 32,
                  "mtp_expert_ram_bytes": 0}
        e._parse_done("DONE 5 3 4 6 length 3 4 0")
        e._attach_expert_tiers({"gpu_hits": 1}, {"plan_hash": "b", "switch_ms": 2.0})
        tier = e.last["expert_tiers"]
        self.assertEqual(tier["resident_bytes"]["ram"], 64)
        self.assertEqual((tier["plan_hash"], tier["switch_ms"]), ("b", 2.0))


class RetryChain(unittest.TestCase):
    """Repeated retries (locked swaps, retry_idx seeds) and thinking ON (the hold follows the reasoning emitted)."""

    def engine(self, tmp, loops, fires=True, select=None, close=None, retry_head=None):
        root = Path(tmp)
        (root / "A.json").write_text(json.dumps(plan(14)))   # 18 swap candidates: three retries of SWAPS
        e = StrataEngine.__new__(StrataEngine)
        e.info = dict(dep_recovery=1, dep_plan_default="A", dep_plan_ids="A")
        e.spawn = (None, ["--frozen-plan-dir", str(root), "--dep-recover-max", "3"], root)
        e.batch = 0
        e.tok = FakeTok({close: THINK_END} if close else {})   # the parser is the Service's, not the engine's
        calls, controls, left = [], [], [loops]

        def raw(ids, count, sampling, cancel, *args, private_keys=""):
            calls.append((ids[:], count, private_keys, dict(sampling)))
            if "recovery_trace=" in private_keys:
                kv = dict(s.split("=") for s in private_keys.split())
                Path(kv["recovery_trace"]).write_bytes(rows(2, 2))
                out = [1]
            elif private_keys == " recovery_retry=1":
                looping = left[0] > 0
                left[0] -= 1 if looping else 0
                out = ([*(retry_head or []), *([700] * count)] if looping else [700 + i for i in range(count)])[:count]
            elif len(ids) > 2:                 # the answer pass of an exhausted wrap-up: a plain answer
                out = [600 + i for i in range(min(count, 20))]
            elif fires:
                out = [70, 71] + [777] * 33 + [778]
                out = out[:count]
            else:
                out = [800 + i for i in range(count)]     # varied tokens: no loop of its own
            done = 0
            try:
                for t in out:
                    done += 1
                    yield t
            finally:
                reused = 1 if not private_keys else 0
                e._parse_done(f"DONE {done} {len(ids)} 42 10 length 0 0 {reused} 0 0 0 0 0 "
                              f"{len(ids) - reused} 0 prefix_invalidation=none")
                if select is not None:
                    e.last["strata_dep_select"] = {"plan_hash": select}
        e._generate = raw
        e._recovery_control = lambda command, expected, h: (controls.append(command.split()[0]), 0.5)[1]
        return e, calls, controls

    def test_repeated_retries_lock_swapped_slots_and_reseed(self):
        with tempfile.TemporaryDirectory() as tmp:
            e, calls, controls = self.engine(tmp, loops=1)   # the first retry repeats itself too
            req = {r.FIELD: True, "temperature": 0.7, "seed": 5}
            out = list(e.generate([1, 2], 36, req, threading.Event()))
            self.assertEqual(controls, ["DEP_RECOVERY_APPLY", "DEP_RECOVERY_APPLY", "DEP_RECOVERY_RESTORE"])
            attempts = e.last["dep_recovery"]["attempts"]
            self.assertEqual([a["attempt"] for a in attempts], [1, 2])
            self.assertEqual(e.last["dep_recovery"]["retries_used"], 2)
            for layer in range(48):   # what round 1 swapped in is never swapped out again
                self.assertFalse(set(attempts[1]["victims"][layer]) & set(attempts[0]["nominees"][layer]))
            retries = [c for c in calls if c[2] == " recovery_retry=1"]
            self.assertEqual([c[3]["seed"] for c in retries], [r.retry_seed(5, 1), r.retry_seed(5, 2)])
            self.assertEqual({c[3]["temperature"] for c in retries}, {0.7})
            self.assertEqual(len(out), 36)   # the kept prefix plus the last retry's tokens fill max_new

    def test_exhausted_retries_close_the_thinking_and_answer(self):
        with tempfile.TemporaryDirectory() as tmp:
            e, calls, controls = self.engine(tmp, loops=3)      # every retry loops: the budget runs out
            req = {r.FIELD: True, "temperature": 0.7, "seed": 5, HOLD_KEY: (40, 151)}

            def ranked(base, stream, start, onset, locked=None):   # the trace's shape is onset dependent: fix the swap
                target = json.loads(json.dumps(base))
                return target, [[32 + i for i in range(6)]] * 48, [[26 + i for i in range(6)]] * 48

            with patch.object(r, "replacement", ranked):
                out = list(e.generate([1, 2], 400, req, threading.Event()))
            meta = e.last["dep_recovery"]
            self.assertEqual((meta["outcome"], meta["wrapped"]), ("exhausted", True))
            self.assertEqual(controls.count("DEP_RECOVERY_APPLY"), 3)
            wrap = [c for c in calls if c[3].get("seed") == r.retry_seed(5, 4)][-1]
            self.assertEqual(wrap[2], "")                        # a plain pass: the plan is restored, no retry key
            self.assertNotIn(r.FIELD, wrap[3])                   # and it may not recover again
            self.assertNotIn(HOLD_KEY, wrap[3])                  # the thinking is closed: no hold to stop at
            self.assertEqual((wrap[3]["repetition_penalty"], wrap[3]["penalty_last_n"]), (1.05, 64))
            extra = e.tok.encode(REASONING_WRAP_UP, parse_special=True)
            self.assertEqual(meta["wrap_at"], 0)                 # nothing of the loop was kept
            self.assertEqual(wrap[0], [1, 2] + extra)            # the request's prompt, the kept reply, the closing text
            self.assertEqual(out, extra + [600 + i for i in range(20)])   # closing text, then the answer, once

    def test_a_swapping_request_on_a_foreign_plan_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            e, calls, controls = self.engine(tmp, loops=1, close=151, select="0" * 64)   # the receipt names another plan
            e.effective_plan = plan(20)
            e.info["dep_select"] = 1
            e.effective_plan_path = str(Path(tmp) / "A.json")
            req = {r.FIELD: True, "temperature": 0.7, "seed": 5, HOLD_KEY: (40, 151)}

            def ranked(base, stream, start, onset, locked=None):
                return json.loads(json.dumps(base)), [[32 + i for i in range(6)]] * 48, [[26 + i for i in range(6)]] * 48

            with patch.object(r, "replacement", ranked):
                with self.assertRaisesRegex(ValueError, "not the plan the engine serves"):
                    list(e.generate([1, 2], 200, req, threading.Event()))
            self.assertEqual(controls.count("DEP_RECOVERY_APPLY"), 0)   # nothing was swapped

    def test_a_repetitive_kept_reply_does_not_fire_the_answer_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            e, calls, controls = self.engine(tmp, loops=3, retry_head=[777] * 40)   # the kept reply repeats itself
            req = {r.FIELD: True, "temperature": 0.7, "seed": 5, HOLD_KEY: (40, 151)}

            def ranked(base, stream, start, onset, locked=None):
                return json.loads(json.dumps(base)), [[32 + i for i in range(6)]] * 48, [[26 + i for i in range(6)]] * 48

            with patch.object(r, "replacement", ranked):
                out = list(e.generate([1, 2], 400, req, threading.Event()))
            self.assertTrue(e.last["dep_recovery"]["wrapped"])
            self.assertEqual(out[-20:], [600 + i for i in range(20)])   # the whole answer pass ran: no false fire

    def test_the_wrap_up_keeps_the_reply_before_the_loop(self):
        with tempfile.TemporaryDirectory() as tmp:
            e, calls, controls = self.engine(tmp, loops=3, retry_head=[5])   # the loop starts one token into the reply
            req = {r.FIELD: True, "temperature": 0.7, "seed": 5, HOLD_KEY: (40, 151)}

            def ranked(base, stream, start, onset, locked=None):
                return json.loads(json.dumps(base)), [[32 + i for i in range(6)]] * 48, [[26 + i for i in range(6)]] * 48

            with patch.object(r, "replacement", ranked):
                list(e.generate([1, 2], 400, req, threading.Event()))
            meta = e.last["dep_recovery"]
            wrap = [c for c in calls if c[3].get("seed") == r.retry_seed(5, 4)][-1]
            self.assertEqual(meta["wrap_at"], 1)                                   # the token before the loop
            self.assertEqual(wrap[0], [1, 2, 5] + e.tok.encode(REASONING_WRAP_UP, parse_special=True))

    def test_a_leg_without_a_thinking_budget_is_never_wrapped(self):
        with tempfile.TemporaryDirectory() as tmp:
            e, calls, controls = self.engine(tmp, loops=3)
            req = {r.FIELD: True, "temperature": 0.7, "seed": 5}    # no hold: this leg is not thinking

            def ranked(base, stream, start, onset, locked=None):
                return json.loads(json.dumps(base)), [[32 + i for i in range(6)]] * 48, [[26 + i for i in range(6)]] * 48

            with patch.object(r, "replacement", ranked):
                flag = list(e.generate([1, 2], 400, req, threading.Event()))
            self.assertEqual(e.last["dep_recovery"]["outcome"], "exhausted")
            self.assertFalse(e.last["dep_recovery"]["wrapped"])
            self.assertFalse([c for c in calls if c[3].get("seed") == r.retry_seed(5, 4)])   # no closing answer

    def test_a_retry_votes_at_the_onset_but_keeps_less_of_the_reply(self):
        with tempfile.TemporaryDirectory() as tmp:
            e, calls, controls = self.engine(tmp, loops=1)
            req = {r.FIELD: True, "temperature": 0.7, "seed": 5}

            def ranked(base, stream, start, onset, locked=None):
                return json.loads(json.dumps(base)), [[32 + i for i in range(6)]] * 48, [[26 + i for i in range(6)]] * 48

            with patch.object(r, "replacement", ranked):
                list(e.generate([1, 2], 200, req, threading.Event()))
            first, second = e.last["dep_recovery"]["attempts"][:2]
            self.assertEqual(first["t0"], first["rewind_at"])                  # the first attempt keeps the onset
            self.assertEqual(second["rewind_at"], max(0, second["t0"] - 2 * r.REWIND_STEP))
            self.assertEqual(second["period"], first["period"])                # the vote window never moves back

    def test_thinking_hold_shrinks_by_reasoning_emitted(self):
        with tempfile.TemporaryDirectory() as tmp:
            e, calls, _ = self.engine(tmp, loops=0)
            req = {r.FIELD: True, "temperature": 0.7, "seed": 5, HOLD_KEY: (40, 151)}   # 40 reasoning tokens left, </think>=151
            list(e.generate([1, 2], 36, req, threading.Event()))
            retry = [c for c in calls if c[2] == " recovery_retry=1"][0]
            self.assertEqual(retry[3][HOLD_KEY], (38, 151))   # onset 2: 40 - 2
            self.assertEqual(retry[3]["repetition_penalty"], 1.05)   # one mild penalty for every sampler
            self.assertEqual(retry[3]["penalty_last_n"], 64)
            self.assertEqual(retry[3]["seed"], r.retry_seed(5, 1))
            self.assertEqual(retry[1], 34)
            self.assertNotIn(" recovery_replay", [c[2] for c in calls])
            calls.clear()
            e2, calls2, _ = self.engine(tmp, loops=0, close=71)
            req2 = {r.FIELD: True, "temperature": 0.7, "seed": 5, HOLD_KEY: (40, 71)}   # the close tag (71) is already in the kept prefix
            list(e2.generate([1, 2], 36, req2, threading.Event()))
            retry2 = [c for c in calls2 if c[2] == " recovery_retry=1"][0]
            self.assertNotIn(HOLD_KEY, retry2[3])


    def test_candidates_exhausted_guard(self):
        plan = {"layers": [{"il": il, "allowed_experts": list(range(8)), "core_experts": [0, 1]} for il in range(r.LAYERS)]}
        self.assertFalse(r.exhausted(plan, {}))
        self.assertTrue(r.exhausted(plan, {0: {2}}))     # layer 0 keeps only expert 3 unprotected: fewer than SWAPS

    def test_hold_left_follows_the_parser(self):
        e = StrataEngine.__new__(StrataEngine)
        e.tok = FakeTok({151: THINK_END})
        self.assertFalse(hasattr(e, "parser_cls"))   # the parser comes from the Service, never from the engine
        self.assertEqual(e._hold_left((40, 151), [5] * 2, OutputParser, e.tok), 38)
        self.assertIsNone(e._hold_left((40, 151), [5, 151], OutputParser, e.tok))   # the close tag ends the thinking: nothing is held
        self.assertEqual(e._hold_left((2, 151), [5, 5, 5], OutputParser, e.tok), -1)  # the budget is spent: the caller treats it as the wrap

    def test_a_later_pass_keeps_the_earlier_recovery_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger = r.Ledger()
            req = {r.FIELD: True, "temperature": 0.7, "seed": 5, r.LEDGER: ledger}
            e, _, _ = self.engine(tmp, loops=1)
            list(e.generate([1, 2], 36, req, threading.Event()))
            first = e.last["dep_recovery"]
            self.assertEqual([a["attempt"] for a in first["attempts"]], [1, 2])
            e2, _, _ = self.engine(tmp, loops=0, fires=False)    # the answer after the wrap: no loop of its own
            list(e2.generate([1, 2], 36, req, threading.Event()))
            meta = e2.last["dep_recovery"]
            self.assertTrue(meta["triggered"])                  # the request did recover: the last pass cannot say no
            self.assertEqual([a["attempt"] for a in meta["attempts"]], [1, 2])
            self.assertEqual((meta["outcome"], meta["retries_used"]), ("regenerated", 2))

    def test_selected_plan_is_fresh_checked_and_survives_a_second_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            chosen = plan(20)
            path, other = Path(tmp) / "selected.json", Path(tmp) / "stale.json"
            for target in (path, other):
                target.write_text(json.dumps(chosen))
            os.utime(path, (time.time() + 60, time.time() + 60))   # the engine writes it during the pass
            e, _, _ = self.engine(tmp, loops=0, fires=False, select=r.fingerprint(chosen))
            e.info["dep_select"] = 1
            e.effective_plan_path = str(path)
            req = {r.FIELD: True, "temperature": 0.7, "seed": 5}
            list(e.generate([1, 2], 36, req, threading.Event()))
            self.assertTrue(path.exists())           # a second pass (the answer after the wrap) reads it again
            self.assertEqual(e.last["dep_recovery"]["base_hash"], r.fingerprint(chosen))
            list(e.generate([1, 2], 36, req, threading.Event()))   # the wrap-up pass: no FileNotFoundError
            e2, _, _ = self.engine(tmp, loops=0, fires=False, select="0" * 64)   # a file older than the request is stale
            e2.info["dep_select"] = 1
            e2.effective_plan_path = str(other)
            os.utime(other, (0, 0))
            list(e2.generate([1, 2], 36, {r.FIELD: True, "temperature": 0.7, "seed": 5}, threading.Event()))
            self.assertEqual(e2.last["dep_recovery"]["outcome"], "no_trigger")   # an untriggered request never fails
            # the wrap-up pass makes no selection of its own (no file to read): the holder of the request carries
            # the plan the first pass read, and the engine's receipt names that same plan
            e3, _, _ = self.engine(tmp, loops=0, fires=False, select=r.fingerprint(chosen))
            e3.info["dep_select"] = 1
            e3.effective_plan_path = str(other)
            shared = {r.FIELD: True, "temperature": 0.7, "seed": 5, BASE_KEY: {"plan": chosen}}
            list(e3.generate([1, 2], 36, shared, threading.Event()))
            self.assertEqual(e3.last["dep_recovery"]["base_hash"], r.fingerprint(chosen))

    def test_a_kept_selection_recovers_from_the_plan_the_engine_serves(self):
        with tempfile.TemporaryDirectory() as tmp:
            chosen = plan(20)
            path = Path(tmp) / "selected.json"
            path.write_text(json.dumps(chosen))
            os.utime(path, (time.time() + 60, time.time() + 60))
            e, calls, controls = self.engine(tmp, loops=1, select=r.fingerprint(chosen))
            e.info["dep_select"] = 1
            e.effective_plan_path = str(path)
            req = {r.FIELD: True, "temperature": 0.7, "seed": 5}
            list(e.generate([1, 2], 200, req, threading.Event()))
            self.assertEqual(e.last["dep_recovery"]["base_hash"], r.fingerprint(chosen))
            os.utime(path, (0, 0))     # the next request keeps what the engine serves: no selection of its own
            list(e.generate([1, 2], 200, req, threading.Event()))
            self.assertEqual(e.last["dep_recovery"]["base_hash"], r.fingerprint(chosen))   # not the startup plan(14)

    def test_an_empty_holder_is_the_requests_own_and_carries_the_plan_to_the_answer_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            chosen = plan(20)
            path = Path(tmp) / "selected.json"
            path.write_text(json.dumps(chosen))
            os.utime(path, (time.time() + 60, time.time() + 60))
            e, _, _ = self.engine(tmp, loops=0, fires=False, select=r.fingerprint(chosen))
            e.info["dep_select"] = 1
            e.effective_plan_path = str(path)
            shared = {r.FIELD: True, "temperature": 0.7, "seed": 5, BASE_KEY: {}}
            list(e.generate([1, 2], 36, shared, threading.Event()))
            self.assertEqual(shared[BASE_KEY]["plan"], chosen)   # an empty holder is the request's, not a fresh one
            path.unlink()                                        # the answer pass has no file to read
            list(e.generate([1, 2], 36, shared, threading.Event()))
            self.assertEqual(e.last["dep_recovery"]["base_hash"], r.fingerprint(chosen))


class CleanCut(unittest.TestCase):
    """The wrap-up sentence joins the kept reply: a cut inside a tag or a character would break both."""

    class Tok:
        def __init__(self, texts):
            self.texts = texts

        def decode(self, ids):
            return "".join(self.texts[i % len(self.texts)] for i in ids)

    def test_a_cut_inside_a_tag_moves_back(self):
        self.assertEqual(r.clean_cut(CleanCut.Tok(["hello ", "</thi"]), [0, 1], 2), 1)
        self.assertEqual(r.clean_cut(CleanCut.Tok(["hello ", "hi</think>"]), [0, 1], 2), 2)   # a closed tag is fine

    def test_a_cut_inside_a_character_moves_back(self):
        self.assertEqual(r.clean_cut(CleanCut.Tok(["ok", "\ufffd"]), [0, 1], 2), 1)

    def test_no_clean_boundary_means_no_wrap(self):
        self.assertIsNone(r.clean_cut(CleanCut.Tok(["</thi"]), [0, 0, 0], 3, limit=2))


class WrapContent(unittest.TestCase):
    """What the client sees: the closing text must reach the parser, or every answer token counts as reasoning and the
    HTTP content stays empty."""

    class Tok(FakeTok):
        def __init__(self):
            table = {900 + ord(c): c for c in REASONING_WRAP_UP}
            table.update({600 + i: "answer " for i in range(20)})
            super().__init__(table)

    def test_the_wrapped_answer_reaches_the_content(self):
        with tempfile.TemporaryDirectory() as tmp:
            e, calls, controls = RetryChain().engine(tmp, loops=3)      # every retry loops: the budget runs out
            e.tok = WrapContent.Tok()
            req = {r.FIELD: True, "temperature": 0.7, "seed": 5, HOLD_KEY: (40, 151)}

            def ranked(base, stream, start, onset, locked=None):
                return json.loads(json.dumps(base)), [[32 + i for i in range(6)]] * 48, [[26 + i for i in range(6)]] * 48

            with patch.object(r, "replacement", ranked):
                out = list(e.generate([1, 2], 400, req, threading.Event()))
            parser, detok, content = OutputParser(thinking=True), Detokenizer(e.tok), ""
            for token in out:
                for ev in parser.feed(detok.push(token)):
                    if ev.kind == "content":
                        content += ev.text or ""
            self.assertNotEqual(parser.state, "reasoning")     # the closing text was in the stream
            self.assertEqual(content.strip(), "answer " * 19 + "answer")


class NearRepeat(unittest.TestCase):
    """The near-repeat detector: a loop that wobbles by one word per cycle fires; ordinary varied text does not."""
    @staticmethod
    def feed(seq, tail):
        out, grown = None, []
        for t in seq:
            grown.append(t)
            fire = tail.update(grown)
            if fire and out is None:
                out = (fire, len(grown))
        return out

    def test_wobbling_loop_fires_after_onset(self):
        import random
        rng = random.Random(7)
        normal = [rng.randrange(60) for _ in range(300)]
        phrase = [rng.randrange(60) for _ in range(12)]
        loop = []
        for cycle in range(60):
            cyc = list(phrase)
            cyc[rng.randrange(2)] = 60 + rng.randrange(2)   # one or two tokens wobble each cycle: no exact period
            loop += cyc
        fired = self.feed(normal + loop, r.LoopTail())
        self.assertIsNotNone(fired)
        (period, onset), at = fired
        self.assertLess(onset, len(normal) + len(loop))
        self.assertGreaterEqual(onset, len(normal) - r.NGRAM_W)

    def test_varied_text_never_fires(self):
        import random
        rng = random.Random(11)
        self.assertIsNone(self.feed([rng.randrange(60) for _ in range(4000)], r.LoopTail()))

    def test_retry_penalty_is_mild_for_every_sampler(self):
        self.assertEqual((r.REPEAT, r.REPEAT_LAST_N), (1.05, 64))   # a long retry must not starve the model of its own words


class AnswerRoom(unittest.TestCase):
    """The reserve leaves the thinking its room on a long reply, and the answer its floor on a short one."""

    def test_reserve_is_capped_on_a_long_reply(self):
        from serve.server import answer_reserve
        self.assertEqual([answer_reserve(n) for n in (8192, 65536, 131072)], [2048, 8192, 8192])
        self.assertEqual([answer_reserve(n) for n in (1024, 4096)], [512, 1024])


class Room:
    def __init__(self, requested=None, answer_room=True):
        self.requested, self.answer_room = requested, answer_room

    def reasoning_budget(self, sampling):
        return self.requested


class ThinkingBudget(unittest.TestCase):
    """answer_room only decides the automatic budget; a budget of the request's own is clamped either way (#984)."""

    def test_answer_room_off_turns_only_the_automatic_budget_off(self):
        self.assertIsNone(thinking_budget(Room(answer_room=False), True, 65536, {}))
        self.assertEqual(thinking_budget(Room(), True, 65536, {}), 65536 - 8192)

    def test_an_explicit_budget_is_clamped_even_with_answer_room_off(self):
        self.assertEqual(thinking_budget(Room(60000, answer_room=False), True, 65536, {}), 65536 - 8192)
        self.assertEqual(thinking_budget(Room(1000, answer_room=False), True, 65536, {}), 1000)
        self.assertEqual(thinking_budget(Room(1000), True, 0, {}), 1000)

    def test_no_thinking_means_no_budget(self):
        self.assertIsNone(thinking_budget(Room(1000), False, 65536, {}))


class DeeperRewind(unittest.TestCase):
    """A retry resumes earlier each attempt, so the stretch that fed the loop leaves the context."""

    def test_each_attempt_rewinds_twice_as_far(self):
        ids = list(range(9000))
        self.assertEqual([r.rewind(ids, 3000, k) for k in (1, 2, 3, 4)], [3000, 1976, 952, 0])
        self.assertEqual(r.rewind(ids, 100, 3), 0)      # never before the prompt


class CharTok:
    """A character tokenizer: the water-filling test measures composition, not BPE."""

    def encode(self, text, parse_special=False, plain=()):
        return [ord(c) for c in text]

    def decode(self, ids):
        return "".join(chr(i) for i in ids)


class FakeService:
    """What the probe needs from a Service: the tokenizer and the template render of a message list."""

    def __init__(self):
        self.tok = CharTok()

    def render(self, messages):
        return self.tok.encode("".join(f"<|{m['role']}|>{m['content']}<|end|>" for m in messages))

    def probe(self, messages, window):
        return dep_probe_ids(self.tok, self.render, messages, window)


class ProbeWaterFilling(unittest.TestCase):
    """The DEP probe keeps the short message that carries the task, next to the long tool logs it sits between."""

    def test_short_message_survives_between_two_long_tool_results(self):
        svc = FakeService()
        head, tail = "A" * 20000, "B" * 20000
        ask = "Fix the failing test in the graph module, keep the diff small."
        messages = [{"role": "tool", "content": head}, {"role": "user", "content": ask},
                    {"role": "tool", "content": tail}]
        ids = svc.probe(messages, 4096)
        self.assertLessEqual(len(ids), 4096)
        text = svc.tok.decode(ids)
        self.assertIn(ask, text)                       # the ask, intact
        self.assertNotIn(head, text)                   # each log keeps its head and its tail, not all of it
        self.assertIn(head[:64], text)
        self.assertIn(tail[-64:], text)

    @unittest.skipUnless(
        os.environ.get("STRATA_DEP_PHASE17C_JOURNAL")
        and Path(os.environ["STRATA_DEP_PHASE17C_JOURNAL"]).is_file(),
        "set STRATA_DEP_PHASE17C_JOURNAL to run the local phase17c48 journal regression test",
    )
    def test_aider_try_two_keeps_the_task_statement(self):
        rows = [json.loads(line) for line in Path(
            os.environ["STRATA_DEP_PHASE17C_JOURNAL"]
        ).read_text().splitlines()]
        svc = FakeService()
        for row in (73, 80):                           # the two exhausted Try-2 requests of the run
            messages = rows[row - 1]["messages"]
            ids = svc.probe(messages, 4096)
            self.assertLessEqual(len(ids), 4096)
            text = svc.tok.decode(ids)
            first = messages[1]["content"][-200:].strip()   # the task statement aider opens with
            self.assertTrue(first[:80] in text, f"row {row}: the task statement left the probe")
            self.assertIn(messages[-1]["content"][:80], text)   # and the failure feedback is still there

    def test_a_prompt_that_already_fits_keeps_the_tail_slice(self):
        svc = FakeService()
        self.assertIsNone(svc.probe([{"role": "user", "content": "hi"}], 4096))
        self.assertIsNone(svc.probe([], 4096))
        image = [{"role": "user", "content": [{"type": "text", "text": "look"}]}]
        self.assertIsNone(svc.probe(image, 4096))   # a part list: the tail slice stands



class JitterDetection(unittest.TestCase):
    """Stage-3 reasoning-only jittering-loop detection, onset localization, parser gating, and tools recovery."""

    @staticmethod
    def _jitter_ids(n=280, seed=42):
        # 5-token random jitter (evades PeriodicTail and 8-gram unique ratio < 0.27, but tiny u1/u2)
        import random
        rng = random.Random(seed)
        return [rng.choice([101, 102, 103, 104, 105]) for _ in range(n)]

    def test_jitter_fires_in_reasoning_and_localizes_onset(self):
        prefix = list(range(1000, 1120))  # 120 unique normal tokens before collapse
        seq = prefix + self._jitter_ids(260)
        tail = r.LoopTail()
        buf, hit = [], None
        for t in seq:
            buf.append(t)
            hit = tail.update(buf, reasoning=True)
            if hit:
                break
        self.assertIsNotNone(hit)
        self.assertEqual(tail.last_kind, "jitter")
        period, onset = hit
        self.assertEqual(period, 0)
        # onset must land strictly inside the collapse (>= 120, zero prefix tokens in [t0, t0+16))
        self.assertGreaterEqual(onset, 120)
        self.assertLessEqual(onset, 136)
        self.assertLess(onset + r.VOTE_WINDOW, len(buf))
        self.assertTrue(all(t in {101, 102, 103, 104, 105} for t in buf[onset:onset + r.VOTE_WINDOW]))

    def test_jitter_disabled_outside_reasoning(self):
        # Same jitter sequence in user-facing answer text (reasoning=False) must not fire Stage 3
        seq = self._jitter_ids(320)
        tail = r.LoopTail()
        buf = []
        for t in seq:
            buf.append(t)
            hit = tail.update(buf, reasoning=False)
            self.assertIsNone(hit)

    def test_split_quoted_think_end_and_rcall_exclusion(self):
        # Verify OutputParser + Detokenizer gating:
        # 1) quoted `</think>` stays in reasoning -> jitter fires
        # 2) split `</thi` + `nk>` leaves reasoning -> jitter does not fire
        # 3) <tool_call> (rcall) inside reasoning pauses Stage 3
        table = {
            101: "Need? ", 102: "Could? ", 103: "Hmm? ", 104: "But? ", 105: "Wait? ",
            200: "`</think>` ", 201: "</thi", 202: "nk>\n",
            210: "\n<tool_call>\n", 211: "<function=cd><parameter=folder>doc</parameter></function>", 212: "\n</tool_call>\n",
        }
        tok = FakeTok(table)
        jitter = self._jitter_ids(300, seed=7)

        # Case 1: quoted `</think>` stays in reasoning
        p, d, tail, buf, hit = OutputParser(thinking=True), Detokenizer(tok), r.LoopTail(), [], None
        for t in [200] + jitter:
            buf.append(t)
            p.feed(d.push(t))
            hit = tail.update(buf, reasoning=(p.state == "reasoning" and not p.pending))
            if hit:
                break
        self.assertIsNotNone(hit)
        self.assertEqual(tail.last_kind, "jitter")

        # Case 2: split `</thi` + `nk>` closes reasoning -> Stage 3 disabled
        p, d, tail, buf = OutputParser(thinking=True), Detokenizer(tok), r.LoopTail(), []
        for t in [201, 202] + jitter:
            buf.append(t)
            p.feed(d.push(t))
            self.assertIsNone(tail.update(buf, reasoning=(p.state == "reasoning" and not p.pending)))

        # Case 3: <tool_call> (rcall) inside reasoning with declared tools resets contiguous reasoning run
        tools = [{"name": "cd", "parameters": {"type": "object", "properties": {"folder": {"type": "string"}}}}]
        p, d, tail, buf = OutputParser(thinking=True, tools=tools), Detokenizer(tok), r.LoopTail(), []
        for t in [210] + jitter[:280]:
            buf.append(t)
            p.feed(d.push(t))
            self.assertEqual(p.state, "rcall")
            self.assertIsNone(tail.update(buf, reasoning=(p.state == "reasoning" and not p.pending)))

    def test_non_streaming_tools_chat_recovers_with_intact_tool_call(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "A.json").write_text(json.dumps(plan()))
            table = {
                101: "Need? ", 102: "Could? ", 103: "Hmm? ", 104: "But? ", 105: "Wait? ",
                300: "Let us inspect.\n", 301: "</think>\n",
                302: '<tool_call>\n<function=cd>\n<parameter=folder>document</parameter>\n</function>\n</tool_call>',
            }
            tok = FakeTok(table)
            e = StrataEngine.__new__(StrataEngine)
            e.info = dict(dep_recovery=1, dep_select=1, dep_plan_default="A", dep_plan_ids="A")
            e.spawn = (None, ["--frozen-plan-dir", str(root)], root)
            e.batch = 0
            e.tok = tok
            jitter = self._jitter_ids(280, seed=11)
            initial_out = [300] * 10 + jitter
            retry_out = [301, 302]

            def raw(ids, count, sampling, cancel, *args, private_keys=""):
                if "recovery_trace=" in private_keys:
                    kv = dict(s.split("=") for s in private_keys.split())
                    first, end = int(kv["recovery_first"]), int(kv["recovery_end"])
                    onset = end - first - r.VOTE_WINDOW
                    Path(kv["recovery_trace"]).write_bytes(rows(first, onset))
                    out = [1]
                elif private_keys == " recovery_retry=1":
                    out = retry_out[:count]
                else:
                    out = initial_out[:count]
                done = 0
                try:
                    for t in out:
                        done += 1
                        yield t
                finally:
                    e.last = dict(prompt_read=len(ids), reused=0, generated=done, prompt_ms=1.0, decode_ms=1.0,
                                  finish="stop", drafts_offered=0, drafts_accepted=0, hits=0, lookups=0,
                                  ram_blobs=0, file_blobs=0, file_mb=0.0, offloaded=0)

            e._generate = raw
            e._recovery_control = lambda cmd, expected, h: 1.0
            tools = [{"name": "cd", "parameters": {"type": "object", "properties": {"folder": {"type": "string"}}}}]
            req = {
                r.FIELD: True,
                RECOVERY_PARSER_KEY: (True, tools, False, False, False),
            }
            out_ids = list(e.generate([1, 2], 512, req, threading.Event(), parser_cls=OutputParser, tok=tok))
            meta = e.last["dep_recovery"]
            self.assertEqual(meta["outcome"], "regenerated")
            self.assertEqual(meta["attempts"][0]["detector"], "jitter")
            # Parse recovered output with real OutputParser + tools: tool call must arrive intact
            p, d = OutputParser(thinking=True, tools=tools), Detokenizer(tok)
            events = []
            for t in out_ids:
                events.extend(p.feed(d.push(t)))
            events.extend(p.finish())
            calls = [ev for ev in events if ev.kind == "tool_call"]
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0].call.name, "cd")
            self.assertEqual(calls[0].call.arguments, {"folder": "document"})

    def test_parser_snapshot_continuation_and_repetitive_tool_arg_protected(self):
        # 1) Continuation after previous pass ended mid-tag `</thi`: `nk>\n` leaves reasoning -> jitter disabled
        table = {
            101: "Need? ", 102: "Could? ", 103: "Hmm? ", 104: "But? ", 105: "Wait? ",
            201: "</thi", 202: "nk>\n",
            310: "\n<tool_call>\n<function=write>\n<parameter=text>",
            311: "ha ",
            312: "</parameter>\n</function>\n</tool_call>",
        }
        tok = FakeTok(table)
        tools = [{"name": "write", "parameters": {"type": "object", "properties": {"text": {"type": "string"}}}}]
        p_outer, d_outer = OutputParser(thinking=True, tools=tools), Detokenizer(tok)
        p_outer.feed(d_outer.push(201))  # previous pass ended at `</thi`
        import copy
        p_cont, d_cont = copy.deepcopy(p_outer), copy.deepcopy(d_outer)
        tail = r.LoopTail()
        buf = []
        for t in [202] + self._jitter_ids(300, seed=19):
            buf.append(t)
            p_cont.feed(d_cont.push(t))
            self.assertIsNone(tail.update(buf, reasoning=(p_cont.state == "reasoning" and not p_cont.pending),
                                          in_tool=(p_cont.state in ("call", "rcall"))))

        # 2) Repetitive legitimate tool argument inside <tool_call> must not fire PeriodicTail or 8-gram
        #    — including on the closing token right after a 256-token rcall/call!
        p2, d2 = OutputParser(thinking=False, tools=tools), Detokenizer(tok)
        tail2, buf2 = r.LoopTail(), []
        for t in [310] + [311] * 260 + [312, 101]:
            buf2.append(t)
            was_tool = p2.state in ("call", "rcall")
            p2.feed(d2.push(t))
            in_tool = was_tool or p2.state in ("call", "rcall") or bool(getattr(p2, "pending", None))
            self.assertIsNone(tail2.update(buf2, reasoning=False, in_tool=in_tool))

        # 3) Patterned prefix (96 unique + 6 IDs repeated 4x each) before 4-token jitter at 120:
        #    vote slice must land strictly at >= 120, not inside the patterned prefix at 96.
        patterned = list(range(1000, 1096)) + [501, 502, 503, 504, 505, 506] * 4
        seq3 = patterned + self._jitter_ids(260, seed=23)
        tail3, buf3, hit3 = r.LoopTail(), [], None
        for t in seq3:
            buf3.append(t)
            hit3 = tail3.update(buf3, reasoning=True)
            if hit3:
                break
        self.assertIsNotNone(hit3)
        self.assertEqual(tail3.last_kind, "jitter")
        self.assertGreaterEqual(hit3[1], 120)
        self.assertTrue(all(t in {101, 102, 103, 104, 105} for t in buf3[hit3[1]:hit3[1] + r.VOTE_WINDOW]))

    def test_kept_pass_saves_plan_in_pool_for_later_pass(self):
        # Regression: a kept pass followed by a post-wrap second pass must not overwrite effective_plan with static base.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p_static = plan(core=26)
            p_online = plan(core=26)
            p_online["layers"][0]["allowed_experts"][-1] = 100  # distinct hash from static
            (root / "A.json").write_text(json.dumps(p_static))
            e = StrataEngine.__new__(StrataEngine)
            e.info = dict(dep_recovery=1, dep_select=1, dep_plan_default="A", dep_plan_ids="A")
            e.spawn = (None, ["--frozen-plan-dir", str(root), "--dep-select"], root)
            e.batch = 0
            e.effective_plan = p_online
            e.effective_plan_path = str(root / "nonexistent_selected.json")
            online_hash = r.fingerprint(p_online)
            pass_num = [0]

            def raw(ids, count, sampling, cancel, *args, private_keys=""):
                pass_num[0] += 1
                yield 10
                e.last = dict(prompt_read=len(ids), reused=0, generated=1, prompt_ms=1.0, decode_ms=1.0,
                              finish="stop", drafts_offered=0, drafts_accepted=0, hits=0, lookups=0,
                              ram_blobs=0, file_blobs=0, file_mb=0.0, offloaded=0,
                              **({"strata_dep_select": {"status": "kept", "plan_hash": online_hash}} if pass_num[0] == 1 else {}))

            e._generate = raw
            shared_pool = {}
            req = {r.FIELD: True, BASE_KEY: shared_pool, r.LEDGER: r.Ledger()}
            list(e.generate([1, 2], 8, req, threading.Event()))
            self.assertEqual(r.fingerprint(shared_pool["plan"]), online_hash)
            # Second pass (post-wrap answer pass without strata_dep_select) must preserve effective_plan
            list(e.generate([1, 2, 10], 8, req, threading.Event()))
            self.assertEqual(r.fingerprint(e.effective_plan), online_hash)


class StreamingRecovery(unittest.TestCase):
    """Hybrid streaming: live reasoning/prose, buffered tool calls and fenced code, append-on-recovery."""

    SNAP_THINKING = (True, None, False, False, False)

    def engine(self, tmp, table, initial, retry=None, loops=0, core=26):
        root = Path(tmp)
        (root / "A.json").write_text(json.dumps(plan(core)))
        e = StrataEngine.__new__(StrataEngine)
        e.info = dict(dep_recovery=1, dep_plan_default="A", dep_plan_ids="A")
        e.spawn = (None, ["--frozen-plan-dir", str(root), "--dep-recover-max", "3"], root)
        e.batch = 0
        e.tok = FakeTok(table)
        calls, progress, state, left = [], [], [], [loops]

        def raw(ids, count, sampling, cancel, *args, private_keys=""):
            calls.append((ids[:], count, private_keys, dict(sampling)))
            if "recovery_trace=" in private_keys:
                kv = dict(s.split("=") for s in private_keys.split())
                first, end = int(kv["recovery_first"]), int(kv["recovery_end"])
                Path(kv["recovery_trace"]).write_bytes(rows(first, end - first - r.VOTE_WINDOW))
                seq = [1]
            elif private_keys == " recovery_retry=1":
                looping = left[0] > 0
                left[0] -= 1 if looping else 0
                seq = ([700] * count if looping else
                       (retry if retry is not None else [700 + i for i in range(count)]))[:count]
            elif retry is not None and len(ids) > 2:       # the answer pass after exhausted retries
                seq = [600 + i for i in range(min(count, 20))]
            else:
                seq = initial[:count]
            done = 0
            try:
                for t in seq:
                    done += 1
                    progress.append(t)
                    yield t
            finally:
                state.append("done")
                e.last = dict(prompt_read=len(ids), reused=0, generated=done, prompt_ms=1.0, decode_ms=1.0,
                              finish="stop", drafts_offered=0, drafts_accepted=0, hits=0, lookups=0,
                              ram_blobs=0, file_blobs=0, file_mb=0.0, offloaded=0)

        e._generate = raw
        e._recovery_control = lambda cmd, expected, h: 0.5
        return e, calls, progress, state

    def test_no_loop_tokens_stream_before_generation_finishes(self):
        with tempfile.TemporaryDirectory() as tmp:
            tokens = [10, 11, 12, 13]
            table = {10: "One ", 11: "two ", 12: "three ", 13: "four"}
            e, _, _, state = self.engine(tmp, table, tokens)
            req = {r.FIELD: True, "stream": True, RECOVERY_PARSER_KEY: self.SNAP_THINKING}
            it = e.generate([1, 2], 4, req, threading.Event())
            self.assertEqual(next(it), 10)
            self.assertEqual(state, [])                 # the first token is out before the pass ended
            self.assertEqual([10, *list(it)], tokens)
            self.assertFalse(e.last["dep_recovery"]["triggered"])

    def test_loop_in_reasoning_appends_retry_without_reemitting_the_prefix(self):
        with tempfile.TemporaryDirectory() as tmp:
            initial = [70, 71] + [777] * 33 + [778]
            table = {900 + ord("\n"): "\n"}              # the separator decodes as a newline
            e, calls, _, _ = self.engine(tmp, table, initial, retry=[700 + i for i in range(40)])
            req = {r.FIELD: True, "stream": True, "temperature": 0.7, "seed": 5,
                   RECOVERY_PARSER_KEY: self.SNAP_THINKING}
            it = e.generate([1, 2], 36, req, threading.Event())
            self.assertEqual(next(it), 70)              # the reasoning before the fire streamed live
            out = [70, *list(it)]
            meta = e.last["dep_recovery"]
            self.assertEqual(meta["outcome"], "regenerated")
            self.assertEqual(meta["retries_used"], 1)
            self.assertEqual(out[:35], initial[:35])     # what was sent stays
            self.assertEqual(out.count(70), 1)           # the retained prefix is not re-emitted
            self.assertEqual(out[36:], [700 + i for i in range(34)])   # separator, then the retry

    def test_tool_call_is_buffered_until_complete(self):
        with tempfile.TemporaryDirectory() as tmp:
            tools = [{"name": "cd", "parameters": {"type": "object",
                                                  "properties": {"folder": {"type": "string"}}}}]
            table = {100: "Let me look.\n",
                     110: "<tool_call>\n", 111: "<function=cd>\n",
                     112: "<parameter=folder>doc</parameter>\n", 113: "</function>\n", 114: "</tool_call>\n",
                     120: "Done.\n"}
            tokens = [100, 110, 111, 112, 113, 114, 120]
            e, _, progress, _ = self.engine(tmp, table, tokens)
            req = {r.FIELD: True, "stream": True,
                   RECOVERY_PARSER_KEY: (False, tools, False, False, False)}
            it = e.generate([1, 2], 7, req, threading.Event())
            self.assertEqual(next(it), 100)
            self.assertEqual(progress, [100])
            self.assertEqual(next(it), 110)             # the whole call is held, then flushed at once
            self.assertIn(114, progress)                # ... only after its closing tag arrived
            self.assertEqual(list(it), [111, 112, 113, 114, 120])

    def test_fenced_code_block_is_buffered_and_unclosed_flushes_at_eof(self):
        with tempfile.TemporaryDirectory() as tmp:
            table = {100: "Before.\n", 110: "```python\n", 111: "print(1)\n", 112: "```\n", 120: "After.\n"}
            e, _, progress, _ = self.engine(tmp, table, [100, 110, 111, 112, 120])
            req = {r.FIELD: True, "stream": True,
                   RECOVERY_PARSER_KEY: (False, None, False, False, False)}
            it = e.generate([1, 2], 5, req, threading.Event())
            self.assertEqual(next(it), 100)
            self.assertEqual(next(it), 110)
            self.assertIn(112, progress)                # the block left the buffer only at its closing fence
            self.assertEqual(list(it), [111, 112, 120])
            e2, _, _, _ = self.engine(tmp, table, [100, 110, 111])   # unclosed at the end
            out = list(e2.generate([1, 2], 3, {r.FIELD: True, "stream": True,
                                              RECOVERY_PARSER_KEY: (False, None, False, False, False)},
                                   threading.Event()))
            self.assertEqual(out, [100, 110, 111])

    def test_think_end_clamps_the_second_rewind(self):
        with tempfile.TemporaryDirectory() as tmp:
            initial = [150] * 5 + [151] + [160, 161] * 40
            table = {150: "hmm ", 151: THINK_END, 160: "a ", 161: "b "}
            e, _, _, _ = self.engine(tmp, table, initial, retry=[700] * 100, loops=1, core=14)
            req = {r.FIELD: True, "stream": True, "temperature": 0.7, "seed": 5,
                   RECOVERY_PARSER_KEY: self.SNAP_THINKING}
            list(e.generate([1, 2], 200, req, threading.Event()))
            attempts = e.last["dep_recovery"]["attempts"]
            self.assertGreaterEqual(len(attempts), 2)
            self.assertGreaterEqual(attempts[0]["rewind_at"], 6)   # </think> ends at index 6
            self.assertGreaterEqual(attempts[1]["rewind_at"], 6)   # ... and the deeper retry is clamped too

    def test_exhausted_wrap_up_does_not_reemit_kept(self):
        with tempfile.TemporaryDirectory() as tmp:
            e, calls, controls = RetryChain().engine(tmp, loops=3, retry_head=[5])
            req = {r.FIELD: True, "stream": True, "temperature": 0.7, "seed": 5, HOLD_KEY: (40, 151),
                   RECOVERY_PARSER_KEY: self.SNAP_THINKING}

            def ranked(base, stream, start, onset, locked=None):
                return json.loads(json.dumps(base)), [[32 + i for i in range(6)]] * 48, [[26 + i for i in range(6)]] * 48

            with patch.object(r, "replacement", ranked):
                out = list(e.generate([1, 2], 400, req, threading.Event()))
            meta = e.last["dep_recovery"]
            self.assertEqual((meta["outcome"], meta["wrapped"]), ("exhausted", True))
            self.assertEqual(meta["wrap_at"], 1)
            extra = e.tok.encode(REASONING_WRAP_UP, parse_special=True)
            self.assertTrue(all(t in out for t in extra))
            # kept (token 5) was streamed before the wrap-up and is never emitted again after it
            self.assertLess(max(i for i, t in enumerate(out) if t == 5), len(out) - 20)
            self.assertEqual(out[-20:], [600 + i for i in range(20)])   # the answer pass is still emitted

    def test_multibyte_character_is_never_split(self):
        class Utf8Tok:
            data = {1: b"\xe3\x81", 2: b"\x82"}

            def token_bytes(self, i):
                return self.data[i]

            def decode(self, ids):
                return b"".join(self.data[i] for i in ids).decode("utf-8", "replace")

            def encode(self, text, parse_special=False, plain=()):
                return [1, 2]

        tok = Utf8Tok()
        gate = RecoveryStream(OutputParser(thinking=True), Detokenizer(tok))
        self.assertEqual(gate.feed(1), [])              # the first bytes leave the decoder pending
        self.assertEqual(gate.feed(2), [1, 2])          # the completed character is flushed whole
        self.assertEqual(tok.decode(gate.emitted_tokens), "あ")
        gate2 = RecoveryStream(OutputParser(thinking=True), Detokenizer(tok))
        self.assertEqual(gate2.feed(1), [])
        gate2.discard()                                 # a cut here drops the half character, not half of it
        self.assertEqual(gate2.emitted_tokens, [])

    def test_dep_recover_default_opt_in_and_eligibility(self):
        from types import SimpleNamespace
        info = dict(dep_recovery=1, dep_plan_default="A", dep_plan_ids="A")

        def svc(default=True, engine_info=info, select=False):
            return SimpleNamespace(dep_recover_default=default,
                                   engine=SimpleNamespace(info=dict(engine_info), dep_select_enabled=select),
                                   embeddings=SimpleNamespace(path=None))

        recover, req = dep_recover_request(svc(), {})
        self.assertTrue(recover)
        self.assertTrue(req[r.FIELD])                  # enabled when the client omitted the field
        self.assertFalse(dep_recover_request(svc(), {r.FIELD: False})[0])   # an explicit false wins
        self.assertFalse(dep_recover_request(svc(), {"stop": ["x"]})[0])    # ineligible: silently skipped
        self.assertFalse(dep_recover_request(svc(), {}, force="<tool_call>")[0])
        self.assertFalse(dep_recover_request(svc(default=False), {})[0])
        self.assertFalse(dep_recover_request(svc(engine_info={}), {})[0])
        with self.assertRaises(ValueError):
            dep_recover_request(svc(), {r.FIELD: True, "stop": ["x"]})
        self.assertTrue(dep_recover_request(svc(), {r.FIELD: True, "stream": True})[0])   # streaming is allowed

    def test_openai_chunks_streams_and_carries_the_receipt(self):
        from serve.frontend import Event
        from types import SimpleNamespace

        class Svc:
            model = "m"

            def __init__(self):
                self.engine = SimpleNamespace(gen=1)

            def model_for(self, req):
                return self.model

        def events():
            yield "event", Event("reasoning", "think ")
            yield "ping", None
            yield "event", Event("content", "answer")
            yield "done", {"finish": "stop", "completion_tokens": 2,
                           "dep_recovery": {"triggered": True, "streaming": True, "outcome": "regenerated"}}

        chunks = list(openai_chunks(Svc(), {"stream": True}, [1, 2], True, None, 8, threading.Event(),
                                    run=events()))
        self.assertEqual(chunks[1]["choices"][0]["delta"], {"reasoning_content": "think "})
        self.assertEqual(chunks[-1]["dep_recovery"]["outcome"], "regenerated")
        self.assertEqual(openai_collect(chunks)["dep_recovery"]["streaming"], True)

    def test_stop_id_held_until_receipt_and_restore_complete(self):
        # Service._run breaks and closes the generator the moment it sees a stop_id (EOS).
        # Streaming recovery must hold that stop_id until self.last["dep_recovery"] and restore finish.
        STOP = 999
        with tempfile.TemporaryDirectory() as tmp:
            e, _, _, _ = self.engine(
                tmp,
                {10: "hello ", 11: "world", STOP: "<|im_end|>"},
                [10, 11, STOP],
            )
            req = {r.FIELD: True, "stream": True,
                   RECOVERY_PARSER_KEY: (False, None, False, False, False),
                   RECOVERY_STOP_IDS_KEY: {STOP}}
            gen = e.generate([1, 2], 16, req, threading.Event(), tok=e.tok)
            seen = []
            try:
                for tok in gen:
                    seen.append(tok)
                    if tok == STOP:
                        break
            finally:
                gen.close()
            self.assertEqual(seen, [10, 11, STOP])
            self.assertIn("dep_recovery", e.last)
            self.assertEqual(e.last["dep_recovery"]["outcome"], "no_trigger")
            self.assertTrue(e.last["dep_recovery"]["streaming"])

            # Also verify post-retry EOS: restore and dep_recovery metadata must land before STOP is yielded.
            e2, _, _, _ = self.engine(
                tmp,
                {10: "a ", 11: "b ", 777: "x", 700: "fixed ", STOP: "<|im_end|>"},
                [10, 11] + [777] * 35,
                retry=[700, STOP],
            )
            ctrl = []
            e2._recovery_control = lambda cmd, expected, h: (ctrl.append(expected), 0.5)[1]
            req2 = {r.FIELD: True, "stream": True,
                    RECOVERY_PARSER_KEY: self.SNAP_THINKING,
                    RECOVERY_STOP_IDS_KEY: {STOP}}
            gen2 = e2.generate([1, 2], 64, req2, threading.Event(), tok=e2.tok)
            seen2 = []
            try:
                for tok in gen2:
                    seen2.append(tok)
                    if tok == STOP:
                        break
            finally:
                gen2.close()
            self.assertEqual(seen2[-1], STOP)
            self.assertEqual(ctrl, ["applied", "restored"])
            self.assertEqual(e2.last["dep_recovery"]["outcome"], "regenerated")
            self.assertTrue(e2.last["dep_recovery"]["streaming"])

    def test_dynamic_pool_presets_and_custom_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp) / "stage50"
            cfg = {"args": ["--pack", "/p", "--native", "/models/Qwen3.8-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
                            "--expert-cache", "auto"]}
            out, out_dir = apply_dynamic_pool_config(cfg, "50%", stage_dir=stage)
            args = out["args"]
            self.assertEqual(args[args.index("--expert-cache") + 1], "14000")
            self.assertIn("--frozen-resident-ram", args)
            self.assertIn("--dep-select", args)
            self.assertIn("--dep-recover", args)
            self.assertEqual(args[args.index("--dep-select-window") + 1], "4096")
            self.assertEqual(args[args.index("--dep-select-reuse-below") + 1], "0.5")
            self.assertEqual(args[args.index("--dep-recover-max") + 1], "3")
            self.assertTrue(out["dep_recover_default"])
            staged_plan = Path(args[args.index("--frozen-pool-plan") + 1])
            self.assertEqual(staged_plan.parent, out_dir)
            doc = json.loads(staged_plan.read_text(encoding="utf-8"))
            self.assertEqual(doc["model"], "Qwen3.8-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf")
            self.assertEqual(len(doc["layers"][0]["allowed_experts"]), 256)
            self.assertEqual(len(doc["layers"][0]["core_experts"]), 128)

            # 37.5% preset preserves explicit numeric expert-cache and explicit dep_recover_default=False.
            stage375 = Path(tmp) / "stage375"
            cfg2 = {"args": ["--native", "/m/shard1.gguf", "--expert-cache", "9999"], "dep_recover_default": False}
            out2, _ = apply_dynamic_pool_config(cfg2, "37.5%", stage_dir=stage375)
            self.assertEqual(out2["args"][out2["args"].index("--expert-cache") + 1], "9999")
            self.assertFalse(out2["dep_recover_default"])
            doc2 = json.loads(Path(out2["args"][out2["args"].index("--frozen-pool-plan") + 1]).read_text())
            self.assertEqual(doc2["model"], "shard1.gguf")
            self.assertEqual(len(doc2["layers"][0]["allowed_experts"]), 192)
            self.assertEqual(len(doc2["layers"][0]["core_experts"]), 96)

            # Explicit --frozen-pool-plan in args conflicts cleanly.
            with self.assertRaises(ValueError):
                apply_dynamic_pool_config({"args": ["--frozen-pool-plan", "x.json"]}, "50%", stage_dir=stage)


if __name__ == "__main__":
    unittest.main()
