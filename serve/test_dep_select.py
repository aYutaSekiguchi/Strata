"""CPU protocol checks. No server, engine child, or GPU."""
from contextlib import redirect_stdout
from io import StringIO
import json
import queue
import threading
import unittest
from types import SimpleNamespace

from serve.server import (DEP_SELECT_KEY, EngineDied, Event, StrataEngine, dep_select_chat_log,
                          dep_select_chat_request, observe_dep_select, openai_chunks, openai_collect)


class FakePipe(StrataEngine):
    def __init__(self, status="selected", *, needed=True, advertised=True, configured=True, ignored=False):
        self.info = {}
        self.spawn = (None, ["--dep-select"] if configured else [])
        ready = queue.Queue()
        ready.put("INFO tier_mode=gpu-ram dep_plan_default=startup dep_plan_ids=startup,offline")
        if advertised:
            ready.put("INFO dep_select=1")
        ready.put("READY 8192 stop hold holdb")
        self._read_ready(ready, None)
        self.lines = queue.Queue()
        self.status = status
        self.needed = needed
        self.ignored = ignored
        self.commands = []
        self.can_stop = True
        self.cancel = threading.Event()
        self.proc = SimpleNamespace(stdin=SimpleNamespace(write=lambda cmd: self.commands.append(cmd.strip()),
                                                            flush=lambda: None))

    def alive(self):
        return True

    def _send(self, command):
        self.commands.append(command)
        if command.startswith("DEP_SELECT_PROBE"):
            if self.status == "poisoned":
                out = ["ERR online DEP switch poisoned the engine; reload required"]
            else:
                out = ["PP 3 3", "T 99", "DEP_SELECT " + json.dumps(self.receipt(True)),
                       "DONE 1 3 1 1 " + ("nonfinite" if self.status == "probe_failed" else "length")]
        elif " dep_select=1 " in command and self.needed and not self.ignored:
            out = ["DEP_SELECT_NEEDED 3 7"]   # the admission id the probe has to echo
        else:
            out = [] if self.ignored or " dep_select=1 " not in command else [
                "DEP_SELECT " + json.dumps(self.receipt(False))]
            out += ["T 11", "DONE 1 4 1 1 stop 0 0 0 0 0 0 0 0 4 0 prefix_invalidation=dep_probe"]
        for line in out:
            self.lines.put(line)

    def receipt(self, triggered):
        return dict(triggered=triggered, window_tokens=3 if triggered else 0, prompt_tokens=4,
                    switch_ms=2 if self.status == "selected" and triggered else 0,
                    status=self.status if triggered else "kept", reason="first" if triggered else "none",
                    reused_before=0 if triggered else 3, plan_hash=self.status)


class OnlineSelection(unittest.TestCase):
    def test_ready_advertisement_drives_cold_chat_through_the_probe(self):
        pipe = FakePipe()
        self.assertIs(type(pipe.info["dep_select"]), int)
        self.assertEqual(pipe.max_context, 8192)
        req = {"temperature": 0, "seed": 5, "max_tokens": 512,
               "chat_template_kwargs": {"enable_thinking": False}}
        with redirect_stdout(StringIO()) as log, dep_select_chat_log(False) as audit:
            sampling = dep_select_chat_request(pipe, req, has_embeddings=False, audit=audit)
            self.assertEqual(list(pipe._generate([1, 2, 3, 4], 512, sampling, pipe.cancel)), [None, 11])

            def final():
                yield {"strata_dep_select": pipe.last["strata_dep_select"]}

            list(observe_dep_select(final(), audit))
        self.assertEqual(pipe.commands[0], "GEN 512 seed=5 dep_select=1 1,2,3,4")
        self.assertEqual(pipe.commands[1], "DEP_SELECT_PROBE sel=7 2,3,4")   # the probe echoes the admission id
        self.assertEqual(pipe.commands[2], "GEN 512 seed=5 sel=7 1,2,3,4")   # and the resumed GEN carries it too
        line, = log.getvalue().splitlines()
        self.assertEqual(json.loads(line.removeprefix("[strata] dep-select "))["outcome"], "selected")

    def test_missing_advertisement_and_missing_receipt_do_not_serve_an_answer(self):
        with redirect_stdout(StringIO()) as log:
            with self.assertRaisesRegex(EngineDied, "did not advertise"), dep_select_chat_log(False) as audit:
                dep_select_chat_request(FakePipe(advertised=False), {}, has_embeddings=False, audit=audit)
        line, = log.getvalue().splitlines()
        self.assertEqual(json.loads(line.removeprefix("[strata] dep-select "))["reason"], "capability_missing")
        pipe = FakePipe(ignored=True)
        req = dep_select_chat_request(pipe, {}, has_embeddings=False, audit={})
        gen = pipe._generate([1, 2, 3, 4], 16, req, pipe.cancel)
        with self.assertRaisesRegex(EngineDied, "without a selection receipt"):
            next(gen)
        self.assertTrue(pipe.lines.empty())

    def test_request_log_records_keep_and_skip_reasons_once(self):
        pipe = FakePipe(needed=False)
        with redirect_stdout(StringIO()) as log, dep_select_chat_log(True) as audit:
            sampling = dep_select_chat_request(pipe, {}, has_embeddings=False, audit=audit)
            self.assertEqual(list(pipe._generate([1, 2, 3, 4], 16, sampling, pipe.cancel)), [11])

            def final():
                yield None
                yield {"strata_dep_select": pipe.last["strata_dep_select"]}

            list(observe_dep_select(final(), audit))
        line, = log.getvalue().splitlines()
        self.assertEqual(json.loads(line.removeprefix("[strata] dep-select "))["reason"], "reuse_threshold_met")
        for engine, req, image, reason in ((FakePipe(advertised=False, configured=False), {}, False, "disabled"),
                                           (pipe, {"strata_frozen_plan": "offline"}, False, "manual_plan"),
                                           (pipe, {}, True, "image_request")):
            with self.subTest(reason=reason), redirect_stdout(StringIO()) as log, dep_select_chat_log(False) as audit:
                self.assertIs(dep_select_chat_request(engine, req, has_embeddings=image, audit=audit), req)
            line, = log.getvalue().splitlines()
            self.assertEqual(json.loads(line.removeprefix("[strata] dep-select ")),
                             {"outcome": "skipped", "reason": reason, "stream": False})

    def run_fake(self, status):
        pipe = FakePipe(status)
        output = list(pipe._generate([1, 2, 3, 4], 16, {DEP_SELECT_KEY: True, "temperature": 1., "top_p": .95,
                                                      "top_k": 20, "seed": 42}, pipe.cancel))
        self.assertEqual(output, [None, 11])
        self.assertEqual(pipe.commands[1], "DEP_SELECT_PROBE sel=7 2,3,4")   # the probe echoes the admission id
        self.assertIn("temperature=1.0 top_p=0.95 top_k=20 seed=42", pipe.commands[0])
        self.assertEqual(pipe.commands[0].replace(" dep_select=1", "").replace(" sel=7", ""),
                         pipe.commands[2].replace(" sel=7", ""))
        self.assertEqual(pipe.last["strata_dep_select"]["status"], status)
        self.assertTrue(all("plan=startup" not in cmd for cmd in pipe.commands))

    def test_selected_and_safe_fallback(self):
        for status in ("selected", "same_hash", "probe_failed", "probe_cancelled", "switch_refused"):
            with self.subTest(status=status):
                self.run_fake(status)

    def test_kept_and_explicit_plan(self):
        pipe = FakePipe(needed=False)
        self.assertEqual(list(pipe._generate([1, 2, 3, 4], 16, {DEP_SELECT_KEY: True}, pipe.cancel)), [11])
        self.assertEqual(pipe.last["strata_dep_select"]["status"], "kept")
        self.assertEqual(len(pipe.commands), 1)
        self.assertEqual(list(pipe._generate([1, 2, 3, 4], 16, {DEP_SELECT_KEY: True,
                             "strata_frozen_plan": "offline"}, pipe.cancel)), [11])
        self.assertNotIn("dep_select=1", pipe.commands[-1])
        self.assertIn("plan=offline", pipe.commands[-1])

    def test_cancel_during_probe_drains_without_answer(self):
        pipe = FakePipe("probe_cancelled")
        gen = pipe._generate([1, 2, 3, 4], 16, {DEP_SELECT_KEY: True}, pipe.cancel)
        self.assertIsNone(next(gen))
        pipe.cancel.set()
        self.assertEqual(list(gen), [])
        self.assertEqual(pipe.commands[-1], "STOP")
        self.assertEqual(len(pipe.commands), 3)
        self.assertTrue(pipe.lines.empty())

    def test_poison_does_not_answer(self):
        pipe = FakePipe("poisoned")
        with self.assertRaisesRegex(EngineDied, "poisoned"):
            list(pipe._generate([1, 2, 3, 4], 16, {DEP_SELECT_KEY: True}, pipe.cancel))
        self.assertEqual(len(pipe.commands), 2)

    def test_response_receipt_final_only_preserves_reasoning(self):
        def events():
            yield "event", Event("reasoning", "private reasoning")
            yield "event", Event("content", "answer")
            yield "done", dict(finish="stop", completion_tokens=2,
                               strata_dep_select=FakePipe().receipt(True))

        svc = SimpleNamespace(model_for=lambda req: "q38", engine=SimpleNamespace())
        chunks = list(openai_chunks(svc, {}, [1, 2, 3, 4], True, None, 16, threading.Event(), run=events()))
        self.assertTrue(all("strata_dep_select" not in chunk for chunk in chunks[:-1]))
        self.assertIn("strata_dep_select", chunks[-1])
        body = openai_collect(iter(chunks))
        self.assertEqual(body["strata_dep_select"], chunks[-1]["strata_dep_select"])
        message = body["choices"][0]["message"]
        self.assertEqual(message["reasoning_content"], "private reasoning")
        self.assertEqual(message["content"], "answer")


if __name__ == "__main__":
    unittest.main()
