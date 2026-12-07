import io
from queue import Queue
from threading import Event
from types import SimpleNamespace
import unittest

from serve.server import FROZEN_PLAN_FIELD, StrataEngine, resolve_frozen_plan


INFO = {"dep_plan_default": "001", "dep_plan_ids": "001,B-2"}


class FrozenPlanRequestTest(unittest.TestCase):
    def test_registry_and_omission(self):
        no_registry = SimpleNamespace(info={})
        self.assertIsNone(resolve_frozen_plan(no_registry, {}))
        with self.assertRaisesRegex(ValueError, "no plan registry"):
            resolve_frozen_plan(no_registry, {FROZEN_PLAN_FIELD: "B-2"})
        engine = SimpleNamespace(info=INFO)
        self.assertEqual(resolve_frozen_plan(engine, {FROZEN_PLAN_FIELD: "B-2"}), "B-2")
        self.assertEqual(resolve_frozen_plan(engine, {}), "001")

    def test_bad_ids(self):
        engine = SimpleNamespace(info=INFO)
        for value in ("", "/tmp/B-2", "B-2\nQUIT", "B-2 plan=001", "B,2", "非", "x" * 49, None, True, 1, []):
            request = {FROZEN_PLAN_FIELD: value}
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "expected a registered plan ID"):
                resolve_frozen_plan(engine, request)
            with self.assertRaises(ValueError):
                StrataEngine.sampling_keys(request)
        with self.assertRaisesRegex(ValueError, "unknown plan ID"):
            resolve_frozen_plan(engine, {FROZEN_PLAN_FIELD: "missing"})

    def test_single_protocol_message_and_default_reset(self):
        engine = StrataEngine.__new__(StrataEngine)
        engine.info = INFO
        engine.proc = SimpleNamespace(stdin=io.StringIO(), poll=lambda: None)
        engine.lines = Queue()
        engine.last = {}
        engine._parse_done = lambda _line: None
        for request in ({FROZEN_PLAN_FIELD: "B-2"}, {}):
            engine.lines.put("DEP_SWITCH_PROGRESS 64")
            engine.lines.put("T 9")
            engine.lines.put("DONE")
            prior = request.copy()
            self.assertEqual(list(engine.generate([12, 34], 1, request, Event())), [9])
            self.assertEqual(request, prior)
        self.assertEqual(engine.proc.stdin.getvalue(), "GEN 1 plan=B-2 12,34\nGEN 1 plan=001 12,34\n")
        with self.assertRaisesRegex(ValueError, "unknown plan ID"):
            list(engine.generate([12, 34], 1, {FROZEN_PLAN_FIELD: "missing"}, Event()))
        self.assertEqual(engine.proc.stdin.getvalue().count("\n"), 2)


if __name__ == "__main__":
    unittest.main()
