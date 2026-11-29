import json
from unittest import TestCase
from benchmarks.mixed_inference_tasks_p3 import MIXED, json_exact, writing_checks


class MixedFixtures(TestCase):
    def test_balanced_unique_fixture(self):
        self.assertEqual(len({t.name for t in MIXED}),36)
        for k in ("coding","extraction","writing"):
            self.assertEqual(sum(t.kind==k for t in MIXED),12)

    def test_exact_json_gate(self):
        for t in MIXED:
            if t.kind=="extraction":
                self.assertTrue(json_exact(json.dumps(t.expected),t.expected))
                self.assertFalse(json_exact(json.dumps(dict(t.expected,extra=True)),t.expected))
        self.assertFalse(json_exact('{"paid":true,"paid":true}',{"paid":True}))
        self.assertFalse(json_exact('{"paid":1}',{"paid":True}))
        self.assertFalse(json_exact('{"paid":NaN}',{"paid":True}))

    def test_writing_checks_are_only_hard_constraints(self):
        t=next(t for t in MIXED if t.name=="late-install")
        self.assertTrue(all(writing_checks(t,"The inspection moved to Tuesday.\n\nThe east stairs stay open.").values()))
        self.assertFalse(all(writing_checks(t,"Tuesday: the east stairs stay open. The lift is ready.").values()))
