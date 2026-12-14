"""Integration smoke checks without downloading any models."""
import sys
import types
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
for name in ("torch", "joblib", "numpy"):
    if name not in sys.modules:
        sys.modules[name] = types.ModuleType(name)

from pipeline import TicketTriage
from controlled_rag import ControlledTicketTriage

ARTICLES = [
    {"article_id": "A", "title": "Data", "symptoms": ["no data"],
     "troubleshooting_steps": ["Open settings.", "Check the SIM."]},
    {"article_id": "B", "title": "SIM", "symptoms": ["SIM missing"],
     "troubleshooting_steps": ["Restart device."]},
]


class ControlledSmoke(unittest.TestCase):
    def setUp(self):
        self.triage = object.__new__(ControlledTicketTriage)
        self.triage.by_id = {a["article_id"]: a for a in ARTICLES}
        self.triage.sub_to_articles = {"data": ["A", "B"]}
        self.triage.reranker = None
        self.candidates = self.triage.candidates("no data", "data")

    def test_success(self):
        def generate(user):
            self.assertIn("A_1", user)
            self.assertIn("Current customer message:", user)
            return '{"step_ids":["A_2","A_1"]}'
        self.triage._generate_controlled = generate
        result = self.triage._ask("no data", self.candidates)
        self.assertEqual(result, {"article_id": "A", "answerable": True,
                                 "draft": "Open settings. Check the SIM.", "reason": "A_1, A_2"})

    def test_fail_closed(self):
        for raw in ('{"step_ids":[]}', '{"step_ids":["X_1"]}',
                    '{"step_ids":["A_1","B_1"]}', '{"step_ids":["A_1","A_1"]}',
                    '{"step_ids":["A_1"],"draft":"invented"}', 'not JSON', None):
            self.triage._generate_controlled = lambda user: raw
            result = self.triage._ask("no data", self.candidates)
            self.assertFalse(result["answerable"])
            self.assertIsNone(result["article_id"])
            self.assertEqual(result["draft"], "")

    def test_empty_pool(self):
        def forbidden(user):
            self.fail("Generator called for an empty pool")
        self.triage._generate_controlled = forbidden
        self.assertFalse(self.triage._ask("no data", [])["answerable"])

    def test_shared_run_and_routing(self):
        self.assertIs(ControlledTicketTriage.run, TicketTriage.run)
        self.assertIs(ControlledTicketTriage.candidates, TicketTriage.candidates)


if __name__ == "__main__":
    unittest.main()
