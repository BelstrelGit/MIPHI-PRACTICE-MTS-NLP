"""Tests for the revised output schemas; no model dependencies."""
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rag_policy import validate_actions, document_blocks

ARTICLES = [
    {"article_id": "A", "title": "Data", "symptoms": ["no data"], "troubleshooting_steps": ["First.", "Second."]},
    {"article_id": "B", "title": "SIM", "symptoms": ["no SIM"], "troubleshooting_steps": ["Other."]},
]


class PolicyTests(unittest.TestCase):
    def test_binary_answer_and_order(self):
        r = validate_actions('{"step_ids":["A_2","A_1"]}', ARTICLES, four=False)
        self.assertEqual((r["reaction"], r["article_id"], r["draft"]), ("answer", "A", "First. Second."))
        self.assertEqual(r["step_ids"], ["A_1", "A_2"])

    def test_binary_refusal(self):
        r = validate_actions('{"step_ids":[]}', ARTICLES, four=False)
        self.assertEqual((r["reaction"], r["status"]), ("abstain", "accepted"))

    def test_binary_rejects_old_schema(self):
        for reaction in ("answer", "supported", "cancel_service"):
            raw = json.dumps({"reaction": reaction, "step_ids": ["A_1"]})
            self.assertEqual(validate_actions(raw, ARTICLES, four=False)["status"], "invalid_format")

    def test_four_reactions(self):
        for reaction in ("answer", "clarify", "escalate", "abstain"):
            raw = json.dumps({"reaction": reaction, "step_ids": ["A_1"] if reaction == "answer" else []})
            result = validate_actions(raw, ARTICLES)
            self.assertEqual((result["reaction"], result["status"]), (reaction, "accepted"))

    def test_reject_invalid_sources(self):
        for ids in (["DEMO_1"], ["Z_1"], ["A_1", "B_1"], ["A_1", "A_1"], [1], "A_1", None):
            for four in (False, True):
                raw = json.dumps({"reaction": "answer", "step_ids": ids} if four else {"step_ids": ids})
                result = validate_actions(raw, ARTICLES, four=four)
                self.assertEqual((result["reaction"], result["step_ids"]), ("abstain", []))
                self.assertNotEqual(result["status"], "accepted")

    def test_reject_extra_fields_and_bad_reactions(self):
        for raw in ('{"reaction":"supported","step_ids":["A_1"]}',
                    '{"reaction":"clarify","step_ids":["A_1"]}',
                    '{"reaction":"answer","step_ids":[]}',
                    '{"reaction":true,"step_ids":[]}',
                    '{"reaction":"answer","step_ids":["A_1"],"draft":"invented"}'):
            self.assertNotEqual(validate_actions(raw, ARTICLES)["status"], "accepted")

    def test_reject_malformed_json(self):
        for raw in (None, "not JSON", "[]", '{"step_ids":[],"step_ids":["A_1"]}',
                    '```json\n{"step_ids":[]}\n```', '{"step_ids":[]} trailing'):
            self.assertNotEqual(validate_actions(raw, ARTICLES, four=False)["status"], "accepted")

    def test_document_ids(self):
        self.assertEqual([s["id"] for s in document_blocks(ARTICLES)[0]["steps"]], ["A_1", "A_2"])


if __name__ == "__main__":
    unittest.main()
