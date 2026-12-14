"""CPU tests without model weights."""
import json
import sys
import types
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
for name in ("torch", "joblib", "numpy"):
    if name not in sys.modules:
        sys.modules[name] = types.ModuleType(name)
from improved_rag import validate_actions, route_pool, ImprovedTriage

ARTICLES = [
    {"article_id": "A", "title": "A", "symptoms": ["data"], "troubleshooting_steps": ["First.", "Second."], "document": "A"},
    {"article_id": "B", "title": "B", "symptoms": ["SIM"], "troubleshooting_steps": ["Other."], "document": "B"},
]
def payload(reaction, ids):
    return json.dumps({"reaction": reaction, "step_ids": ids})

class RagTests(unittest.TestCase):
    def test_pool(self):
        self.assertEqual(route_pool({"x":["A"],"y":["A","B"]}, ["x","y"]), ["A","B"])
        self.assertEqual(route_pool({}, ["missing"]), [])

    def test_retrieve(self):
        t = object.__new__(ImprovedTriage)
        t.sub_to_articles = {"x":["A"],"y":["B"]}
        t.by_id = {a["article_id"]:a for a in ARTICLES}
        t.reranker = types.SimpleNamespace(predict=lambda pairs, **kw: [0.1,0.9])
        self.assertEqual([a["article_id"] for a in t.retrieve("data", ["x","y"], "V0")], ["A"])
        self.assertEqual([a["article_id"] for a in t.retrieve("data", ["x","y"], "V1")], ["B","A"])

    def test_actions(self):
        r = validate_actions(payload("answer", ["A_2","A_1"]), ARTICLES)
        self.assertEqual(r["draft"], "First. Second.")
        self.assertEqual(r["article_id"], "A")
        self.assertEqual(r["step_ids"], ["A_1","A_2"])

    def test_invalid(self):
        for raw in ["not json", "[]", payload("answer", []), payload("answer", ["Z_1"]),
                    payload("answer", ["A_1","B_1"]), payload("answer", ["A_1","A_1"]),
                    payload("clarify", ["A_1"]), payload("answer", [1]), payload(True, [])]:
            with self.subTest(raw=raw):
                r = validate_actions(raw, ARTICLES)
                self.assertEqual(r["reaction"], "abstain")
                self.assertNotEqual(r["status"], "accepted")
                self.assertEqual(r["step_ids"], [])

    def test_non_answer(self):
        for reaction in ["clarify","escalate","abstain"]:
            self.assertEqual(validate_actions(payload(reaction, []), [])["reaction"], reaction)
        self.assertEqual(validate_actions(payload("clarify", []), [], four=False)["status"], "invalid_format")

    def test_integration_stub(self):
        t = object.__new__(ImprovedTriage)
        t.generator_key = "4b"
        t.classify_ticket = lambda text: {"subtypes":["x","y"]}
        t.sub_to_articles = {"x":["A"],"y":["B"]}
        t.by_id = {a["article_id"]:a for a in ARTICLES}
        t.reranker = types.SimpleNamespace(predict=lambda pairs, **kw: [0.9,0.1])
        t.generate = lambda system,user: payload("answer", ["A_1"])
        r = t.run_variant("data issue","V4","Client: no connection")
        self.assertEqual(r["draft"], "First.")
        self.assertEqual(r["article_id"], "A")
        self.assertEqual(t.run_variant("Cancel Netflix","V4")["status"], "scope_filter")

if __name__ == "__main__":
    unittest.main()
