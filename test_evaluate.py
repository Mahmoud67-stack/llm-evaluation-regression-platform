import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock, patch

from evaluate import answer_scores, compare, evaluate, export_squad, main, read_rows


class EvaluationTests(unittest.TestCase):
    def test_normalization_and_multiset_f1(self):
        self.assertEqual(answer_scores("ORBIT!", "orbit"), (1.0, 1.0))
        self.assertAlmostEqual(answer_scores("a a b", "a b")[1], 0.8)

    def test_duplicate_ids_and_missing_predictions_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cases.jsonl"
            path.write_text('{"id":"duplicate"}\n{"id":"duplicate"}\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                read_rows(path)
        with self.assertRaisesRegex(ValueError, "missing"):
            evaluate({"only": {}}, {})

    def test_cli_gates_and_case_diagnostics(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "report.json"
            command = [
                "compare",
                "--cases",
                "examples/cases.jsonl",
                "--baseline",
                "examples/baseline.jsonl",
                "--policy",
                "examples/policy.json",
                "--output",
                str(output),
                "--candidate",
            ]
            self.assertEqual(main([*command, "examples/baseline.jsonl"]), 0)
            self.assertEqual(main([*command, "examples/candidate.jsonl"]), 1)
            report = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(report["case_regressions"][0]["id"], "window")
            self.assertEqual(report["candidate"]["metrics"]["citation_support"], 0.5)
            self.assertEqual(report["candidate"]["metrics"]["p95_latency_ms"], 55)

    def test_invalid_telemetry_fails(self):
        case = {"question": "Where is it?", "answers": ["here"], "sources": {}}
        with self.assertRaisesRegex(ValueError, "latency_ms"):
            evaluate(
                {"x": case},
                {
                    "x": {
                        "answer": "here",
                        "citations": [],
                        "latency_ms": float("nan"),
                        "cost_usd": 0,
                    }
                },
            )

    def test_misspelled_policy_rule_fails(self):
        with self.assertRaisesRegex(ValueError, "supported threshold"):
            compare({}, {}, {"minimun": {"answer_f1": 0.9}})

    def test_squad_export_maps_references_and_context(self):
        datasets = ModuleType("datasets")
        loader = Mock(
            return_value=[
                {
                    "id": "q1",
                    "question": "Where is it?",
                    "context": "It is here.",
                    "answers": {"text": ["here"], "answer_start": [6]},
                }
            ]
        )
        datasets.load_dataset = loader
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, {"datasets": datasets}):
            output = Path(tmp) / "squad.jsonl"
            export_squad(output, 1, "test-revision")
            self.assertEqual(read_rows(output)["q1"]["sources"], {"context": "It is here."})
            self.assertEqual(read_rows(output)["q1"]["answers"], ["here"])
        loader.assert_called_once_with(
            "rajpurkar/squad", split="validation[:1]", revision="test-revision"
        )
