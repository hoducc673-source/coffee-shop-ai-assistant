import io
import json
from copy import deepcopy
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from shop_assistant.acceptance import EXPECTED, _validate_reply, main, run_case
from shop_assistant.dialogue import Dialogue
from shop_assistant.providers import ModelError


class TestProvider:
    label = "验收驱动单测替身"

    def complete(self, system, payload, schema=None):
        if "catalog" in payload:
            return {"tool": "sales_breakdown", "product": None, "goal": None}
        if "options" in payload:
            return {"facts": [], "steps": []}
        if "funding" in system:
            if "18" in payload["message"]:
                return {"net": 18, "cost": 8, "funding": "merchant", "face": None}
            return {"net": None, "cost": None, "funding": None, "face": 1}
        return {"goal": "profit"}


class AcceptanceTests(unittest.TestCase):
    def test_walkthrough_with_transcripts_and_evidence(self):
        for name in EXPECTED:
            with self.subTest(case=name):
                result = run_case(TestProvider(), name)
                self.assertIsNone(result["error"])
                self.assertGreater(result["model_attempt_count"], 0)
                self.assertEqual(result["model_attempt_count"], result["model_return_count"])
                self.assertEqual(result["fallback_count"], 0)
                self.assertTrue(all(not e["evidence_errors"] for e in result["actual"]))
                self.assertTrue(result["transcripts"][0]["tool_records"])
                self.assertTrue(result["passed"], result["checks"])
                if name == "main":
                    self.assertEqual(len(result["transcripts"]), 2)
                    self.assertNotEqual(result["transcripts"][0]["run_id"], result["transcripts"][1]["run_id"])

    def test_bad_pointer_wrong_run_and_unmatched_value(self):
        chat = Dialogue(TestProvider())
        chat.send("生椰拿铁少卖了")
        reply = chat.send("提高利润")
        for attribute, value in (("run_id", "other"), ("record_index", -1), ("path", "/result/current/nothing")):
            bad = deepcopy(reply)
            bad["card"]["facts"][0]["evidence_ref"][attribute] = value
            self.assertTrue(_validate_reply(bad, chat))
        bad = deepcopy(reply)
        bad["card"]["facts"][0]["value"] = "made-up"
        self.assertTrue(_validate_reply(bad, chat))

    def test_fallback_behavior_and_complete_pass_are_distinct(self):
        class InvalidChoice(TestProvider):
            def complete(self, system, payload, schema=None):
                if "options" in payload:
                    return {"facts": ["invented"], "steps": []}
                return super().complete(system, payload)
        outcome = run_case(InvalidChoice(), "T2")
        self.assertTrue(outcome["behavior_passed"])
        self.assertFalse(outcome["passed"])
        self.assertEqual(outcome["fallback_count"], 1)

    def test_cli_writes_each_result_and_returns_nonzero_for_failed_provider(self):
        class Broken(TestProvider):
            def complete(self, system, payload, schema=None):
                raise ModelError("模拟连接失败")
        seen = []
        from shop_assistant.acceptance import _save
        def watched(path, report):
            _save(path, report)
            seen.append(json.loads(path.read_text())["completed_runs"])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "out.json")
            with patch("shop_assistant.acceptance.from_env", return_value=Broken()), \
                    patch("shop_assistant.acceptance._save", side_effect=watched), redirect_stdout(io.StringIO()):
                exit_code = main(["--output", str(path), "--repeat", "2", "--case", "t1"])
            self.assertEqual((exit_code, seen), (1, [1, 2]))
            report = json.loads(path.read_text())
            self.assertTrue(report["complete"])
            self.assertEqual(report["passed_runs"], 0)
            for case in report["cases"]:
                self.assertEqual(case["model_attempt_count"], 1)
                self.assertEqual(case["model_return_count"], 0)
                self.assertEqual(case["model_attempts"][0]["status"], "error")
                self.assertEqual(case["error"]["type"], "ModelError")
                self.assertIn("生意不行", case["actual"][0]["input"])
            with patch("shop_assistant.acceptance.from_env", side_effect=ModelError("配置无效")), redirect_stderr(io.StringIO()):
                self.assertEqual(main(["--output", str(path), "--case", "main"]), 1)
            self.assertIn("configuration_error", json.loads(path.read_text()))
            with patch("shop_assistant.acceptance.from_env", return_value=TestProvider()), redirect_stdout(io.StringIO()):
                self.assertEqual(main(["--output", str(path), "--case", "主线"]), 0)


if __name__ == "__main__":
    unittest.main()
