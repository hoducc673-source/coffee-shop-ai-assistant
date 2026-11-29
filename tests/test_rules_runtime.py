import json
import unittest
from unittest.mock import patch

from shop_assistant.__main__ import walkthrough
from shop_assistant.data import STORE, PRODUCT, AFTERNOON, PERIOD_A, PERIOD_B, build_dataset
from shop_assistant.provenance import verify_number_provenance
from shop_assistant.rules import assess_funnel, check_answer
from shop_assistant.runtime import ToolRun


class RuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a = build_dataset("A")
        cls.params = dict(store=STORE, product=PRODUCT, channel="外卖", period_a=PERIOD_A,
                          period_b=PERIOD_B, time_window=AFTERNOON)

    def test_r1_r2_r6_order_threshold_and_mixed_case(self):
        run = ToolRun(build_dataset("C"))
        result = run.call("funnel_and_supply", **self.params)["result"]
        rule = assess_funnel(result)
        self.assertEqual([c["name"] for c in rule["checks"]], ["supply", "traffic", "conversion"])
        self.assertEqual(rule["anomalies"], ["supply", "conversion"])
        self.assertTrue(rule["mixed_signals"])
        self.assertEqual(rule["next_action"], "check_unavailable_reason")
        self.assertIsNone(rule["recoverable_cups_estimate"])

        # Test an exact 10% decline and a user-configurable threshold on the same evidence.
        result["current"]["total_visits"] = 900
        self.assertIn("traffic", assess_funnel(result)["anomalies"])
        self.assertNotIn("traffic", assess_funnel(result, decline_threshold=0.11)["anomalies"])
        result["baseline"]["total_visits"] = 0
        self.assertEqual(assess_funnel(result)["checks"][1]["status"], "no_positive_baseline")

    def test_r4_failure_retry_and_independent_runs(self):
        run = ToolRun(self.a)
        group = ["product"]
        run.call("sales_breakdown", store=STORE, product=None, period_a=PERIOD_A,
                 period_b=PERIOD_B, group_by=group)
        group.clear()
        self.assertEqual(run.records[0]["params"]["group_by"], ["product"])
        with patch("shop_assistant.runtime.funnel_and_supply", side_effect=TimeoutError("模拟查询超时")):
            failed = run.call("funnel_and_supply", **self.params)
        self.assertEqual(failed["status"], "timeout")
        self.assertEqual(failed["error"]["type"], "TimeoutError")
        self.assertIsNone(failed["result"])
        run.call("funnel_and_supply", **self.params)
        self.assertEqual([r["status"] for r in run.records], ["success", "timeout", "success", "success"])
        self.assertEqual(run.records[0]["result"]["groups"][0]["change"], -52)
        later = ToolRun(build_dataset("T2"))
        partial = later.call("funnel_and_supply", **self.params)
        self.assertEqual(partial["status"], "partial")
        self.assertNotEqual(later.run_id, run.run_id)
        self.assertEqual(assess_funnel(partial["result"])["next_action"], "request_missing_records")
        self.assertEqual([r["name"] for r in later.records], ["funnel_and_supply", "assess_funnel"])
        self.assertEqual(run.call("coupon_breakeven", cups_now=150, margin_per_cup=None,
                                  coupon_value=2, visits=1000)["status"], "partial")

    def test_r5_exact_live_record_rejects_invented_500_and_180(self):
        run = ToolRun(self.a)
        run.call("funnel_and_supply", **self.params)
        good = "14:00 后共 1,000 次访问；下午 3:30 起售罄。参考率 20.0%，约 50 杯，日均约 10 杯。"
        self.assertEqual(verify_number_provenance(good, run.records), [])
        bad = "已经损失500元，应多备180杯。"
        self.assertEqual(verify_number_provenance(bad, run.records), ["500", "180"])
        revised = check_answer(bad, run.records, lambda text, unmatched: good)
        self.assertEqual((revised["status"], revised["attempts"]), ("已校验", 2))
        still_wrong = check_answer(bad, run.records, lambda text, unmatched: text)
        self.assertEqual((still_wrong["status"], still_wrong["attempts"]), ("未校验", 2))

    def test_walkthrough_recomputes_and_reports_actual_field_changes(self):
        report = walkthrough()
        json.dumps(report, allow_nan=False)
        a, b = (report["scenarios"][name] for name in ("A", "B"))
        self.assertEqual(a["example_card"]["status"], "已校验")
        self.assertNotIn("300", a["example_card"]["text"])
        self.assertNotIn("元", a["example_card"]["text"])
        self.assertEqual([r["params"]["coupon_value"] for r in b["records"]
                          if r["name"] == "coupon_breakeven"], [2, 1])
        edit, mask = report["changes"]
        self.assertEqual(len(edit["diff"]["buckets"]), 1)
        self.assertEqual(edit["diff"]["buckets"][0]["before"], {"cups": 4})
        self.assertEqual(edit["diff"]["buckets"][0]["after"], {"cups": 5})
        self.assertEqual(edit["current"]["conv_per_100_avail_visits"], 15.1)
        self.assertEqual(len(mask["diff"]["buckets"]), 8)
        self.assertEqual(mask["current"]["log_coverage"], 0.8)
        self.assertEqual(mask["current"]["missing_reason"], "partial_log_missing")
        self.assertEqual(mask["current"]["missing_windows"],
                         [{"date": PERIOD_B[0], "start": "14:00", "end": "16:00"}])
        self.assertEqual((mask["current"]["cups_sold"], mask["current"]["total_visits"]), (151, 1000))
        self.assertIsNone(mask["current"]["available_minutes"])
        self.assertIsNone(mask["current"]["conv_per_100_avail_visits"])
