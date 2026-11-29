import unittest
from dataclasses import replace

from shop_assistant.analytics import funnel_and_supply
from shop_assistant.coupons import coupon_breakeven
from shop_assistant.data import AFTERNOON, PERIOD_A, PERIOD_B, PRODUCT, STORE, build_dataset, edit_bucket
from shop_assistant.provenance import verify_number_provenance as verify
from shop_assistant.rules import check_answer
from shop_assistant.runtime import ToolRun


P = dict(store=STORE, product=PRODUCT, channel="外卖", period_a=PERIOD_A, period_b=PERIOD_B,
         time_window=AFTERNOON)


class PhaseTwoEvidence(unittest.TestCase):
    def test_raw_and_derived_mixed_results_withhold_attribution(self):
        dataset = build_dataset("C")
        raw = funnel_and_supply(dataset, **P)
        self.assertTrue(raw["mixed_signals"])
        for field in ("estimated_recoverable_cups", "estimated_recoverable_cups_per_day"):
            self.assertEqual(raw[field]["reason"], "mixed_signals")
            self.assertFalse(raw[field]["attributable"])
            self.assertIsNone(raw[field]["value"])
        self.assertEqual(raw["current"]["baseline_conv_in_sold_out_window"], 20)
        run = ToolRun(dataset)
        run.call("sales_breakdown", store=STORE, product=PRODUCT, period_a=PERIOD_A,
                 period_b=PERIOD_B, group_by=["channel", "timeslot"])
        run.call("funnel_and_supply", **P)
        bad = "售罄导致少卖 25 杯，价格导致少卖 60 杯"
        self.assertEqual(verify(bad, run.records), ["25", "60"])
        self.assertEqual(check_answer(bad, run.records)["status"], "未校验")
        self.assertEqual(verify("因为提前售罄，所以少卖了六十杯。", run.records), ["60"])
        self.assertEqual(verify("本周总共少卖60杯，供给与转化都要核查。", run.records), [])
        self.assertEqual(verify("不能认定是售罄导致少卖60杯。", run.records), [])

    def test_round_only_qualified_estimates(self):
        dataset = edit_bucket(build_dataset("A"), date=PERIOD_B[0], start="15:45", visits=26)
        run = ToolRun(dataset)
        raw = run.call("funnel_and_supply", **P)["result"]
        self.assertEqual(raw["estimated_recoverable_cups"]["value"], 50.2)
        self.assertEqual(verify("单品一周有机会多卖约 50 杯", run.records), [])
        self.assertEqual(verify("单品有机会多卖 50 杯左右", run.records), [])
        self.assertEqual(verify("单品有机会多卖约 51 杯", run.records), ["51"])
        self.assertEqual(verify("单品一周可多卖 50 杯", run.records), ["50"])
        self.assertEqual(verify("日均约10.0杯", run.records), [])
        self.assertEqual(verify("日均约10.1杯", run.records), ["10.1"])
        # Do not round a factual rate down to a cup count without an estimate object.
        ordinary = [{"status": "success", "result": {"cups_per_avail_hour": 8.4}}]
        self.assertEqual(verify("约8杯", ordinary), ["8"])
        self.assertEqual(verify("约50元", run.records), ["50"])

    def test_assessment_source_and_percentages(self):
        run = ToolRun(build_dataset("A"))
        run.call("funnel_and_supply", **P)
        source, derived = run.records
        self.assertEqual(derived["kind"], "rule")
        self.assertEqual(derived["source_tool"], source["name"])
        self.assertIs(run.records[derived["source_record_index"]], source)
        self.assertEqual(derived["result"]["threshold_pct"], 10)
        self.assertEqual(derived["result"]["checks"][0]["relative_change_pct"], -25)
        self.assertEqual(verify("可售时长下降 25%，超过 10% 的异常阈值", run.records), [])
        self.assertEqual(verify("可售时长下降24%，阈值是11%", run.records), ["24%", "11%"])
        custom = ToolRun(build_dataset("C"))
        result = custom.call("funnel_and_supply", **P, decline_threshold=0.15)["result"]
        self.assertFalse(result["mixed_signals"])
        self.assertEqual(custom.records[-1]["result"]["anomalies"], ["conversion"])
        self.assertEqual(custom.records[-1]["result"]["threshold_pct"], 15)

    def test_timeout_retry_preserves_run_and_ledger(self):
        run = ToolRun(build_dataset("A"), faults={"funnel_and_supply": "timeout"})
        first = run.call("sales_breakdown", store=STORE, product=None, period_a=PERIOD_A,
                         period_b=PERIOD_B, group_by=["product"])
        fail = run.call("funnel_and_supply", **P)
        self.assertEqual((fail["status"], fail["result"], fail["error"]["type"]),
                         ("timeout", None, "TimeoutError"))
        self.assertEqual(len(run.records), 2)
        retry = run.call("funnel_and_supply", **P)
        self.assertEqual(retry["status"], "success")
        self.assertEqual(run.records[-1]["source_record_index"], 2)
        self.assertIs(first, run.records[0])
        self.assertEqual(set(r["run_id"] for r in run.records), {run.run_id})
        with self.assertRaises(ValueError):
            ToolRun(build_dataset("A"), faults={"funnel_and_supply": "oops"})

    def test_promotion_evidence_boundaries_and_zero_sales(self):
        dataset = build_dataset()
        changes = funnel_and_supply(dataset, **P)["promotion_changes"]
        self.assertEqual([(p["face_value"], p["change"], p["end_date"]) for p in changes],
                         [(2, "ended", PERIOD_A[1])])
        # Promotion expires on Wednesday, before the end of the baseline week.
        earlier = replace(dataset.promotions[0], end_date="2026-11-18")
        changes = funnel_and_supply(replace(dataset, promotions=(earlier,)), **P)["promotion_changes"]
        self.assertEqual(changes[0]["end_date"], "2026-11-18")
        self.assertEqual(funnel_and_supply(dataset, **dict(P, time_window=("16:00", "18:00")))
                         ["promotion_changes"], [])
        zero = coupon_breakeven(0, 10, 2, 1000)
        self.assertEqual(zero["reason"], "no_current_sales")
        self.assertIsNone(zero["feasible"])
        self.assertIsNone(zero["breakeven_cups"])
        self.assertEqual(zero["baseline_contribution"], 0)
