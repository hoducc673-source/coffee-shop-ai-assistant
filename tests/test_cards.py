import unittest
from copy import deepcopy
from dataclasses import replace
from unittest.mock import patch

from shop_assistant.cards import card_options, render_card
from shop_assistant.data import AFTERNOON, PERIOD_A, PERIOD_B, PRODUCT, STORE, build_dataset
from shop_assistant.provenance import verify_number_provenance
from shop_assistant.runtime import ToolRun


FUNNEL = dict(store=STORE, product=PRODUCT, channel="外卖", period_a=PERIOD_A,
              period_b=PERIOD_B, time_window=AFTERNOON)


def _investigate(scenario):
    run = ToolRun(build_dataset(scenario))
    run.call("funnel_and_supply", **FUNNEL)
    return run


def _card(run, action):
    options = card_options(run, action)
    return render_card(run, action, {name: list(options[name]) for name in ("facts", "steps")})


def _coupon(run, value, margin=10):
    return run.call("coupon_breakeven", coupon_value=value, cups_now=150,
                    margin_per_cup=margin, visits=1000, trial_days=3)


class ActionCardTests(unittest.TestCase):
    def assert_references(self, card, run):
        for fact in card["facts"]:
            ref = fact["evidence_ref"]
            record = run.records[ref["record_index"]]
            self.assertEqual((ref["run_id"], ref["tool"]), (run.run_id, record["name"]))
            value = record
            for token in ref["path"].strip("/").split("/"):
                value = value[int(token)] if isinstance(value, list) else value[token]
            self.assertEqual(value, fact["value"])
        self.assertEqual(verify_number_provenance(card["text"], run.records), [])

    def test_supply_estimate_scope_and_selected_optional_steps(self):
        run = _investigate("A")
        card = _card(run, "supply")
        self.assert_references(card, run)
        self.assertIn("15:30", card["text"])
        self.assertIn("约 50 杯", card["text"])
        self.assertIn("若恢复可售", card["text"])
        self.assertNotIn("元", card["text"])
        options = card_options(run, "supply")
        selection = {"facts": options["required_facts"], "steps": options["required_steps"] + ["small_batch"]}
        short = render_card(run, "supply", selection)
        self.assertIn("若店员确认原料用完", short["text"])
        self.assertNotIn("对照后台上下架时间", short["text"])

    def test_mixed_and_missing_without_false_precision(self):
        mixed = _investigate("C")
        card = _card(mixed, "mixed")
        self.assert_references(card, mixed)
        self.assertIn("525 分钟", card["text"])
        self.assertIn("16 杯", card["text"])
        self.assertNotIn("元", card["text"])
        self.assertNotIn("opportunity", [f["key"] for f in card["facts"]])
        missing = _investigate("T2")
        card = _card(missing, "missing")
        self.assert_references(card, missing)
        self.assertIn("150 杯", card["text"])
        self.assertIn("覆盖率 0%", card["text"])

    def test_no_coupon_until_costs_and_latest_matching_comparison(self):
        run = _investigate("B")
        with self.assertRaises(ValueError):
            card_options(run, "coupon")
        for action in ("conversion", "unknown_cost", "not_funded"):
            card = _card(run, action)
            self.assert_references(card, run)
            self.assertNotIn("元", card["text"])
        _coupon(run, 2)
        first = _card(run, "coupon")
        self.assertIn("188 杯", first["text"])
        _coupon(run, 1)
        second = _card(run, "coupon")
        self.assert_references(second, run)
        self.assertIn("167 杯", second["text"])
        self.assertIn("17 杯", second["text"])
        self.assertIn("38 杯", second["text"])
        self.assertIn("900 元", second["text"])
        self.assertIn("实际贡献待记录", second["text"])
        refs = {f["key"]: f["evidence_ref"]["record_index"] for f in second["facts"]}
        coupon_records = [i for i, r in enumerate(run.records) if r["name"] == "coupon_breakeven"]
        self.assertEqual([refs["previous_threshold"], refs["threshold"]], coupon_records)
        _coupon(run, 3, margin=7)
        self.assertNotIn("previous_face", card_options(run, "coupon")["facts"])

    def test_infeasible_and_unreachable_threshold(self):
        run = _investigate("B")
        for amount in (10, 9):
            _coupon(run, amount)
            card = _card(run, "coupon")
            self.assert_references(card, run)
            self.assertIn("搁置", card["title"])
            self.assertNotIn("trial", [s["key"] for s in card["steps"]])

    def test_monitor_and_traffic_actions_follow_observed_changes(self):
        data = build_dataset("B")
        steady = ToolRun(data)
        steady.call("funnel_and_supply", **dict(FUNNEL, period_b=PERIOD_A))
        self.assert_references(_card(steady, "monitor"), steady)

        rows = tuple(replace(b, visits=19) if (b.product == PRODUCT and b.channel == "外卖"
                     and PERIOD_B[0] <= b.date <= PERIOD_B[1] and AFTERNOON[0] <= b.start < AFTERNOON[1])
                     else b for b in data.buckets)
        traffic = ToolRun(replace(data, buckets=rows))
        traffic.call("funnel_and_supply", **FUNNEL)
        card = _card(traffic, "traffic")
        self.assert_references(card, traffic)
        self.assertIn("760 次", card["text"])
        self.assertIn("review_traffic", [step["key"] for step in card["steps"]])

    def test_partial_zero_sales_coupon_does_not_project_returns(self):
        source = build_dataset("B")
        rows = tuple(replace(b, cups=0) if (b.product == PRODUCT and b.channel == "外卖"
                     and PERIOD_B[0] <= b.date <= PERIOD_B[1] and AFTERNOON[0] <= b.start < AFTERNOON[1])
                     else b for b in source.buckets)
        run = ToolRun(replace(source, buckets=rows))
        run.call("funnel_and_supply", **FUNNEL)
        for margin in (None, 10):
            rec = run.call("coupon_breakeven", coupon_value=2, cups_now=0, visits=1000, margin_per_cup=margin)
            self.assertEqual(rec["status"], "partial")
            card = _card(run, "coupon")
            self.assert_references(card, run)
            self.assertIn("参考时段成交 0 杯", card["text"])
            self.assertNotIn("元", card["text"])
            self.assertNotIn("trial", [s["key"] for s in card["steps"]])

    def test_rejects_injected_values_unlinked_data_and_stale_landings(self):
        run = _investigate("A")
        good = card_options(run, "supply")
        selected = {"facts": good["required_facts"], "steps": good["required_steps"]}
        for illegal in (dict(selected, text="实际损失 500 元"), dict(selected, facts=["opportunity"]),
                        dict(selected, steps=good["required_steps"] + ["trial"]),
                        dict(selected, facts=good["required_facts"] + ["fake_margin"]),
                        dict(selected, steps=["ask_shift", "ask_shift", "review_supply"])):
            with self.assertRaises(ValueError):
                render_card(run, "supply", illegal)
        for action in ("coupon", "mixed", "conversion", "missing", "failure"):
            with self.assertRaises(ValueError):
                card_options(run, action)
        run.records.append(deepcopy(_investigate("B").records[0]))
        with self.assertRaises(ValueError):
            card_options(run, "supply")

    def test_failure_keeps_observed_sales_and_recovery_supersedes_error(self):
        run = ToolRun(build_dataset("A"))
        run.call("sales_breakdown", store=STORE, product=PRODUCT, period_a=PERIOD_A, period_b=PERIOD_B,
                 group_by=["channel", "timeslot"])
        with patch("shop_assistant.runtime.funnel_and_supply", side_effect=TimeoutError("查询超时")):
            run.call("funnel_and_supply", **FUNNEL)
        card = _card(run, "failure")
        self.assert_references(card, run)
        self.assertIn("150 杯", card["text"])
        self.assertIn("retry", [s["key"] for s in card["steps"]])
        run.call("funnel_and_supply", **FUNNEL)
        with self.assertRaises(ValueError):
            _card(run, "failure")


if __name__ == "__main__":
    unittest.main()
