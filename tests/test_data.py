import json
import unittest
from collections import Counter
from dataclasses import FrozenInstanceError, replace

from shop_assistant.data import (
    AVAILABLE, SOLD_OUT, UNKNOWN, Dataset, PERIOD_A, PERIOD_B, PRODUCT,
    build_dataset, diff_snapshots, edit_bucket, remove_coverage,
)


class DataTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.samples = {scenario: build_dataset(scenario) for scenario in ("A", "B", "C", "D", "T2")}

    def focus(self, scenario, period=PERIOD_B):
        return [b for b in self.samples[scenario].buckets if b.product == PRODUCT
                and b.channel == "外卖" and period[0] <= b.date <= period[1]
                and "14:00" <= b.start < "16:00"]

    def test_store_and_product_totals_and_full_trading_hours(self):
        for scenario, sample in self.samples.items():
            per_day = Counter((b.product, b.channel, b.date) for b in sample.buckets)
            self.assertEqual(len(per_day), 4 * 2 * 10)
            self.assertEqual(set(per_day.values()), {40})
            for period, totals in (
                (PERIOD_A, (900, 290, 520, 380)),
                (PERIOD_B, (838 if scenario == "C" else 848, 286, 518, 383)),
            ):
                products = Counter()
                groups = Counter()
                for b in sample.buckets:
                    if period[0] <= b.date <= period[1]:
                        products[b.product] += b.cups
                        if b.product == PRODUCT:
                            if b.channel == "堂食":
                                slot = "堂食"
                            elif b.start < "14:00":
                                slot = "上午"
                            elif b.start < "16:00":
                                slot = "午后"
                            else:
                                slot = "傍晚"
                            groups[slot] += b.cups
                self.assertEqual(products, dict(zip((PRODUCT, "桂花乌龙拿铁", "冰美式", "燕麦拿铁"), totals)))
                expected = ((300, 260, 200, 140) if period == PERIOD_A else
                            (298, 258, 140 if scenario == "C" else 150, 142))
                self.assertEqual(groups, dict(zip(("堂食", "上午", "午后", "傍晚"), expected)))

    def test_focus_funnel_and_expiry(self):
        for scenario, expected in (("A", (150, 450, 750, 250)), ("B", (150, 600, 1000, 0)),
                                   ("C", (140, 525, 875, 125))):
            focus = self.focus(scenario)
            baseline = self.focus(scenario, PERIOD_A)
            self.assertEqual([(b.cups, b.visits, b.availability) for b in baseline],
                             [(5, 25, AVAILABLE)] * 40)
            result = (sum(b.cups for b in focus), 15 * sum(b.availability == AVAILABLE for b in focus),
                      sum(b.visits for b in focus if b.availability == AVAILABLE),
                      sum(b.visits for b in focus if b.availability == SOLD_OUT))
            self.assertEqual(result, expected)
            coupon, = self.samples[scenario].promotions
            self.assertEqual((coupon.start_date, coupon.end_date), PERIOD_A)
            self.assertEqual((coupon.start_time, coupon.end_time, coupon.face_value,
                              coupon.merchant_funded), ("14:00", "16:00", 2, True))

    def test_missing_coverage_keeps_zeroes_and_partial_coverage(self):
        source = self.samples["A"]
        t2 = self.samples["T2"]
        self.assertEqual(remove_coverage(source), t2)
        changes = diff_snapshots(source, t2)
        self.assertEqual(len(changes["buckets"]), 40)
        for row in changes["buckets"]:
            self.assertEqual(set(row["before"]), {"availability"})
            self.assertEqual(row["after"], {"availability": UNKNOWN})
        self.assertEqual(sum(b.cups == 0 and b.visits == 25 for b in self.focus("T2")), 10)
        partial = remove_coverage(source, period=(PERIOD_B[0], PERIOD_B[0]),
                                  time_window=("15:45", "16:00"))
        self.assertEqual(len(diff_snapshots(source, partial)["buckets"]), 1)
        self.assertEqual(sum(b.availability == UNKNOWN for b in self.focus("B")), 0)

    def test_valid_edit_and_snapshot_diff(self):
        source = self.samples["A"]
        target = next(b for b in self.focus("A") if b.start == "14:00")
        edited = edit_bucket(source, date=target.date, start=target.start, cups=3)
        diff = diff_snapshots(source, edited)
        json.dumps(diff, allow_nan=False)
        change, = diff["buckets"]
        self.assertEqual((change["before"], change["after"]), ({"cups": 5}, {"cups": 3}))
        self.assertEqual(sum(b.cups for b in edited.buckets), sum(b.cups for b in source.buckets) - 2)
        self.assertEqual(diff["promotions"], {"removed": [], "added": []})
        with self.assertRaises(FrozenInstanceError):
            target.cups = 3

    def test_edit_validation(self):
        source = self.samples["A"]
        for changes in ({"cups": -1}, {"cups": True}, {"cups": 26}, {"visits": -1},
                        {"availability": "absent"}, {"availability": SOLD_OUT}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                edit_bucket(source, date=PERIOD_B[0], start="14:00", **changes)
        with self.assertRaises(KeyError):
            edit_bucket(source, date="2026-11-22", start="14:00", cups=0)
        with self.assertRaises(ValueError):
            Dataset(source.buckets + (source.buckets[0],), ())

    def test_a_to_b_diff_and_added_removed_records(self):
        source = self.samples["A"]
        diff = diff_snapshots(source, self.samples["B"])
        self.assertEqual(len(diff["buckets"]), 40)
        self.assertEqual(sum("availability" in change["after"] for change in diff["buckets"]), 10)
        self.assertFalse(any("visits" in change["after"] for change in diff["buckets"]))
        row = self.focus("A")[0]
        reduced = Dataset((row,), ())
        empty = Dataset((), ())
        self.assertIsNone(diff_snapshots(empty, reduced)["buckets"][0]["before"])
        self.assertIsNone(diff_snapshots(reduced, empty)["buckets"][0]["after"])
        coupon = replace(source.promotions[0], face_value=1)
        promo_diff = diff_snapshots(source, Dataset(source.buckets, (coupon,)))["promotions"]
        self.assertEqual(promo_diff["removed"][0]["face_value"], 2)
        self.assertEqual(promo_diff["added"][0]["face_value"], 1)

    def test_sample_d_and_delivery_65_percent_calibration(self):
        from shop_assistant.analytics import funnel_and_supply
        from shop_assistant.data import STORE
        from shop_assistant.rules import assess_funnel

        for scenario, sample in self.samples.items():
            period_a = [b for b in sample.buckets if PERIOD_A[0] <= b.date <= PERIOD_A[1]]
            total_a = sum(b.cups for b in period_a)
            delivery_a = sum(b.cups for b in period_a if b.channel == "外卖")
            self.assertEqual((delivery_a, total_a), (1359, 2090), scenario)
            self.assertAlmostEqual(delivery_a / total_a, 1359 / 2090)

        d_ds = self.samples["D"]
        self.assertEqual(d_ds.promotions, ())
        funnel_d = funnel_and_supply(d_ds, STORE, PRODUCT, "外卖", PERIOD_A, PERIOD_B, "14:00-16:00")
        self.assertEqual(funnel_d["current"]["cups_sold"], 150)
        self.assertEqual(funnel_d["current"]["total_visits"], 750)
        self.assertEqual(funnel_d["current"]["available_minutes"], 600)
        self.assertEqual(funnel_d["current"]["conv_per_100_avail_visits"], 20.0)
        assess_d = assess_funnel(funnel_d)
        self.assertEqual(assess_d["anomalies"], ["traffic"])
        self.assertEqual(assess_d["next_action"], "check_traffic_change")


if __name__ == "__main__":
    unittest.main()
