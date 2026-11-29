import unittest
from dataclasses import replace
from itertools import combinations

from shop_assistant.analytics import funnel_and_supply, sales_breakdown
from shop_assistant.data import (
    AFTERNOON, PERIOD_A, PERIOD_B, PRODUCT, STORE, build_dataset, edit_bucket,
)


def funnel(dataset, period_a=PERIOD_A, period_b=PERIOD_B, window=AFTERNOON):
    return funnel_and_supply(dataset, STORE, PRODUCT, "外卖", period_a, period_b, window)


class AnalyticsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a = build_dataset("A")

    def test_breakdown_reconciles_across_all_dimension_combinations(self):
        for size in range(4):
            for dims in combinations(("product", "channel", "timeslot"), size):
                with self.subTest(dims=dims):
                    groups = sales_breakdown(self.a, STORE, None, PERIOD_A, PERIOD_B, dims)["groups"]
                    self.assertEqual(sum(g["cups_a"] for g in groups), 2090)
                    self.assertEqual(sum(g["cups_b"] for g in groups), 2035)
                    self.assertEqual([g["change"] for g in groups], sorted(g["change"] for g in groups))
        group = sales_breakdown(self.a, STORE, None, PERIOD_A, PERIOD_B, ["product"])["groups"][0]
        self.assertEqual((group["product"], group["change"]), (PRODUCT, -52))
        groups = sales_breakdown(self.a, STORE, PRODUCT, PERIOD_A, PERIOD_B, ["channel", "timeslot"])["groups"]
        self.assertEqual((groups[0]["timeslot"], groups[0]["change_pct"]), ("14:00–16:00", -25))
        self.assertIn(("堂食", "全天"), [(row["channel"], row["timeslot"]) for row in groups])

    def test_sample_metrics_and_recoverable_opportunity(self):
        for sample, minutes, visits, rate, estimate, historical in (
            ("A", 450, 750, 20, 50, 20), ("B", 600, 1000, 15, 0, None),
            ("C", 525, 875, 16, None, 20),
        ):
            with self.subTest(sample=sample):
                result = funnel(build_dataset(sample))
                old, new = result["baseline"], result["current"]
                self.assertEqual((old["available_minutes"], old["cups_sold"]), (600, 200))
                self.assertEqual(new["available_minutes"], minutes)
                self.assertEqual(new["available_visits"], visits)
                self.assertEqual(new["unavailable_visits"], 1000 - visits)
                self.assertEqual(new["conv_per_100_avail_visits"], rate)
                self.assertEqual(new["cups_per_avail_hour"], rate)
                self.assertEqual(new["baseline_conv_in_sold_out_window"], historical)
                self.assertEqual(result["estimated_recoverable_cups"]["value"], estimate)
                self.assertTrue(result["estimated_recoverable_cups"]["is_estimate"])
                self.assertEqual(result["estimated_recoverable_cups_per_day"]["value"],
                                 estimate / 5 if estimate is not None else None)
                self.assertEqual(new["log_coverage"], 1)
                self.assertIsNone(new["missing_reason"])
                self.assertEqual(old["promotions"][0]["end_date"], PERIOD_A[1])
                self.assertEqual(new["promotions"], [])
                if sample == "C":
                    self.assertEqual(new["sold_out_windows"][0], {
                        "date": PERIOD_B[0], "start": "15:45", "end": "16:00",
                    })

    def test_non_focus_product_off_peak_edit_reaches_store_total(self):
        params = dict(date=PERIOD_B[0], start="19:45", product="冰美式", channel="堂食")
        original = next(b for b in self.a.buckets if b.date == params["date"] and b.start == params["start"]
                        and b.product == params["product"] and b.channel == params["channel"])
        changed = edit_bucket(self.a, **params, cups=original.cups + 1)
        total = sales_breakdown(changed, STORE, None, PERIOD_A, PERIOD_B, [])["groups"][0]
        product = sales_breakdown(changed, STORE, "冰美式", PERIOD_A, PERIOD_B, [])["groups"][0]
        self.assertEqual((total["cups_b"], product["cups_b"]), (2036, 519))

    def test_gap_preserves_orders_and_merges_windows(self):
        partial = edit_bucket(self.a, date=PERIOD_B[0], start="15:00", availability="unknown")
        for dataset, reason, ratio in [(partial, "partial_log_missing", 39 / 40),
                                       (build_dataset("T2"), "full_log_missing", 0)]:
            with self.subTest(reason=reason):
                result = funnel(dataset)
                new = result["current"]
                self.assertEqual((new["cups_sold"], new["total_visits"]), (150, 1000))
                self.assertEqual((new["missing_reason"], new["log_coverage"]), (reason, ratio))
                for key in ("available_minutes", "available_visits", "unavailable_visits", "sold_out_windows",
                            "conv_per_100_avail_visits", "cups_per_avail_hour", "baseline_conv_in_sold_out_window"):
                    self.assertIsNone(new[key])
                self.assertIsNone(result["estimated_recoverable_cups"]["value"])
                if ratio == 0:
                    self.assertEqual(len(new["missing_windows"]), 5)
                    self.assertEqual(new["missing_windows"][0]["end"], "16:00")
                self.assertEqual(new["missing_bucket_windows"], [])

    def test_deleted_record_distinct_from_zero_orders_and_unknown_log(self):
        key = (STORE, PRODUCT, "外卖", PERIOD_B[0], "14:00")
        reduced = replace(self.a, buckets=tuple(row for row in self.a.buckets if row.key != key))
        results = funnel(reduced)["current"]
        self.assertIsNone(results["cups_sold"])
        self.assertEqual(results["observed_cups"], 145)
        self.assertIsNone(results["total_visits"])
        self.assertEqual(results["observed_visits"], 975)
        self.assertEqual(len(results["missing_bucket_windows"]), 1)
        changed = sales_breakdown(reduced, STORE, PRODUCT, PERIOD_A, PERIOD_B, ["timeslot"])["groups"]
        self.assertIsNone(next(g for g in changed if g["timeslot"] == "14:00–16:00")["change"])
        empty = funnel(self.a, window=("15:30", "16:00"))["current"]
        self.assertEqual((empty["cups_sold"], empty["available_visits"]), (0, 0))
        self.assertIsNone(empty["conv_per_100_avail_visits"])
        self.assertIsNone(empty["missing_reason"])

    def test_estimate_uses_previous_same_weekday_and_quarter(self):
        # Only one current quarter has more traffic, and its matched historical rate changed.
        changed = edit_bucket(self.a, date=PERIOD_A[0], start="15:45", cups=10)
        changed = edit_bucket(changed, date=PERIOD_B[0], start="15:45", visits=50)
        result = funnel(changed)
        self.assertEqual(result["estimated_recoverable_cups"]["value"], 65)
        self.assertEqual(result["current"]["baseline_conv_in_sold_out_window"], 22)
        # Unknown or zero-denominator historical quarters cannot justify an opportunity estimate.
        for edits in ({"availability": "unknown"}, {"visits": 0, "cups": 0}):
            altered = edit_bucket(changed, date=PERIOD_A[0], start="15:45", **edits)
            self.assertIsNone(funnel(altered)["estimated_recoverable_cups"]["value"])

    def test_weekends_and_activity_windows(self):
        # Expanding through Sunday does not add two days of missing weekday logs.
        result = funnel(self.a, period_b=(PERIOD_B[0], "2026-11-29"))
        self.assertEqual((result["current"]["log_coverage"], result["current"]["cups_sold"]), (1, 150))
        self.assertEqual(funnel(self.a, window=("16:00", "16:15"))["baseline"]["promotions"], [])
        self.assertEqual(funnel(self.a, window=("13:45", "14:15"))["baseline"]["promotions"][0]["face_value"], 2)

    def test_invalid_queries(self):
        for dims in (["channel", "channel"], ["bogus"], "timeslot"):
            with self.assertRaises(ValueError):
                sales_breakdown(self.a, STORE, PRODUCT, PERIOD_A, PERIOD_B, dims)
        for window in (("15:15", "15:00"), ("14:04", "16:00")):
            with self.assertRaises(ValueError):
                funnel(self.a, window=window)


if __name__ == "__main__":
    unittest.main()
