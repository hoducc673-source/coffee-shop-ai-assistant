import unittest

from shop_assistant.coupons import coupon_breakeven


class CouponTests(unittest.TestCase):
    def test_reference_and_live_change_of_face_value(self):
        for face, cups, extra in [(2, 188, 38), (1, 167, 17), (0, 150, 0), (3, 215, 65)]:
            with self.subTest(face=face):
                r = coupon_breakeven(150, 10, face, 1000)
                self.assertTrue(r["feasible"])
                self.assertEqual((r["breakeven_cups"], r["extra_cups_needed"]), (cups, extra))
                self.assertEqual(r["baseline_contribution"], 1500)
                self.assertEqual(r["coupon_cost_if_flat"], 150 * face)
                self.assertEqual(r["trial_baseline_contribution"], 900)
                self.assertEqual((r["period_days"], r["trial_days"]), (5, 3))
                self.assertEqual(r["trial_status"], "pending")
                self.assertIsNone(r["trial_actual_contribution"])
                margin = r["post_coupon_margin"]
                self.assertGreaterEqual(r["trial_breakeven_cups"] * margin, 900)
                self.assertLess((r["trial_breakeven_cups"] - 1) * margin, 900)
                self.assertLess((cups - 1) * margin, 1500)
                self.assertGreaterEqual(cups * margin, 1500)

    def test_r3_missing_or_nonpositive_margin(self):
        missing = coupon_breakeven(150, None, 2, 1000)
        self.assertIsNone(missing["feasible"])
        self.assertEqual(missing["reason"], "missing_margin")
        for field in ("breakeven_cups", "coupon_cost_if_flat", "trial_baseline_contribution"):
            self.assertIsNone(missing[field])
        for margin in (2, 1, 0, -1):
            with self.subTest(margin=margin):
                r = coupon_breakeven(150, margin, 2, 1000)
                self.assertFalse(r["feasible"])
                self.assertIsNone(r["breakeven_cups"])
                self.assertIsNone(r["breakeven_conv_per_100"])

    def test_zero_and_money_precision(self):
        self.assertIsNone(coupon_breakeven(0, 10, 2, 0)["breakeven_conv_per_100"])
        self.assertIsNone(coupon_breakeven(0, 10, 2, 1000)["breakeven_cups"])
        self.assertIsNone(coupon_breakeven(150, 10, 2, 0)["breakeven_conv_per_100"])
        self.assertEqual(coupon_breakeven(2, 0.30, 0.10, 10)["breakeven_cups"], 3)

    def test_three_actual_comparable_days_use_their_own_baseline(self):
        r = coupon_breakeven(90, 10, 2, 600, days=3, trial_days=3)
        self.assertEqual(r["breakeven_cups"], 113)
        self.assertEqual(r["trial_baseline_contribution"], 900)
        self.assertIsNone(r["trial_actual_contribution"])

    def test_volume_threshold_can_exceed_available_traffic(self):
        r = coupon_breakeven(90, 10, 9.9, 600)
        self.assertEqual(r["breakeven_cups"], 9000)
        self.assertFalse(r["feasible"])
        self.assertFalse(r["reachable_at_current_traffic"])
        self.assertEqual(r["reason"], "insufficient_current_traffic")

    def test_invalid_inputs(self):
        kwargs = dict(cups_now=150, margin_per_cup=10, coupon_value=2, visits=1000)
        for name, value in (("cups_now", -1), ("visits", True), ("days", 0),
                            ("trial_days", 0), ("coupon_value", -1),
                            ("margin_per_cup", float("nan")), ("coupon_value", float("inf"))):
            with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                coupon_breakeven(**{**kwargs, name: value})
