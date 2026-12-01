import unittest

from shop_assistant.provenance import verify_number_provenance


class NumberProvenanceTest(unittest.TestCase):
    def setUp(self):
        self.record = {
            "name": "funnel_and_supply", "elapsed_ms": 731, "status": "success",
            "params": {"period_b": ["2026-11-23", "2026-11-27"],
                       "time_window": "14:00-16:00", "store_id": 487},
            "result": {
                "current": {"cups_sold": 150, "total_visits": 1000,
                            "conv_per_100_avail_visits": 20.0, "log_coverage": 1,
                            "sold_out_windows": [{"date": "2026-11-24",
                                                  "start": "15:30", "end": "16:00"}]},
                "estimated_recoverable_cups": {"value": 50, "is_estimate": True,
                                              "source": "来自15分钟明细"},
            },
        }

    def check(self, text, missing, records=None, *, extra_money=None):
        self.assertEqual(
            verify_number_provenance(text, [self.record] if records is None else records, extra_money=extra_money),
            missing,
        )

    def test_action_numbers_and_decimal_normalization(self):
        self.check("1，000 次访问、150 杯，每100次卖20杯；转化20.0%，预计可恢复50杯。", [])
        self.check("约 999 杯；重发后 8.5 元，仍称 999 杯。", ["999", "8.5"])

    def test_clocks_match_whole_and_accept_colloquial_time(self):
        self.check("14:00–16:00；15:30、下午 3：30、3:30、下午3点半、14–16 点。", [])
        self.check("下午三点半起，三个下午多赚一点。", [])
        self.check("下午四点一刻、三点三刻。", ["下午四点一刻", "三点三刻"])
        self.check("15:31、16:30、上午3:30、03:30、13–16点。",
                   ["15:31", "16:30", "上午3:30", "03:30", "13"])

    def test_written_business_numbers_and_currency_units(self):
        self.check("预计多卖五十杯，本周一百五十杯，转化率百分之二十。", [])
        self.check("已损失五百元，应加备一百八十杯，本周多赚150元。", ["500", "180", "150"])
        self.check("转化率百分之六十，预计多卖两千杯。", ["60%", "2000"])
        self.check("券面一元，试三天。", [], [{"status": "success", "params": {"coupon_value": 1, "trial_days": 3}}])

    def test_colloquial_kuai_approx_and_cross_unit_isolation(self):
        self.check("至少损失九百九十九块，少卖八百多杯。", ["999", "800"])
        self.check("大概亏损一千二块钱，少卖两百五杯。", ["1200", "250"])
        # Non-monetary classifier phrases, conditional "万一", and approximate day idioms must not be mangled into numbers.
        self.check("这一块问题先核实，大家一块看看。先花一两天排查，万一杯数一点没涨，预计多卖五十余杯。", [])
        self.check("观察三天，少卖一两杯。", ["3", "12"])
        # Confirmed 18 yuan receipt can authorize money expressions (including arithmetic in money parentheses), never cups/counts/minutes.
        self.check("单杯实收18元，实收18，每杯贡献10元（18 减 8），预计可售150杯。", [], extra_money=[18, 8, 10])
        # Chinese proportion "成" must be normalized and checked against run evidence; unrelated "成" idioms remain intact.
        self.check("本周销量跌了九成，或降了两成半。", ["90%"], [{"status": "success", "result": {"change_pct": -25.0}}])
        self.check("本周销量跌了九成。", ["90%"], [{"status": "success", "result": {"change_pct": -25.0}}])
        self.check("先看转化跌了两成，销量降了三成，一成不变的做法要改，万一成功。", [], [{"status": "success", "result": {"change_pct": -20.0, "cups_change_pct": -30.0}}])
        # extra_money=18 must NOT whitelist 18 cups or 18 visits.
        self.assertEqual(
            verify_number_provenance("本周售出18杯，访问18次，损失18元。", [self.record], extra_money=[18]),
            ["18"],
        )
        # Empty records still catch hallucinated counts/yuan.
        self.assertEqual(
            verify_number_provenance("本周售出18杯，可售150杯，损失九百九十九块。", [], extra_money=[18]),
            ["18", "150", "999"],
        )

    def test_dates_match_whole(self):
        self.check("2026年11月24日、11月24日、2026/11/27、11 月 24 号、11 月 24 到 27 号，请把 24 到 27 号补齐。", [])
        self.check("11 月 24 号，28 到 29 号。", ["28", "29"])
        self.check("2026-11-25、11月25日、11 月 25 号。", ["2026-11-25", "11月25日", "11 月 25 号"])

    def test_time_date_metadata_and_coverage_cannot_support_counts(self):
        self.check("3杯、14杯、15杯、30杯、2026杯、24杯、覆盖率100%、100杯、1元、731元、487杯。",
                   ["3", "14", "15", "30", "2026", "24", "100", "1", "731", "487"])
        self.check("增长100%，覆盖率20%。", ["100%", "20%"])

    def test_failure_partial_results_and_business_parameters(self):
        records = [
            {"status": "partial", "params": {"coupon_value": 2},
             "result": {"observed_cups": 250, "missing": None, "log_coverage": 0.5}},
            {"status": "error", "params": {"trial_days": 3}, "result": {"cups_sold": 888},
             "error": {"message": "错误 599"}},
        ]
        self.check("2元券、试3天、已观测250杯，日志覆盖率为50%。", [], records)
        self.check("售出888杯，剩599杯，共50杯，或0.5元。", ["888", "599", "50", "0.5"], records)

    def test_signed_changes_and_percentage_units(self):
        record = {"status": "success", "result": {"change": -52, "change_pct": -25.0}}
        self.check("变化−52，少卖了52杯，下降25%，变化 −25.0%。", [], [record])
        self.check("售出52杯，降幅52%，增加25杯。", ["52", "52%", "25"], [record])

    def test_prior_run_and_free_text_cannot_authorize_claims(self):
        self.check("150杯。", ["150"], [])
        record = {"status": "partial", "result": {"reason": "重试 777 次",
                                                  "source": "777", "is_estimate": True}}
        self.check("777杯，或1杯。", ["777", "1"], [record])

    def test_mixed_run_ids_are_rejected(self):
        with self.assertRaises(ValueError):
            verify_number_provenance("本周150杯", [
                dict(self.record, run_id="before"), dict(self.record, run_id="after"),
            ])


if __name__ == "__main__":
    unittest.main()
