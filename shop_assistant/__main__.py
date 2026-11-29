"""Run the first-stage acceptance walkthrough or export its raw simulated records."""

import argparse
import json
from dataclasses import asdict

from .data import AFTERNOON, PERIOD_A, PERIOD_B, PRODUCT, STORE
from .data import build_dataset, diff_snapshots, edit_bucket, remove_coverage
from .rules import assess_funnel, check_answer
from .runtime import ToolRun


def _call(run, name, **params):
    record = run.call(name, **params)
    if record["status"] == "error":
        raise RuntimeError(f"{name}: {record['error']}")
    return record["result"]


def _inspect(run):
    result = _call(run, "funnel_and_supply", store=STORE, product=PRODUCT, channel="外卖",
                   period_a=PERIOD_A, period_b=PERIOD_B, time_window=AFTERNOON)
    return result, assess_funnel(result)


def walkthrough():
    snapshots = {name: build_dataset(name) for name in ("A", "B", "C", "T2")}
    report = {"source": "模拟记录；本地工具实算", "scenarios": {},
              "a_to_b_diff": diff_snapshots(snapshots["A"], snapshots["B"])}
    for name, snapshot in snapshots.items():
        run = ToolRun(snapshot)
        filters = dict(store=STORE, period_a=PERIOD_A, period_b=PERIOD_B)
        _call(run, "sales_breakdown", **filters, product=None, group_by=["product"])
        _call(run, "sales_breakdown", **filters, product=PRODUCT, group_by=["channel", "timeslot"])
        result, assessment = _inspect(run)
        entry = {"assessment": assessment, "current": result["current"], "records": run.records}
        if name == "A":
            total = result["estimated_recoverable_cups"]["value"]
            daily = result["estimated_recoverable_cups_per_day"]["value"]
            start = result["current"]["sold_out_windows"][0]["start"]
            card = (f"先别发券。查一下为什么每天 {start} 后顾客无法下单。"
                    f"若恢复可售后购买率与上周同时段一致，单品一周有机会多卖约 {total:g} 杯，"
                    f"日均约 {daily:g} 杯。先问当班店员，再决定是否提前备料。")
            entry["example_card"] = check_answer(card, run.records)
        if name == "B":
            # An explicit simulated owner response, only supplied during this scenario.
            owner = {"net_receipt_before_coupon": 18, "variable_cost": 8, "merchant_funded": True}
            entry["simulated_owner_input"] = owner
            entry["coupon_comparison"] = [
                _call(run, "coupon_breakeven", cups_now=result["current"]["cups_sold"],
                      margin_per_cup=owner["net_receipt_before_coupon"] - owner["variable_cost"],
                      visits=result["current"]["total_visits"], coupon_value=face, days=5, trial_days=3)
                for face in (2, 1)
            ]
        report["scenarios"][name] = entry

    # Change one observed sale, then remove Monday's availability evidence, not its sales.
    original = snapshots["B"]
    target = next(r for r in original.buckets if r.product == PRODUCT and r.channel == "外卖"
                  and r.date == PERIOD_B[0] and r.start == AFTERNOON[0])
    edited = edit_bucket(original, date=target.date, start=target.start, cups=target.cups + 1)
    masked = remove_coverage(edited, period=(target.date, target.date), time_window=AFTERNOON)
    changes = []
    for label, before, after in (("改单桶销量", original, edited), ("删除周一下午的覆盖", edited, masked)):
        run = ToolRun(after)
        result, assessment = _inspect(run)
        changes.append({"operation": label, "diff": diff_snapshots(before, after),
                        "current": result["current"], "assessment": assessment, "records": run.records})
    report["changes"] = changes
    return report


def _display(report):
    for name, entry in report["scenarios"].items():
        data = entry["current"]
        print(f"{name:>2} | {data['cups_sold']} 杯 | 总访问 {data['total_visits']} | "
              f"可售分钟 {data['available_minutes']} | 可售期间每百次访问售出 "
              f"{data['conv_per_100_avail_visits']} | {entry['assessment']['next_action']}")
    a = report["scenarios"]["A"]["example_card"]
    print(f"\nA 示例卡〔{a['status']}〕 {a['text']}")
    options = report["scenarios"]["B"]["coupon_comparison"]
    for face, option in zip((2, 1), options):
        print(f"B 模拟店主提供成本后：{face} 元券需 {option['breakeven_cups']} 杯，"
              f"比现状多 {option['extra_cups_needed']} 杯")
    print(f"试券三个下午参考贡献：{options[0]['trial_baseline_contribution']:g} 元；结果待记录。")
    for change in report["changes"]:
        data = change["current"]
        print(f"\n{change['operation']} | {len(change['diff']['buckets'])} 个桶改变 | "
              f"销量 {data['cups_sold']} | 访问 {data['total_visits']} | "
              f"日志覆盖率 {data['log_coverage']:.0%} | 可售分钟 {data['available_minutes']} | "
              f"可售期间每百次访问售出 {data['conv_per_100_avail_visits']}")
        if data["missing_windows"]:
            print(f"原因 {data['missing_reason']}，缺失时段 {data['missing_windows']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--json", action="store_true", help="输出完整真实工具记录和原始字段 diff")
    options.add_argument("--export-data", choices=["A", "B", "C", "T2"], help="输出完整 15 分钟模拟明细")
    args = parser.parse_args()
    if args.export_data:
        print(json.dumps(asdict(build_dataset(args.export_data)), ensure_ascii=False, indent=2))
        return
    report = walkthrough()
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    else:
        _display(report)


if __name__ == "__main__":
    main()
