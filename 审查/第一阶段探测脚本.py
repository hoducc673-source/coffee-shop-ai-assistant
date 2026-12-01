import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.dont_write_bytecode = True
from dataclasses import replace
from shop_assistant.data import *
from shop_assistant.data import Dataset
from shop_assistant.analytics import funnel_and_supply, sales_breakdown
from shop_assistant.coupons import coupon_breakeven
from shop_assistant.rules import assess_funnel
from shop_assistant.runtime import ToolRun
from shop_assistant.provenance import verify_number_provenance as V

P = dict(store=STORE, product=PRODUCT, channel="外卖", period_a=PERIOD_A, period_b=PERIOD_B, time_window=AFTERNOON)
F = dict(store=STORE, period_a=PERIOD_A, period_b=PERIOD_B)

def full_run(name_or_ds, coupon=False):
    ds = build_dataset(name_or_ds) if isinstance(name_or_ds, str) else name_or_ds
    r = ToolRun(ds)
    r.call("sales_breakdown", **F, product=None, group_by=["product"])
    r.call("sales_breakdown", **F, product=PRODUCT, group_by=["channel", "timeslot"])
    res = r.call("funnel_and_supply", **P)["result"]
    if coupon:
        for face in (2, 1):
            r.call("coupon_breakeven", cups_now=150, margin_per_cup=10, coupon_value=face, visits=1000)
    return r, res

def show(title, val):
    print(f"--- {title}: {val}")

# ===== 1. Provenance false negatives / positives =====
rA, resA = full_run("A")
rB, resB = full_run("B", coupon=True)
rC, resC = full_run("C")
cases = [
    ("A", rA, "上周 150 杯，本周 200 杯"),                      # semantic swap
    ("A", rA, "可售期间每百次访问从 20 降到 15"),              # 15 not in A? 
    ("A", rA, "发 2 元券每周白让利 300 元"),                    # 300 should be flagged in A
    ("A", rA, "连续五天下午 3:30 后都无法下单"),
    ("A", rA, "下午两点到四点少卖 50 杯，降幅 25%"),
    ("A", rA, "可售时长下降 25%，超过 10% 的异常阈值"),
    ("A", rA, "按三天试券"),
    ("A", rA, "11 月 23 日起"),
    ("A", rA, "多卖一杯"),
    ("C", rC, "售罄导致少卖 25 杯，价格导致少卖 35 杯"),          # R6 attribution
    ("C", rC, "售罄导致少卖 25 杯，价格导致少卖 60 杯"),
    ("B", rB, "每天 300 元，三个下午参考 900 元，2 元券需 188 杯，多卖 38 杯，每百次 18.8 杯"),
    ("B", rB, "1 元券需 167 杯，多卖 17 杯"),
    ("B", rB, "试券后达到每百次 19 杯，三天只多赚 12 元"),
]
for scen, run, text in cases:
    show(f"V[{scen}] {text}", V(text, run.records))

# rounding: make A estimate non-integer
ds = build_dataset("A")
ds2 = edit_bucket(ds, date=PERIOD_B[0], start="15:45", visits=26)
r2, res2 = full_run(ds2)
est = res2["estimated_recoverable_cups"]["value"]
show("non-integer estimate", est)
show("V rounding '约 50 杯'", V("单品一周有机会多卖约 50 杯", r2.records))
show("V rounding '约 50.2 杯'", V("单品一周有机会多卖约 50.2 杯", r2.records))

# ===== 2. R6 leakage: C exposes estimate in raw tool output =====
show("C raw estimated_recoverable_cups", resC["estimated_recoverable_cups"])
show("C assess recoverable", assess_funnel(resC)["recoverable_cups_estimate"])
show("C current conv vs baseline sold-out rate", (resC["current"]["conv_per_100_avail_visits"], resC["current"]["baseline_conv_in_sold_out_window"]))

# ===== 3. Promotions visibility =====
show("A current promotions", resA["current"]["promotions"])
show("A baseline promotions", resA["baseline"]["promotions"])

# ===== 4. A->B diff size =====
d = diff_snapshots(build_dataset("A"), build_dataset("B"))
show("A->B diff bucket count", len(d["buckets"]))
from collections import Counter
show("A->B diff field combos", Counter(tuple(sorted(c["after"].keys())) for c in d["buckets"]))

# ===== 5. Baseline-only gap and missing bucket rows =====
ds3 = edit_bucket(build_dataset("A"), date=PERIOD_A[0], start="14:00", availability="unknown")
res3 = funnel_and_supply(ds3, **P)
a3 = assess_funnel(res3)
show("baseline gap: current conv / action", (res3["current"]["conv_per_100_avail_visits"], a3["next_action"], res3["estimated_recoverable_cups"]["value"], res3["estimated_recoverable_cups"]["reason"]))
rows = tuple(b for b in build_dataset("B").buckets if not (b.product == PRODUCT and b.channel == "外卖" and b.date == PERIOD_B[0] and b.start == "14:00"))
ds4 = Dataset(rows, build_dataset("B").promotions)
res4 = funnel_and_supply(ds4, **P)
show("deleted row: cups_sold/observed/coverage/missing_bucket_windows", (res4["current"]["cups_sold"], res4["current"]["observed_cups"], res4["current"]["log_coverage"], res4["current"]["missing_bucket_windows"]))
r4 = ToolRun(ds4); rec = r4.call("funnel_and_supply", **P); show("deleted row status", rec["status"])

# ===== 6. Baseline sold out in same slot =====
ds5 = build_dataset("A")
for d_ in ("2026-11-16",):
    ds5 = edit_bucket(ds5, date=d_, start="15:45", cups=0, availability="sold_out")
res5 = funnel_and_supply(ds5, **P)
show("baseline sold-out in same slot -> estimate", (res5["estimated_recoverable_cups"]["value"], res5["estimated_recoverable_cups"]["reason"]))

# ===== 7. Coupon edges =====
for kw in [dict(cups_now=150, margin_per_cup=10, coupon_value=10, visits=1000),
           dict(cups_now=0, margin_per_cup=10, coupon_value=2, visits=1000),
           dict(cups_now=150, margin_per_cup=10, coupon_value=2, visits=0),
           dict(cups_now=150, margin_per_cup=10, coupon_value=1.5, visits=1000),
           dict(cups_now=150, margin_per_cup=-1, coupon_value=1, visits=1000)]:
    out = coupon_breakeven(**kw)
    show(f"coupon {kw}", {k: out[k] for k in ("feasible", "reason", "breakeven_cups", "extra_cups_needed", "breakeven_conv_per_100", "trial_baseline_contribution")})
r6 = ToolRun(build_dataset("T2"))
f6 = r6.call("funnel_and_supply", **P)["result"]
show("coupon with T2 cups (None?)", r6.call("coupon_breakeven", cups_now=f6["current"]["cups_sold"], margin_per_cup=10, coupon_value=2, visits=f6["current"]["total_visits"])["status"])

# ===== 8. Edit consistency guards =====
try:
    edit_bucket(build_dataset("B"), date=PERIOD_B[0], start="15:45", availability="sold_out")
    show("B set sold_out keeping cups", "ALLOWED (bad)")
except ValueError as e:
    show("B set sold_out keeping cups", f"rejected: {e}")

# ===== 9. Timing =====
import time
t = time.perf_counter(); build_dataset("A"); show("build_dataset ms", round((time.perf_counter() - t) * 1000, 1))
t = time.perf_counter(); full_run("A"); show("full run ms", round((time.perf_counter() - t) * 1000, 1))
