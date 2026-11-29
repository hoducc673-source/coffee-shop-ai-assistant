"""Analytics over observed quarter-hour records; all public results are JSON-compatible."""

from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import date, timedelta
from .rules import DEFAULT_DECLINE_THRESHOLD, assess_funnel


DIMENSIONS = ("product", "channel", "timeslot")
QUARTER = 15


def _workdays(period):
    if not isinstance(period, (list, tuple)) or len(period) != 2:
        raise ValueError("日期范围应包含开始和结束日期")
    first, last = (date.fromisoformat(day) for day in period)
    if last < first:
        raise ValueError("结束日期早于开始日期")
    days = []
    day = first
    while day <= last:
        if day.weekday() < 5:
            days.append(day.isoformat())
        day += timedelta(days=1)
    if not days:
        raise ValueError("所选范围内没有工作日")
    return days


def _minute(clock):
    hour, minute = map(int, clock.split(":"))
    if not (0 <= hour <= 24 and 0 <= minute < 60) or (hour == 24 and minute):
        raise ValueError("无效的时刻")
    return 60 * hour + minute


def _clock(minute):
    return f"{minute // 60:02d}:{minute % 60:02d}"


def _bounds(window):
    if isinstance(window, str):
        window = window.replace("–", "-").split("-")
    if not isinstance(window, (list, tuple)) or len(window) != 2:
        raise ValueError("时段应包含开始和结束时刻")
    start, end = map(_minute, window)
    if start >= end or start % QUARTER or end % QUARTER:
        raise ValueError("时段须按 15 分钟对齐，且结束晚于开始")
    return start, end


def _timeslot(row):
    if row.channel == "堂食":
        return "全天"
    if "10:00" <= row.start < "14:00":
        return "10:00–14:00"
    if "14:00" <= row.start < "16:00":
        return "14:00–16:00"
    if "16:00" <= row.start < "20:00":
        return "16:00–20:00"
    return "其他时段"


def _ratio(top, bottom, scale):
    return round(top / bottom * scale, 6) if bottom else None


def sales_breakdown(dataset, store, product, period_a, period_b, group_by):
    """Compare recorded weekday sales. A missing group or zero base has no percent change."""
    if not isinstance(group_by, (tuple, list)) or len(group_by) != len(set(group_by)):
        raise ValueError("分组须为不重复的维度列表")
    if not set(group_by).issubset(DIMENSIONS):
        raise ValueError("可按 product、channel、timeslot 分组")

    days_a, days_b = set(_workdays(period_a)), set(_workdays(period_b))
    schedules = defaultdict(set)
    sums_a, sums_b, counts_a, counts_b = Counter(), Counter(), Counter(), Counter()
    for row in dataset.buckets:
        if row.store != store or (product is not None and row.product != product):
            continue
        if row.date not in days_a and row.date not in days_b:
            continue
        key = tuple(_timeslot(row) if dim == "timeslot" else getattr(row, dim)
                    for dim in group_by)
        schedules[key].add((row.product, row.channel, row.start))
        if row.date in days_a:
            sums_a[key] += row.cups
            counts_a[key] += 1
        if row.date in days_b:
            sums_b[key] += row.cups
            counts_b[key] += 1

    groups = []
    for key in sorted(schedules):
        slots = len(schedules[key])
        old = sums_a[key] if counts_a[key] == slots * len(days_a) else None
        new = sums_b[key] if counts_b[key] == slots * len(days_b) else None
        change = new - old if old is not None and new is not None else None
        groups.append({
            **dict(zip(group_by, key)), "cups_a": old, "cups_b": new,
            "observed_cups_a": sums_a.get(key), "observed_cups_b": sums_b.get(key),
            "change": change, "change_pct": _ratio(change, old, 100) if change is not None else None,
        })
    groups.sort(key=lambda group: (group["change"] is None, group["change"]))
    return {"groups": groups}


def _windows(keys):
    """Merge consecutive quarter-hour keys within each individual date."""
    windows = []
    for day, start in sorted(keys):
        end = _clock(_minute(start) + QUARTER)
        if windows and windows[-1]["date"] == day and windows[-1]["end"] == start:
            windows[-1]["end"] = end
        else:
            windows.append({"date": day, "start": start, "end": end})
    return windows


def _summary(rows, days, start, end, promotions):
    expected = {(day, _clock(t)) for day in days for t in range(start, end, QUARTER)}
    present = {key: rows[key] for key in expected if key in rows}
    known = {key for key, row in present.items() if row.availability != "unknown"}
    missing = expected - known
    sold_out = {key for key, row in present.items() if row.availability == "sold_out"}
    available = [row for row in present.values() if row.availability == "available"]
    observed_cups = sum(row.cups for row in present.values())
    observed_visits = sum(row.visits for row in present.values())
    available_visits = sum(row.visits for row in available)
    minutes = len(available) * QUARTER
    missing_reason = None
    if missing:
        missing_reason = "partial_log_missing" if known else "full_log_missing"
    active_promotions = [
        asdict(promo) for promo in promotions
        if any(promo.start_date <= day <= promo.end_date for day in days)
        and start < _minute(promo.end_time) and _minute(promo.start_time) < end
    ]
    result = {
        "cups_sold": observed_cups if len(present) == len(expected) else None,
        "total_visits": observed_visits if len(present) == len(expected) else None,
        "observed_cups": observed_cups if present else None,
        "observed_visits": observed_visits if present else None,
        "available_minutes": None if missing else minutes,
        "sold_out_windows": None if missing else _windows(sold_out),
        "available_visits": None if missing else available_visits,
        "unavailable_visits": None if missing else sum(present[key].visits for key in sold_out),
        "conv_per_100_avail_visits": None if missing else _ratio(observed_cups, available_visits, 100),
        "cups_per_avail_hour": None if missing else _ratio(observed_cups, minutes, 60),
        "baseline_conv_in_sold_out_window": None,
        "promotions": active_promotions,
        "log_coverage": len(known) / len(expected),
        "missing_reason": missing_reason,
        "missing_windows": _windows(missing),
        "missing_bucket_windows": _windows(expected - present.keys()),
    }
    return result, present, sold_out


def _recoverable(current, baseline, sold_out, complete):
    """Estimate each sold-out quarter using visits and its own previous-week rate."""
    if not complete:
        return None, None, "incomplete_logs"
    if not sold_out:
        return 0, None, None
    estimate, old_cups, old_visits = 0.0, 0, 0
    for day, clock in sorted(sold_out):
        previous_day = (date.fromisoformat(day) - timedelta(days=7)).isoformat()
        previous = baseline.get((previous_day, clock))
        if previous is None or previous.availability != "available" or not previous.visits:
            return None, None, "comparable_baseline_unavailable"
        estimate += current[(day, clock)].visits * previous.cups / previous.visits
        old_cups += previous.cups
        old_visits += previous.visits
    return round(estimate, 6), _ratio(old_cups, old_visits, 100), None


def funnel_and_supply(dataset, store, product, channel, period_a, period_b, time_window,
                     decline_threshold=DEFAULT_DECLINE_THRESHOLD):
    """Compute both sides using the same local weekday/time filter and full log coverage."""
    start, end = _bounds(time_window)
    days_a, days_b = _workdays(period_a), _workdays(period_b)
    dates = set(days_a + days_b)
    selector = (store, product, channel)
    rows = {}
    for row in dataset.buckets:
        if (row.store, row.product, row.channel) != selector or row.date not in dates:
            continue
        if not (start <= _minute(row.start) < end):
            continue
        if row.availability not in ("available", "sold_out", "unknown"):
            raise ValueError("可售状态须为 available、sold_out 或 unknown")
        key = (row.date, row.start)
        if key in rows:
            raise ValueError("同一时段存在重复明细")
        rows[key] = row
    promotions = [p for p in dataset.promotions if (p.store, p.product, p.channel) == selector]
    baseline, previous_rows, _ = _summary(rows, days_a, start, end, promotions)
    current, current_rows, sold_out = _summary(rows, days_b, start, end, promotions)
    value, historical_rate, reason = _recoverable(current_rows, previous_rows, sold_out,
                                                 not (baseline["missing_reason"] or current["missing_reason"]))
    current["baseline_conv_in_sold_out_window"] = historical_rate
    result = {"baseline": baseline, "current": current, "decline_threshold": decline_threshold}
    mixed = assess_funnel(result)["mixed_signals"]
    if mixed:
        value, reason = None, "mixed_signals"
    evidence = {
        "is_estimate": True,
        "attributable": reason is None and bool(sold_out),
        "mixed_signals": mixed,
        "source": "本期各售罄 15 分钟桶的访问 × 上周同星期、同时段可售时的购买率，再求和",
        "assumptions": ["恢复可售后购买率与对应历史时段相同", "仅估算该商品，未扣除跨商品替代"],
        "reason": reason,
    }
    # Only say a promotion ended when its recorded end predates the comparison.
    # A promotion present on both sides might also end partway through the second period.
    changes = []
    for promo in baseline["promotions"] + [p for p in current["promotions"] if p not in baseline["promotions"]]:
        if promo in baseline["promotions"] and promo["end_date"] < min(days_b):
            changes.append({**promo, "change": "ended"})
        elif min(days_b) <= promo["end_date"] <= max(days_b) and promo in current["promotions"]:
            changes.append({**promo, "change": "ends_in_current_period"})
        if promo not in baseline["promotions"] and promo in current["promotions"] and min(days_b) <= promo["start_date"]:
            changes.append({**promo, "change": "started"})
    result.update({
        "promotion_changes": changes,
        "mixed_signals": mixed,
        "estimated_recoverable_cups": {"value": value, **evidence},
        "estimated_recoverable_cups_per_day": {
            "value": round(value / len(days_b), 6) if value is not None else None,
            **evidence,
            "days": len(days_b),
        },
    })
    return result
