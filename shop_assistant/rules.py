"""可在模型调用前后运行的经营判断规则。"""

from decimal import Decimal

from .provenance import verify_number_provenance


DEFAULT_DECLINE_THRESHOLD = 0.10


def assess_funnel(funnel, decline_threshold=None):
    """R1/R2/R4/R6。供给、访问与转化按固定顺序检查，逐项保留未知值。"""
    if decline_threshold is None:
        decline_threshold = funnel.get("decline_threshold", DEFAULT_DECLINE_THRESHOLD)
    threshold = Decimal(str(decline_threshold))
    if not threshold.is_finite() or not 0 < threshold <= 1:
        raise ValueError("decline_threshold 应在 (0, 1] 范围内")
    checks = []
    anomalies = []
    before, after = funnel["baseline"], funnel["current"]
    for name, field in (("supply", "available_minutes"),
                        ("traffic", "total_visits"),
                        ("conversion", "conv_per_100_avail_visits")):
        previous, current = before[field], after[field]
        change = None
        if previous is None or current is None:
            status = "unknown"
        elif previous == 0:
            status = "no_positive_baseline"
        else:
            change = Decimal(str(current)) / Decimal(str(previous)) - 1
            status = "decline" if change <= -threshold else "within_threshold"
        if status == "decline":
            anomalies.append(name)
        checks.append({"name": name, "metric": field, "baseline": previous, "current": current,
                       "relative_change": float(change) if change is not None else None,
                       "relative_change_pct": float(change * 100) if change is not None else None,
                       "status": status})

    if before["missing_reason"] or after["missing_reason"]:
        action = "request_missing_records"
    elif "supply" in anomalies:
        action = "check_unavailable_reason"
    elif "traffic" in anomalies:
        action = "check_traffic_change"
    elif "conversion" in anomalies:
        action = "check_conversion_context"
    else:
        action = "review_comparability" if any(c["status"] in ("unknown", "no_positive_baseline")
                                                for c in checks) else "monitor"
    # In a mixed case present the review order, without assigning lost sales to a cause.
    return {"threshold_pct": float(threshold * 100), "checks": checks, "anomalies": anomalies,
            "next_action": action,
            "mixed_signals": len(anomalies) > 1,
            "recoverable_cups_estimate": (funnel.get("estimated_recoverable_cups")
                                         if action == "check_unavailable_reason" and anomalies == ["supply"]
                                         else None)}


def check_answer(text, tool_records, rewrite=None):
    """R5：给上层一次重写机会，保留最终仍未溯源的数字供界面标记。"""
    unmatched = verify_number_provenance(text, tool_records)
    attempts = 1
    if unmatched and rewrite is not None:
        text = rewrite(text, unmatched)
        attempts += 1
        unmatched = verify_number_provenance(text, tool_records)
    return {"text": text, "status": "未校验" if unmatched else "已校验",
            "unmatched": unmatched, "attempts": attempts}
