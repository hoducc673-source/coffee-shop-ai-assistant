"""商家全额承担、每杯用一张券时的单品贡献测算。"""

from decimal import Decimal, InvalidOperation, ROUND_CEILING


def _nonnegative_number(name, value):
    try:
        number = Decimal(str(value))
    except (InvalidOperation, ValueError):
        raise ValueError(f"{name} 必须是有效数值") from None
    if not number.is_finite() or number < 0:
        raise ValueError(f"{name} 必须是非负有限数")
    return number


def _count(name, value, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} 必须是至少为 {minimum} 的整数")
    return value


def coupon_breakeven(cups_now, margin_per_cup, coupon_value, visits, days=5, trial_days=3):
    """只测算追平无券贡献的门槛。margin_per_cup 是扣券前单杯贡献。"""
    _count("cups_now", cups_now)
    _count("visits", visits)
    _count("days", days, 1)
    _count("trial_days", trial_days, 1)
    face = _nonnegative_number("coupon_value", coupon_value)
    assumptions = ["每杯使用一张券", "券面由商家全额承担", "门槛按相同访问量测算",
                   "试券参考值按基准日均贡献折算"]
    result = {
        "feasible": None, "reachable_at_current_traffic": None, "reason": None,
        "period_days": days, "trial_days": trial_days,
        "baseline_contribution": None,
        "baseline_daily_contribution": None, "post_coupon_margin": None,
        "breakeven_cups": None, "extra_cups_needed": None,
        "breakeven_conv_per_100": None, "coupon_cost_if_flat": None,
        "trial_baseline_contribution": None, "trial_breakeven_cups": None,
        "trial_actual_contribution": None,
        "trial_status": "pending", "assumptions": assumptions,
    }
    if margin_per_cup is None:
        result["reason"] = "no_current_sales" if cups_now == 0 else "missing_margin"
        return result

    # A loss-making item is a valid input. More discounted sales cannot fix its margin.
    try:
        margin = Decimal(str(margin_per_cup))
    except (InvalidOperation, ValueError):
        raise ValueError("margin_per_cup 必须是有限数") from None
    if not margin.is_finite():
        raise ValueError("margin_per_cup 必须是有限数")
    baseline = margin * cups_now
    daily = baseline / days
    trial_baseline = daily * trial_days
    discounted_margin = margin - face
    result.update(
        feasible=discounted_margin > 0,
        post_coupon_margin=float(discounted_margin),
        baseline_contribution=float(baseline),
        baseline_daily_contribution=float(daily),
        coupon_cost_if_flat=float(face * cups_now),
        trial_baseline_contribution=float(trial_baseline),
    )
    if cups_now == 0:
        result.update(feasible=None, reason="no_current_sales")
        return result
    if discounted_margin <= 0:
        result["reason"] = "nonpositive_post_coupon_margin"
        return result
    cups = int((baseline / discounted_margin).to_integral_value(rounding=ROUND_CEILING))
    result["breakeven_cups"] = cups
    result["trial_breakeven_cups"] = int((trial_baseline / discounted_margin).to_integral_value(rounding=ROUND_CEILING))
    result["extra_cups_needed"] = cups - cups_now
    result["breakeven_conv_per_100"] = cups * 100 / visits if visits else None
    # The simulated funnel allows at most one cup per visit.
    result["reachable_at_current_traffic"] = cups <= visits
    if cups > visits:
        result.update(feasible=False, reason="insufficient_current_traffic")
    return result
