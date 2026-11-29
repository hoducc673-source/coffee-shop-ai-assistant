"""Render a model's choice of facts and next steps from one tool run."""

from copy import deepcopy
from decimal import Decimal

from .rules import assess_funnel


TITLES = {
    "supply": "先别发券，先查顾客什么时候买不了。",
    "mixed": "有多个环节同时走弱，先处理最容易核实的一项。",
    "missing": "先补齐可售记录，再决定要不要发券。",
    "conversion": "能下单时成交也变少了，先查顾客为什么没有下单。",
    "coupon": "先算清发券要多卖多少，再决定试不试。",
    "traffic": "先查商品页访问为什么少了。",
    "monitor": "先观察下一个可比时段。",
    "failure": "这次查询失败，经营判断需要等查询恢复。",
    "unknown_cost": "先补充每杯实收、变动成本和券的承担方。",
    "not_funded": "先确认每张券实际由店里承担多少。",
}

# Code, section and wording are fixed. The model can select context-appropriate
# optional questions/actions and prioritize them within each section.
STEPS = {
    "ask_shift": ("下一步", "问当班店员，当时是缺料、交接时漏补，还是临时关单。"),
    "check_listing": ("下一步", "对照后台上下架时间与交接记录，核实当天现场发生了什么。"),
    "small_batch": ("下一步", "若店员确认原料用完，先提前备一小批，收档记下余料。"),
    "review_supply": ("复查", "看原售罄时段能否持续接单，并记录恢复出单与剩料情况。"),
    "check_traffic": ("下一步", "检查入口展示、营业时间和活动变化，先找访问减少的环节。"),
    "review_traffic": ("复查", "按同星期、同时段对照访问量，再看可售期间的成交。"),
    "check_conversion": ("下一步", "核对到手价、评价、出餐时间近期是否有变化。"),
    "review_conversion": ("复查", "在可售情况相近的时段再次比较每百次可售访问的成交杯数。"),
    "check_coupon_end": ("下一步", "核对优惠变更当天的客诉、到手价和订单，看看还有哪些因素同时改变。"),
    "log_gaps": ("下一步", "按缺口补上下架记录，保留当时的订单与访问。"),
    "requery": ("复查", "补齐后用同一商品、渠道和时段重新查询。"),
    "trial": ("下一步", "若愿意承担让利，可在同渠道的可比下午小范围试券，记下实际核销。"),
    "review_contribution": ("复查", "用试券期实收减去变动成本与商家实际承担的优惠，和无券参考贡献对照。实收若已扣券，避免重复扣减。"),
    "watch_variation": ("复查", "差额很小时，延长观察并核对客流、可售时间是否可比。"),
    "change_offer": ("下一步", "先搁置当前券额，改小券额或核实成本后重新测算。"),
    "record_sales": ("下一步", "先积累可比时段的成交与访问，再评估让利。"),
    "ask_cost": ("下一步", "确认扣券前单杯实收、原料包材成本，以及由谁承担每张券。"),
    "check_share": ("下一步", "查活动结算规则，确认商家实际承担的金额及每单使用条件。"),
    "reprice": ("复查", "按确认后的商家实际承担金额和单杯贡献重新算账。"),
    "observe": ("下一步", "保留当前经营安排，记录下一可比时段的订单、访问与可售情况。"),
    "review_window": ("复查", "对齐同星期、同渠道和营业时段再比较。"),
    "retry": ("下一步", "保留已查到的记录，稍后重试失败的查询。"),
    "review_retry": ("复查", "确认查询成功并核对覆盖范围后，再作经营判断。"),
}


def _number(value):
    """Keep the exact decimal used in the tool result, without rounding for display."""
    raw = format(Decimal(str(value)), "f")
    return raw.rstrip("0").rstrip(".") if "." in raw else raw


class _Catalog:
    def __init__(self, run, action):
        if action not in TITLES:
            raise ValueError("未知行动类型")
        if any(record.get("run_id") != run.run_id for record in run.records):
            raise ValueError("行动卡只能引用本轮记录")
        self.run = run
        self.title = TITLES[action]
        self.facts = {}
        self.steps = {}
        self.required_facts = []
        self.required_steps = []

    def fact(self, index, key, path, wording, required=True):
        record = self.run.records[index]
        value = record
        for part in path.strip("/").split("/"):
            value = value[int(part)] if isinstance(value, (list, tuple)) else value[part]
        display = _number(value) if isinstance(value, (int, float)) else value
        text = wording(value) if callable(wording) else wording.format(display)
        self.facts[key] = {
            "key": key, "text": text, "value": deepcopy(value),
            "evidence_ref": {"run_id": self.run.run_id, "record_index": index,
                             "tool": record["name"], "path": path},
        }
        if required:
            self.required_facts.append(key)

    def actions(self, required, optional=()):
        self.required_steps.extend(required)
        for key in (*required, *optional):
            section, text = STEPS[key]
            self.steps[key] = {"key": key, "section": section, "text": text}


def _period_metrics(card, index, metric, kind, label, unit, required=True):
    summary = card.run.records[index]["result"]
    for period, when in (("baseline", "上期"), ("current", "本期")):
        if summary[period][metric] is not None:
            card.fact(index, f"{kind}_{period}", f"/result/{period}/{metric}",
                      when + label + " {} " + unit + "。", required)


def _coupon_facts(card, start, funnel):
    records = card.run.records
    ids = [i for i in range(start + 1, len(records)) if records[i]["name"] == "coupon_breakeven"]
    if not ids or records[ids[-1]]["status"] not in ("success", "partial"):
        raise ValueError("缺少本轮成功的券额测算")
    i = ids[-1]
    params, result = records[i]["params"], records[i]["result"]
    if params["cups_now"] != funnel["current"]["cups_sold"] or params["visits"] != funnel["current"]["total_visits"]:
        raise ValueError("券额测算与本轮漏斗范围不一致")
    if result["reason"] == "no_current_sales":
        card.title = "当前还没有可用的成交基线。"
        card.fact(i, "zero_sales", "/params/cups_now", "参考时段成交 {} 杯。")
        card.actions(("record_sales", "review_window"))
        return
    if params.get("margin_per_cup") is None:
        raise ValueError("缺少单杯贡献")
    card.fact(i, "face", "/params/coupon_value", "当前按每杯用一张、商家承担 {} 元的券测算。")
    card.fact(i, "baseline_contribution", "/result/baseline_contribution", "当前无券参考贡献为 {} 元。")
    card.fact(i, "margin", "/result/post_coupon_margin", "扣券后每杯贡献为 {} 元。", False)
    if result["feasible"] is False:
        reasons = {
            "nonpositive_post_coupon_margin": "扣券后单杯贡献不为正，增加销量也无法补足让利。",
            "insufficient_current_traffic": "所需销量超过现有访问能支持的最高杯数。",
        }
        card.title = "按当前条件，先搁置这档券额。"
        card.fact(i, "barrier", "/result/reason", lambda value: reasons[value])
        card.actions(("change_offer", "reprice"))
    else:
        card.fact(i, "threshold", "/result/breakeven_cups", "要追平无券参考贡献，至少需卖 {} 杯。")
        card.fact(i, "additional", "/result/extra_cups_needed", "相当于要比现状多卖 {} 杯。")
        card.fact(i, "trial_days", "/params/trial_days", "试券观察期为 {} 天。")
        card.fact(i, "trial_baseline", "/result/trial_baseline_contribution", "这些可比下午的无券参考贡献为 {} 元。")
        card.fact(i, "trial_status", "/result/trial_status", lambda _: "试券期的实际贡献待记录。")
        card.actions(("trial", "review_contribution"), ("watch_variation",))

    for prior in reversed(ids[:-1]):
        previous = records[prior]
        other = previous["params"]
        if (previous["status"] != "success" or other["coupon_value"] == params["coupon_value"]
                or any(other.get(k) != params.get(k) for k in ("margin_per_cup", "cups_now", "visits", "days", "trial_days"))
                or not previous["result"]["feasible"] or not previous["result"]["baseline_contribution"]):
            continue
        card.fact(prior, "previous_face", "/params/coupon_value", "上一档按每杯 {} 元券测算。")
        card.fact(prior, "previous_threshold", "/result/breakeven_cups", "上一档追平同一基线需要 {} 杯。")
        card.fact(prior, "previous_additional", "/result/extra_cups_needed", "上一档需要比现状多卖 {} 杯。")
        break


def _failure_facts(card):
    records = card.run.records
    # Auxiliary rule/card records don't supersede the latest business query.
    queries = [i for i, r in enumerate(records) if r["name"] in
               ("sales_breakdown", "funnel_and_supply", "coupon_breakeven", "assess_funnel")]
    if not queries or records[queries[-1]]["status"] not in ("error", "timeout", "failed"):
        raise ValueError("本轮最近的查询没有失败记录")
    i = queries[-1]
    card.fact(i, "failed_tool", "/name", "查询 {} 未完成。")
    for previous in reversed(queries[:-1]):
        record = records[previous]
        if record["name"] == "sales_breakdown" and record["status"] in ("success", "partial"):
            groups = record["result"]["groups"]
            if groups and groups[0]["cups_b"] is not None:
                card.fact(previous, "observed_group", "/result/groups/0", lambda g:
                          "已查到" + " ".join(g[d] for d in ("product", "channel", "timeslot") if d in g)
                          + f"分组本期售出 {g['cups_b']} 杯。")
            break
    card.actions(("retry", "review_retry"))


def _make_catalog(run, action):
    card = _Catalog(run, action)
    if action == "failure":
        _failure_facts(card)
        return card

    indices = [i for i, r in enumerate(run.records) if r["name"] == "funnel_and_supply"]
    if not indices or run.records[indices[-1]]["status"] not in ("success", "partial"):
        raise ValueError("缺少本轮可用的漏斗结果")
    i = indices[-1]
    result = run.records[i]["result"]
    diagnoses = [r for r in run.records[i + 1:] if r["name"] == "assess_funnel"]
    if diagnoses and diagnoses[-1]["status"] not in ("success", "partial"):
        raise ValueError("本轮规则判断未成功")
    assessment = diagnoses[-1]["result"] if diagnoses else assess_funnel(result)
    anomalies = assessment["anomalies"]

    if assessment["next_action"] == "request_missing_records":
        supported = {"missing"}
    elif assessment["mixed_signals"]:
        supported = {"mixed"}
    elif anomalies == ["conversion"]:
        supported = {"conversion", "coupon", "unknown_cost", "not_funded"}
    elif anomalies == ["supply"]:
        supported = {"supply"}
    elif anomalies == ["traffic"]:
        supported = {"traffic"}
    else:
        supported = {"monitor"}
    if action not in supported:
        raise ValueError("所选行动与本轮数据及诊断不符")

    current = result["current"]
    if current["cups_sold"] is not None:
        card.fact(i, "current_sales", "/result/current/cups_sold", "本期售出 {} 杯。", False)

    if action == "missing":
        for period, label in (("current", "本期"), ("baseline", "上期")):
            missing = result[period]["missing_reason"]
            if missing:
                base = "/result/" + period
                card.fact(i, period + "_coverage", base + "/log_coverage", lambda value, when=label: when + "日志覆盖率 " + _number(Decimal(str(value)) * 100) + "%。")
                card.fact(i, period + "_gap", base + "/missing_windows", lambda windows, when=label:
                          when + "缺口包括 " + _window_text(windows[0]) + "。")
        if "current_sales" in card.facts:
            card.required_facts.append("current_sales")
        card.actions(("log_gaps", "requery"))
        return card

    if action in ("coupon", "conversion", "unknown_cost", "not_funded"):
        _period_metrics(card, i, "conv_per_100_avail_visits", "conversion", "每百次可售访问售出", "杯")
        _period_metrics(card, i, "total_visits", "traffic", "商品页访问", "次", False)
        promotions = result["baseline"]["promotions"]
        for j, promo in enumerate(promotions):
            if promo["end_date"] < run.records[i]["params"]["period_b"][0]:
                card.fact(i, "past_offer", f"/result/baseline/promotions/{j}/end_date",
                          "上期活动结束于 {}。活动变更可能与成交变化有关，仍需验证。", False)
                break
        if action == "coupon":
            _coupon_facts(card, i, result)
            return card

    if "supply" in anomalies:
        _period_metrics(card, i, "available_minutes", "minutes", "可售", "分钟")
        if current["sold_out_windows"]:
            card.fact(i, "sold_out", "/result/current/sold_out_windows",
                      lambda value: "可售日志记录了售罄，例如 " + _window_text(value[0]) + "。")
        if current["unavailable_visits"] is not None:
            card.fact(i, "blocked_visits", "/result/current/unavailable_visits", "不可售期间有 {} 次访问。", False)
    if action == "supply":
        _period_metrics(card, i, "conv_per_100_avail_visits", "conversion", "每百次可售访问售出", "杯")
        if result.get("estimated_recoverable_cups", {}).get("value") is not None:
            card.fact(i, "opportunity", "/result/estimated_recoverable_cups",
                      lambda v: f"若恢复可售后仍保持上周同星期同时段购买率，估算单品可多卖约 {_number(v['value'])} 杯。")
        if result.get("estimated_recoverable_cups_per_day", {}).get("value") is not None:
            card.fact(i, "daily_opportunity", "/result/estimated_recoverable_cups_per_day",
                      lambda v: f"按同一假设，日均单品恢复机会约 {_number(v['value'])} 杯。", False)
        card.actions(("ask_shift", "review_supply"), ("small_batch", "check_listing"))
    elif action == "mixed":
        primary = "ask_shift" if "supply" in anomalies else "check_traffic"
        follow = "review_supply" if "supply" in anomalies else "review_traffic"
        if "traffic" in anomalies:
            _period_metrics(card, i, "total_visits", "traffic", "商品页访问", "次")
        if "conversion" in anomalies:
            _period_metrics(card, i, "conv_per_100_avail_visits", "conversion", "每百次可售访问售出", "杯")
        secondary = "review_conversion" if "conversion" in anomalies else "review_traffic"
        card.actions((primary, follow, secondary), ("check_listing",) if "supply" in anomalies else ("check_conversion",))
    elif action in ("conversion", "unknown_cost", "not_funded"):
        if action == "unknown_cost":
            card.actions(("ask_cost", "reprice"), ("check_conversion",))
        elif action == "not_funded":
            card.actions(("check_share", "reprice"), ("check_conversion",))
        else:
            card.actions(("check_conversion", "review_conversion"), ("check_coupon_end",))
    elif action == "traffic":
        _period_metrics(card, i, "total_visits", "traffic", "商品页访问", "次")
        card.actions(("check_traffic", "review_traffic"))
    else:
        card.fact(i, "scope", "/params/product", "所查商品为 {}。")
        _period_metrics(card, i, "total_visits", "traffic", "商品页访问", "次", False)
        card.actions(("observe", "review_window"))
    return card


def _window_text(window):
    return f"{window['date']} {window['start']}–{window['end']}"


def card_options(run, action):
    """Return allowable choices; no text or value supplied by a model is trusted."""
    card = _make_catalog(run, action)
    return {
        "facts": {k: v["text"] for k, v in card.facts.items()},
        "steps": {k: v["section"] + " · " + v["text"] for k, v in card.steps.items()},
        "required_facts": card.required_facts,
        "required_steps": card.required_steps,
    }


def _selected(keys, options, required):
    if not isinstance(keys, list) or any(not isinstance(k, str) for k in keys):
        raise ValueError("选择项须为字符串数组")
    chosen = set(keys)
    if len(keys) != len(chosen) or not chosen.issubset(options) or not set(required).issubset(chosen):
        raise ValueError("选择项重复、越界或遗漏了必要依据或行动")
    return [options[k] for k in keys]


def render_card(run, action, selection):
    if not isinstance(selection, dict) or set(selection) != {"facts", "steps"}:
        raise ValueError("卡片选择仅允许 facts 和 steps")
    card = _make_catalog(run, action)
    facts = _selected(selection["facts"], card.facts, card.required_facts)
    steps = _selected(selection["steps"], card.steps, card.required_steps)
    sections = [card.title, "依据　" + "".join(fact["text"] for fact in facts)]
    for section in ("下一步", "复查"):
        sections.append(section + "　" + "".join(s["text"] for s in steps if s["section"] == section))
    return {"action": action, "title": card.title, "text": "\n".join(sections), "facts": facts, "steps": steps}
