"""Zero-dependency HTTP/SSE backend and controller for the conversation-first web demo."""

import argparse
from collections import defaultdict, deque
from copy import deepcopy
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import queue
import re
import threading
import time
from urllib.error import URLError
from urllib.parse import parse_qs, urlsplit
from urllib.request import ProxyHandler, Request, build_opener
from uuid import uuid4

from .agent import ShopAgent
from .analytics import funnel_and_supply, sales_breakdown
from .data import (
    AFTERNOON, PERIOD_A, PERIOD_B, PRODUCT, STORE,
    build_dataset, diff_snapshots, edit_bucket, remove_coverage,
)
from .providers import ModelError, agent_provider_from_env
from .rules import assess_funnel


ROOT_DIR = Path(__file__).resolve().parent.parent
STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"
RETEST_PATH = ROOT_DIR / "验收" / "Web智能体复测.json"
VALID_SCENARIOS = ("A", "B", "C", "D", "T2")


def _dataset_signature(dataset):
    return str(hash(dataset))


MAX_MESSAGE_CHARS = 500
CASE_LABELS = {
    "main": "主线演示（A → B → 1元券追问）",
    "T1": "T1 诉求模糊（先全店定位再问目标）",
    "T2": "T2 数据不足（可售日志缺失）",
    "T3": "T3 工具失败（超时后同轮重试）",
    "T4": "T4 店主先入为主（坚持打八折）",
    "T5": "T5 混合原因（售罄 + 转化双下降）",
}

_ACTION_LABELS = {
    "check_unavailable_reason": "暂缓发券，先查下架原因",
    "check_conversion_context": "转化走弱，先核实客流与券门槛",
    "request_missing_records": "可售日志有缺口，待补齐",
    "check_traffic_change": "访问下降，先查入口曝光",
    "monitor": "指标平稳，继续观察",
}


def _format_num_brief(val):
    if val is None:
        return "未知"
    num = float(val)
    if abs(num - round(num)) < 1e-6:
        return str(int(round(num)))
    return f"{num:.1f}".rstrip("0").rstrip(".")


def _build_proactive_alert(dataset, scenario):
    """Scan weekday store performance and raise an alert only when an actionable >=10% decline occurs."""
    prod_groups = sales_breakdown(dataset, STORE, None, PERIOD_A, PERIOD_B, ["product"]).get("groups", [])
    slot_groups = sales_breakdown(dataset, STORE, None, PERIOD_A, PERIOD_B, ["product", "channel", "timeslot"]).get("groups", [])
    store_change = sum(g["change"] for g in prod_groups if g.get("change") is not None)

    declining = [
        g for g in slot_groups
        if g.get("change") is not None and g["change"] < 0 and g.get("change_pct") is not None and g["change_pct"] <= -10.0
    ]
    if not declining:
        return {
            "has_alert": False,
            "scenario": scenario,
            "anomalies": [],
            "next_action": "monitor",
            "mixed_signals": False,
            "scanned_products": len(prod_groups),
            "calm_products": [g["product"] for g in prod_groups if g.get("product")],
            "store_change": store_change,
            "tone": "calm",
            "kicker": "门店巡检 · 整体平稳",
            "title": "本周全店饮品整体平稳，暂无需主动干预",
            "summary": "已自动核对全店 4 款饮品的外卖分时段与堂食明细，均未触及 10% 显著走低阈值。如有具体想查的单品或活动，可直接提问。",
            "primary_action": None,
            "secondary_action": None,
        }

    top = declining[0]
    product = top.get("product") or PRODUCT
    channel = top.get("channel") or "外卖"
    timeslot = top.get("timeslot") or "14:00–16:00"
    tw = "10:00-20:00" if timeslot == "全天" else timeslot.replace("–", "-")

    funnel = funnel_and_supply(dataset, STORE, product, channel, PERIOD_A, PERIOD_B, tw)
    assessment = assess_funnel(funnel)
    cur = funnel.get("current") or {}
    base = funnel.get("baseline") or {}

    top_prod_change = next((g["change"] for g in prod_groups if g.get("product") == product), top["change"])
    other_net = store_change - (top_prod_change or 0)
    if store_change < 0 and other_net <= 5:
        substitution_note = f"全店净少 {abs(store_change)} 杯，其余饮品未同步涨量（无明显店内替代）"
    elif other_net > 5:
        substitution_note = f"其他饮品同期多卖 {other_net} 杯，存在部分店内换品替代"
    else:
        substitution_note = f"全店同期变化 {store_change:+d} 杯"

    calm_products = [
        g["product"] for g in prod_groups
        if g.get("product") and g["product"] != product
        and (g.get("change_pct") is None or g["change_pct"] > -10.0)
    ]

    anomalies = list(assessment.get("anomalies") or [])
    next_action = assessment.get("next_action")
    mixed = bool(assessment.get("mixed_signals"))
    cups_a = top.get("cups_a")
    cups_b = top.get("cups_b")
    drop_abs = abs(top.get("change") or 0)
    promo_end = next((p for p in funnel.get("promotion_changes", []) if p.get("change") == "ended"), None)
    sold_wins = cur.get("sold_out_windows") or []
    sold_label = f"{sold_wins[0]['start']}–{sold_wins[0]['end']}" if sold_wins else "下午后半段"

    if next_action == "request_missing_records":
        cov_pct = round((cur.get("log_coverage") or 0) * 100)
        tone = "caramel"
        kicker = "可售日志缺失"
        title = f"{product}午后少卖 {drop_abs} 杯"
        summary = (
            f"可售记录缺失（覆盖率 {cov_pct}%），暂时无法判断是否与断货有关。"
            f"已记录：{cups_b} 杯销量、{cur.get('total_visits')} 次访问。"
        )
        primary_action = {
            "mode": "send",
            "label": "查看日志缺口",
            "prompt": f"{product}{channel} {timeslot} 可售日志有缺失，帮我看看已有多少销量和访问记录、还缺哪些时段？",
        }
        secondary_action = {
            "mode": "fill",
            "label": "了解缺日志为何暂不算补贴",
            "prompt": "既然后台已经看到销量和访问量了，为什么还不能直接测算 2 元补贴门槛？",
        }
    elif mixed:
        tone = "caramel"
        has_supply = "supply" in anomalies
        has_traffic = "traffic" in anomalies
        has_conv = "conversion" in anomalies
        sig_names = [
            "可售供给" if s == "supply" else ("进店访问" if s == "traffic" else "可售转化")
            for s in anomalies
        ]
        kicker = f"混合异常 · {'与'.join(sig_names)}走低"
        if has_supply and has_conv and not has_traffic:
            title = f"{product}午后少卖 {drop_abs} 杯（售罄与转化双走低）"
            summary = (
                f"{channel} {timeslot} 可售缩至 {cur.get('available_minutes')} 分钟（{sold_label} 售罄），"
                f"且可售转化从 {_format_num_brief(base.get('conv_per_100_avail_visits'))} 降至 {_format_num_brief(cur.get('conv_per_100_avail_visits'))}。"
                "建议先核实下架原因再排查转化。"
            )
            action_prompt = f"{product}{channel} {timeslot} 最近少卖了，帮我同时核查售罄和转化两件事并排个先后顺序"
        elif has_traffic and has_conv and not has_supply:
            title = f"{product}午后访问与转化同步下降"
            summary = (
                f"{channel} {timeslot} 全程 {cur.get('available_minutes')} 分钟可售、未发生断货，"
                f"进店访问由 {base.get('total_visits')} 降至 {cur.get('total_visits')} 次，可售转化由 "
                f"{_format_num_brief(base.get('conv_per_100_avail_visits'))} 降至 {_format_num_brief(cur.get('conv_per_100_avail_visits'))}。"
                "建议先核查入口流量变化再排查转化。"
            )
            action_prompt = f"{product}{channel} {timeslot} 全程有货但少卖了，帮我把访问和转化两项变化查清楚并排个先后顺序"
        else:
            title = f"{product}午后少卖 {drop_abs} 杯（多项指标同步走低）"
            avail_note = f"出现 {sold_label} 售罄（可售 {cur.get('available_minutes')} 分），" if has_supply else f"全程 {cur.get('available_minutes')} 分钟可售（无售罄），"
            summary = (
                f"{channel} {timeslot} {avail_note}主要异常出现在{'、'.join(sig_names)}，"
                "建议按可核查成本从先到后逐一排查。"
            )
            action_prompt = f"{product}{channel} {timeslot} 多项指标走低，帮我查清楚原因并排好排查顺序"
        primary_action = {
            "mode": "send",
            "label": "一起查原因",
            "prompt": action_prompt,
        }
        secondary_action = {
            "mode": "fill",
            "label": "补充门店现场情况",
            "prompt": "最近写字楼周边有新开竞品分流，结合门店记录看看优先先查哪一项？",
        }
    elif next_action == "check_unavailable_reason":
        tone = "rust"
        kicker = "午后连续售罄"
        title = f"{product}午后销量下降 {abs(round(top.get('change_pct') or 25))}%"
        summary = (
            f"{channel} {timeslot} 少卖 {drop_abs} 杯（{cups_a} → {cups_b}）；{sold_label} 有连续售罄记录（漏失 "
            f"{cur.get('unavailable_visits')} 次访问），有货时每百次访问仍成交 {_format_num_brief(cur.get('conv_per_100_avail_visits'))} 杯，建议先核实可售情况。"
        )
        primary_action = {
            "mode": "send",
            "label": "一起查原因",
            "prompt": f"平台催我报{product}下午茶 2 元补贴，先帮我查清原因再决定要不要报",
        }
        secondary_action = {
            "mode": "fill",
            "label": "补充现场原因（人手 / 备料）",
            "prompt": "不是缺椰浆，是下午兼职三点半下班一个人忙不过来关了外卖，这种情况下该怎么处理？",
        }
    elif next_action == "check_traffic_change":
        tone = "caramel"
        kicker = "进店访问下滑"
        title = f"{product}午后进店访问减少 {abs(round(assessment['checks'][1]['relative_change_pct'] or 25))}%"
        summary = (
            f"{channel} {timeslot} 少卖 {drop_abs} 杯；全程 {cur.get('available_minutes')} 分钟可售且整体可售转化稳在 "
            f"{_format_num_brief(cur.get('conv_per_100_avail_visits'))}，总访问由 {base.get('total_visits')} 降至 {cur.get('total_visits')} 次。建议先核查平台榜单排名与入口曝光变化。"
        )
        primary_action = {
            "mode": "send",
            "label": "一起查原因",
            "prompt": f"{product}{channel} {timeslot} 最近少卖了 {drop_abs} 杯，帮我查一下是没货、人少了还是大家不买了",
        }
        secondary_action = {
            "mode": "fill",
            "label": "对比店内其他饮品",
            "prompt": "冰美式和燕麦拿铁这周表现怎么样，是不是整店午后流量都下来了？",
        }
    elif next_action == "check_conversion_context":
        tone = "caramel"
        kicker = "可售转化走低"
        promo_txt = f"上周 {promo_end['face_value']} 元补贴已停用，" if promo_end else ""
        title = f"{product}午后销量下降 {abs(round(top.get('change_pct') or 25))}%（全程可售）"
        summary = (
            f"{channel} {timeslot} 全程 {cur.get('available_minutes')} 分钟有货、访问稳定在 {cur.get('total_visits')} 次，"
            f"{promo_txt}可售转化从 {_format_num_brief(base.get('conv_per_100_avail_visits'))} 降至 {_format_num_brief(cur.get('conv_per_100_avail_visits'))}。"
        )
        primary_action = {
            "mode": "send",
            "label": "一起查原因",
            "prompt": f"平台催我报{product}下午茶 2 元补贴，先帮我核查原因再评估是否需要试券",
        }
        secondary_action = {
            "mode": "fill",
            "label": "填入成本算券门槛",
            "prompt": "生椰拿铁扣券前每杯实收18元，原料包材成本8元，平台2元补贴由商家全额承担，帮我算算发券门槛",
        }
    else:
        tone = "caramel"
        kicker = "巡检提醒"
        title = f"{product}{channel} {timeslot} 少卖 {drop_abs} 杯"
        summary = f"该时段销量从 {cups_a} 杯降至 {cups_b} 杯，可进入对话核对明细变化。"
        primary_action = {
            "mode": "send",
            "label": "一起查原因",
            "prompt": f"{product}最近 {timeslot} 少卖了，帮我查清原因",
        }
        secondary_action = {
            "mode": "fill",
            "label": "查看全店其他饮品表现",
            "prompt": "顺便帮我看看冰美式和燕麦拿铁这周卖得怎么样？",
        }

    return {
        "has_alert": True,
        "scenario": scenario,
        "anomalies": anomalies,
        "next_action": next_action,
        "mixed_signals": mixed,
        "sold_out_windows": sold_wins,
        "product": product,
        "channel": channel,
        "timeslot": timeslot,
        "time_window": tw,
        "cups_a": cups_a,
        "cups_b": cups_b,
        "change": top.get("change"),
        "change_pct": top.get("change_pct"),
        "store_change": store_change,
        "substitution_note": substitution_note,
        "scanned_products": len(prod_groups),
        "calm_products": calm_products,
        "tone": tone,
        "kicker": kicker,
        "title": title,
        "summary": summary,
        "cta_label": primary_action["label"],
        "primary_action": primary_action,
        "secondary_action": secondary_action,
    }


def _summarize_diff(raw_diff):
    buckets = raw_diff.get("buckets", [])
    avail_changes = sum(
        1 for b in buckets
        if (b.get("before") or {}).get("availability") != (b.get("after") or {}).get("availability")
        and ("availability" in (b.get("before") or {}) or "availability" in (b.get("after") or {}))
    )
    sales_only = len(buckets) - avail_changes
    return {
        "total_buckets": len(buckets),
        "availability_changes": avail_changes,
        "sales_only_changes": sales_only,
        "buckets": buckets,
        "promotions": raw_diff.get("promotions", {"removed": [], "added": []}),
    }


def _extract_turn_visuals(turn_records, all_records_up_to_end):
    product_bd = None
    channel_bd = None
    funnel = None
    funnel_params = None
    assessment = None
    failed_tool = None
    has_coupon_in_turn = False

    for rec in turn_records:
        name = rec.get("name")
        status = rec.get("status")
        if name == "sales_breakdown" and status in ("success", "partial") and rec.get("result"):
            if rec["params"].get("product") is None:
                product_bd = rec["result"]
            else:
                channel_bd = rec["result"]
        elif name == "funnel_and_supply":
            if status in ("success", "partial") and rec.get("result"):
                funnel = rec["result"]
                funnel_params = deepcopy(rec.get("params") or {})
                failed_tool = None
            elif status in ("timeout", "error", "failed"):
                failed_tool = {
                    "name": name,
                    "status": status,
                    "error": rec.get("error"),
                }
        elif name == "assess_funnel" and status in ("success", "partial"):
            assessment = rec["result"]
        elif name == "coupon_breakeven" and status in ("success", "partial") and rec.get("result"):
            has_coupon_in_turn = True

    coupon_comparisons = []
    if has_coupon_in_turn:
        latest_funnel_scope = None
        coupon_entries = []
        for rec in all_records_up_to_end:
            name = rec.get("name")
            if name == "funnel_and_supply" and rec.get("status") in ("success", "partial") and rec.get("result"):
                fp = rec.get("params") or {}
                latest_funnel_scope = (
                    fp.get("product"),
                    fp.get("channel"),
                    str(fp.get("time_window") or ""),
                )
            elif name == "coupon_breakeven" and rec.get("status") in ("success", "partial") and rec.get("result"):
                cp = rec.get("params") or {}
                baseline_key = (
                    latest_funnel_scope,
                    cp.get("cups_now"),
                    cp.get("margin_per_cup"),
                    cp.get("visits"),
                    cp.get("days", 5),
                    cp.get("trial_days", 3),
                )
                coupon_entries.append({
                    "baseline": baseline_key,
                    "face": cp.get("coupon_value"),
                    "entry": {
                        "params": cp,
                        "result": rec["result"],
                        "status": rec.get("status"),
                    },
                })
        if coupon_entries:
            active_baseline = coupon_entries[-1]["baseline"]
            latest_face = coupon_entries[-1]["face"]
            coupon_map = {}
            coupon_order = []
            for item in coupon_entries:
                if item["baseline"] != active_baseline:
                    continue
                face = item["face"]
                if face not in coupon_map:
                    coupon_order.append(face)
                entry = deepcopy(item["entry"])
                entry["is_latest"] = (face == latest_face)
                coupon_map[face] = entry
            coupon_comparisons = [coupon_map[f] for f in coupon_order]

    return {
        "breakdown": {
            "product": (product_bd or {}).get("groups", []),
            "channel_timeslot": (channel_bd or {}).get("groups", []),
        },
        "funnel": funnel,
        "funnel_params": funnel_params,
        "assessment": assessment,
        "failed_tool": failed_tool,
        "coupon_comparisons": coupon_comparisons,
    }


def _enrich_turns(turns, all_records):
    enriched = []
    for turn in turns:
        r_start = turn.get("record_start", 0)
        r_end = turn.get("record_end", len(all_records))
        t_records = all_records[r_start:r_end]
        visuals = _extract_turn_visuals(t_records, all_records[:r_end])
        item = deepcopy(turn)
        item["turn_records"] = deepcopy(t_records)
        item["turn_visuals"] = visuals
        enriched.append(item)
    return enriched


def _suggest_quick_replies(turns, all_records):
    if not turns:
        return [
            "最近生椰拿铁卖不动了，下周要不要发券？",
            "冰美式和燕麦拿铁这周卖得怎么样？",
            "最近生意不行，帮我看看哪块掉了",
        ]
    last_visuals = turns[-1].get("turn_visuals") or {}
    if last_visuals.get("failed_tool"):
        return ["请用刚才的范围再查一次"]

    latest_funnel = None
    latest_assessment = None
    coupon_faces = []
    for rec in all_records:
        if rec.get("name") == "funnel_and_supply" and rec.get("status") in ("success", "partial"):
            latest_funnel = rec.get("result")
        elif rec.get("name") == "assess_funnel" and rec.get("status") in ("success", "partial"):
            latest_assessment = rec.get("result")
        elif rec.get("name") == "coupon_breakeven" and rec.get("status") in ("success", "partial"):
            coupon_faces.append(rec["params"].get("coupon_value"))

    if latest_funnel and latest_funnel.get("current", {}).get("missing_reason"):
        return ["已知销量和访问还能说明什么？下一步该怎么补记录？"]
    if coupon_faces:
        if 1 not in coupon_faces:
            return ["那如果换 1 元门槛神券呢？", "如果报 3 元单品补贴呢？"]
        return ["试券三天之后怎么判断该留还是该停？", "堂食全天的销量有没有受影响？"]
    if latest_assessment:
        anomalies = latest_assessment.get("anomalies", [])
        if anomalies == ["conversion"]:
            return ["扣券前每杯到手实收18元，原料和包材每杯8元，平台补贴由商家全额承担。"]
        if "supply" in anomalies:
            return [
                "不是缺椰浆，是下午兼职下班太忙关了外卖，该怎么调整？",
                "肯定是太贵了，直接打八折吧？",
                "顺便帮我看看冰美式这周卖得怎么样？",
            ]
    if len(turns) == 1:
        return ["下午这段时间多赚钱优先。", "先尽量多卖几杯。"]
    return ["冰美式和燕麦拿铁这周卖得怎么样？", "堂食的销量有变化吗？"]


def _summary_from_records(records, scenario, run_id, card_title=None):
    latest_scope = None
    funnel_by_scope = {}
    assess_by_scope = {}
    coupon_by_scope = {}
    for rec in records:
        name = rec.get("name")
        if rec.get("status") not in ("success", "partial"):
            continue
        if name == "funnel_and_supply" and rec.get("result"):
            fp = rec.get("params") or {}
            scope = (fp.get("product"), fp.get("channel"), str(fp.get("time_window") or ""))
            latest_scope = scope
            funnel_by_scope[scope] = rec.get("result")
        elif name == "assess_funnel" and rec.get("result"):
            src_idx = rec.get("source_record_index")
            scope = latest_scope
            if isinstance(src_idx, int) and 0 <= src_idx < len(records):
                sp = records[src_idx].get("params") or {}
                if sp.get("product"):
                    scope = (sp.get("product"), sp.get("channel"), str(sp.get("time_window") or ""))
            if scope is not None:
                assess_by_scope[scope] = rec.get("result")
        elif name == "coupon_breakeven" and rec.get("result") and latest_scope is not None:
            cp = rec.get("params") or {}
            coupon_by_scope[latest_scope] = {
                "cups_now": cp.get("cups_now"),
                "breakeven_cups": (rec.get("result") or {}).get("breakeven_cups"),
            }

    funnel = funnel_by_scope.get(latest_scope) if latest_scope is not None else None
    assessment = assess_by_scope.get(latest_scope) if latest_scope is not None else None
    current = (funnel or {}).get("current") or {}
    coupon_entry = coupon_by_scope.get(latest_scope) if latest_scope is not None else None
    coupon_cups = (
        coupon_entry["breakeven_cups"]
        if coupon_entry and not current.get("missing_reason") and coupon_entry.get("cups_now") == current.get("cups_sold")
        else None
    )
    action_key = (assessment or {}).get("next_action")
    headline = card_title or _ACTION_LABELS.get(action_key, "已完成本轮查证")
    if coupon_cups is not None and not card_title:
        headline = f"算清发券门槛（需 {coupon_cups} 杯追平）"
    return {
        "scenario": scenario,
        "run_id": run_id,
        "headline": headline,
        "cups_sold": current.get("cups_sold"),
        "total_visits": current.get("total_visits"),
        "available_minutes": current.get("available_minutes"),
        "conv_per_100_avail_visits": current.get("conv_per_100_avail_visits"),
    }


def _run_summary(agent, scenario):
    records = agent.run.records if hasattr(agent, "run") else []
    run_id = agent.run.run_id if hasattr(agent, "run") else None
    return _summary_from_records(records, scenario, run_id)


def _focus_buckets(dataset):
    baseline = []
    current = []
    for row in dataset.buckets:
        if (row.store, row.product, row.channel) != (STORE, PRODUCT, "外卖"):
            continue
        if not (AFTERNOON[0] <= row.start < AFTERNOON[1]):
            continue
        item = {
            "date": row.date,
            "start": row.start,
            "cups": row.cups,
            "visits": row.visits,
            "availability": row.availability,
        }
        if PERIOD_A[0] <= row.date <= PERIOD_A[1]:
            baseline.append(item)
        elif PERIOD_B[0] <= row.date <= PERIOD_B[1]:
            current.append(item)
    return baseline, current


class _Session:
    def __init__(self, session_id, provider, scenario="A", timeout_once=False, owner_id="default"):
        self.session_id = session_id
        self.owner_id = owner_id
        self.scenario = scenario
        self.base_scenario = scenario
        self.timeout_once = bool(timeout_once)
        self.dataset = build_dataset(scenario)
        self.working_dataset = self.dataset
        self.working_label = scenario
        self.working_base_scenario = scenario
        faults = {"funnel_and_supply": "timeout"} if self.timeout_once else None
        self.agent = ShopAgent(provider, scenario, faults=faults, dataset=self.dataset)
        self.previous_run = None
        self.diff_summary = None
        self.updated_at = time.time()
        self.lock = threading.Lock()

    def summary(self, active_id):
        title = (self.agent.question or "").strip()
        if not title:
            title = "新对话"
        elif len(title) > 22:
            title = title[:22] + "…"
        return {
            "id": self.session_id,
            "title": title,
            "scenario": self.scenario,
            "turn_count": len(self.agent.turns),
            "updated_at": self.updated_at,
            "active": self.session_id == active_id,
        }


class DemoController:
    """In-process controller powering both the HTTP server and integration tests."""

    def __init__(self, provider_factory=agent_provider_from_env, replay_path=RETEST_PATH, max_turns_per_hour=None):
        self._provider_factory = provider_factory
        self._replay_path = Path(replay_path)
        self._max_turns_per_hour = max_turns_per_hour
        self._sessions = {}
        self._sessions_lock = threading.Lock()
        self._rate_buckets = defaultdict(deque)
        self._rate_lock = threading.Lock()
        self._replay_cache = None

    def _rate_limit_value(self):
        if self._max_turns_per_hour is not None:
            return int(self._max_turns_per_hour)
        try:
            return int(os.getenv("SHOP_MAX_TURNS_PER_HOUR", "60"))
        except ValueError:
            return 60

    def _check_rate_limit(self, client_key="local"):
        limit = self._rate_limit_value()
        if limit <= 0:
            return None
        now = time.monotonic()
        with self._rate_lock:
            q = self._rate_buckets[client_key]
            while q and now - q[0] > 3600:
                q.popleft()
            if len(q) >= limit:
                return f"每小时最多体验 {limit} 轮实时对话，请稍后再试或切换测试用例回放。"
            q.append(now)
        return None

    def _get_session(self, session_id="default", *, owner_id="default"):
        key = (owner_id, session_id)
        with self._sessions_lock:
            session = self._sessions.get(key)
            if session is None:
                provider = self._provider_factory()
                session = _Session(session_id, provider, "A", False, owner_id=owner_id)
                self._sessions[key] = session
            return session

    def list_sessions(self, active_id="default", *, owner_id="default"):
        with self._sessions_lock:
            items = [s.summary(active_id) for s in self._sessions.values() if s.owner_id == owner_id]
        items.sort(key=lambda item: item["updated_at"], reverse=True)
        return items

    def create_session(self, *, scenario="A", timeout_once=False, owner_id="default"):
        if scenario not in VALID_SCENARIOS:
            raise ValueError("情境仅支持 A、B、C、D 或 T2")
        sid = "s_" + uuid4().hex[:8]
        provider = self._provider_factory()
        session = _Session(sid, provider, scenario, timeout_once, owner_id=owner_id)
        with self._sessions_lock:
            self._sessions[(owner_id, sid)] = session
        return self.get_state(sid, owner_id=owner_id)

    def delete_session(self, session_id, *, owner_id="default"):
        with self._sessions_lock:
            self._sessions.pop((owner_id, session_id), None)
            remaining = sorted(
                (s for s in self._sessions.values() if s.owner_id == owner_id),
                key=lambda s: s.updated_at,
                reverse=True,
            )
            next_id = remaining[0].session_id if remaining else None
        if next_id is None:
            return self.create_session(owner_id=owner_id)
        return self.get_state(next_id, owner_id=owner_id)

    def reset_session(self, session_id="default", *, scenario="A", timeout_once=False, owner_id="default"):
        if scenario not in VALID_SCENARIOS:
            raise ValueError("情境仅支持 A、B、C、D 或 T2")
        provider = self._provider_factory()
        new_session = _Session(session_id, provider, scenario, timeout_once, owner_id=owner_id)
        with self._sessions_lock:
            self._sessions[(owner_id, session_id)] = new_session
        return self.get_state(session_id, owner_id=owner_id)

    def _state_payload(self, session):
        d = session.agent
        turns = _enrich_turns(d.turns, d.run.records)
        return {
            "mode": "live",
            "session_id": session.session_id,
            "sessions": self.list_sessions(session.session_id, owner_id=session.owner_id),
            "source_label": f"实时对话 · {d.provider.label}",
            "store": STORE,
            "product": PRODUCT,
            "period_a": list(PERIOD_A),
            "period_b": list(PERIOD_B),
            "afternoon": list(AFTERNOON),
            "scenario": session.scenario,
            "base_scenario": session.base_scenario,
            "working_label": session.working_label,
            "has_working_edits": session.working_dataset != session.dataset,
            "dataset_sig": _dataset_signature(session.dataset),
            "working_dataset_sig": _dataset_signature(session.working_dataset),
            "timeout_once": session.timeout_once,
            "run_id": d.run.run_id,
            "provider_label": d.provider.label,
            "question": d.question,
            "turns": turns,
            "records": deepcopy(d.run.records),
            "model_calls": deepcopy(d.inferences),
            "quick_replies": _suggest_quick_replies(turns, d.run.records),
            "previous_run": deepcopy(session.previous_run),
            "current_summary": _run_summary(d, session.scenario) if d.turns else None,
            "diff_summary": deepcopy(session.diff_summary),
            "proactive_alert": _build_proactive_alert(session.working_dataset, session.working_label),
        }

    def get_state(self, session_id="default", *, owner_id="default"):
        session = self._get_session(session_id, owner_id=owner_id)
        with session.lock:
            return self._state_payload(session)

    def stream_chat(self, session_id="default", message="", *, client_key="local", owner_id="default"):
        session = self._get_session(session_id, owner_id=owner_id)
        if len(message or "") > MAX_MESSAGE_CHARS:
            with session.lock:
                yield {"type": "error", "message": f"单次提问请控制在 {MAX_MESSAGE_CHARS} 字以内。", "state": self._state_payload(session)}
            return
        rate_msg = self._check_rate_limit(client_key)
        if rate_msg:
            with session.lock:
                yield {"type": "error", "message": rate_msg, "state": self._state_payload(session)}
            return

        event_queue = queue.Queue()

        def worker():
            with session.lock:
                if not session.agent.turns and session.working_dataset != session.dataset:
                    session.dataset = session.working_dataset
                    session.scenario = session.working_label
                    session.base_scenario = session.working_base_scenario
                    faults = {"funnel_and_supply": "timeout"} if session.timeout_once else None
                    session.agent = ShopAgent(
                        session.agent.provider,
                        session.scenario,
                        faults=faults,
                        dataset=session.dataset,
                    )
                prev_cb = session.agent._on_event
                session.agent._on_event = event_queue.put
                session.agent.run._on_event = event_queue.put
                try:
                    reply = session.agent.send(message)
                    session.updated_at = time.time()
                    state = self._state_payload(session)
                    event_queue.put({"type": "done", "reply": deepcopy(reply), "state": state})
                except (ModelError, ValueError) as exc:
                    state = self._state_payload(session)
                    event_queue.put({"type": "error", "message": str(exc), "state": state})
                except Exception as exc:
                    state = self._state_payload(session)
                    event_queue.put({"type": "error", "message": f"运行异常：{exc}", "state": state})
                finally:
                    session.agent._on_event = prev_cb
                    session.agent.run._on_event = prev_cb
                    event_queue.put(None)

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        while True:
            item = event_queue.get()
            if item is None:
                break
            yield item

    def stream_reanalyse(self, session_id="default", *, scenario=None, use_working_dataset=False, timeout_once=False, client_key="local", owner_id="default"):
        session = self._get_session(session_id, owner_id=owner_id)
        rate_msg = self._check_rate_limit(client_key)
        if rate_msg:
            with session.lock:
                yield {"type": "error", "message": rate_msg, "state": self._state_payload(session)}
            return

        event_queue = queue.Queue()

        def worker():
            with session.lock:
                prev_agent = session.agent
                if not prev_agent.question:
                    event_queue.put({
                        "type": "error",
                        "message": "请先提出一个经营问题，再切换数据重新分析。",
                        "state": self._state_payload(session),
                    })
                    event_queue.put(None)
                    return

                if use_working_dataset:
                    target_ds = session.working_dataset
                    target_label = session.working_label
                    target_base = session.working_base_scenario
                elif scenario in VALID_SCENARIOS:
                    target_ds = build_dataset(scenario)
                    target_label = scenario
                    target_base = scenario
                else:
                    target_ds = session.working_dataset
                    target_label = session.working_label
                    target_base = session.working_base_scenario

                prev_summary = _run_summary(prev_agent, session.scenario)
                prev_ds = session.dataset
                prev_cb = prev_agent._on_event
                prev_agent._on_event = event_queue.put
                faults = {"funnel_and_supply": "timeout"} if timeout_once else None
                try:
                    new_agent, reply = prev_agent.reanalyse(
                        target_label, dataset=target_ds, faults=faults
                    )
                    new_agent._on_event = None
                    new_agent.run._on_event = None
                    session.previous_run = prev_summary
                    session.diff_summary = _summarize_diff(diff_snapshots(prev_ds, target_ds))
                    session.agent = new_agent
                    session.dataset = target_ds
                    session.working_dataset = target_ds
                    session.scenario = target_label
                    session.base_scenario = target_base
                    session.working_label = target_label
                    session.working_base_scenario = target_base
                    session.timeout_once = bool(timeout_once)
                    session.updated_at = time.time()
                    state = self._state_payload(session)
                    event_queue.put({"type": "done", "reply": deepcopy(reply), "state": state})
                except (ModelError, ValueError) as exc:
                    state = self._state_payload(session)
                    event_queue.put({"type": "error", "message": str(exc), "state": state})
                except Exception as exc:
                    state = self._state_payload(session)
                    event_queue.put({"type": "error", "message": f"重新分析失败：{exc}", "state": state})
                finally:
                    prev_agent._on_event = prev_cb
                    event_queue.put(None)

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        while True:
            item = event_queue.get()
            if item is None:
                break
            yield item

    def get_buckets(self, session_id="default", compare_scenario=None, *, owner_id="default"):
        session = self._get_session(session_id, owner_id=owner_id)
        with session.lock:
            baseline, current = _focus_buckets(session.working_dataset)
            working_diff = _summarize_diff(diff_snapshots(session.dataset, session.working_dataset))
            compare_diff = None
            if compare_scenario in VALID_SCENARIOS:
                compare_diff = _summarize_diff(diff_snapshots(session.dataset, build_dataset(compare_scenario)))
            return {
                "scenario": session.scenario,
                "working_label": session.working_label,
                "has_working_edits": session.working_dataset != session.dataset,
                "dataset_sig": _dataset_signature(session.dataset),
                "working_dataset_sig": _dataset_signature(session.working_dataset),
                "baseline_buckets": baseline,
                "current_buckets": current,
                "working_diff": working_diff,
                "compare_scenario": compare_scenario,
                "compare_diff": compare_diff,
            }

    def stage_scenario(self, session_id="default", scenario="B", *, owner_id="default"):
        if scenario not in VALID_SCENARIOS:
            raise ValueError("情境仅支持 A、B、C、D 或 T2")
        session = self._get_session(session_id, owner_id=owner_id)
        with session.lock:
            session.working_dataset = build_dataset(scenario)
            session.working_label = scenario
            session.working_base_scenario = scenario
        return self.get_buckets(session_id, compare_scenario=scenario, owner_id=owner_id)

    def edit_current_bucket(self, session_id="default", *, date, start, cups=None, visits=None, availability=None, owner_id="default"):
        session = self._get_session(session_id, owner_id=owner_id)
        with session.lock:
            updated = edit_bucket(
                session.working_dataset, date=date, start=start,
                cups=cups, visits=visits, availability=availability,
            )
            session.working_dataset = updated
            session.working_label = "自定义记录"
        return self.get_buckets(session_id, owner_id=owner_id)

    def mask_day_coverage(self, session_id="default", *, date=PERIOD_B[0], owner_id="default"):
        session = self._get_session(session_id, owner_id=owner_id)
        with session.lock:
            updated = remove_coverage(session.working_dataset, period=(date, date), time_window=AFTERNOON)
            session.working_dataset = updated
            session.working_label = "自定义记录"
        return self.get_buckets(session_id, owner_id=owner_id)

    def check_health(self):
        try:
            provider = self._provider_factory()
        except ModelError as exc:
            return {"live_available": False, "provider": "未配置", "hint": str(exc)}
        if provider.kind == "openai":
            if not provider.api_key.strip():
                return {
                    "live_available": False,
                    "provider": provider.label,
                    "hint": "尚未填入 API Key：可在项目根目录 .env 中填写 DEEPSEEK_API_KEY 后刷新页面；或先点右上角「更多 → 典型测试用例回放」体验。",
                }
            return {
                "live_available": True,
                "provider": provider.label,
                "hint": f"已接入 {provider.label}，可随时自由提问。",
            }
        url = urlsplit(provider.base_url)
        local = url.hostname in ("127.0.0.1", "::1", "localhost")
        opener = build_opener(ProxyHandler({})) if local else build_opener()
        req = Request(provider.base_url.rstrip("/") + "/api/tags", method="GET")
        try:
            with opener.open(req, timeout=1.5) as resp:
                ok = 200 <= resp.status < 400
                return {
                    "live_available": ok,
                    "provider": provider.label,
                    "hint": "本地模型服务在线，可直接自由对话。" if ok else "本地模型服务响应异常，可先看典型测试用例回放。",
                }
        except (URLError, OSError, TimeoutError):
            return {
                "live_available": False,
                "provider": provider.label,
                "hint": "未检测到本地 Ollama，也尚未配置 DEEPSEEK_API_KEY；可在 .env 填入 Key，或点右上角「更多 → 典型测试用例回放」体验。",
            }

    def _load_replay(self):
        if self._replay_cache is None:
            if not self._replay_path.exists():
                raise FileNotFoundError(f"未找到回放文件：{self._replay_path}")
            self._replay_cache = json.loads(self._replay_path.read_text(encoding="utf-8"))
        return self._replay_cache

    def list_replay_cases(self):
        report = self._load_replay()
        grouped = {}
        order = ("main", "T1", "T2", "T3", "T4", "T5")
        for entry in report.get("cases", []):
            name = entry["case"]
            bucket = grouped.setdefault(name, [])
            bucket.append(entry)

        ordered_names = [k for k in order if k in grouped] + [k for k in grouped if k not in order]
        items = []
        for name in ordered_names:
            runs = sorted(grouped[name], key=lambda r: r.get("repeat", 1))
            passed_count = sum(1 for r in runs if r.get("passed"))
            first = runs[0]
            items.append({
                "case": name,
                "label": CASE_LABELS.get(name, name),
                "expected": first.get("expected", ""),
                "passed": passed_count == len(runs),
                "passed_count": passed_count,
                "total_repeats": len(runs),
                "pass_summary": f"{passed_count}/{len(runs)} 通过",
                "repeats": [r.get("repeat", 1) for r in runs],
                "model": first.get("model", ""),
                "turn_count": len(first.get("actual", [])),
            })
        return {
            "source_file": str(self._replay_path.relative_to(ROOT_DIR)) if self._replay_path.is_relative_to(ROOT_DIR) else str(self._replay_path),
            "passed_runs": report.get("passed_runs"),
            "planned_runs": report.get("planned_runs"),
            "cases": items,
        }

    def get_replay_case(self, case_name="main", repeat=1):
        report = self._load_replay()
        match = next(
            (c for c in report.get("cases", []) if c["case"] == case_name and c.get("repeat", 1) == repeat),
            None,
        )
        if match is None:
            raise KeyError(f"未找到回放用例 {case_name} #{repeat}")

        transcript_by_run = {t["run_id"]: t for t in match.get("transcripts", [])}
        a_to_b_diff = _summarize_diff(diff_snapshots(build_dataset("A"), build_dataset("B")))

        steps = []
        turns_by_run = {}
        last_count_by_run = {}
        last_summary_by_run = {}
        previous_for_run = {}
        prev_run_id = None
        for idx, event in enumerate(match.get("actual", [])):
            run_id = event["run_id"]
            t = transcript_by_run.get(run_id, {})
            rec_end = event.get("record_count", 0)
            rec_start = last_count_by_run.get(run_id, 0)
            last_count_by_run[run_id] = rec_end
            records = deepcopy(t.get("tool_records", [])[:rec_end])

            if prev_run_id is not None and run_id != prev_run_id:
                previous_for_run[run_id] = deepcopy(last_summary_by_run.get(prev_run_id))
            prev_run_id = run_id

            run_turns = turns_by_run.setdefault(run_id, [])
            turn_obj = {
                "user": event["input"],
                "assistant": deepcopy(event["reply"]),
                "record_start": rec_start,
                "record_end": rec_end,
            }
            if event.get("operation") == "reanalyse":
                turn_obj["reanalysis"] = True
            run_turns.append(turn_obj)

            enriched_turns = _enrich_turns(run_turns, records)
            prev_summary = previous_for_run.get(run_id)
            diff_summary = a_to_b_diff if (case_name == "main" and prev_summary is not None) else None

            card = (event["reply"] or {}).get("card") or {}
            cur_summary = _summary_from_records(
                records,
                event.get("scenario", t.get("scenario", "A")),
                run_id,
                card_title=card.get("title"),
            )
            last_summary_by_run[run_id] = cur_summary

            steps.append({
                "step_index": idx,
                "input": event["input"],
                "operation": event.get("operation", "send"),
                "state": {
                    "mode": "replay",
                    "source_label": f"典型测试用例回放 · {match.get('model', '')}（本地真实测试实录，非现场调用）",
                    "store": STORE,
                    "product": PRODUCT,
                    "period_a": list(PERIOD_A),
                    "period_b": list(PERIOD_B),
                    "afternoon": list(AFTERNOON),
                    "scenario": event.get("scenario", t.get("scenario", "A")),
                    "working_label": event.get("scenario", t.get("scenario", "A")),
                    "has_working_edits": False,
                    "timeout_once": case_name == "T3",
                    "run_id": run_id,
                    "provider_label": match.get("model", ""),
                    "question": run_turns[0]["user"] if run_turns else "",
                    "turns": enriched_turns,
                    "records": records,
                    "model_calls": deepcopy(t.get("model_calls", [])),
                    "quick_replies": [],
                    "previous_run": deepcopy(prev_summary),
                    "current_summary": cur_summary,
                    "diff_summary": deepcopy(diff_summary),
                    "proactive_alert": None,
                },
            })

        return {
            "source_file": str(self._replay_path.relative_to(ROOT_DIR)) if self._replay_path.is_relative_to(ROOT_DIR) else str(self._replay_path),
            "case": case_name,
            "repeat": repeat,
            "label": CASE_LABELS.get(case_name, case_name),
            "expected": match.get("expected", ""),
            "passed": bool(match.get("passed")),
            "model": match.get("model", ""),
            "steps": steps,
        }


def make_handler(controller):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format, *args):
            return

        def _client_key(self):
            fwd = self.headers.get("X-Forwarded-For", "")
            if fwd:
                return fwd.split(",")[0].strip() or "local"
            return self.client_address[0] if self.client_address else "local"

        def _visitor_id(self):
            raw = (self.headers.get("X-Visitor-Id") or "").strip()
            cleaned = re.sub(r"[^A-Za-z0-9_-]", "", raw)[:64]
            return cleaned or "default"

        def _send_bytes(self, status, content_type, data):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _send_json(self, status, payload):
            data = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self._send_bytes(status, "application/json; charset=utf-8", data)

        def _read_json(self):
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                obj = json.loads(raw.decode("utf-8"))
                return obj if isinstance(obj, dict) else {}
            except (ValueError, UnicodeDecodeError):
                raise ValueError("请求体须为有效 JSON 对象") from None

        def _send_sse(self, events):
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("Connection", "close")
            self.end_headers()
            for item in events:
                line = f"data: {json.dumps(item, ensure_ascii=False, allow_nan=False)}\n\n".encode("utf-8")
                self.wfile.write(line)
                self.wfile.flush()

        def do_GET(self):
            parsed = urlsplit(self.path)
            qs = parse_qs(parsed.query)
            sid = qs.get("session_id", ["default"])[0]
            owner_id = self._visitor_id()
            try:
                if parsed.path in ("/", "/index.html"):
                    html = STATIC_INDEX.read_bytes()
                    self._send_bytes(HTTPStatus.OK, "text/html; charset=utf-8", html)
                elif parsed.path == "/api/health":
                    self._send_json(HTTPStatus.OK, controller.check_health())
                elif parsed.path == "/api/state":
                    self._send_json(HTTPStatus.OK, controller.get_state(sid, owner_id=owner_id))
                elif parsed.path == "/api/data/buckets":
                    compare = qs.get("compare", [None])[0]
                    self._send_json(HTTPStatus.OK, controller.get_buckets(sid, compare_scenario=compare, owner_id=owner_id))
                elif parsed.path == "/api/replay/cases":
                    self._send_json(HTTPStatus.OK, controller.list_replay_cases())
                elif parsed.path == "/api/replay/case":
                    case = qs.get("case", ["main"])[0]
                    repeat = int(qs.get("repeat", ["1"])[0])
                    self._send_json(HTTPStatus.OK, controller.get_replay_case(case, repeat))
                else:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "未找到接口"})
            except (KeyError, ValueError, FileNotFoundError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

        def do_POST(self):
            parsed = urlsplit(self.path)
            try:
                body = self._read_json()
                sid = body.get("session_id") or "default"
                client_key = self._client_key()
                owner_id = self._visitor_id()
                if parsed.path == "/api/sessions":
                    state = controller.create_session(
                        scenario=body.get("scenario", "A"),
                        timeout_once=bool(body.get("timeout_once", False)),
                        owner_id=owner_id,
                    )
                    self._send_json(HTTPStatus.OK, state)
                elif parsed.path == "/api/sessions/delete":
                    state = controller.delete_session(sid, owner_id=owner_id)
                    self._send_json(HTTPStatus.OK, state)
                elif parsed.path == "/api/session/reset":
                    state = controller.reset_session(
                        sid,
                        scenario=body.get("scenario", "A"),
                        timeout_once=bool(body.get("timeout_once", False)),
                        owner_id=owner_id,
                    )
                    self._send_json(HTTPStatus.OK, state)
                elif parsed.path == "/api/chat/stream":
                    self._send_sse(controller.stream_chat(sid, str(body.get("message", "")), client_key=client_key, owner_id=owner_id))
                elif parsed.path == "/api/reanalyse/stream":
                    self._send_sse(controller.stream_reanalyse(
                        sid,
                        scenario=body.get("scenario"),
                        use_working_dataset=bool(body.get("use_working_dataset", False)),
                        timeout_once=bool(body.get("timeout_once", False)),
                        client_key=client_key,
                        owner_id=owner_id,
                    ))
                elif parsed.path == "/api/data/stage":
                    res = controller.stage_scenario(sid, scenario=body.get("scenario", "B"), owner_id=owner_id)
                    self._send_json(HTTPStatus.OK, res)
                elif parsed.path == "/api/data/edit":
                    if body.get("mask_date"):
                        res = controller.mask_day_coverage(sid, date=body["mask_date"], owner_id=owner_id)
                    else:
                        res = controller.edit_current_bucket(
                            sid,
                            date=body["date"],
                            start=body["start"],
                            cups=body.get("cups"),
                            visits=body.get("visits"),
                            availability=body.get("availability"),
                            owner_id=owner_id,
                        )
                    self._send_json(HTTPStatus.OK, res)
                else:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "未找到接口"})
            except (KeyError, ValueError, TypeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

    return Handler


def create_server(host="127.0.0.1", port=8765, controller=None):
    ctrl = controller or DemoController()
    return ThreadingHTTPServer((host, port), make_handler(ctrl))


def main(argv=None):
    default_port = int(os.getenv("PORT", "8765"))
    parser = argparse.ArgumentParser(description="启动小店 AI 经营助手单页演示服务")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址（默认 127.0.0.1）")
    parser.add_argument("--port", type=int, default=default_port, help=f"监听端口（默认 {default_port}）")
    parser.add_argument("--scenario", choices=list(VALID_SCENARIOS), default="A", help="初始样本（默认 A）")
    parser.add_argument("--timeout-once", action="store_true", help="首次漏斗查询注入一次超时")
    args = parser.parse_args(argv)

    controller = DemoController()
    controller.reset_session("default", scenario=args.scenario, timeout_once=args.timeout_once)
    server = create_server(args.host, args.port, controller=controller)
    health = controller.check_health()
    print(f"街角咖啡 AI 经营助手已启动：http://{args.host}:{args.port}")
    print(f"模型配置：{health['provider']}（{health['hint']}）")
    print("按 Ctrl+C 停止服务。")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n服务已停止。")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
