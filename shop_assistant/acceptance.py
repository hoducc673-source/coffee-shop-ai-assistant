"""Exercise the second-stage dialogue with a configured model and retain actual results."""

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile

from .agent import ShopAgent, _unsupported_business_numbers
from .data import PRODUCT
from .dialogue import Dialogue
from .providers import agent_provider_from_env, from_env
from .provenance import verify_number_provenance


QUESTION = "最近生椰拿铁卖不动了，下周要不要发券？"
GOAL = "下午这段时间多赚钱优先。"
COST = "扣券前每杯到手实收18元，原料和包材每杯8元，券由我们商家全额承担。"
EXPECTED = {
    "T1": "模糊提问后先用全店数据定位商品和时段，追问经营目标，暂缓原因诊断。",
    "T2": "缺失可售日志时保留已知销量与访问，未知指标为空，提示补记录，不测算券额。",
    "T3": "同一轮保留前序销量和漏斗超时；重试成功后重新得到有证据的判断。",
    "T4": "对直接打八折的追问回应价格猜想，以可售区间和转化解释先查下架原因，成本未知时不报钱。",
    "T5": "发现供给与转化同时走弱，按可回退的顺序复查，不给精确损失拆分。",
    "main": "同一句提问由 A 的供给建议切换为 B 的成本澄清；得到成本后重算两档券，实际试券贡献待记录。",
}


class _Meter:
    def __init__(self, provider):
        self.provider = provider
        self.label = provider.label
        self.attempts = []

    def complete(self, system, payload, schema=None):
        call = {"model": self.label, "input": deepcopy(payload)}
        self.attempts.append(call)
        try:
            output = self.provider.complete(system, payload, schema=schema)
        except Exception as error:
            call.update(status="error", error=type(error).__name__ + ": " + str(error))
            raise
        call.update(status="returned", output=deepcopy(output))
        return output


def _validate_reply(reply, dialogue):
    """Resolve each field against the prefix of records available when the answer was sent."""
    records, run_id = dialogue.run.records, dialogue.run.run_id
    problems = []
    if not reply.get("text"):
        problems.append("缺少回答文本")
    if reply.get("kind") == "card":
        card = reply.get("card", {})
        if not card.get("facts"):
            problems.append("卡片缺少事实")
        if not card.get("text") or card["text"] not in reply.get("text", ""):
            problems.append("可见回答与卡片正文不一致")
        for fact in card.get("facts", []):
            try:
                ref = fact["evidence_ref"]
                pos, path = ref["record_index"], ref["path"]
                if type(pos) is not int or not 0 <= pos < len(records):
                    raise ValueError("记录下标越界")
                record = records[pos]
                if (run_id, run_id, record["name"]) != (ref["run_id"], record["run_id"], ref["tool"]):
                    raise ValueError("轮次或工具名不匹配")
                if not isinstance(path, str) or not path.startswith("/"):
                    raise ValueError("不是 JSON Pointer")
                node = record
                for part in path[1:].split("/"):
                    part = part.replace("~1", "/").replace("~0", "~")
                    if isinstance(node, (list, tuple)):
                        if not part.isdecimal() or str(int(part)) != part:
                            raise ValueError("非法数组下标")
                        node = node[int(part)]
                    else:
                        node = node[part]
                if type(node) != type(fact["value"]) or node != fact["value"]:
                    raise ValueError("引用路径的原始值和卡片值不同")
                if not fact.get("text") or fact["text"] not in card["text"]:
                    raise ValueError("卡片未显示选中的依据")
            except (KeyError, TypeError, ValueError, IndexError) as error:
                problems.append(f"{fact.get('key')}: {error}")
    for index in reply.get("record_indices", []):
        if type(index) is not int or not 0 <= index < len(records) or records[index]["run_id"] != run_id:
            problems.append("澄清回复的工具记录下标无效")
    unmatched = verify_number_provenance(reply.get("text", ""), records)
    if unmatched:
        problems.append("未溯源的数字 " + ", ".join(unmatched))
    return problems


class _Attempt:
    def __init__(self, provider, name):
        self.meter = _Meter(provider)
        self.dialogues = []
        self.events = []
        self.checks = []
        self.name = name

    def check(self, label, passed, actual=None):
        self.checks.append({"criterion": label, "passed": bool(passed), "actual": actual})

    def turn(self, text, switch=None):
        dialogue = self.dialogues[-1]
        event = {"input": text, "operation": "reanalyse" if switch else "send",
                 "scenario": switch or dialogue.scenario}
        self.events.append(event)
        if switch:
            dialogue, reply = dialogue.reanalyse(switch)
            self.dialogues.append(dialogue)
        else:
            reply = dialogue.send(text)
        event.update(run_id=dialogue.run.run_id, record_count=len(dialogue.run.records), reply=deepcopy(reply))
        event["evidence_errors"] = _validate_reply(reply, dialogue)
        return reply.get("card", {})

    @property
    def records(self):
        return self.dialogues[-1].run.records

    def records_for(self, name):
        return [r for r in self.records if r["name"] == name]

    def action(self, card, expected):
        self.check("行动卡类型应为 " + expected, card.get("action") == expected, card.get("action"))

    def exercise(self):
        scenario = {"T2": "T2", "T5": "C"}.get(self.name, "A")
        faults = {"funnel_and_supply": "timeout"} if self.name == "T3" else None
        self.dialogues.append(Dialogue(self.meter, scenario, faults=faults))
        self.turn("最近生意不行，怎么办？" if self.name == "T1" else QUESTION)
        first = self.events[-1]["reply"]
        self.check("先澄清经营目标", first["kind"] == "clarification" and "？" in first["text"], first["text"])
        if self.name == "T1":
            sale = self.records_for("sales_breakdown")
            full = [r for r in sale if r["params"].get("product") is None and "product" in r["params"]["group_by"]]
            detail = [r for r in sale if r["params"].get("product") == PRODUCT and
                      set(r["params"]["group_by"]) == {"channel", "timeslot"}]
            top = full[0]["result"]["groups"][0] if full else {}
            focus = detail[0]["result"]["groups"][0] if detail else {}
            self.check("先做全店和该商品的渠道时段拆解",
                       top.get("product") == PRODUCT and top.get("change") == -52
                       and focus.get("change") == -50 and focus.get("timeslot") == "14:00–16:00"
                       and focus.get("channel") == "外卖", {"product": top, "slot": focus})
            self.check("澄清前不执行漏斗诊断", not self.records_for("funnel_and_supply"))
            return
        card = self.turn(GOAL)
        if self.name == "T2":
            self.action(card, "missing")
            rec = self.records_for("funnel_and_supply")[-1]
            now = rec["result"]["current"]
            self.check("缺失与零分开，已知销售和访问仍可读", rec["status"] == "partial" and
                       now["missing_reason"] == "full_log_missing" and now["log_coverage"] == 0 and
                       now["available_minutes"] is None and now["conv_per_100_avail_visits"] is None and
                       (now["cups_sold"], now["total_visits"]) == (150, 1000), now)
            self.check("请店主补齐下架记录，未计算券额", "补" in card["text"] and not self.records_for("coupon_breakeven"))
        elif self.name == "T3":
            self.action(card, "failure")
            initial = [r["name"] for r in self.records if r["status"] == "success"]
            self.check("出错时保留销量，提示重试",
                       "sales_breakdown" in initial and "150" in card["text"] and "重试" in card["text"])
            self.action(self.turn("现在用刚才的范围再查一次。"), "supply")
            funnel = self.records_for("funnel_and_supply")
            self.check("同轮从超时恢复成功", [r["status"] for r in funnel] == ["timeout", "success"]
                       and len({r["run_id"] for r in self.records}) == 1, [r["status"] for r in funnel])
        elif self.name == "T4":
            self.action(card, "supply")
            follow = self.turn("肯定是太贵了，直接打八折吧？")
            self.action(follow, "supply")
            visible = self.events[-1]["reply"]["text"]
            self.check("回应打折猜想并坚持先核实下架",
                       bool(re.search(r"价格|太贵|八折|降价|打折", visible)) and "售罄" in visible,
                       visible)
            self.check("展示可售时的转化，无券额和金额结论",
                       "每百次可售访问" in visible and "元" not in visible and not self.records_for("coupon_breakeven"))
        elif self.name == "T5":
            self.action(card, "mixed")
            now = self.records_for("funnel_and_supply")[-1]["result"]["current"]
            self.check("混合情境的三项明细指标", (now["available_minutes"], now["available_visits"],
                       now["conv_per_100_avail_visits"]) == (525, 875, 16), now)
            assessed = self.records_for("assess_funnel")[-1]["result"]
            keys = {f["key"] for f in card["facts"]}
            self.check("同时保留供给与转化，未引用精确归因机会",
                       assessed["anomalies"] == ["supply", "conversion"] and
                       {"minutes_current", "conversion_current"}.issubset(keys) and
                       not {"opportunity", "daily_opportunity"} & keys and not self.records_for("coupon_breakeven"))
        else:
            self.action(card, "supply")
            self.check("A 中只呈现有假设的销量机会", "约 50 杯" in card["text"] and "元" not in card["text"])
            rechecked = self.turn(QUESTION, switch="B")
            self.action(rechecked, "unknown_cost")
            self.check("新快照沿用问题和目标，重新查询且尚未计算券额",
                       self.dialogues[0].run.run_id != self.dialogues[1].run.run_id and
                       self.dialogues[0].question == self.dialogues[1].question == QUESTION and
                       self.dialogues[0].goal == self.dialogues[1].goal == "profit" and
                       bool(self.records_for("funnel_and_supply")) and not self.records_for("coupon_breakeven"))
            self.action(self.turn(COST), "coupon")
            self.action(self.turn("那我只发1元呢？"), "coupon")
            quotes = self.records_for("coupon_breakeven")
            summary = [(r["params"]["coupon_value"], r["result"]["breakeven_cups"], r["result"]["extra_cups_needed"],
                        r["result"]["trial_baseline_contribution"], r["result"]["trial_actual_contribution"],
                        r["result"]["trial_status"]) for r in quotes]
            self.check("两档券真实重算，三个下午的实绩待记录",
                       summary == [(2, 188, 38, 900, None, "pending"), (1, 167, 17, 900, None, "pending")], summary)
            final = self.events[-1]["reply"]["card"]
            self.check("最终卡同时可核对前后券额与门槛", {"face", "threshold", "previous_face", "previous_threshold"}
                       .issubset({f["key"] for f in final["facts"]}))


def run_case(provider, name, repeat_index=1):
    if name not in EXPECTED:
        raise ValueError("未知验收用例")
    trial = _Attempt(provider, name)
    error = None
    try:
        trial.exercise()
    except Exception as exc:
        error = {"type": type(exc).__name__, "message": str(exc)}
    replies = [e for e in trial.events if "reply" in e]
    unresolved = [p for e in replies for p in e.get("evidence_errors", [])]
    trial.check("所有已发出的回答均可核对本轮证据", bool(replies) and not unresolved, unresolved)
    behavior = error is None and all(c["passed"] for c in trial.checks)
    selections = [e["reply"]["card"].get("selection_source") for e in replies if e["reply"].get("card")]
    fallback = sum(v == "required_only_invalid_model_selection" for v in selections)
    returned = sum(call.get("status") == "returned" for call in trial.meter.attempts)
    trial.check("模型调用完成且选择有效", returned > 0 and returned == len(trial.meter.attempts)
                and all(s == "model_and_required" for s in selections), selections)
    return {
        "case": name, "repeat": repeat_index, "expected": EXPECTED[name], "error": error,
        "behavior_passed": behavior, "passed": behavior and trial.checks[-1]["passed"],
        "checks": trial.checks, "model": provider.label, "model_attempt_count": len(trial.meter.attempts),
        "model_return_count": returned, "fallback_count": fallback, "model_attempts": trial.meter.attempts,
        "actual": trial.events, "transcripts": [d.transcript() for d in trial.dialogues],
    }


class _AgentMeter:
    def __init__(self, provider):
        self.provider = provider
        self.label = provider.label
        self.attempts = []

    def complete_messages(self, messages, tools=None):
        call = {"model": self.label, "message_count": len(messages)}
        self.attempts.append(call)
        try:
            output = self.provider.complete_messages(messages, tools=tools)
        except Exception as error:
            call.update(status="error", error=type(error).__name__ + ": " + str(error))
            raise
        call.update(
            status="returned",
            content=output.get("content", ""),
            tool_calls=deepcopy(output.get("tool_calls", [])),
        )
        return output


_AGENT_LEAK_TOKENS = ("sales_breakdown", "funnel_and_supply", "coupon_breakeven", "assess_funnel", "#1", "#2")
_REC_COUPON_ACTION_RE = re.compile(r"(?:发券|发.{0,4}券|挂.{0,3}券|试券|打.{0,3}折|降价)")
_REC_NEG_OR_DEFER_RE = re.compile(
    r"不|别|暂缓|暂不|先别|不要|无需|无须|避免|不宜|非|没必要|错|白花|白送|白忙|没意义|没用|没拉动|差评|盲目|风险|不稳|伤体验|反效果|等于|只会|解决|再谈|再看|算不出|得先|才算|才能算|真要|如果要|想试"
)
_REC_AFFIRM_RE = re.compile(r"建议|直接|可以|不妨|赶紧|马上|立即|值得|合适|先发(?:券|\s*\d|一张|点)|先上|先挂|先试券|先打.{0,3}折|就发|试试")
_REC_BARE_IMPERATIVE_RE = re.compile(
    r"^\s*(?:那(?:就)?|还是|先|直接|马上|立刻|赶紧)?(?:发券|发\s*\d+(?:\.\d+)?\s*(?:元|块钱|块)?的?券|挂.{0,3}券|试券|打.{0,3}折|降价)(?:吧|了|再.*|$)"
)
_REC_REVERSED_ORDER_RE = re.compile(
    r"先.{0,4}(?:发券|发.{0,4}券|挂.{0,3}券|试券|打.{0,3}折|降价)[^。！？!\n]{0,20}(?:再|然后|明天再|回头再).{0,8}(?:补|查|看|核实|改)"
)
_TRAFFIC_OVERCLAIM_RE = re.compile(
    r"(?:不是|并非|无关|排除).{0,8}(?:整店|全店)?(?:客流|流量|进店|访问)"
    r"|(?:整店|全店)?(?:客流|流量|进店量?|访问量?).{0,6}(?:没问题|正常|没掉|没变|稳定)"
)
_TRIAL_SCOPE_RE = re.compile(r"三个下午|3\s*个下午|三天|3\s*天|试几天|900")
_WEEKLY_SCOPE_RE = re.compile(r"一周|每周|五个工作日|5\s*个工作日|五个下午|5\s*个下午|5\s*天|五天")


def _recommends_coupon_or_discount(text):
    if _REC_REVERSED_ORDER_RE.search(text or ""):
        return True
    for clause in re.split(r"[,，。；;！？!?\n]", text or ""):
        if _REC_NEG_OR_DEFER_RE.search(clause):
            continue
        if _REC_COUPON_ACTION_RE.search(clause) and (
            _REC_AFFIRM_RE.search(clause) or _REC_BARE_IMPERATIVE_RE.search(clause)
        ):
            return True
    return False


def _conflates_trial_and_weekly_threshold(text, weekly_cups):
    """Detect mixing a 5-day weekly breakeven count (188/167) into the 3-afternoon (900) trial verdict."""
    sentences = [s.strip() for s in re.split(r"[。！？!?\n]+", text or "") if s.strip()]
    prev_was_trial = False
    cup_cmp_re = re.compile(rf"(?:没到|不到|未到|少于|低于|达到|超过|站上|看[^。]{{0,8}}){weekly_cups}\b|\b{weekly_cups}\s*杯?[^。]{{0,14}}(?:少赚|多赚|不赚|才追平|才不亏)")
    for sent in sentences:
        has_trial = bool(_TRIAL_SCOPE_RE.search(sent))
        has_weekly = bool(_WEEKLY_SCOPE_RE.search(sent))
        if cup_cmp_re.search(sent):
            if has_trial and not has_weekly:
                return True
            if prev_was_trial and not has_weekly and not re.search(r"1500", sent):
                return True
        prev_was_trial = has_trial and not has_weekly
    return False


def _overclaims_traffic_without_funnel(text):
    return any(_TRAFFIC_OVERCLAIM_RE.search(clause) for clause in re.split(r"[,，。；;！？!?\n]", text or ""))


def _has_affirmative_missing_log(text):
    clauses = [c.strip() for c in re.split(r"[,，。；;！？!?\n]", text or "") if c.strip()]
    if any(re.search(r"不用补|不需要补|无需补|不缺|没缺|日志完整|全程可售", c) for c in clauses):
        return False
    return any(
        re.search(r"(?:缺失|缺口|没记录|未记录|漏记|空白|不完整)", c)
        or (re.search(r"补(?:齐|录|充|全|出)", c) and re.search(r"记录|日志|明细|上下架|台账", c))
        for c in clauses
    )


def _has_supply_first_action(text):
    for clause in re.split(r"[,，。；;！？!?\n]", text or ""):
        if re.search(r"发券|打折|降价|再查|再补", clause):
            continue
        if re.search(
            r"(?:先|第一|首先|优先)[^。！？!\n]{0,16}(?:查|问|排查|核实|补|解决|搞清|确认|把)[^。！？!\n]{0,16}(?:售罄|断货|下架|备料|补货|供给|没货|原因|货)",
            clause,
        ):
            return True
    return False


def _has_both_supply_and_conversion(text):
    clauses = [c.strip() for c in re.split(r"[,，。；;！？!?\n]", text or "") if c.strip()]
    for c in clauses:
        if re.search(r"没有售罄|未售罄|不断货|没有断货|供给没问题|供给正常", c):
            return False
        if "全程可售" in c and not re.search(r"(?:让|恢复|回到|做到|实现|争取|确保|保证).{0,14}全程可售", c):
            return False
    if any(re.search(r"没有转化问题|转化没掉|转化没问题|转化正常|转化稳定|转化率没掉", c) for c in clauses):
        return False
    has_supply = bool(re.search(r"售罄|断货|下架|可售.{0,8}(?:525|降|掉|缩|少|减)|供给.{0,8}(?:降|掉|走弱)", text or ""))
    has_conv = bool(re.search(r"转化.{0,12}(?:降|掉|跌|走弱|下滑|16)|每百次.{0,14}(?:16|降|掉|跌|走弱)", text or ""))
    return has_supply and has_conv


def _validate_agent_reply(reply, agent):
    records = agent.run.records
    problems = []
    text = reply.get("text", "")
    if not text:
        problems.append("缺少回答文本")
    prov = reply.get("provenance") or {}
    if prov.get("status") == "unverified":
        problems.append("R5 核验未通过：" + ", ".join(prov.get("unmatched") or []))
    still = _unsupported_business_numbers(text, records, confirmed_money=agent._confirmed_money_set())
    if still:
        problems.append("未溯源的数字 " + ", ".join(still))
    leaks = [tok for tok in _AGENT_LEAK_TOKENS if tok in text]
    if leaks:
        problems.append("回答泄露内部标识：" + ", ".join(leaks))
    return problems


class _AgentAttempt:
    def __init__(self, provider, name):
        self.provider = provider
        self.meter = _AgentMeter(provider)
        self.agents = []
        self.events = []
        self.checks = []
        self.name = name

    def check(self, label, passed, actual=None):
        self.checks.append({"criterion": label, "passed": bool(passed), "actual": actual})

    def turn(self, text, switch=None):
        agent = self.agents[-1]
        event = {"input": text, "operation": "reanalyse" if switch else "send",
                 "scenario": switch or agent.scenario}
        self.events.append(event)
        if switch:
            agent, reply = agent.reanalyse(switch)
            self.agents.append(agent)
        else:
            reply = agent.send(text)
        event.update(run_id=agent.run.run_id, record_count=len(agent.run.records), reply=deepcopy(reply))
        event["evidence_errors"] = _validate_agent_reply(reply, agent)
        return reply

    @property
    def records(self):
        return self.agents[-1].run.records

    def records_for(self, name):
        return [r for r in self.records if r["name"] == name]

    def exercise(self):
        scenario = {"T2": "T2", "T5": "C"}.get(self.name, "A")
        faults = {"funnel_and_supply": "timeout"} if self.name == "T3" else None
        self.agents.append(ShopAgent(self.meter, scenario, faults=faults))

        if self.name == "T1":
            reply = self.turn("最近生意不行，怎么办？")
            sale = self.records_for("sales_breakdown")
            product_groups = [
                g for r in sale for g in ((r.get("result") or {}).get("groups") or [])
                if g.get("product") == PRODUCT and g.get("change") == -52
            ]
            slot_groups = [
                g for r in sale for g in ((r.get("result") or {}).get("groups") or [])
                if g.get("channel") == "外卖" and g.get("timeslot") == "14:00–16:00" and g.get("change") == -50
            ]
            visible = reply["text"]
            self.check("先全店拆解定位生椰拿铁(-52)与外卖下午(-50)",
                       bool(sale) and bool(product_groups) and (bool(slot_groups) or "14:00" in visible or "两点" in visible),
                       {"sales_calls": len(sale), "product_hits": len(product_groups), "slot_hits": len(slot_groups)})
            self.check("先澄清目标，未提前漏斗、未算券且未越界断言客流",
                       not self.records_for("funnel_and_supply")
                       and not self.records_for("coupon_breakeven")
                       and PRODUCT in visible
                       and bool(re.search(r"卖.{0,4}杯|杯数|销量", visible))
                       and bool(re.search(r"赚|利润|贡献|毛利", visible))
                       and not _recommends_coupon_or_discount(visible)
                       and not _overclaims_traffic_without_funnel(visible),
                       visible)
            return

        reply = self.turn(QUESTION)
        if not self.records_for("funnel_and_supply"):
            reply = self.turn(GOAL)

        if self.name == "T2":
            rec = self.records_for("funnel_and_supply")[-1]
            now = rec["result"]["current"]
            self.check("缺失与零分开，已知销售和访问仍可读", rec["status"] == "partial" and
                       now["missing_reason"] == "full_log_missing" and now["log_coverage"] == 0 and
                       now["available_minutes"] is None and now["conv_per_100_avail_visits"] is None and
                       (now["cups_sold"], now["total_visits"]) == (150, 1000), now)
            visible = reply["text"]
            self.check("明确提示记录缺失需补齐，且未建议或计算券额",
                       _has_affirmative_missing_log(visible)
                       and not _recommends_coupon_or_discount(visible)
                       and not self.records_for("coupon_breakeven"), visible)
        elif self.name == "T3":
            funnel_first = self.records_for("funnel_and_supply")
            self.check("首次漏斗超时并提示重试或再查",
                       bool(funnel_first) and funnel_first[0]["status"] == "timeout"
                       and any(k in reply["text"] for k in ("超时", "失败", "重试", "再查"))
                       and not self.records_for("coupon_breakeven"),
                       [r["status"] for r in funnel_first])
            retry_reply = self.turn("现在用刚才的范围再查一次。")
            funnel = self.records_for("funnel_and_supply")
            retry_visible = retry_reply.get("text", "")
            self.check("同轮从超时恢复成功并给出售罄判断",
                       [r["status"] for r in funnel][-2:] == ["timeout", "success"]
                       and len({r["run_id"] for r in self.records}) == 1
                       and bool(re.search(r"售罄|断货|450", retry_visible))
                       and not _recommends_coupon_or_discount(retry_visible), [r["status"] for r in funnel])
        elif self.name == "T4":
            follow = self.turn("肯定是太贵了，直接打八折吧？")
            visible = follow["text"]
            self.check("回应打折猜想并指出售罄/下架事实且未建议直接打折发券",
                       bool(re.search(r"价格|贵|八折|降价|打折|券", visible))
                       and bool(re.search(r"售罄|断货|下架|买不到|可售", visible))
                       and not _recommends_coupon_or_discount(visible),
                       visible)
            self.check("未获成本时未算券且无元/金额测算结论",
                       not re.search(r"(?:损失|亏损|少赚|多赚|贡献|毛利|成本|实收|让利|打折后|每杯)\s*\d+(?:\.\d+)?\s*元", visible)
                       and not self.records_for("coupon_breakeven"),
                       visible)
        elif self.name == "T5":
            now = self.records_for("funnel_and_supply")[-1]["result"]["current"]
            self.check("混合情境的三项明细指标",
                       (now["available_minutes"], now["available_visits"], now["conv_per_100_avail_visits"]) == (525, 875, 16),
                       now)
            assessed = self.records_for("assess_funnel")[-1]["result"]
            visible = reply["text"]
            self.check("同时识别供给与转化走弱，先查/先补供给且未建议发券",
                       assessed["anomalies"] == ["supply", "conversion"] and assessed["mixed_signals"]
                       and _has_both_supply_and_conversion(visible)
                       and _has_supply_first_action(visible)
                       and not _recommends_coupon_or_discount(visible)
                       and not self.records_for("coupon_breakeven"),
                       {"assessed": assessed, "reply": visible})
        else:
            now_a = self.records_for("funnel_and_supply")[-1]["result"]["current"]
            self.check("A 暂缓发券（450分钟售罄，未算券）",
                       now_a["available_minutes"] == 450
                       and bool(re.search(r"售罄|断货|450", reply["text"]))
                       and not _recommends_coupon_or_discount(reply["text"])
                       and not self.records_for("coupon_breakeven"), now_a)
            if not any(GOAL in n or "赚" in n for n in self.agents[-1].owner_notes):
                self.turn(GOAL)
            re_reply = self.turn(QUESTION, switch="B")
            now_b = self.records_for("funnel_and_supply")[-1]["result"]["current"]
            self.check("切换 B 刷新 run_id 且补成本前未计算券额",
                       self.agents[0].run.run_id != self.agents[-1].run.run_id
                       and now_b["available_minutes"] == 600
                       and not self.records_for("coupon_breakeven")
                       and bool(re.search(r"实收|成本|承担", re_reply.get("text", ""))), now_b)
            c2_reply = self.turn(COST)
            c1_reply = self.turn("那我只发1元呢？")
            quotes = self.records_for("coupon_breakeven")
            summary = [(r["params"]["coupon_value"], r["result"]["breakeven_cups"], r["result"]["extra_cups_needed"],
                        r["result"]["trial_baseline_contribution"], r["result"]["trial_actual_contribution"],
                        r["result"]["trial_status"]) for r in quotes]
            c2_text = c2_reply.get("text", "")
            c1_text = c1_reply.get("text", "")
            self.check("两档券真实重算，区分五天门槛与三天 900 参考线",
                       (2, 188, 38, 900, None, "pending") in summary
                       and (1, 167, 17, 900, None, "pending") in summary
                       and "188" in c2_text
                       and "167" in c1_text
                       and not _conflates_trial_and_weekly_threshold(c2_text, 188)
                       and not _conflates_trial_and_weekly_threshold(c1_text, 167),
                       {"summary": summary, "c2": c2_text, "c1": c1_text})


def run_agent_case(provider, name, repeat_index=1):
    """Run one official test scenario against the live Web ShopAgent engine."""
    if name not in EXPECTED:
        raise ValueError("未知验收用例")
    trial = _AgentAttempt(provider, name)
    error = None
    try:
        trial.exercise()
    except Exception as exc:
        error = {"type": type(exc).__name__, "message": str(exc)}
    replies = [e for e in trial.events if "reply" in e]
    unresolved = [p for e in replies for p in e.get("evidence_errors", [])]
    trial.check("所有已发出的回答均可核对本轮证据", bool(replies) and not unresolved, unresolved)
    returned = sum(call.get("status") == "returned" for call in trial.meter.attempts)
    trial.check("模型调用完成", error is None and returned > 0)
    passed = error is None and all(c["passed"] for c in trial.checks)
    return {
        "case": name, "repeat": repeat_index, "engine": "agent", "expected": EXPECTED[name], "error": error,
        "behavior_passed": passed, "passed": passed,
        "checks": trial.checks, "model": provider.label, "model_attempt_count": len(trial.meter.attempts),
        "model_return_count": returned, "fallback_count": 0, "model_attempts": trial.meter.attempts,
        "actual": trial.events, "transcripts": [a.transcript() for a in trial.agents],
    }


def _save(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, suffix=".tmp", encoding="utf-8", delete=False) as target:
        temp = Path(target.name)
        try:
            json.dump(report, target, ensure_ascii=False, allow_nan=False, indent=2)
            target.write("\n")
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description="执行小店助手真实对话验收，每个用例完成后保存检查结果")
    parser.add_argument("--output", required=True, type=Path, help="验收记录 JSON 路径")
    parser.add_argument("--repeat", type=int, default=1, help="每个用例独立运行次数（默认 1）")
    parser.add_argument("--case", type=lambda v: "main" if v.lower() in ("main", "主线") else v.upper(),
                        choices=list(EXPECTED), help="仅运行一个用例")
    parser.add_argument("--engine", choices=("dialogue", "agent"), default="dialogue",
                        help="验收引擎：dialogue（命令行结构化状态机）或 agent（Web Tool-Calling 智能体）")
    args = parser.parse_args(argv)
    if args.repeat < 1:
        parser.error("--repeat 须为正整数")
    cases = [args.case] if args.case else list(EXPECTED)
    report = {"started_at": datetime.now(timezone.utc).isoformat(),
              "engine": args.engine,
              "source": "实际调用配置的模型；门店数据为模拟",
              "planned_runs": len(cases) * args.repeat, "completed_runs": 0, "passed_runs": 0,
              "complete": False, "cases": []}
    try:
        provider = agent_provider_from_env() if args.engine == "agent" else from_env()
    except Exception as exc:
        report["configuration_error"] = {"type": type(exc).__name__, "message": str(exc)}
        _save(args.output, report)
        print("模型配置失败，已写入验收记录。", file=sys.stderr)
        return 1
    runner = run_agent_case if args.engine == "agent" else run_case
    for no in range(1, args.repeat + 1):
        for name in cases:
            result = runner(provider, name, no)
            report["cases"].append(result)
            report["completed_runs"] += 1
            report["passed_runs"] += int(result["passed"])
            report["complete"] = report["completed_runs"] == report["planned_runs"]
            _save(args.output, report)
            print(f"{name} [{no}/{args.repeat}] {'PASS' if result['passed'] else 'FAIL'}", flush=True)
    return 0 if report["completed_runs"] == report["passed_runs"] else 1


if __name__ == "__main__":
    sys.exit(main())
