"""Genuine multi-turn Function Calling AI agent for the coffee shop owner."""

from copy import deepcopy
import json
import re

from .data import AFTERNOON, PERIOD_A, PERIOD_B, STORE, build_dataset
from .providers import ModelError
from .provenance import verify_number_provenance
from .runtime import ToolRun


SYSTEM_PROMPT = f"""你是「{STORE}」的经营分析搭档。你在和店老板当面聊店里的账。

门店当前可查数据范围（工作日）：
- 上周基准：{PERIOD_A[0]} 至 {PERIOD_A[1]}
- 本周诊断：{PERIOD_B[0]} 至 {PERIOD_B[1]}
- 可查商品：生椰拿铁、冰美式、燕麦拿铁、桂花乌龙拿铁
- 可查渠道：外卖（10:00-14:00、14:00-16:00、16:00-20:00，也可按 15 分钟对齐时段查询）、堂食（10:00-20:00 全天）

说话方式要求（非常重要）：
1. 用自然、口语化、连贯的中文段落交流，像懂行的老同事或店长当面沟通。
2. 禁止机器人腔（不要说“好的，我来为您分析”“综上所述”“值得注意的是”“作为一个AI”）。
3. 页面上已经会展示数据卡片和图表，不要把卡片里的每一行数字机械地逐条念一遍；挑真正影响决定的重点说透，重点讲清楚“为什么”和“明天先做什么、怎么做完后怎么看效果”。
4. 不要输出任何工具英文名（如 sales_breakdown）、JSON 字段名或 `#2` 这类内部编号。

分析纪律（必须严格遵守）：
1. **先查后问**：遇到“最近卖不动了”“最近生意不行”等宽泛问题，先调用 `sales_breakdown` 查全店或分时段销量，直接告诉老板哪款商品、哪个时段掉了多少，再问一个真正会影响决策的问题（例如：这次更在意多卖几杯，还是下午这两小时多赚一点？）。不要把渠道和时段筛选推回给老板。
2. **自由提问灵活回应**：不管老板问哪款商品（比如冰美式、燕麦拿铁）、哪个时段或堂食、不同券额（1 元、2 元、3 元），还是追问外部原因（天气、竞品、出餐慢），都要结合实际工具查询结果回应；系统里没有的数据（比如天气、竞品活动、门店评分）就坦诚说明需要店里核实，不能编造。
3. **漏斗排查顺序（R1/R2）**：诊断具体时段销量变化时，调用 `funnel_and_supply`，严格按「供给（可售时长/售罄）→ 流量（访问）→ 转化（可售期间每百次访问售出）」排查。
4. **成本底线（R3）**：在店主亲口提供「扣券前单杯实收、变动成本、券由谁承担」之前，**严禁调用 `coupon_breakeven`**，也**严禁在回答里估算或写出任何人民币金额损失**（例如未获成本时不能说“每周损失 500 元”）。如果确实需要发券，礼貌请老板补充这三个数后再帮他算账。
5. **数据缺失与工具超时（R4）**：如果 `funnel_and_supply` 显示 `missing_reason`（日志缺失），保留已知的销量和访问量，明确指出缺失了哪段可售记录、可售时长和转化目前无法计算，**绝不把未知当成 0，也不要建议发券**。如果工具返回超时或失败，保留前序已查到的销量事实，如实说明明细查询超时并请老板点击重试或再问一次。
6. **多因素并行时不精确归因（R6）**：当规则判断返回 `mixed_signals=true`（供给和转化同时下降）时，明确指出两个环节都在走弱，按“先核实容易查、成本低的下架原因，再观察或验证转化”排序；**严禁说出“售罄导致少卖 X 杯、价格导致少卖 Y 杯”**。
7. **试券口径诚实透明**：调用 `coupon_breakeven` 后，写明这是按「每杯都用商家承担的券」算出的保本门槛；三个下午的参考贡献（如 900 元）是无券参考线，实际试券贡献待记录；复查时提醒看实际总贡献与参考线的差额，不要只看单一转化率。
8. **绝对严禁编造数字（R5）**：回答中出现的每一个业务数字（杯数、分钟、访问量、百分比、金额、保本杯数），必须严格来自本轮工具返回值或老板刚才说过的数字。"""


TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "sales_breakdown",
            "description": "按商品、渠道或时段汇总对比上周与本周的工作日销量，用于自动定位降幅最大的商品或时段。",
            "parameters": {
                "type": "object",
                "properties": {
                    "product": {
                        "type": ["string", "null"],
                        "description": "指定商品名称（生椰拿铁/冰美式/燕麦拿铁/桂花乌龙拿铁），传 null 查询全店所有商品。",
                    },
                    "group_by": {
                        "type": "array",
                        "items": {"type": "string", "enum": ["product", "channel", "timeslot"]},
                        "description": "分组维度，如 ['product'] 查全店各商品，['channel', 'timeslot'] 查某商品分渠道时段。",
                    },
                },
                "required": ["group_by"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "funnel_and_supply",
            "description": "查询指定商品、渠道和时段的 15 分钟明细漏斗：售出杯数、可售时长、售罄时段、可售/不可售访问、可售转化、促销记录、日志覆盖率，并自动运行固定规则评估（供给→流量→转化）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "product": {
                        "type": "string",
                        "description": "商品名称，如 生椰拿铁、冰美式、燕麦拿铁、桂花乌龙拿铁。",
                    },
                    "channel": {
                        "type": "string",
                        "enum": ["外卖", "堂食"],
                        "description": "销售渠道。",
                    },
                    "time_window": {
                        "type": "string",
                        "description": "15 分钟对齐的时间段，如 '14:00-16:00'、'10:00-14:00'、'16:00-20:00' 或 '10:00-20:00'。",
                    },
                },
                "required": ["product", "channel", "time_window"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "coupon_breakeven",
            "description": "在店主明确给出单杯实收、变动成本和商家全额承担券后，计算追平当前无券贡献所需的保本杯数、需多卖杯数和试券期参考基线。",
            "parameters": {
                "type": "object",
                "properties": {
                    "cups_now": {"type": "integer", "description": "当前该时段售出杯数，来自 funnel_and_supply 返回的 current.cups_sold。"},
                    "margin_per_cup": {"type": "number", "description": "扣券前单杯贡献（元）= 扣券前单杯实收 - 每杯变动成本。"},
                    "coupon_value": {"type": "number", "description": "要测算的每杯券面额（元），如 2 或 1。"},
                    "visits": {"type": "integer", "description": "该时段总访问次数，来自 funnel_and_supply 返回的 current.total_visits。"},
                    "days": {"type": "integer", "description": "当前周期天数，默认 5。"},
                    "trial_days": {"type": "integer", "description": "试券观察天数，默认 3。"},
                },
                "required": ["cups_now", "margin_per_cup", "coupon_value", "visits"],
            },
        },
    },
]


_UNIT_AFTER_RE = re.compile(r"^\s*(?:元|块钱|杯|次|分钟|%|折)")
_LIST_ITEM_RE = re.compile(r"(?:^|\n)\s*\d+[.、)]\s*$")
_DELTA_BEFORE_RE = re.compile(r"(?:差|只差|少|降|跌|低|亏|减)\s*(?:了|约|达)?\s*$")


def _unsupported_business_numbers(text, records):
    """Filter R5 mismatches down to real business numbers so harmless prose ordinals pass."""
    if not records:
        return []
    raw_missing = verify_number_provenance(text, records)
    if not raw_missing:
        return []
    flagged = []
    for token in raw_missing:
        has_risk = False
        pattern = re.compile(rf"(?<![\d.,]){re.escape(token)}(?![\d.,])")
        for m in pattern.finditer(text):
            pos, end = m.start(), m.end()
            before = text[max(0, pos - 16):pos]
            after = text[end:end + 8]
            if _LIST_ITEM_RE.search(text[max(0, pos - 8):end + 2]):
                continue
            if _DELTA_BEFORE_RE.search(before) and not token.startswith("-"):
                unit_suffix = after.lstrip()[:1] if _UNIT_AFTER_RE.match(after) else ""
                if not verify_number_provenance(f"下降 {token}{unit_suffix}", records):
                    continue
            if _UNIT_AFTER_RE.match(after):
                has_risk = True
                break
            try:
                val = abs(float(token.replace(",", "").rstrip("%")))
                if val >= 10:
                    has_risk = True
                    break
            except ValueError:
                has_risk = True
                break
            if "第" not in before[-2:]:
                has_risk = True
                break
        if has_risk and token not in flagged:
            flagged.append(token)
    return flagged


class ShopAgent:
    """True multi-turn Tool-Calling agent using deterministic local tools and R1-R6 guardrails."""

    def __init__(self, provider, scenario="A", *, faults=None, dataset=None, on_event=None):
        self.provider = provider
        self.scenario = scenario
        self.dataset = dataset if dataset is not None else build_dataset(scenario)
        self._on_event = on_event
        self.run = ToolRun(self.dataset, faults, on_event=on_event)
        self.products = sorted({row.product for row in self.dataset.buckets})
        self.question = ""
        self.messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        self.turns = []
        self.inferences = []
        self.owner_notes = []

    def _emit(self, event_type, **payload):
        if self._on_event is not None:
            self._on_event({"type": event_type, "run_id": self.run.run_id, **payload})

    def _call_model(self, kind, messages, tools=TOOL_SCHEMAS):
        audit = {"kind": kind, "model": self.provider.label, "message_count": len(messages)}
        self._emit("model_start", kind=kind, model=self.provider.label)
        try:
            res = self.provider.complete_messages(messages, tools=tools)
        except ModelError as exc:
            self.inferences.append({**audit, "error": str(exc)})
            self._emit("model_end", kind=kind, model=self.provider.label, ok=False, error=str(exc))
            raise
        self.inferences.append({
            **audit,
            "content": res.get("content", ""),
            "tool_calls": [{"name": tc["name"], "arguments": deepcopy(tc["arguments"])} for tc in res.get("tool_calls", [])],
        })
        self._emit("model_end", kind=kind, model=self.provider.label, ok=True)
        return res

    def _execute_tool(self, name, args):
        args = dict(args or {})
        if name == "sales_breakdown":
            product = args.get("product")
            if product == "":
                product = None
            group_by = args.get("group_by") or ["product"]
            return self.run.call(
                "sales_breakdown",
                store=STORE,
                product=product,
                period_a=PERIOD_A,
                period_b=PERIOD_B,
                group_by=group_by,
            )
        if name == "funnel_and_supply":
            tw = str(args.get("time_window") or "14:00-16:00").replace(" ", "")
            return self.run.call(
                "funnel_and_supply",
                store=STORE,
                product=args.get("product") or "生椰拿铁",
                channel=args.get("channel") or "外卖",
                period_a=PERIOD_A,
                period_b=PERIOD_B,
                time_window=tw,
            )
        if name == "coupon_breakeven":
            cleaned = dict(args)
            for k in ("cups_now", "visits", "days", "trial_days"):
                if k in cleaned and isinstance(cleaned[k], float) and cleaned[k].is_integer():
                    cleaned[k] = int(cleaned[k])
            return self.run.call("coupon_breakeven", **cleaned)
        return self.run.call(name, **args)

    @staticmethod
    def _assistant_tool_message(res):
        calls = res.get("tool_calls") or []
        if not calls:
            return {"role": "assistant", "content": res.get("content", "")}
        return {
            "role": "assistant",
            "content": res.get("content") or "",
            "tool_calls": [
                {
                    "id": tc["id"],
                    "type": "function",
                    "function": {
                        "name": tc["name"],
                        "arguments": json.dumps(tc["arguments"], ensure_ascii=False),
                    },
                }
                for tc in calls
            ],
        }

    def send(self, message, *, _reanalysis=False, _system_hint=None):
        text = str(message or "").strip()
        if not text:
            return {"kind": "clarification", "text": "你想先看店里哪款商品或哪笔账？"}

        saved_messages = deepcopy(self.messages)
        saved_question = self.question
        saved_notes = list(self.owner_notes)
        record_start = len(self.run.records)

        if not self.question:
            self.question = text
        elif not _reanalysis:
            self.owner_notes.append(text)

        if _system_hint:
            self.messages.append({"role": "system", "content": _system_hint})
        self.messages.append({"role": "user", "content": text})

        try:
            answer = ""
            for step in range(6):
                kind = "agent_turn" if step == 0 else "agent_followup"
                res = self._call_model(kind, self.messages, tools=TOOL_SCHEMAS)
                calls = res.get("tool_calls") or []
                if not calls:
                    answer = (res.get("content") or "").strip()
                    break
                self.messages.append(self._assistant_tool_message(res))
                for tc in calls:
                    rec = self._execute_tool(tc["name"], tc["arguments"])
                    payload = rec["result"] if rec["status"] in ("success", "partial") else {
                        "status": rec["status"],
                        "error": rec.get("error"),
                    }
                    # Also include the auto-appended assess_funnel rule summary when present.
                    if (tc["name"] == "funnel_and_supply" and self.run.records
                            and self.run.records[-1].get("name") == "assess_funnel"):
                        payload = {
                            "funnel": payload,
                            "rule_assessment": self.run.records[-1]["result"],
                        }
                    self.messages.append({
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "name": tc["name"],
                        "content": json.dumps(payload, ensure_ascii=False),
                    })
            else:
                res = self._call_model("agent_final", self.messages, tools=None)
                answer = (res.get("content") or "").strip()

            if not answer:
                answer = "我已经查看了门店记录，请问你希望优先从哪部分继续看？"

            # R5 provenance check with 1-shot rewrite if unsupported business numbers appear
            provenance = {"status": "no_tools" if not self.run.records else "verified", "unmatched": []}
            if self.run.records:
                # Include user's own stated numbers as valid context alongside tool records
                unmatched = _unsupported_business_numbers(answer, self.run.records)
                if unmatched:
                    # Check if unmatched numbers were actually stated by the owner in conversation
                    owner_text = " ".join([self.question] + self.owner_notes)
                    truly_missing = [
                        tok for tok in unmatched
                        if tok.rstrip("%") not in owner_text and tok not in owner_text
                    ]
                    if truly_missing:
                        self.messages.append({"role": "assistant", "content": answer})
                        self.messages.append({
                            "role": "user",
                            "content": (
                                "系统核验提醒：你刚才回复里的数字 "
                                + "、".join(truly_missing)
                                + " 在本轮工具返回值和我说过的话里都找不到依据。"
                                "请立刻改写刚才给我的回复，删掉或修正这些没有依据的数字，保持自然口语，不要提“系统核验”。"
                            ),
                        })
                        revised = self._call_model("r5_rewrite", self.messages, tools=None)
                        revised_text = (revised.get("content") or "").strip()
                        if revised_text:
                            answer = revised_text
                        still = [
                            tok for tok in _unsupported_business_numbers(answer, self.run.records)
                            if tok.rstrip("%") not in owner_text and tok not in owner_text
                        ]
                        provenance = {
                            "status": "unverified" if still else "rewritten",
                            "unmatched": still,
                        }
                        self.messages.pop()  # keep clean history without internal reminder
                        self.messages.pop()

            self.messages.append({"role": "assistant", "content": answer})
            record_end = len(self.run.records)
            reply = {"kind": "agent", "text": answer, "provenance": provenance}
            turn = {
                "user": text,
                "assistant": deepcopy(reply),
                "record_start": record_start,
                "record_end": record_end,
            }
            if _reanalysis:
                turn["reanalysis"] = True
            self.turns.append(turn)
            return reply
        except ModelError:
            self.messages = saved_messages
            self.question = saved_question
            self.owner_notes = saved_notes
            raise

    def reanalyse(self, scenario, *, dataset=None, faults=None):
        """Re-run the original question on a fresh snapshot with zero old evidence migrated."""
        if not self.question:
            raise ValueError("请先提出一个经营问题，再切换数据重新分析。")
        new = ShopAgent(
            self.provider,
            scenario,
            faults=faults,
            dataset=dataset,
            on_event=self._on_event,
        )
        goal_notes = [n for n in self.owner_notes if any(k in n for k in ("赚", "毛利", "贡献", "利润", "销量", "杯"))]
        hint = (
            "门店的底层经营数据刚刚已切换为新快照。请基于全新快照重新调用工具查证并回答店主，"
            "切勿沿用或提及之前旧数据的结论或数字。"
        )
        if goal_notes:
            hint += " 店主此前明确过的经营偏好：" + "；".join(goal_notes) + "，请直接沿用该目标，不必重复询问。"
        reply = new.send(self.question, _reanalysis=True, _system_hint=hint)
        return new, reply

    def transcript(self):
        return {
            "model": self.provider.label,
            "scenario": self.scenario,
            "run_id": self.run.run_id,
            "question": self.question,
            "turns": self.turns,
            "model_calls": self.inferences,
            "tool_records": self.run.records,
        }
