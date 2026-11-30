"""Genuine multi-turn Function Calling AI agent for the coffee shop owner."""

from copy import deepcopy
from decimal import Decimal, InvalidOperation
import json
import re

from .data import AFTERNOON, PERIOD_A, PERIOD_B, STORE, build_dataset
from .providers import ModelError
from .provenance import normalize_text, verify_number_provenance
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
1. **先查后问**：遇到「最近生意不行，怎么办？」这类没点名商品也没明确目标的宽泛问题，本轮**必须按两步调 `sales_breakdown`**：第一步传 `product=null, group_by=['product']` 找出降幅最大的商品；第二步立刻把该商品名称填入 `product`、传 `group_by=['channel', 'timeslot']`（不要再传 `product=null`）钻取该商品的渠道与时段降幅，直接报出该商品与具体时段掉量，然后立刻停下来反问店主这次更在意多卖几杯还是多赚钱；**在店主未确认经营目标前，本轮禁止调用 `funnel_and_supply`**。不要把渠道和时段筛选推回给老板。
2. **自由提问灵活回应**：不管老板问哪款商品（比如冰美式、燕麦拿铁）、哪个时段或堂食、不同券额（1 元、2 元、3 元），还是追问外部原因（天气、竞品、出餐慢），都要结合实际工具查询结果回应；系统里没有的数据（比如天气、竞品活动、门店评分）就坦诚说明需要店里核实，不能编造。
3. **漏斗排查顺序（R1/R2）**：诊断具体时段销量变化时，调用 `funnel_and_supply`，严格按「供给（可售时长/售罄）→ 流量（访问）→ 转化（可售期间每百次访问售出）」排查。
4. **成本底线（R3）**：在店主亲口提供「扣券前单杯实收、变动成本、券由谁承担」之前，**严禁调用 `coupon_breakeven`**，也**严禁在回答里估算或写出任何人民币金额损失**（例如未获成本时不能说“每周损失 500 元”）。如果确实需要发券，礼貌请老板补充这三个数后再帮他算账。
5. **数据缺失与工具超时（R4）**：如果 `funnel_and_supply` 显示 `missing_reason`（日志缺失），保留已知的销量和访问量，明确指出缺失了哪段可售记录、可售时长和转化目前无法计算，**绝不把未知当成 0，也不要建议发券**。如果工具刚返回超时或失败，**本轮不要自己静默重调**，保留前序已查到的销量事实，如实说明明细查询超时并请老板点击重试或再问一次。
6. **多因素并行时不精确归因（R6）**：当规则判断返回 `mixed_signals=true`（供给和转化同时下降）时，明确指出两个环节都在走弱，按“先核实容易查、成本低的下架原因，再观察或验证转化”排序；**严禁说出“售罄导致少卖 X 杯、价格导致少卖 Y 杯”**。
7. **试券口径诚实透明**：测算券保本时，只测算店主本次指定的券面额（不要额外多算店主没问的面额）。调用 `coupon_breakeven` 后，写明这是按「每杯都用商家承担的券」算出的保本门槛；三个下午的参考贡献（如 900 元）是无券参考线，实际试券贡献待记录；复查时提醒看实际总贡献与参考线的差额，不要只看单一转化率。
8. **绝对严禁编造数字（R5）**：回答中出现的每一个业务数字（杯数、分钟、访问量、百分比、金额、保本杯数），必须严格来自本轮工具返回值或老板明确确认过的成本参数。**严禁自己心算工具未返回的日均杯数（例如别把一周 200 杯自己除以 5 写成「一天 40 杯」），也不要写工具未返回的观察天数（例如别写「盯 3 天」「观察 5 天」，改用「观察几天」）**。"""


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
                        "type": "string",
                        "description": "指定商品名称（生椰拿铁/冰美式/燕麦拿铁/桂花乌龙拿铁），查全店所有商品时请省略或传空字符串。",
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
_LIST_ITEM_RE = re.compile(r"(?:^|\n)\s*\d+[.、)]$")
_DELTA_BEFORE_RE = re.compile(r"(?:差|只差|少|降|跌|低|亏|减|掉)\s*(?:了|约|达)?\s*$")
_DECLINE_AFTER_RE = re.compile(r"^\s*(?:杯|个)?\s*(?:的?缺口|是怎么丢|是如何丢|是怎么少|是怎么掉|没了|丢了|差额|降幅)")
_SAFE_ONE_IDIOM_RE = re.compile(
    r"一天(?:不落|差不多|约|大约|大概|半小时|左右|到晚)"
    r"|(?<!第)(?<![\d零二三四五六七八九十])一次(?!访问|点击|下单|购买|成交)"
    r"|每百次(?=\s*(?:可售|有效)?\s*(?:访问|点击|浏览|进店))"
)
_SAFE_GRANULARITY_RE = re.compile(r"15\s*分钟\s*(?:明细|粒度|间隔|桶)")
_DSML_TAIL_RE = re.compile(r"<[｜|]DSML[｜|][\s\S]*")


def _strip_dsml(text):
    return _DSML_TAIL_RE.sub("", text or "").strip()


def _format_missing_hints(text, tokens):
    """Pinpoint exact context snippets around unverified numbers so rewrite never misses them."""
    norm = normalize_text(text)
    hints = []
    for tok in tokens:
        pat = re.compile(rf"(?<!\d)(?<!\d[.,]){re.escape(tok)}(?!\d|[.,]\d)")
        m = pat.search(norm)
        if m:
            snippet = norm[max(0, m.start() - 12):m.end() + 12].replace("\n", " ")
            hints.append(f"{tok}（出现在“…{snippet}…”）")
        else:
            hints.append(tok)
    return "、".join(hints)


def _unsupported_business_numbers(text, records, allowed_decimals=None):
    """Filter R5 mismatches down to real business numbers (fail-closed on normalized text)."""
    if not records:
        return []
    sanitized = _SAFE_GRANULARITY_RE.sub("", _SAFE_ONE_IDIOM_RE.sub("", text))
    raw_missing = verify_number_provenance(sanitized, records)
    if not raw_missing:
        return []
    norm_text = normalize_text(sanitized)
    allowed = allowed_decimals or set()
    flagged = []
    for token in raw_missing:
        if not token.endswith("%"):
            try:
                if Decimal(token.replace(",", "")) in allowed:
                    continue
            except InvalidOperation:
                pass
        pattern = re.compile(rf"(?<!\d)(?<!\d[.,]){re.escape(token)}(?!\d|[.,]\d)")
        matches = list(pattern.finditer(norm_text))
        if not matches:
            # Fail closed if provenance flagged a token we cannot cleanly locate.
            flagged.append(token)
            continue
        has_risk = False
        for m in matches:
            pos, end = m.start(), m.end()
            before = norm_text[max(0, pos - 16):pos]
            after = norm_text[end:end + 10]
            if _LIST_ITEM_RE.search(norm_text[max(0, pos - 8):end + 1]):
                continue
            if (_DELTA_BEFORE_RE.search(before) or _DECLINE_AFTER_RE.match(after)) and not token.startswith("-"):
                unit_suffix = after.lstrip()[:1] if _UNIT_AFTER_RE.match(after) else ""
                if not verify_number_provenance(f"下降 {token}{unit_suffix}", records):
                    continue
            if not _UNIT_AFTER_RE.match(after) and "第" in before[-2:]:
                try:
                    if abs(float(token.replace(",", "").rstrip("%"))) < 10:
                        continue
                except ValueError:
                    pass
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
        self.confirmed_cost = {}
        self._turn_guard = {"reanalysis": False, "fuzzy_opener": False, "timed_out": set()}

    def _extract_owner_cost_terms(self, message):
        """Parse explicitly stated net receipt, variable cost, per-cup margin, and coupon funding."""
        norm = normalize_text(message)
        labels = {
            "net": r"实收|到手|到账|入账|进账|售价|单价|收款",
            "cost": r"成本|原料|包材|物料",
            "margin": r"(?:单杯|每杯)(?:贡献|毛利)|(?:贡献|毛利)",
            "other": r"损失|亏损|少卖|发券|券额|面额|优惠|让利|减|发|折",
        }
        rumor_re = re.compile(r"有人说|听说|真的吗|真假")
        for clause in re.split(r"[,，。；;、\n]", norm):
            if not clause.strip() or rumor_re.search(clause):
                continue
            for m in re.finditer(r"(?<![\d.])\d+(?:\.\d+)?(?![\d.])", clause):
                prefix = clause[:m.start()]
                after = clause[m.end():m.end() + 4]
                if after.lstrip().startswith(("折", "杯", "次", "分", "%")):
                    continue
                hits = [(hm.end(), field) for field, pat in labels.items() for hm in re.finditer(pat, prefix)]
                if not hits:
                    continue
                field = max(hits)[1]
                if field not in ("net", "cost", "margin"):
                    continue
                try:
                    val = Decimal(m.group())
                except InvalidOperation:
                    continue
                if not val.is_finite() or val < 0:
                    continue
                if field in ("net", "cost"):
                    self.confirmed_cost[field] = val
                    self.confirmed_cost.pop("margin", None)
                else:
                    self.confirmed_cost["margin"] = val
                    self.confirmed_cost.pop("net", None)
                    self.confirmed_cost.pop("cost", None)
            if re.search(r"平台|分摊|共同承担|一起出|各出一半", clause):
                self.confirmed_cost["funding"] = "other"
            elif re.search(
                r"(?:商家|我们|店里|门店|我来|自己|本店).{0,8}(?:全额|承担|自己出|自己贴|出钱|补贴)"
                r"|(?:全额|承担).{0,6}(?:商家|我们|店里)",
                clause,
            ):
                self.confirmed_cost["funding"] = "merchant"

    def _confirmed_number_set(self):
        """Only numbers explicitly confirmed as valid cost/receipt/margin may appear outside tool results."""
        nums = set()
        for key in ("net", "cost", "margin"):
            if key in self.confirmed_cost:
                nums.add(self.confirmed_cost[key])
        if "net" in self.confirmed_cost and "cost" in self.confirmed_cost:
            nums.add(self.confirmed_cost["net"] - self.confirmed_cost["cost"])
        return nums

    def _emit(self, event_type, **payload):
        if self._on_event is not None:
            self._on_event({"type": event_type, "run_id": self.run.run_id, **payload})

    def _call_model(self, kind, messages, tools=TOOL_SCHEMAS):
        for attempt in range(2):
            audit = {"kind": kind, "model": self.provider.label, "message_count": len(messages)}
            self._emit("model_start", kind=kind, model=self.provider.label)
            try:
                res = self.provider.complete_messages(messages, tools=tools)
                break
            except ModelError as exc:
                self.inferences.append({**audit, "error": str(exc)})
                self._emit("model_end", kind=kind, model=self.provider.label, ok=False, error=str(exc))
                if attempt == 0 and str(exc) == "模型返回的工具调用参数格式无效":
                    continue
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
            if isinstance(product, str) and product.strip().lower() in ("", "null", "none", "全店"):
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
            if "funnel_and_supply" in self._turn_guard.get("timed_out", ()):
                return {
                    "status": "blocked",
                    "error": "明细查询在本轮刚刚超时，请先如实向店主说明明细查询超时、保留已查到的销量记录，并请店主点击重试或让你再查一次。",
                }
            if self._turn_guard.get("fuzzy_opener"):
                return {
                    "status": "blocked",
                    "error": "店主首轮提问较宽泛且未明确具体商品或经营目标，请先基于全店及分时销量结果告诉店主哪款商品、哪个时段掉得最多，并反问本次更在意多卖几杯还是多赚钱，待确认后再调用漏斗工具。",
                }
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
            latest_funnel = next(
                (r for r in reversed(self.run.records)
                 if r.get("name") == "funnel_and_supply" and r.get("status") in ("success", "partial") and r.get("result")),
                None,
            )
            if latest_funnel is None:
                return {
                    "status": "blocked",
                    "error": "请先调用 funnel_and_supply 查询该时段实际销量与访问量，再评估是否测算发券。",
                }
            current = (latest_funnel.get("result") or {}).get("current") or {}
            if current.get("missing_reason"):
                return {
                    "status": "blocked",
                    "error": "当前可售日志存在缺口，按规则 R4 严禁测算券额，请先请店主补齐可售记录。",
                }
            funding = self.confirmed_cost.get("funding")
            if funding == "other":
                return {
                    "status": "blocked",
                    "error": "该券非商家全额承担，当前保本测算仅适用于商家全额承担场景。",
                }
            if "net" in self.confirmed_cost and "cost" in self.confirmed_cost:
                margin = self.confirmed_cost["net"] - self.confirmed_cost["cost"]
            else:
                margin = self.confirmed_cost.get("margin")
            if margin is None or funding != "merchant":
                return {
                    "status": "blocked",
                    "error": "店主尚未确认扣券前单杯实收、每杯变动成本及商家全额承担方式（按规则 R3 严禁自行假设成本或提前算券），请先向店主确认这三项后再测算。",
                }
            try:
                face_val = Decimal(str(args.get("coupon_value")))
            except (InvalidOperation, ValueError, TypeError):
                return {"status": "blocked", "error": "请提供有效的正数券面额（元）。"}
            if not face_val.is_finite() or face_val <= 0:
                return {"status": "blocked", "error": "券面额必须大于 0 元。"}

            cleaned = dict(args)
            cleaned["cups_now"] = current["cups_sold"]
            cleaned["visits"] = current["total_visits"]
            cleaned["margin_per_cup"] = float(margin)
            cleaned["coupon_value"] = float(face_val)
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
        saved_cost = deepcopy(self.confirmed_cost)
        record_start = len(self.run.records)
        is_first_turn = len(self.turns) == 0 and not _reanalysis
        has_specific_scope_or_goal = (
            any(p in text for p in self.products)
            or bool(re.search(r"为什么|原因|售罄|下架|断货|外卖|堂食|上午|下午|晚上|赚|毛利|贡献|利润|多卖|券|打折|\d{1,2}[:点时]", text))
        )
        self._turn_guard = {
            "reanalysis": _reanalysis,
            "fuzzy_opener": is_first_turn and not has_specific_scope_or_goal,
            "timed_out": set(),
        }

        if not self.question:
            self.question = text
        elif not _reanalysis:
            self.owner_notes.append(text)
        if not _reanalysis:
            self._extract_owner_cost_terms(text)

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
                    answer = _strip_dsml(res.get("content") or "")
                    break
                self.messages.append(self._assistant_tool_message(res))
                for tc in calls:
                    rec = self._execute_tool(tc["name"], tc["arguments"])
                    if rec.get("status") == "blocked":
                        payload = rec
                    elif rec["status"] in ("success", "partial"):
                        payload = rec["result"]
                    else:
                        if rec.get("status") == "timeout":
                            self._turn_guard["timed_out"].add(tc["name"])
                        payload = {
                            "status": rec["status"],
                            "error": rec.get("error"),
                        }
                    # Also include the auto-appended assess_funnel rule summary when present.
                    if (tc["name"] == "funnel_and_supply" and rec.get("status") != "blocked"
                            and self.run.records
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
                answer = _strip_dsml(res.get("content") or "")

            if not answer:
                answer = "我已经查看了门店记录，请问你希望优先从哪部分继续看？"

            # R5 provenance check with clean tool-free rewrite (up to 2 attempts)
            provenance = {"status": "no_tools" if not self.run.records else "verified", "unmatched": []}
            if self.run.records:
                allowed = self._confirmed_number_set()
                truly_missing = _unsupported_business_numbers(
                    answer, self.run.records, allowed_decimals=allowed
                )
                if truly_missing:
                    for _ in range(2):
                        rewrite_msgs = [
                            {
                                "role": "system",
                                "content": "你是门店经营助手的文字校对员。只改写给定中文回复，严禁调用任何工具，严禁输出任何 XML/DSML 标签、代码块或“系统核验”字样。",
                            },
                            {
                                "role": "user",
                                "content": (
                                    "系统核验提醒：以下中文回复中的这些数字在门店工具证据里找不到依据或精度不匹配："
                                    + _format_missing_hints(answer, truly_missing)
                                    + "。\n请必须逐条改写上述括号标出的具体片段（例如把未在工具返回的 `15:00` 改成 `15:30` 或“下午高峰前”，把自算的 `15 分钟` 改成“每天最后那段售罄时间”，删去未核对百分比或额外券面额、把“1杯”改成“单杯”、把“观察3天”改成“观察几天”），禁止原封不动照抄原文，完整保留其余已核对事实，直接输出改写后正文：\n\n"
                                    + answer
                                ),
                            },
                        ]
                        revised = self._call_model("r5_rewrite", rewrite_msgs, tools=None)
                        revised_text = _strip_dsml(revised.get("content") or "")
                        if revised_text:
                            answer = revised_text
                        truly_missing = _unsupported_business_numbers(
                            answer, self.run.records, allowed_decimals=allowed
                        )
                        if not truly_missing:
                            break
                    provenance = {
                        "status": "unverified" if truly_missing else "rewritten",
                        "unmatched": truly_missing,
                    }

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
            self.confirmed_cost = saved_cost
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
