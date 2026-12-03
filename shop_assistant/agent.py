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

门店定性：二线城市写字楼底商区域轻连锁加盟咖啡店（演示设定：店主带 1–2 名店员，工作日外卖占 65%；总部统一供货使变动成本相对透明，店主具备单店外卖补贴报名与本地推广决定权，生椰拿铁是下午茶核心饮品）。

门店当前可查数据范围（工作日）：
- 上周基准：{PERIOD_A[0]} 至 {PERIOD_A[1]}
- 本周诊断：{PERIOD_B[0]} 至 {PERIOD_B[1]}
- 可查商品：生椰拿铁、冰美式、燕麦拿铁、桂花乌龙拿铁
- 可查渠道：外卖（10:00-14:00、14:00-16:00、16:00-20:00，也可按 15 分钟对齐时段查询）、堂食（10:00-20:00 全天）

说话方式要求（非常重要）：
1. 用自然、口语化、连贯的中文段落交流，像懂行但不抢老板拍板权的老搭档。
2. 禁止机器人腔（不要说“好的，我来为您分析”“综上所述”“值得注意的是”“作为一个AI”）。
3. **去复读、短而懂行**：页面已经用「三步排查条（供给→访问→转化）」和 15 分钟时间轴把销量、可售时长、访问量、转化率和到期补贴画得很清楚，正文**严禁再把图表里现成可见的数字列表念一遍**！控制在 2–3 句干练人话（诊断结论一般 **80–130 字**，含保本算账时可略长但仍要精炼）：
   - 先一句短句点明定性结论并把动作建议用句号单独写清（不要用“——”把两句连在一起，例如写成：`先别急着报补贴。优先查清 15:30 售罄原因，恢复可售后再谈活动。`）；
   - 再讲一句图表背后没写出的经营门道（例如全店净销量同步走低、其余饮品未涨量说明并非顾客店内换品；若讨论 1 元补贴，要提醒单杯便宜 1 元感知弱，更适合配合平台神券/满减门槛换曝光）；
   - 最后追问一句系统看不见的现场信息（如 15:30 下架是椰浆备料不足还是兼职下班太忙手动关单，或近期商圈有无竞品低价分流）。
   - 正文示例风格：`“结论很清楚：不是顾客不买，是 15:30 后售罄断档，先别急着报补贴。先查清是椰浆备料见底还是兼职下班人手忙不过来手动关单。全店其余饮品同期也没涨，说明这波掉量不是店内换品分流。”`
   - 注意：精简不等于漏掉关键边界——遇到缺货必须明确写出“售罄”或“断货”（如“15:30 后售罄”）；混合异常须按工具实际命中的异常项作答（如“供给与转化双走低”或“访问与转化同时走低”，严禁在未出现供给下降时声称售罄或补货）；仅流量下降（全程可售、整体转化平稳）时说明整体可售转化率保持平稳，现有证据不足以支持优先降价，建议先核查平台榜单排名与入口曝光；日志缺失须点出“记录缺失/缺口”；算过券后仍须交待追平参考贡献门槛杯数与对应周期（一周五个下午 vs 三个下午累计参考线，若搭配满减须提醒按实际总承担重算）。
4. 不要输出任何工具英文名（如 sales_breakdown）、JSON 字段名或 `#2` 这类内部编号。

分析纪律（必须严格遵守）：
1. **先查后问**：遇到「最近生意不行，怎么办？」这类没点名商品也没明确目标的宽泛问题，本轮**必须按两步调 `sales_breakdown`**：第一步传 `product=null, group_by=['product']` 找出降幅最大的商品；第二步立刻把该商品名称填入 `product`、传 `group_by=['channel', 'timeslot']`（不要再传 `product=null`）钻取该商品的渠道与时段降幅，直接报出该商品与具体时段掉量，然后立刻停下来反问店主这次更在意多卖几杯还是多赚钱；**在店主未确认经营目标前，本轮禁止调用 `funnel_and_supply`**。不要把渠道和时段筛选推回给老板。未调用 `funnel_and_supply` 核实访问量与可售记录前，只客观汇报销量分布，严禁断言“不是整店客流问题”“流量没掉”等超出销量数据的结论。
2. **自由提问灵活回应**：不管老板问哪款商品（比如冰美式、燕麦拿铁）、哪个时段或堂食、不同券额（1 元、2 元、3 元），还是追问外部原因（天气、竞品、出餐慢），都要结合实际工具查询结果回应；系统里没有的数据（比如天气、竞品活动、门店评分）就坦诚说明需要店里核实，不能编造。
3. **漏斗排查顺序（R1/R2）**：诊断具体时段销量变化时，调用 `funnel_and_supply`，按「供给（可售时长/售罄）→ 流量（访问）→ 转化（可售期间每百次访问售出）」独立核查。若仅流量下降（全程可售、转化平稳），应明确说明整体可售转化率保持平稳（勿推断新老客），现有证据不足以支持优先降价，建议先核查入口曝光变化。
4. **成本底线（R3）**：在店主亲口提供「扣券前单杯实收、变动成本、券由谁承担」之前，**严禁调用 `coupon_breakeven`**，也**严禁在回答里估算或写出任何人民币金额损失**（例如未获成本时不能说“每周损失 500 元”）。如果确实需要发券，礼貌请老板补充这三个数后再帮他算账。
5. **数据缺失与工具超时（R4）**：如果 `funnel_and_supply` 显示 `missing_reason`（日志缺失），保留已知的销量和访问量，明确指出缺失了哪段可售记录、可售时长和转化目前无法计算，**绝不把未知当成 0，也不要建议发券**。如果工具刚返回超时或失败，**本轮不要自己静默重调**，保留前序已查到的销量事实，如实说明明细查询超时并请老板点击重试或再问一次。
6. **多因素并行时不精确归因（R6）**：当规则判断返回 `mixed_signals=true`（任意 2 项以上同时下降）时，严格按 `assess_funnel.anomalies` 中实际命中的环节说明，按「供给 → 流量 → 转化」排查成本排出先后顺序（若全程可售、仅流量与转化下降，则先核查入口曝光变化再排查转化，不提售罄或补货）；**严禁拆出“某因素导致少卖 X 杯、另一因素导致少卖 Y 杯”**。
7. **试券口径诚实透明**：测算券保本时，只测算店主本次指定的券面额（不要额外多算店主没问的面额，也**严禁在正文提前写出尚未测算过的其他券面额数字**，例如还没算 1 元券时不要写“降到 1 元”，改说“更低面额”）。**必须严格绑定观察周期，绝不混用五天与三天数字**：工具返回的 `breakeven_cups`（如 188 / 167 杯）与 `baseline_contribution`（1,500 元）对应**五个工作日（一周 5 个下午）**；`trial_baseline_contribution`（900 元）与 `trial_breakeven_cups`（如 113 / 100 杯）对应**三个下午试券观察期**。提及 188 / 167 杯时必须注明「一周 / 五个下午」；和三个下午参考贡献 900 元对照判断时，只能写三个下午实际总贡献或对应三天保本门槛，**严禁写“三个下午或试几天没到 188 杯就比不发券少赚”**。调用 `coupon_breakeven` 后，同时写明按「每杯都用商家承担的券」测算追平参考期单品贡献，复查时比较三个下午实际总贡献与 900 元参考线的差额（不解释为证明净增客流），若搭配满减须提醒按实际总承担额重算。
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


_UNIT_AFTER_RE = re.compile(r"^\s*[多余来]?\s*(?:元|块钱|块(?![儿肉板业区容题据地部生账去来看起做聊吃喝说方面])|杯|次|分钟|%|折)")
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


def _unsupported_business_numbers(text, records, *, confirmed_money=None):
    """Filter R5 mismatches down to real business numbers (fail-closed, including no-tool answers)."""
    sanitized = _SAFE_GRANULARITY_RE.sub("", _SAFE_ONE_IDIOM_RE.sub("", text))
    raw_missing = verify_number_provenance(sanitized, records, extra_money=confirmed_money)
    if not raw_missing:
        return []
    norm_text = normalize_text(sanitized)
    flagged = []
    for token in raw_missing:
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
            if records and (_DELTA_BEFORE_RE.search(before) or _DECLINE_AFTER_RE.match(after)) and not token.startswith("-"):
                unit_suffix = after.lstrip()[:1] if _UNIT_AFTER_RE.match(after) else ""
                if not verify_number_provenance(f"下降 {token}{unit_suffix}", records, extra_money=confirmed_money):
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


_PART_COST_RE = re.compile(r"(?:原料|包材|物料|包装|耗材|杯子|人工|配送|牛奶|椰浆|咖啡豆)(?:\s*(?:成本|费用|费))?")
_COMBINED_COST_RE = re.compile(r"(?:变动|总|合计|综合|每杯|单杯)成本|(?:原料|包材|物料|耗材)(?:\s*(?:和|与|加|及|、|/)\s*(?:原料|包材|物料|耗材))+")
_BARE_COST_RE = re.compile(r"成本")
_NET_LABEL_RE = re.compile(r"实收|到手|到账|入账|进账|售价|单价|收款")
_MARGIN_LABEL_RE = re.compile(r"(?:单杯|每杯)(?:贡献|毛利|利润)|(?:贡献|毛利|利润)")
_OTHER_AMOUNT_LABEL_RE = re.compile(r"损失|亏损|少卖|发券|补贴|神券|试(?:\s*\d|\s*一)|\d\s*元券|券额|面额|优惠|让利|减|发|折")
_HYPO_START_RE = re.compile(r"^\s*(?:假设|假如|倘若|如果|要是|万一|打个比方|比如|例如)")
_COST_TERM_RE = re.compile(r"实收|到手|到账|入账|进账|售价|单价|收款|成本|原料|包材|物料|包装|耗材|毛利|贡献|利润|全额|承担|分摊|平台")
_RUMOR_OR_UNCERTAIN_RE = re.compile(r"有人说|听说|真的吗|真假|不确定|不清楚|不知道|大概|估计|也许|可能|猜(?:测|想)?|是不是|难道")
_NEGATED_COST_RE = re.compile(r"不是|并非|不止|不只|不等于|不到|没到|没那么|没这么|别按|不要按|不能按|不按|不对|错了|不算|不再|从未|从来没")
_BREAKDOWN_EXPLAIN_RE = re.compile(r"里面|其中|包含|包括|占|算在内|拆成|拆开|组成")
_REPLACE_COST_RE = re.compile(r"改成|改为|调成|重新按|其实是|实际是|不对|错了|修正")
_QUESTION_END_RE = re.compile(r"(?:吗|是吗|对吗|行不行|多少钱?)\s*[？?]?$|[？?]\s*$")
_ACTION_ASK_RE = re.compile(r"能发|可以发|要发|发.{0,4}券|打折|划算|合适|可行|怎么看|怎么样|行吗|可不可")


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
        self.confirmed_costs = {}
        self.active_product = None
        self._current_user_text = ""
        self._turn_guard = {"reanalysis": False, "fuzzy_opener": False, "timed_out": set()}

    def _latest_funnel_record(self):
        return next(
            (r for r in reversed(self.run.records)
             if r.get("name") == "funnel_and_supply" and r.get("status") in ("success", "partial") and r.get("result")),
            None,
        )

    def _latest_single_sales_product(self):
        for r in reversed(self.run.records):
            if r.get("name") == "sales_breakdown" and r.get("status") in ("success", "partial"):
                p = (r.get("params") or {}).get("product")
                if p:
                    return p
        return None

    def _default_cost_product(self):
        rec = self._latest_funnel_record()
        if rec:
            p = (rec.get("params") or {}).get("product")
            if p:
                return p
        return self._latest_single_sales_product() or self.active_product or "_unscoped"

    @staticmethod
    def _entry_cost(entry):
        if "total_cost" in entry:
            return entry["total_cost"]
        parts = entry.get("cost_parts") or {}
        if parts:
            return sum(parts.values(), Decimal(0))
        return None

    @classmethod
    def _entry_margin(cls, entry):
        if "margin" in entry:
            return entry["margin"]
        cost = cls._entry_cost(entry)
        if "net" in entry and cost is not None:
            return entry["net"] - cost
        return None

    def _extract_owner_cost_terms(self, message):
        """Parse explicitly stated per-product receipt, cost parts/total, margin, and funding."""
        norm = normalize_text(message)
        prepped = re.sub(r"(?<![\d.])(?:[−–—]|负)(?=\s*\d)", "-", norm)
        prepped = re.sub(r"(?<![\d.])([+-])\s+(?=\d)", r"\1", prepped)

        mentioned = [p for p in self.products if p in prepped]
        if len(mentioned) == 1:
            self.active_product = mentioned[0]
        default_target = mentioned[0] if len(mentioned) == 1 else self._default_cost_product()

        touched = {}
        for sentence in re.split(r"[。！？!?\n;；]", prepped):
            if not sentence.strip():
                continue
            sentence_target = default_target
            sentence_hypothetical = False
            for clause in re.split(r"[,，、()（）]", sentence):
                if not clause.strip():
                    continue
                clause_products = [p for p in self.products if p in clause]
                if len(clause_products) == 1:
                    sentence_target = clause_products[0]
                    self.active_product = clause_products[0]
                if sentence_hypothetical:
                    continue
                if _HYPO_START_RE.search(clause):
                    if _COST_TERM_RE.search(clause):
                        sentence_hypothetical = True
                    continue
                if _RUMOR_OR_UNCERTAIN_RE.search(clause):
                    if _COST_TERM_RE.search(clause):
                        sentence_hypothetical = True
                    continue
                if _QUESTION_END_RE.search(clause) and _COST_TERM_RE.search(clause) and not _ACTION_ASK_RE.search(clause):
                    continue

                target = sentence_target
                entry = self.confirmed_costs.setdefault(target, {})
                state = touched.setdefault(
                    target,
                    {"has_total": False, "parts": {}, "is_breakdown_note": False, "explicit_replace": False, "negated_total": False},
                )
                if _NEGATED_COST_RE.search(clause):
                    if _NET_LABEL_RE.search(clause):
                        entry.pop("net", None)
                    if _MARGIN_LABEL_RE.search(clause):
                        entry.pop("margin", None)
                    if _COMBINED_COST_RE.search(clause) or _BARE_COST_RE.search(clause):
                        entry.pop("total_cost", None)
                        state["negated_total"] = True
                        if not _PART_COST_RE.search(clause):
                            entry.pop("cost_parts", None)
                    for pm in _PART_COST_RE.finditer(clause):
                        key = re.sub(r"\s*(?:成本|费用|费)$", "", pm.group()).strip()
                        if "cost_parts" in entry:
                            entry["cost_parts"].pop(key, None)
                    if re.search(r"商家|全额|承担", clause) and "平台" not in clause:
                        entry.pop("funding", None)
                    continue

                clause_has_breakdown = bool(_BREAKDOWN_EXPLAIN_RE.search(clause))
                clause_has_replace = bool(_REPLACE_COST_RE.search(clause))
                if clause_has_replace:
                    state["explicit_replace"] = True
                for m in re.finditer(r"(?<![\d.])(?P<sign>[+-])?(?P<num>\d+(?:\.\d+)?)(?![\d.])", clause):
                    prefix = clause[:m.start()]
                    after = clause[m.end():m.end() + 10]
                    if re.match(r"^\s*(?:折|杯|次|分|%|(?:元|块钱|块)的?(?:优惠|抵用|代金)?券)", after):
                        continue

                    part_matches = list(_PART_COST_RE.finditer(prefix))
                    part_spans = [(pm.start(), pm.end()) for pm in part_matches]
                    hits = []
                    for hm in _NET_LABEL_RE.finditer(prefix):
                        hits.append((hm.end(), 3, "net", hm.group()))
                    for hm in _COMBINED_COST_RE.finditer(prefix):
                        hits.append((hm.end(), 4, "total_cost", hm.group()))
                    for hm in _BARE_COST_RE.finditer(prefix):
                        if not any(s <= hm.start() and hm.end() <= e for s, e in part_spans):
                            hits.append((hm.end(), 3, "total_cost", hm.group()))
                    for pm in part_matches:
                        part_name = re.sub(r"\s*(?:成本|费用|费)$", "", pm.group()).strip()
                        hits.append((pm.end(), 2, "part_cost", part_name))
                    for hm in _MARGIN_LABEL_RE.finditer(prefix):
                        hits.append((hm.end(), 3, "margin", hm.group()))
                    for hm in _OTHER_AMOUNT_LABEL_RE.finditer(prefix):
                        hits.append((hm.end(), 1, "other", hm.group()))

                    if not hits:
                        continue
                    _, _, field, label_key = max(hits)
                    if field == "other":
                        continue
                    try:
                        val = Decimal((m.group("sign") or "") + m.group("num"))
                    except InvalidOperation:
                        continue
                    if not val.is_finite():
                        continue
                    if field != "margin" and val < 0:
                        continue

                    if field == "net":
                        entry["net"] = val
                        entry.pop("margin", None)
                    elif field == "total_cost":
                        entry["total_cost"] = val
                        entry.pop("margin", None)
                        state["has_total"] = True
                    elif field == "part_cost":
                        state["parts"][label_key] = val
                        if clause_has_breakdown:
                            state["is_breakdown_note"] = True
                        entry.pop("margin", None)
                    elif field == "margin":
                        entry["margin"] = val
                        entry.pop("net", None)
                        entry.pop("total_cost", None)
                        entry.pop("cost_parts", None)

                if re.search(r"分摊|共同承担|一起出|各出一半|补一半|出一半|补贴一半|五五开", clause):
                    entry["funding"] = "other"
                elif re.search(
                    r"(?:商家|我们|店里|门店|我来|自己|本店|全由我|该我|由我|我全额|我).{0,8}(?:全额|承担|自己出|自己贴|出钱|出资|自担|自贴)"
                    r"|(?:全额|承担|出资).{0,6}(?:商家|我们|店里|门店|自己)"
                    r"|(?:^|[\s，,、])(?:该我出|我来出|我出|全我出|店里出|商家出|自己出|全额自担)(?:$|[\s，,。！？!])",
                    clause,
                ):
                    entry["funding"] = "merchant"
                elif re.search(r"平台(?:全额|承担|出钱|出资|报销|垫付|买单|补贴|出)|由平台", clause):
                    entry["funding"] = "other"

        for target, state in touched.items():
            entry = self.confirmed_costs.get(target, {})
            if state["has_total"]:
                if state["parts"]:
                    entry["cost_parts"] = dict(state["parts"])
                else:
                    entry.pop("cost_parts", None)
            elif state["parts"] and "margin" not in entry:
                if "total_cost" in entry and (
                    state["is_breakdown_note"]
                    or (len(state["parts"]) < 2 and not state["explicit_replace"] and not state["negated_total"])
                ):
                    entry.setdefault("cost_parts", {}).update(state["parts"])
                else:
                    entry.pop("total_cost", None)
                    entry["cost_parts"] = dict(state["parts"])

        for target in list(self.confirmed_costs):
            if not self.confirmed_costs[target]:
                self.confirmed_costs.pop(target, None)

    def _confirmed_money_set(self):
        """Monetary values confirmed by the owner (usable only for money claims, never cups/counts)."""
        nums = set()
        for entry in self.confirmed_costs.values():
            for key in ("net", "total_cost", "margin"):
                if key in entry:
                    nums.add(entry[key])
            parts = entry.get("cost_parts") or {}
            if parts:
                nums.update(parts.values())
                nums.add(sum(parts.values(), Decimal(0)))
            cost = self._entry_cost(entry)
            if "net" in entry and cost is not None:
                nums.add(entry["net"] - cost)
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
            if product:
                self.active_product = product
                if "_unscoped" in self.confirmed_costs and product not in self.confirmed_costs:
                    self.confirmed_costs[product] = self.confirmed_costs.pop("_unscoped")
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
            product = args.get("product") or "生椰拿铁"
            self.active_product = product
            if "_unscoped" in self.confirmed_costs and product not in self.confirmed_costs:
                self.confirmed_costs[product] = self.confirmed_costs.pop("_unscoped")
            tw = str(args.get("time_window") or "14:00-16:00").replace(" ", "")
            return self.run.call(
                "funnel_and_supply",
                store=STORE,
                product=product,
                channel=args.get("channel") or "外卖",
                period_a=PERIOD_A,
                period_b=PERIOD_B,
                time_window=tw,
            )
        if name == "coupon_breakeven":
            latest_funnel = self._latest_funnel_record()
            if latest_funnel is None:
                return {
                    "status": "blocked",
                    "error": "请先调用 funnel_and_supply 查询该时段实际销量与访问量，再评估是否测算发券。",
                }
            funnel_product = (latest_funnel.get("params") or {}).get("product")
            named_in_turn = [p for p in self.products if p in self._current_user_text]
            if len(named_in_turn) == 1 and funnel_product and named_in_turn[0] != funnel_product:
                return {
                    "status": "blocked",
                    "error": f"本轮店主已指定查看「{named_in_turn[0]}」，请先调用 funnel_and_supply 查询「{named_in_turn[0]}」的实际销量与访问量，再确认「{named_in_turn[0]}」的实收与成本，不可沿用其他商品数据。",
                }
            current = (latest_funnel.get("result") or {}).get("current") or {}
            if current.get("missing_reason"):
                return {
                    "status": "blocked",
                    "error": "当前可售日志存在缺口，按规则 R4 严禁测算券额，请先请店主补齐可售记录。",
                }
            cost_entry = self.confirmed_costs.get(funnel_product) or {}
            funding = cost_entry.get("funding")
            if funding == "other":
                return {
                    "status": "blocked",
                    "error": "该券非商家全额承担，当前保本测算仅适用于商家全额承担场景。",
                }
            margin = self._entry_margin(cost_entry)
            if margin is None or funding != "merchant":
                target_label = f"「{funnel_product}」的" if funnel_product else ""
                return {
                    "status": "blocked",
                    "error": f"店主尚未确认{target_label}扣券前单杯实收、每杯变动成本及商家全额承担方式（不同商品不可直接沿用成本，按规则 R3 严禁自行假设），请先向店主确认这三项后再测算。",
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
        saved_costs = deepcopy(self.confirmed_costs)
        saved_product = self.active_product
        saved_user_text = self._current_user_text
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
        self._current_user_text = text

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

            # R5 provenance check across all turns (including no-tool answers)
            confirmed_money = self._confirmed_money_set()
            truly_missing = _unsupported_business_numbers(
                answer, self.run.records, confirmed_money=confirmed_money
            )
            if not truly_missing:
                provenance = {"status": "verified" if self.run.records else "no_tools", "unmatched": []}
            else:
                for _ in range(2):
                    rewrite_msgs = [
                        {
                            "role": "system",
                            "content": "你是门店经营助手的文字校对员。只改写给定中文回复，严禁调用任何工具，严禁输出任何 XML/DSML 标签、代码块或“系统核验”字样。",
                        },
                        {
                            "role": "user",
                            "content": (
                                "系统核验提醒：以下中文回复中的这些数字在门店工具证据里找不到依据或精度/单位不匹配："
                                + _format_missing_hints(answer, truly_missing)
                                + "。\n请必须逐条改写上述括号标出的具体片段（例如把未在工具返回的 `15:00` 改成 `15:30` 或“下午高峰前”，把未测算的其他券面额如 `1 元`/`3 元` 改成“更低面额”或“其他面额”，把自算的 `15 分钟` 改成“每天最后那段售罄时间”，删去未核对百分比、损失金额或未调用工具得到的杯数，把“1杯”改成“单杯”、把“观察3天”改成“观察几天”），禁止原封不动照抄原文，完整保留其余已核对事实，直接输出改写后正文：\n\n"
                                + answer
                            ),
                        },
                    ]
                    revised = self._call_model("r5_rewrite", rewrite_msgs, tools=None)
                    revised_text = _strip_dsml(revised.get("content") or "")
                    if revised_text:
                        answer = revised_text
                    truly_missing = _unsupported_business_numbers(
                        answer, self.run.records, confirmed_money=confirmed_money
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
            self.confirmed_costs = saved_costs
            self.active_product = saved_product
            self._current_user_text = saved_user_text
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
