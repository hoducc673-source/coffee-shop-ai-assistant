"""State and tool execution for one shop owner's conversation."""

from copy import deepcopy
from decimal import Decimal, InvalidOperation
import re

from .cards import card_options, render_card
from .data import PERIOD_A, PERIOD_B, STORE, build_dataset
from .providers import ModelError
from .runtime import ToolRun


class Dialogue:
    def __init__(self, provider, scenario="A", *, faults=None, dataset=None, on_event=None):
        self.provider = provider
        self.dataset = dataset if dataset is not None else build_dataset(scenario)
        self._on_event = on_event
        self.run = ToolRun(self.dataset, faults, on_event=on_event)
        self.products = sorted({row.product for row in self.dataset.buckets})
        self.scenario = scenario
        self.question = ""
        self.product = self.goal = self.scope = self.funnel = None
        self.face = None
        self.cost = {}
        self.stage = "start"
        self.turns = []
        self.inferences = []
        self.last_action = None

    def _emit(self, event_type, **payload):
        if self._on_event is not None:
            self._on_event({"type": event_type, "run_id": self.run.run_id, **payload})

    def _infer(self, kind, instructions, payload, schema=None):
        audit = {"kind": kind, "model": self.provider.label, "input": deepcopy(payload)}
        if schema:
            audit["response_schema"] = deepcopy(schema)
        self._emit("model_start", kind=kind, model=self.provider.label)
        try:
            output = self.provider.complete(instructions, payload, schema=schema)
        except ModelError as exc:
            self.inferences.append({**audit, "error": str(exc)})
            self._emit("model_end", kind=kind, model=self.provider.label, ok=False, error=str(exc))
            raise
        self.inferences.append({**audit, "output": deepcopy(output)})
        self._emit("model_end", kind=kind, model=self.provider.label, ok=True)
        return output

    def _card(self, action, message):
        choices = card_options(self.run, action)
        # Rules always include essential evidence. The model can select optional facts and actions.
        required = {"facts": choices["required_facts"], "steps": choices["required_steps"]}
        optional = {k: {code: desc for code, desc in choices[k].items() if code not in required[k]}
                    for k in ("facts", "steps")}
        payload = {"shop_owner": message, "goal": self.goal, "options": optional,
                   "confirmed_facts": [choices["facts"][key] for key in required["facts"]]}
        fields = {}
        for key, options in optional.items():
            items = {"type": "string", "enum": list(options)} if options else {"type": "string"}
            fields[key] = {"type": "array", "items": items, "maxItems": min(2, len(options))}
        schema = {"type": "object", "properties": fields, "required": ["facts", "steps"],
                  "additionalProperties": False}
        selected = self._infer("choose_card", "为这位店主选择有用的补充依据和步骤。仅用 options 内的英文键，"
                               '输出 {"facts":[],"steps":[]}。每组最多两项；如果没有选项，此组必须为空。', payload, schema)
        invalid = (set(selected) != {"facts", "steps"} or
                   any(not isinstance(selected[k], list) or
                       len(selected[k]) > 2 or any(not isinstance(code, str) or code not in optional[k] for code in selected[k])
                       for k in ("facts", "steps")))
        selection = {k: required[k] + ([] if invalid else list(dict.fromkeys(selected[k]))) for k in required}
        card = render_card(self.run, action, selection)
        card["selection_source"] = "required_only_invalid_model_selection" if invalid else "model_and_required"
        self.last_action = action
        return {"kind": "card", "text": card["text"], "card": card}

    def _location(self, product, message):
        filters = dict(store=STORE, period_a=PERIOD_A, period_b=PERIOD_B)
        overview = self.run.call("sales_breakdown", product=None, group_by=["product"], **filters)
        rows = (overview["result"] or {}).get("groups", [])
        if not rows:
            return {"kind": "clarification", "text": "未取得全店可比销量，请重试查询。"}
        if product == "other":
            return {"kind": "clarification", "text": "门店中能查询的商品有" + "、".join(self.products) + "。请告诉我你关心哪款。"}
        row = next((r for r in rows if r["product"] == product), rows[0])
        self.product = row["product"]
        detail = self.run.call("sales_breakdown", product=self.product, group_by=["channel", "timeslot"], **filters)
        groups = (detail["result"] or {}).get("groups", [])
        if not groups or groups[0]["change"] is None:
            return {"kind": "clarification", "text": "这个商品的分时销量还不完整，请补齐记录后再查。"}
        group = groups[0]
        window = ("10:00", "20:00") if group["timeslot"] == "全天" else tuple(group["timeslot"].split("–"))
        self.scope = dict(**filters, product=self.product, channel=group["channel"], time_window=window)
        if self.goal:
            return self._diagnose(message)
        self.stage = "goal"
        headline = (f"{self.product}全店净少卖 {abs(row['change'])} 杯。" if row["change"] is not None and row["change"] < 0
                    else f"已对比{self.product}两周的销量。")
        if group["change"] < 0:
            headline += f"{group['channel']} {group['timeslot']} 少卖 {abs(group['change'])} 杯，先查这个时段。"
        return {"kind": "clarification", "text": headline + "你更想多卖几杯，还是提高这段时间的贡献？",
                "record_indices": [len(self.run.records)-2, len(self.run.records)-1]}

    def _diagnose(self, message):
        record = self.run.call("funnel_and_supply", **self.scope)
        if record["status"] in ("timeout", "error"):
            self.stage = "retry"
            return self._card("failure", message)
        self.funnel = record["result"]
        assessment = self.run.records[-1]["result"]
        if assessment["next_action"] == "request_missing_records":
            action = "missing"
        elif assessment["mixed_signals"]:
            action = "mixed"
        else:
            action = {"check_unavailable_reason": "supply", "check_conversion_context": "conversion",
                      "check_traffic_change": "traffic"}.get(assessment["next_action"], "monitor")
        self.stage = "followup"
        if action == "conversion":
            ended = [p for p in self.funnel.get("promotion_changes", []) if p["change"] == "ended"]
            if ended and self.face is None:
                self.face = ended[-1]["face_value"]
            self.stage = "cost"
            if self.goal == "profit":
                action = "unknown_cost"
        reply = self._card(action, message)
        if self.stage == "cost":
            reply["text"] += "\n若要测算试券，请告诉我扣券前单杯实收、每杯变动成本，以及谁承担券额。"
        return reply

    def _start(self, message):
        raw = self._infer("sales_query",
            '理解店主的经营问题，准备查询销量。返回 {"tool":"sales_breakdown","product":null,"goal":null}。'
            'product 为原话明确提及的目录商品；没指定用 null，提及目录外商品用 "other"。'
            'goal 只在店主明确选择销量或利润时填 sales 或 profit；询问要不要发券不代表已选目标。',
            {"message": message, "catalog": self.products})
        product = raw.get("product")
        if product not in self.products and product not in (None, "other", ""):
            product = "other"
        # An exact catalog mention takes precedence over a misrecognized model slot.
        named = [p for p in self.products if p in message]
        if len(named) == 1:
            product = named[0]
        self.goal = raw.get("goal") if raw.get("goal") in ("sales", "profit") else None
        self.question = message
        if raw.get("tool") != "sales_breakdown":
            raise ModelError("模型未返回可执行的销量查询，请重新提问。")
        return self._location(product, message)

    @staticmethod
    def _stated_amount(value, message):
        if isinstance(value, bool) or value is None:
            return None
        try:
            amount = Decimal(str(value))
        except (ValueError, InvalidOperation):
            return None
        if not amount.is_finite() or amount < 0:
            return None
        numbers = re.findall(r"(?<![\d.])-?\d+(?:\.\d+)?(?![\d.])", message)
        if any(Decimal(n) == amount for n in numbers):
            return float(amount)
        # Common single-digit prices in spontaneous Chinese follow-ups, e.g. 一块钱.
        for word, number in zip("零一二三四五六七八九两", [0,1,2,3,4,5,6,7,8,9,2]):
            if amount == number and re.search(word + r"\s*(?:元|块)", message):
                return float(amount)
        return None

    def _terms(self, message):
        if re.search(r"[一二三四五六七八九十\d.]+\s*折", message):
            return {"kind": "clarification", "text": "折扣按商品标价计算。请给出折算后每杯由商家承担的优惠金额，我再测算。"}
        terms = self._infer("coupon_inputs",
            '从当前原话抽取明确给出的经营参数。返回 {"net":null,"cost":null,"face":null,"funding":null}。'
            'net=扣券前每杯实收，cost=每杯变动成本，face=要试的券面额，单位元；三者不可互换。'
            'funding 只取 merchant（店主/商家全额出）、other（平台出或分摊）、或 null。缺少的字段填 null。'
            '如「只发1元呢」是face=1，其余null。打八折不等于发8元券。', {"message": message})
        confirmed_change = False
        for k in ("net", "cost", "face"):
            value = self._stated_amount(terms.get(k), message)
            if value is not None and not self._field_supported(k, value, message):
                value = None
            if value is not None:
                confirmed_change = True
                if k == "face":
                    self.face = value
                else:
                    self.cost[k] = value
        funding = terms.get("funding")
        if funding in ("merchant", "other") and any(s in message for s in ("出","担","摊","平台","店里","我们","补贴")):
            self.cost["funding"] = funding
            confirmed_change = True
        if self.cost.get("funding") == "other":
            self.stage = "cost"
            return self._card("not_funded", message)
        if not {"net", "cost", "funding"}.issubset(self.cost):
            self.stage = "cost"
            return self._card("unknown_cost", message)
        if self.face is None:
            return {"kind": "clarification", "text": "你想测算每杯多少元的券？"}
        if not confirmed_change:
            return {"kind": "clarification", "text": "要重新测算，可以告诉我新的券面额、实收或成本。"}
        current = self.funnel["current"]
        margin = Decimal(str(self.cost["net"])) - Decimal(str(self.cost["cost"]))
        self.run.call("coupon_breakeven", cups_now=current["cups_sold"], margin_per_cup=float(margin),
                      coupon_value=self.face, visits=current["total_visits"])
        self.stage = "quote"
        return self._card("coupon", message)

    @classmethod
    def _field_supported(cls, key, value, message):
        """A number next to a cost label cannot become a coupon or a receipt."""
        labels = {"net": r"实收|到手|到账|入账|进账|售价|收款",
                  "cost": r"成本|原料|包材|物料",
                  "face": r"发|面额|券额|改成|改为|换成|优惠|让利|减"}
        for clause in re.split(r"[,，。；;、\n]", message):
            if cls._stated_amount(value, clause) is None:
                continue
            # Match the nearest field before each amount even if the owner omits punctuation.
            for number in re.finditer(r"-?\d+(?:\.\d+)?|[零一二两三四五六七八九](?=[元块])", clause):
                if cls._stated_amount(value, number.group() + "元") is None:
                    continue
                prefix = clause[:number.start()]
                hits = [(m.end(), field) for field, pattern in labels.items() for m in re.finditer(pattern, prefix)]
                if hits:
                    if max(hits)[1] == key:
                        return True
                elif key == "face" and re.search(r"券|元|块", clause) and not any(
                        re.search(labels[f], clause) for f in ("net", "cost")):
                    return True
        return False

    def send(self, message):
        # Keep the last confirmed state if the model service fails mid-turn.
        # Tool attempts stay in the evidence ledger and can be inspected after retry.
        fields = ("stage", "goal", "scope", "product", "question", "face", "funnel", "cost", "last_action")
        confirmed = {key: deepcopy(getattr(self, key)) for key in fields}
        try:
            return self._send(message)
        except ModelError:
            for key, value in confirmed.items():
                setattr(self, key, value)
            raise

    def _send(self, message):
        message = message.strip()
        if not message:
            return {"kind": "clarification", "text": "请说说你想查哪个经营问题。"}
        if self.stage == "start":
            reply = self._start(message)
        elif self.stage == "goal":
            raw = self._infer("goal", '理解店主的经营目标。只输出 {"goal":"profit"} 或 {"goal":"sales"}。'
                              '多赚钱、保毛利、看收益是 profit；多卖几杯、订单增长是 sales；无法判断填 null。',
                              {"message": message})
            if raw.get("goal") in ("profit", "sales"):
                self.goal = raw["goal"]
                reply = self._diagnose(message)
            else:
                reply = {"kind":"clarification","text":"请选这次优先看销量，还是看扣除变动成本后的贡献。"}
        elif self.stage == "retry":
            reply = self._diagnose(message)
        elif self.stage in ("cost", "quote"):
            reply = self._terms(message)
        else:
            reply = self._card(self.last_action, message)
            if self.last_action in ("supply", "mixed") and any(word in message for word in
                    ("折", "便宜", "贵", "降价", "价格", "券")):
                reply["text"] = "要验证价格猜想，先查清顾客当时能否下单。\n" + reply["text"]
        self.turns.append({"user": message, "assistant": deepcopy(reply)})
        return reply

    def reanalyse(self, scenario, *, dataset=None, faults=None):
        """Repeat the confirmed question on a fresh snapshot; no old facts or prices migrate."""
        new = Dialogue(self.provider, scenario, faults=faults, dataset=dataset, on_event=self._on_event)
        new.question, new.goal = self.question, self.goal
        if not new.question:
            raise ValueError("先提出一个经营问题。")
        reply = new._location(self.product, self.question)
        new.turns.append({"user": self.question, "assistant": deepcopy(reply), "reanalysis": True})
        return new, reply

    def transcript(self):
        return {"model": self.provider.label, "scenario": self.scenario, "run_id": self.run.run_id,
                "goal": self.goal, "turns": self.turns, "model_calls": self.inferences,
                "tool_records": self.run.records, "owner_inputs": dict(self.cost)}
