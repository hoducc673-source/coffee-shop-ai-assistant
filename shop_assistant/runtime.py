"""一轮查询绑定一个数据快照。工具参数、结果、状态和耗时可供证据面板使用。"""

from copy import deepcopy
from functools import partial
from time import perf_counter
from uuid import uuid4

from .analytics import funnel_and_supply, sales_breakdown
from .coupons import coupon_breakeven
from .rules import assess_funnel


class ToolRun:
    def __init__(self, dataset, faults=None, on_event=None):
        self.run_id = uuid4().hex
        self.records = []
        self._dataset = dataset
        self._on_event = on_event
        self._faults = dict(faults or {})
        for tool, fault in self._faults.items():
            if tool not in ("sales_breakdown", "funnel_and_supply", "coupon_breakeven") or fault != "timeout":
                raise ValueError("故障注入仅支持对现有工具模拟一次 timeout")

    def _emit(self, event_type, **payload):
        if self._on_event is not None:
            self._on_event({"type": event_type, "run_id": self.run_id, **payload})

    def call(self, name, **params):
        tools = {
            "sales_breakdown": partial(sales_breakdown, self._dataset),
            "funnel_and_supply": partial(funnel_and_supply, self._dataset),
            "coupon_breakeven": coupon_breakeven,
        }
        start = perf_counter()
        if name == "coupon_breakeven":
            params.setdefault("days", 5)
            params.setdefault("trial_days", 3)
        record = {"run_id": self.run_id, "name": name, "params": deepcopy(params), "result": None}
        self._emit("tool_start", name=name, params=deepcopy(params))
        try:
            if name not in tools:
                raise ValueError(f"未知工具 {name}")
            if self._faults.pop(name, None) == "timeout":
                raise TimeoutError("模拟工具查询超时，可在本轮重试")
            result = tools[name](**params)
            incomplete = (name == "funnel_and_supply" and
                          any(result[period]["missing_reason"] for period in ("baseline", "current")))
            if name == "coupon_breakeven":
                incomplete = result["reason"] in ("missing_margin", "no_current_sales")
            if name == "sales_breakdown":
                incomplete = not result["groups"] or any(g["change"] is None for g in result["groups"])
            record.update(status="partial" if incomplete else "success", result=result)
        except Exception as error:
            # A retry appends a new record; preceding successful queries remain visible.
            record.update(status="timeout" if isinstance(error, TimeoutError) else "error",
                          error={"type": type(error).__name__, "message": str(error)})
        record["elapsed_ms"] = round((perf_counter() - start) * 1000, 3)
        self.records.append(record)
        self._emit("tool_end", record=deepcopy(record), record_index=len(self.records) - 1)
        if name == "funnel_and_supply" and record["status"] in ("success", "partial"):
            rule_start = perf_counter()
            assessment = assess_funnel(record["result"])
            rule_record = {
                "run_id": self.run_id, "name": "assess_funnel", "kind": "rule",
                "source_tool": name, "source_record_index": len(self.records) - 1,
                "params": {"decline_threshold": record["result"]["decline_threshold"]},
                "result": assessment, "status": "success",
                "elapsed_ms": round((perf_counter() - rule_start) * 1000, 3),
            }
            self.records.append(rule_record)
            self._emit("tool_end", record=deepcopy(rule_record), record_index=len(self.records) - 1)
        return record
