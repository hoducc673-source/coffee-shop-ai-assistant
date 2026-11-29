"""一轮查询绑定一个数据快照。工具参数、结果、状态和耗时可供证据面板使用。"""

from copy import deepcopy
from functools import partial
from time import perf_counter
from uuid import uuid4

from .analytics import funnel_and_supply, sales_breakdown
from .coupons import coupon_breakeven


class ToolRun:
    def __init__(self, dataset):
        self.run_id = uuid4().hex
        self.records = []
        self._dataset = dataset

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
        try:
            if name not in tools:
                raise ValueError(f"未知工具 {name}")
            result = tools[name](**params)
            incomplete = (name == "funnel_and_supply" and
                          any(result[period]["missing_reason"] for period in ("baseline", "current")))
            if name == "coupon_breakeven":
                incomplete = result["reason"] == "missing_margin"
            if name == "sales_breakdown":
                incomplete = not result["groups"] or any(g["change"] is None for g in result["groups"])
            record.update(status="partial" if incomplete else "success", result=result)
        except Exception as error:
            # A retry appends a new record; preceding successful queries remain visible.
            record.update(status="error", error={"type": type(error).__name__, "message": str(error)})
        record["elapsed_ms"] = round((perf_counter() - start) * 1000, 3)
        self.records.append(record)
        return record
