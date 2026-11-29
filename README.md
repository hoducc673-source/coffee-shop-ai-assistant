# 小店 AI 经营助手 · 第一阶段

咖啡店主问「生椰拿铁少卖了，下周要不要发券？」本阶段提供可独立复核的模拟明细、查询工具、经营判断规则和命令行验收脚本。需要 Python 3.9 或更高版本，仅使用标准库。

## 运行

在项目根目录执行以下命令。第一条运行单元测试，第二条打印验收摘要，后两条分别把完整工具记录和情境 A 的原始明细输出到终端。

```sh
python3 -B -m unittest discover -s tests -v
python3 -B -m shop_assistant
python3 -B -m shop_assistant --json
python3 -B -m shop_assistant --export-data A
```

[本次验收记录](./第一阶段验收记录.json) 保存了一次实际命令行运行的工具输入、返回值、字段差异与校验状态。示例卡由验收脚本根据查询结果生成。调用大模型的自然语言对话属于下一阶段。

## 数据与接口

`shop_assistant/data.py` 以门店、商品、渠道、日期、起始时刻标识一个 15 分钟桶。每桶保存销量 `cups`、访问 `visits`、可售状态 `availability`。模拟中按一单一杯，促销另存生效日期、时段、券额及承担方。A、B、C 共用上一周基准，T2 屏蔽 A 本周目标时段的可售日志。日期闭区间内仅取工作日，时段左闭右开。

| 工具 | 输入 | 主要输出 |
| --- | --- | --- |
| `sales_breakdown` | 门店、商品或全店、两个日期范围、`product/channel/timeslot` 任意分组组合 | `groups` 逐组列出 `cups_a`、`cups_b`、`change`、`change_pct`，降幅最大的在前 |
| `funnel_and_supply` | 门店、商品、渠道、两个日期范围、时段 | `baseline` 与 `current` 分别列出销量、总访问、可售分钟、可售及不可售访问、每百次可售访问售出杯数、售罄窗口和活动记录。另返回恢复机会估算与假设 |
| `coupon_breakeven` | 当前杯数、扣券前单杯贡献、券额、访问量、基准与试券天数 | `breakeven_cups`、`extra_cups_needed` 和试券期参考贡献 `trial_baseline_contribution`。成本未知或扣券后单杯贡献不为正时返回原因 |

前两个工具直接传入数据快照，也可用 `ToolRun(dataset).call(name, **params)` 调用上述三个工具。每轮 `records` 保存独立运行 ID、输入、结果、耗时和状态。`assess_funnel` 依次检查供给、流量、转化，默认把相对下降至少 10% 标为异常；多项异常时给出排查顺序。`verify_number_provenance` 返回本轮参数和工具证据中找不到的数字，用于复核示例行动卡。

## 四项复核

1. **可售三态与部分缺日志。** 原始导出使用 `available`、`sold_out`、`unknown`。JSON 的 `changes[1]` 屏蔽周一下午的可售日志，销量仍为 151，覆盖率 `log_coverage` 降至 0.8，可售分钟和转化变为 `null`。`missing_reason` 为 `partial_log_missing`，`missing_windows` 给出缺口。T2 的覆盖率为 0，原因为 `full_log_missing`。
2. **R5 数字溯源。** 查看 `scenarios.A.example_card` 的校验状态和 `tests/test_provenance.py` 的反例。完整 A 的约 50 杯恢复机会，来自每个售罄桶的访问数乘以上周同星期、同时段的购买率；估算保留 `is_estimate`、`source`、`assumptions`。同一轮示例卡写入无依据的「损失 500 元」会被标出。此校验检查数字能否溯源，单位、语义和因果解释仍需审阅。
3. **全店明细与券工具边界。** 查看 `scenarios.A.records`，全店降幅最大的是生椰拿铁，少卖 52 杯，其中外卖工作日 14:00–16:00 少卖 50 杯。B 使用模拟店主提供的实收 18 元、变动成本 8 元。在每杯用一张商家承担的券的假设下，追平当前 1,500 元贡献，2 元券至少需 188 杯，1 元券至少需 167 杯。三个下午的 900 元是无券参考贡献。实际试券贡献为 `null`，`trial_status` 为 `pending`。
4. **原始记录修改与字段差异。** 查看 `changes[0].diff`，B 周一 14:00 的销量从 4 改为 5，差异只含这一桶的 `cups`。工具重跑后销量变为 151 杯，访问仍为 1,000，每百次可售访问售出 15.1 杯。随后查看 `changes[1].diff`，其中八条明细仅改变可售状态。`edit_bucket` 与 `remove_coverage` 返回独立快照；`diff_snapshots(before, after)` 按业务键返回字段级变化。`a_to_b_diff` 可用于对照整组样本切换。
