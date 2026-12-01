# 小店 AI 经营助手

咖啡店主问「生椰拿铁少卖了，下周要不要发券？」项目锚定**二线写字楼底商独立咖啡店**（外卖占 65%、依托平台补贴）真实经营场景，打造**每日主动巡检 + 多轮 Tool-Calling AI 经营搭档**，配合**居中单栏暖纸精品咖啡风单页界面**：欢迎页支持每日主动巡检预警（交易正常不打扰、异常先预警并校验店内替代）与 4 个浅松绿手绘风开场问题，诊断流内嵌「供给—流量—转化」三段结构图与 15 分钟售罄时间轴、试券盈亏沙盘与 3 天复盘模拟、一键门店动作单，支持右上角滑出式 15 分钟明细编辑与样本对比抽屉、提问纠正示例与决策依据核验、按商品隔离的服务端成本与 R5 数字/比例溯源护栏、五天/三天周期口径分离、多访客/多会话隔离及 Web 端 6 项实测同步回放。Python 3.9+ 服务端与前端全部零外部依赖（仅使用 Python 标准库与原生 HTML/JS/CSS），共配备 **94 项自动化单元测试**。

## 快速启动（支持 DeepSeek API 与本地 Ollama）

1. 在项目根目录复制 `.env.example` 为 `.env`，填入你的 DeepSeek Key（`.env` 已被 `.gitignore` 忽略，不会上传仓库）：

```sh
cp .env.example .env
# 在 .env 中填入 DEEPSEEK_API_KEY=你的密钥
```

2. 启动 Web 服务并在浏览器打开 `http://127.0.0.1:8765`：

```sh
python3 -B -m shop_assistant.web --port 8765
```

- **自由提问体验**：除主线「生椰拿铁要不要发券」外，可直接问「冰美式和燕麦拿铁这周卖得怎么样？」「堂食全天的销量有变化吗？」「那我只发 1 元呢？」等任意问题，模型会自主决定调用哪个工具并用自然中文段落回答。
- **样本切换、明细编辑与重算**：点击右上角「样本 A ▾」打开滑出抽屉，支持切到样本 B / C / T2、现场编辑任意 15 分钟桶或屏蔽周一日志，再点「用同一问题重新分析」观察判断反转与对话流内嵌的「上次 vs 本次」对比条。
- **多会话、容错与测试用例回放**：点击右上角「更多 ▾」支持「+ 新开一段对话」与历史会话列表切换/删除（非破坏性保留旧对话）、开启「超时容错演示 (T3)」以及进入「典型测试用例回放」（6 项去重后的实测录播）。
- **Docker 一键启动**（用于后续公网部署）：`docker build -t shop-assistant . && docker run -p 8765:8765 -e DEEPSEEK_API_KEY=你的密钥 shop-assistant`。

运行全部单元测试（共 94 项）与当前 Web 智能体真实模型验收：

```sh
python3 -B -m unittest discover -s tests -v
python3 -B -m shop_assistant.acceptance --engine agent --repeat 1 --output /tmp/shop-agent-check.json
```

已落盘的真实 Web 智能体 6 项验收实录见 [Web智能体复测.json](./验收/Web智能体复测.json)（`ShopAgent` + `deepseek-chat`，在包含行动顺序、无工具 R5 与五天/三天周期区分判据下 T1–T5 与主线 **6/6 通过**，共 33 次模型调用全部返回、0 `unverified`；与第二阶段命令行 `Dialogue` + 本地 Ollama 的 **18/18** 实测 [第二阶段复测.json](./验收/第二阶段复测.json) 区分口径）。

## 体验第二阶段命令行对话

在项目根目录启动，当前交付机已下载模型并通过本地 Ollama 完成验收。

```sh
python3 -B -m shop_assistant.chat --scenario A
```

1. 输入「最近生椰拿铁卖不动了，下周要不要发券？」。看到商品和时段定位后，回答「我想多赚钱」。
2. 阅读 A 的行动卡，输入 `:scenario B` 用同一问题及经营目标重新分析。工具会在新快照上重跑。A→B 共 40 个 15 分钟桶变化，其中 10 个桶从售罄变为可售，另外 30 个桶只调整销量。两个情境总销量都是 150 杯，访问明细与活动记录一致。
3. 回答「扣券前实收 18 元，原料包材成本 8 元，券由商家全额承担」，再追问「那我只发 1 元呢？」。键入 `:trace` 检查本轮模型选择、工具参数、返回值和每条事实的字段路径。`:quit` 结束。启动时指定 `--output 文件名.json` 可保存多轮记录。

带 `--timeout-once` 启动可演示漏斗查询超时；在对话里输入「请重试」，能看到同一轮中先失败再恢复。直接用 `--scenario C` 或 `--scenario T2` 可检查多因素和缺日志的处理。

**模型与分工。** 默认调用本机 `127.0.0.1:11434` 的 `qwen2.5:3b`。新环境先启动 Ollama 并执行 `ollama pull qwen2.5:3b`。模型提取商品、目标和成本参数，并按本轮许可的事实与步骤选择行动卡内容。应用执行查询、检测异常、计算贡献门槛并渲染中文。每条卡片事实的 `evidence_ref` 含运行编号、记录序号、工具名和 JSON Pointer。可通过 `SHOP_PROVIDER=openai`、`SHOP_MODEL`、`SHOP_BASE_URL` 和 `SHOP_API_KEY` 配置兼容服务；交付的实测来自本机 Ollama。核心产品设计、架构、业务规则与主体代码由作者独立完成，部分前端界面排版与视觉样式借助 AI 工具润色。模型及运行时来源见 [Qwen 模型页](https://ollama.com/library/qwen2.5:3b) 与 [Ollama 结构化输出文档](https://docs.ollama.com/capabilities/structured-outputs)。

**第二阶段验收。** [初测](./验收/第二阶段初测.json) 和 [复测](./验收/第二阶段复测.json) 均含完整对话、模型响应、工具记录、逐项预期和检查结果。[审查交接](./第二阶段交付与复测.md) 汇总了原探测的修复与局限。可用下列命令重新生成独立报告：

```sh
python3 -B -m unittest discover -s tests -v
python3 -B -m shop_assistant.acceptance --repeat 3 --output /tmp/shop-recheck.json
```

## 第一阶段命令行工具

在项目根目录执行以下命令。第一条运行单元测试，第二条打印验收摘要，后两条分别把完整工具记录和情境 A 的原始明细输出到终端。

```sh
python3 -B -m unittest discover -s tests -v
python3 -B -m shop_assistant
python3 -B -m shop_assistant --json
python3 -B -m shop_assistant --export-data A
```

[本次验收记录](./第一阶段验收记录.json) 保存了一次实际命令行运行的工具输入、返回值、字段差异与校验状态。示例卡由验收脚本根据查询结果生成。该文件保留第一阶段原始输出。第二阶段的规则证据和模型调用另见上面的复测记录。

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
