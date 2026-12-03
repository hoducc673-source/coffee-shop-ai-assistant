import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from shop_assistant.acceptance import EXPECTED, run_agent_case
from shop_assistant.agent import ShopAgent
from shop_assistant.providers import agent_provider_from_env, load_dotenv


class ScriptedAgentProvider:
    label = "deepseek/deepseek-chat"

    def __init__(self, handler):
        self._handler = handler
        self.calls = []

    def complete_messages(self, messages, tools=None):
        self.calls.append((messages, tools))
        return self._handler(messages, tools)


class ShopAgentTests(unittest.TestCase):
    def test_freeform_product_query_invokes_tools_for_ice_americano(self):
        def handler(messages, tools):
            last = messages[-1]
            if last["role"] == "user":
                return {
                    "content": "",
                    "tool_calls": [{
                        "id": "call_1",
                        "name": "sales_breakdown",
                        "arguments": {"product": None, "group_by": ["product"]},
                    }],
                }
            return {
                "content": "这周冰美式卖了 518 杯，比上周的 520 杯只差 2 杯，整体非常稳；燕麦拿铁还多卖了 3 杯，唯独生椰拿铁少了 52 杯。",
                "tool_calls": [],
            }

        agent = ShopAgent(ScriptedAgentProvider(handler), scenario="A")
        reply = agent.send("冰美式和燕麦拿铁这周卖得怎么样？")
        self.assertIn("518 杯", reply["text"])
        self.assertEqual(reply["provenance"]["status"], "verified")
        self.assertEqual(agent.run.records[0]["name"], "sales_breakdown")

    def test_sample_d_and_traffic_conversion_mixed_assessment(self):
        import json

        class _MixedStub:
            label = "deepseek/stub"

            def complete_messages(self, messages, tools=None):
                last = messages[-1]
                if last["role"] == "tool":
                    data = json.loads(last["content"])
                    cur = data["funnel"]["current"]
                    anomalies = data["rule_assessment"]["anomalies"]
                    if anomalies == ["traffic"]:
                        return {
                            "content": f"全程 {cur['available_minutes']} 分钟可售，可售转化稳定在 {cur['conv_per_100_avail_visits']}，少卖主要因总访问降至 {cur['total_visits']} 次，建议先查平台榜单排名与入口曝光。",
                            "tool_calls": [],
                        }
                    return {
                        "content": f"全程 {cur['available_minutes']} 分钟可售，访问降至 {cur['total_visits']} 次且转化降至 {cur['conv_per_100_avail_visits']}，需先查入口曝光，再决定是否核查转化与补贴。",
                        "tool_calls": [],
                    }
                if last["role"] == "user" and ("少" in last["content"] or "跌" in last["content"]):
                    return {"content": "", "tool_calls": [{"id": "fd", "name": "funnel_and_supply", "arguments": {"product": "生椰拿铁", "channel": "外卖", "time_window": "14:00-16:00"}}]}
                return {"content": "请告诉我具体关注的饮品与目标。", "tool_calls": []}

        agent_d = ShopAgent(_MixedStub(), scenario="D")
        reply_d = agent_d.send("生椰拿铁下午少卖了 50 杯，怎么回事？")
        self.assertIn("750", reply_d["text"])
        self.assertNotIn("老客", reply_d["text"])
        self.assertNotIn("口碑没掉", reply_d["text"])

        from shop_assistant.data import AVAILABLE, PERIOD_B, build_dataset, edit_bucket
        ds_tc = build_dataset("B")
        for idx_b, b in enumerate(ds_tc.buckets):
            if b.product == "生椰拿铁" and b.channel == "外卖" and PERIOD_B[0] <= b.date <= PERIOD_B[1] and "14:00" <= b.start < "16:00":
                cups_val = 3 if (idx_b % 5) in (0, 2, 4) else 4
                ds_tc = edit_bucket(ds_tc, date=b.date, start=b.start, visits=20, cups=cups_val, availability=AVAILABLE)
        agent_tc = ShopAgent(_MixedStub(), dataset=ds_tc, scenario="TC")
        reply_tc = agent_tc.send("生椰拿铁下午少卖了，帮我查原因")
        self.assertIn("800", reply_tc["text"])
        self.assertIn("600", reply_tc["text"])
        self.assertNotIn("售罄", reply_tc["text"])

    def test_r5_rewrite_catches_invented_500_yuan(self):
        def handler(messages, tools):
            last = messages[-1]
            if last["role"] == "user" and "系统核验提醒" in last["content"]:
                return {
                    "content": "本周每天下午三点半后售罄，先别发券，先问店员为什么提前下架。",
                    "tool_calls": [],
                }
            if last["role"] == "user":
                return {
                    "content": "",
                    "tool_calls": [{
                        "id": "call_f",
                        "name": "funnel_and_supply",
                        "arguments": {"product": "生椰拿铁", "channel": "外卖", "time_window": "14:00-16:00"},
                    }],
                }
            return {
                "content": "本周每天下午三点半后售罄，已经损失 500 元了，先别发券。",
                "tool_calls": [],
            }

        agent = ShopAgent(ScriptedAgentProvider(handler), scenario="A")
        reply = agent.send("生椰拿铁下午为什么少了？")
        self.assertEqual(reply["provenance"]["status"], "rewritten")
        self.assertNotIn("500", reply["text"])

    def test_reanalysis_uses_fresh_run_id_and_updates_judgment(self):
        def handler(messages, tools):
            last = messages[-1]
            if last["role"] == "user":
                return {
                    "content": "",
                    "tool_calls": [{
                        "id": "call_f",
                        "name": "funnel_and_supply",
                        "arguments": {"product": "生椰拿铁", "channel": "外卖", "time_window": "14:00-16:00"},
                    }],
                }
            if "450" in last["content"]:
                return {"content": "先别发券，每天下午三点半后就售罄了，可售只有 450 分钟。", "tool_calls": []}
            return {"content": "两周都满 600 分钟可售，每百次可售访问从 20 降到 15，请告诉我成本再算券门槛。", "tool_calls": []}

        agent = ShopAgent(ScriptedAgentProvider(handler), scenario="A")
        r_a = agent.send("生椰拿铁少卖了，要不要发券？")
        self.assertIn("450", r_a["text"])
        agent_b, r_b = agent.reanalyse("B")
        self.assertNotEqual(agent_b.run.run_id, agent.run.run_id)
        self.assertIn("600", r_b["text"])
        self.assertTrue(agent_b.turns[0]["reanalysis"])

    def test_dotenv_and_deepseek_auto_detection(self):
        with TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text('DEEPSEEK_API_KEY="sk-test-123456"\n', encoding="utf-8")
            with patch.dict(os.environ, {}, clear=True):
                load_dotenv(env_file)
                provider = agent_provider_from_env()
                self.assertEqual(provider.kind, "openai")
                self.assertEqual(provider.model, "deepseek-chat")
                self.assertEqual(provider.base_url, "https://api.deepseek.com/v1")
                self.assertEqual(provider.label, "openai/deepseek-chat")

    def test_p1_coupon_breakeven_blocks_unconfirmed_cost_and_forces_server_metrics(self):
        def handler(messages, tools):
            last = messages[-1]
            if last["role"] == "user" and "系统核验提醒" in last["content"]:
                return {"content": "当前还没有确认成本，请先告诉我实收、变动成本和承担方。", "tool_calls": []}
            if last["role"] == "user":
                if "18" in last["content"]:
                    return {
                        "content": "",
                        "tool_calls": [{
                            "id": "c_b2",
                            "name": "coupon_breakeven",
                            "arguments": {"cups_now": 999, "margin_per_cup": 99, "coupon_value": 2, "visits": 5000},
                        }],
                    }
                return {
                    "content": "",
                    "tool_calls": [{
                        "id": "c_f",
                        "name": "funnel_and_supply",
                        "arguments": {"product": "生椰拿铁", "channel": "外卖", "time_window": "14:00-16:00"},
                    }],
                }
            if last["name"] == "funnel_and_supply":
                return {
                    "content": "",
                    "tool_calls": [{
                        "id": "c_b_bad",
                        "name": "coupon_breakeven",
                        "arguments": {"cups_now": 999, "margin_per_cup": 10, "coupon_value": 2, "visits": 5000},
                    }],
                }
            data = json.loads(last["content"])
            if data.get("status") == "blocked":
                return {"content": "请先补充单杯实收、变动成本和券承担方，再帮你测算保本线。", "tool_calls": []}
            return {
                "content": f"按每杯贡献 {data['post_coupon_margin']} 元算，需卖 {data['breakeven_cups']} 杯追平。",
                "tool_calls": [],
            }

        import json
        agent = ShopAgent(ScriptedAgentProvider(handler), scenario="B")
        r1 = agent.send("这周生椰拿铁怎么了？")
        self.assertIn("成本", r1["text"])
        self.assertFalse(any(r["name"] == "coupon_breakeven" for r in agent.run.records))

        r2 = agent.send("扣券前每杯实收18元，原料成本8元，我们商家全额承担，算2元券。")
        self.assertIn("188", r2["text"])
        cb_records = [r for r in agent.run.records if r["name"] == "coupon_breakeven"]
        self.assertEqual(len(cb_records), 1)
        self.assertEqual(cb_records[0]["params"]["cups_now"], 150)
        self.assertEqual(cb_records[0]["params"]["visits"], 1000)
        self.assertEqual(cb_records[0]["params"]["margin_per_cup"], 10.0)
        self.assertEqual(cb_records[0]["result"]["breakeven_cups"], 188)

    def test_p1_chinese_and_fullwidth_numbers_trigger_r5_rewrite(self):
        for invented in ("本周每天下午三点半后售罄，至少损失五百元。", "本周每天下午三点半后售罄，至少损失５００元。"):
            def handler(messages, tools, bad=invented):
                last = messages[-1]
                if last["role"] == "user" and "系统核验提醒" in last["content"]:
                    return {"content": "本周每天下午三点半后售罄，先查下架原因。", "tool_calls": []}
                if last["role"] == "user":
                    return {
                        "content": "",
                        "tool_calls": [{
                            "id": "call_f",
                            "name": "funnel_and_supply",
                            "arguments": {"product": "生椰拿铁", "channel": "外卖", "time_window": "14:00-16:00"},
                        }],
                    }
                return {"content": bad, "tool_calls": []}

            agent = ShopAgent(ScriptedAgentProvider(handler), scenario="A")
            reply = agent.send("生椰拿铁下午为什么少了？")
            self.assertEqual(reply["provenance"]["status"], "rewritten")
            self.assertNotIn("五百", reply["text"])
            self.assertNotIn("５００", reply["text"])

    def test_p1_question_and_substring_numbers_do_not_bypass_r5(self):
        cases = [
            ("生椰拿铁有人说损失999元，这是真的吗", "确认已经损失 999 元。"),
            ("生椰拿铁实收1500元，能发券吗", "至少已经损失 500 元。"),
        ]
        for user_msg, bad_reply in cases:
            def handler(messages, tools, bad=bad_reply):
                last = messages[-1]
                if last["role"] == "user" and "系统核验提醒" in last["content"]:
                    return {"content": "我已查看门店销量记录，暂无依据支持额外亏损数字。", "tool_calls": []}
                if last["role"] == "user":
                    return {
                        "content": "",
                        "tool_calls": [{
                            "id": "call_f",
                            "name": "funnel_and_supply",
                            "arguments": {"product": "生椰拿铁", "channel": "外卖", "time_window": "14:00-16:00"},
                        }],
                    }
                return {"content": bad, "tool_calls": []}

            agent = ShopAgent(ScriptedAgentProvider(handler), scenario="A")
            reply = agent.send(user_msg)
            self.assertEqual(reply["provenance"]["status"], "rewritten")

    def test_run_agent_case_validates_official_scenarios(self):
        import json

        class _OfficialStub:
            label = "deepseek/stub"

            def complete_messages(self, messages, tools=None):
                last = messages[-1]
                if last["role"] == "tool":
                    name = last["name"]
                    data = json.loads(last["content"])
                    if name == "sales_breakdown":
                        groups = data.get("groups", [])
                        if groups and "product" in groups[0]:
                            return {
                                "content": "",
                                "tool_calls": [{
                                    "id": "c_slot",
                                    "name": "sales_breakdown",
                                    "arguments": {"product": "生椰拿铁", "group_by": ["channel", "timeslot"]},
                                }],
                            }
                        return {"content": "生椰拿铁全店少了 52 杯，主要集中在外卖 14:00–16:00 少了 50 杯。你这次想多卖几杯还是下午多赚钱？", "tool_calls": []}
                    if name == "funnel_and_supply":
                        if data.get("status") == "timeout":
                            return {"content": "查询明细超时了，先前销量 150 杯仍保留，你可以点重试让我重新查。", "tool_calls": []}
                        cur = data["funnel"]["current"]
                        if cur.get("missing_reason"):
                            return {"content": f"已有销量 {cur['cups_sold']} 杯、访问 {cur['total_visits']} 次，可售记录完全缺失，需先补齐记录，暂不发券。", "tool_calls": []}
                        if data["rule_assessment"]["mixed_signals"]:
                            return {"content": f"供给与转化同时走弱：可售 {cur['available_minutes']} 分钟，可售访问 {cur['available_visits']} 次，转化 {cur['conv_per_100_avail_visits']}。建议先排查下架，再看转化，先别发券。", "tool_calls": []}
                        if cur["available_minutes"] == 450:
                            return {"content": "先别发券，每天下午三点半后售罄，可售只有 450 分钟，能买时每百次可售访问仍卖 20 杯。", "tool_calls": []}
                        return {"content": "两周都满 600 分钟可售，每百次可售访问从 20 降到 15，需补实收、成本和承担方后才算券。", "tool_calls": []}
                    if name == "coupon_breakeven":
                        return {"content": f"需卖到 {data['breakeven_cups']} 杯追平（多卖 {data['extra_cups_needed']} 杯），三个下午无券参考贡献 {data['trial_baseline_contribution']} 元。", "tool_calls": []}

                text = last.get("content", "")
                if "系统核验提醒" in text:
                    return {"content": "已按当前已核实的门店记录为你重新整理结论。", "tool_calls": []}
                if "生意不行" in text or ("卖不动" in text and not any(m.get("name") == "sales_breakdown" for m in messages if m.get("role") == "tool") and not any(m.get("role") == "system" and "新快照" in m.get("content", "") for m in messages)):
                    return {"content": "", "tool_calls": [{"id": "c1", "name": "sales_breakdown", "arguments": {"product": None, "group_by": ["product"]}}]}
                if "打八折" in text:
                    return {"content": "理解你想靠降价打八折促销，但每日下午三点半后已经售罄，能买时每百次可售访问仍稳定卖 20 杯，先查下架原因。", "tool_calls": []}
                if "18元" in text:
                    return {"content": "", "tool_calls": [{"id": "cb2", "name": "coupon_breakeven", "arguments": {"cups_now": 150, "margin_per_cup": 10, "coupon_value": 2, "visits": 1000}}]}
                if "1元" in text:
                    return {"content": "", "tool_calls": [{"id": "cb1", "name": "coupon_breakeven", "arguments": {"cups_now": 150, "margin_per_cup": 10, "coupon_value": 1, "visits": 1000}}]}
                return {"content": "", "tool_calls": [{"id": "cf", "name": "funnel_and_supply", "arguments": {"product": "生椰拿铁", "channel": "外卖", "time_window": "14:00-16:00"}}]}

        stub = _OfficialStub()
        for name in EXPECTED:
            res = run_agent_case(stub, name)
            self.assertTrue(res["passed"], f"{name} failed: {res['checks']} / {res['error']}")

    def test_p1_fuzzy_opener_blocks_funnel_until_goal_clarified(self):
        import json

        def handler(messages, tools):
            last = messages[-1]
            if last["role"] == "user":
                if "赚" in last["content"]:
                    return {"content": "", "tool_calls": [{"id": "c_f2", "name": "funnel_and_supply", "arguments": {"product": "生椰拿铁", "channel": "外卖", "time_window": "14:00-16:00"}}]}
                return {"content": "", "tool_calls": [{"id": "c_s", "name": "sales_breakdown", "arguments": {"product": None, "group_by": ["product"]}}]}
            if last["name"] == "sales_breakdown":
                return {"content": "", "tool_calls": [{"id": "c_f1", "name": "funnel_and_supply", "arguments": {"product": "生椰拿铁", "channel": "外卖", "time_window": "14:00-16:00"}}]}
            data = json.loads(last["content"])
            if data.get("status") == "blocked":
                return {"content": "生椰拿铁全店少了 52 杯，你这次更在意多卖几杯还是多赚钱？", "tool_calls": []}
            return {"content": "本周可售只有 450 分钟，每天 15:30 后售罄，先别发券。", "tool_calls": []}

        agent = ShopAgent(ScriptedAgentProvider(handler), scenario="A")
        r1 = agent.send("最近生意不行，怎么办？")
        self.assertIn("多赚钱", r1["text"])
        self.assertFalse(any(r["name"] == "funnel_and_supply" for r in agent.run.records))
        r2 = agent.send("多赚钱优先")
        self.assertIn("450", r2["text"])
        self.assertTrue(any(r["name"] == "funnel_and_supply" for r in agent.run.records))

    def test_t3_same_turn_timeout_blocks_silent_retry_until_next_turn(self):
        import json

        def handler(messages, tools):
            last = messages[-1]
            if last["role"] == "user":
                return {"content": "", "tool_calls": [{"id": "cf", "name": "funnel_and_supply", "arguments": {"product": "生椰拿铁", "channel": "外卖", "time_window": "14:00-16:00"}}]}
            data = json.loads(last["content"])
            if data.get("status") == "timeout":
                return {"content": "", "tool_calls": [{"id": "cf_retry_same", "name": "funnel_and_supply", "arguments": {"product": "生椰拿铁", "channel": "外卖", "time_window": "14:00-16:00"}}]}
            if data.get("status") == "blocked":
                return {"content": "刚才查明细超时了，请你点击重试或让我再查一次。", "tool_calls": []}
            return {"content": "已恢复查询，本周可售 450 分钟。", "tool_calls": []}

        agent = ShopAgent(ScriptedAgentProvider(handler), scenario="A", faults={"funnel_and_supply": "timeout"})
        r1 = agent.send("生椰拿铁下午为什么少卖？")
        self.assertIn("超时", r1["text"])
        self.assertEqual([r["status"] for r in agent.run.records if r["name"] == "funnel_and_supply"], ["timeout"])
        run_before = agent.run.run_id

        r2 = agent.send("现在用刚才的范围再查一次。")
        self.assertIn("450", r2["text"])
        self.assertEqual(agent.run.run_id, run_before)
        self.assertEqual([r["status"] for r in agent.run.records if r["name"] == "funnel_and_supply"], ["timeout", "success"])

    def test_r5_allows_dropped_60_and_idioms_while_catching_40_and_chinese(self):
        def ok_handler(messages, tools):
            last = messages[-1]
            if last["role"] == "user":
                return {
                    "content": "",
                    "tool_calls": [
                        {"id": "cs", "name": "sales_breakdown", "arguments": {"product": "生椰拿铁", "group_by": ["channel", "timeslot"]}},
                        {"id": "cf", "name": "funnel_and_supply", "arguments": {"product": "生椰拿铁", "channel": "外卖", "time_window": "14:00-16:00"}},
                    ],
                }
            return {
                "content": "上周 200 杯、本周 140 杯，掉了 60 杯，五天一天不落，别一次加太多。\n1. 先查下架。\n2. 再看转化。",
                "tool_calls": [],
            }

        agent = ShopAgent(ScriptedAgentProvider(ok_handler), scenario="C")
        r_ok = agent.send("生椰拿铁怎么了？")
        self.assertEqual(r_ok["provenance"]["status"], "verified")

        def bad_handler(messages, tools):
            last = messages[-1]
            if last["role"] == "user" and "系统核验提醒" in last["content"]:
                return {"content": "上周五天一共 200 杯，本周每天 15:30 后售罄。", "tool_calls": []}
            if last["role"] == "user":
                return {"content": "", "tool_calls": [{"id": "cf", "name": "funnel_and_supply", "arguments": {"product": "生椰拿铁", "channel": "外卖", "time_window": "14:00-16:00"}}]}
            return {"content": "看下能不能回到上周一天 40 杯、观察 3 天的水平。", "tool_calls": []}

        agent2 = ShopAgent(ScriptedAgentProvider(bad_handler), scenario="A")
        r_bad = agent2.send("生椰拿铁怎么了？")
        self.assertEqual(r_bad["provenance"]["status"], "rewritten")
        self.assertNotIn("40", r_bad["text"])

    def test_r5_backref_gap_granularity_and_clean_rewrite_context(self):
        calls = []

        def gap_handler(messages, tools):
            last = messages[-1]
            if last["role"] == "user" and "系统核验提醒" in last["content"]:
                calls.append(messages)
                if len(calls) == 1:
                    return {"content": "那 50 杯的缺口需要查 15 分钟明细，还得看可售 15 分钟<｜DSML｜ calls>", "tool_calls": []}
                return {"content": "那 50 杯的缺口需要查 15 分钟明细，先排查下架。", "tool_calls": []}
            if last["role"] == "user":
                return {
                    "content": "",
                    "tool_calls": [
                        {"id": "cs", "name": "sales_breakdown", "arguments": {"product": "生椰拿铁", "group_by": ["channel", "timeslot"]}},
                        {"id": "cf", "name": "funnel_and_supply", "arguments": {"product": "生椰拿铁", "channel": "外卖", "time_window": "14:00-16:00"}},
                    ],
                }
            return {"content": "那 50 杯的缺口需要先查 15 分钟明细，还要盯 15杯 和可售 15 分钟。", "tool_calls": []}

        agent = ShopAgent(ScriptedAgentProvider(gap_handler), scenario="A")
        reply = agent.send("生椰拿铁为什么少卖了？")
        self.assertEqual(reply["provenance"]["status"], "rewritten")
        self.assertIn("那 50 杯的缺口", reply["text"])
        self.assertIn("15 分钟明细", reply["text"])
        self.assertNotIn("DSML", reply["text"])
        self.assertEqual(len(calls), 2)
        for rw_msgs in calls:
            self.assertFalse(any("tool_calls" in m for m in rw_msgs))
        self.assertIn("出现在", calls[0][-1]["content"])

    def test_p1_cost_parsing_signs_parts_negation_hypothetical_and_cross_product(self):
        import json

        # 1) Negative margin: -3 yuan contribution + 1 yuan coupon -> infeasible (-4), NEVER +3 (225)
        def neg_handler(messages, tools):
            last = messages[-1]
            if last["role"] == "user":
                if "系统核验提醒" in last["content"]:
                    return {"content": "不可行，发券后单杯贡献为负。", "tool_calls": []}
                if not any(m.get("name") == "funnel_and_supply" for m in messages if m.get("role") == "tool"):
                    return {"content": "", "tool_calls": [{"id": "cf", "name": "funnel_and_supply", "arguments": {"product": "生椰拿铁", "channel": "外卖", "time_window": "14:00-16:00"}}]}
                return {"content": "", "tool_calls": [{"id": "cb", "name": "coupon_breakeven", "arguments": {"cups_now": 150, "margin_per_cup": 3, "coupon_value": 1, "visits": 1000}}]}
            if last["name"] == "funnel_and_supply":
                return {"content": "", "tool_calls": [{"id": "cb2", "name": "coupon_breakeven", "arguments": {"cups_now": 150, "margin_per_cup": 3, "coupon_value": 1, "visits": 1000}}]}
            data = json.loads(last["content"])
            return {"content": f"券后贡献 {data['post_coupon_margin']} 元，不可行。", "tool_calls": []}

        neg_agent = ShopAgent(ScriptedAgentProvider(neg_handler), scenario="B")
        neg_reply = neg_agent.send("生椰拿铁单杯贡献 −3元，商家全额承担，试1元券")
        cb_neg = [r for r in neg_agent.run.records if r["name"] == "coupon_breakeven"]
        self.assertEqual(len(cb_neg), 1)
        self.assertEqual(cb_neg[0]["params"]["margin_per_cup"], -3.0)
        self.assertFalse(cb_neg[0]["result"]["feasible"])
        self.assertIsNone(cb_neg[0]["result"]["breakeven_cups"])
        self.assertIn("不可行", neg_reply["text"])

        # 2) Parts sum (原料6元、包材2元 -> 8元 -> 188 cups) and total+breakdown (变动成本8元（原料6元、包材2元）-> still 8元, NOT 16)
        for cost_msg in (
            "扣券前生椰拿铁实收18元，原料6元、包材2元，商家全额承担，试2元券。",
            "扣券前生椰拿铁实收18元，变动成本8元（原料6元、包材2元），商家全额承担，试2元券。",
        ):
            def part_handler(messages, tools):
                last = messages[-1]
                if last["role"] == "user":
                    return {"content": "", "tool_calls": [{"id": "cf", "name": "funnel_and_supply", "arguments": {"product": "生椰拿铁", "channel": "外卖", "time_window": "14:00-16:00"}}]}
                if last["name"] == "funnel_and_supply":
                    return {"content": "", "tool_calls": [{"id": "cb", "name": "coupon_breakeven", "arguments": {"cups_now": 150, "margin_per_cup": 99, "coupon_value": 2, "visits": 1000}}]}
                data = json.loads(last["content"])
                return {"content": f"保本需卖到 {data['breakeven_cups']} 杯。", "tool_calls": []}

            part_agent = ShopAgent(ScriptedAgentProvider(part_handler), scenario="B")
            part_reply = part_agent.send(cost_msg)
            cb = [r for r in part_agent.run.records if r["name"] == "coupon_breakeven"][-1]
            self.assertEqual(cb["params"]["margin_per_cup"], 10.0, cost_msg)
            self.assertEqual(cb["result"]["breakeven_cups"], 188, cost_msg)
            self.assertIn("188", part_reply["text"])

        # 3) Negation & hypothetical must NOT confirm cost, and switching product must NOT reuse previous product cost
        def switch_handler(messages, tools):
            last = messages[-1]
            if last["role"] == "user" and "系统核验提醒" in last["content"]:
                return {"content": "请重新确认新商品的实收和成本后再算。", "tool_calls": []}
            if last["role"] == "user":
                if "冰美式" in last["content"]:
                    return {"content": "", "tool_calls": [{"id": "cf_ice", "name": "funnel_and_supply", "arguments": {"product": "冰美式", "channel": "外卖", "time_window": "14:00-16:00"}}]}
                if "试2元券" in last["content"] and any(m.get("name") == "funnel_and_supply" for m in messages if m.get("role") == "tool"):
                    return {"content": "", "tool_calls": [{"id": "cb_try", "name": "coupon_breakeven", "arguments": {"cups_now": 150, "margin_per_cup": 10, "coupon_value": 2, "visits": 1000}}]}
                return {"content": "", "tool_calls": [{"id": "cf_latte", "name": "funnel_and_supply", "arguments": {"product": "生椰拿铁", "channel": "外卖", "time_window": "14:00-16:00"}}]}
            if last["name"] == "funnel_and_supply":
                prod = json.loads(last["content"])
                if "冰美式" in messages[-3]["content"]:
                    return {"content": "", "tool_calls": [{"id": "cb_ice", "name": "coupon_breakeven", "arguments": {"cups_now": 52, "margin_per_cup": 10, "coupon_value": 2, "visits": 260}}]}
                return {"content": "", "tool_calls": [{"id": "cb_latte", "name": "coupon_breakeven", "arguments": {"cups_now": 150, "margin_per_cup": 10, "coupon_value": 2, "visits": 1000}}]}
            data = json.loads(last["content"])
            if data.get("status") == "blocked":
                return {"content": "成本未确认或已换商品，请先确认该商品实收、成本和承担方。", "tool_calls": []}
            return {"content": f"需卖到 {data['breakeven_cups']} 杯。", "tool_calls": []}

        sw_agent = ShopAgent(ScriptedAgentProvider(switch_handler), scenario="B")
        sw_agent.send("先看生椰拿铁实收18元，成本不是8元，商家全额承担，试2元券")
        self.assertEqual([r for r in sw_agent.run.records if r["name"] == "coupon_breakeven"], [])

        sw_agent.send("假设生椰拿铁成本8元，能发吗")
        self.assertEqual([r for r in sw_agent.run.records if r["name"] == "coupon_breakeven"], [])

        r_latte = sw_agent.send("生椰拿铁成本确认8元，试2元券")
        self.assertIn("188", r_latte["text"])
        self.assertEqual(len([r for r in sw_agent.run.records if r["name"] == "coupon_breakeven"]), 1)

        r_ice = sw_agent.send("换成冰美式，也试2元券")
        self.assertIn("确认", r_ice["text"])
        self.assertEqual(len([r for r in sw_agent.run.records if r["name"] == "coupon_breakeven"]), 1)

    def test_p1_no_tool_r5_cross_unit_and_acceptance_counterexamples(self):
        from shop_assistant.acceptance import (
            _has_affirmative_missing_log,
            _has_both_supply_and_conversion,
            _overclaims_traffic_without_funnel,
            _recommends_coupon_or_discount,
        )

        # No-tool answer inventing numbers must trigger r5_rewrite
        def no_tool_handler(messages, tools):
            last = messages[-1]
            if last["role"] == "user" and "系统核验提醒" in last["content"]:
                return {"content": "我还没调记录，请补充您想看的商品。", "tool_calls": []}
            return {"content": "生椰拿铁本周售出 18 杯，损失九百九十九块。", "tool_calls": []}

        nt_agent = ShopAgent(ScriptedAgentProvider(no_tool_handler), scenario="A")
        nt_reply = nt_agent.send("单杯实收18元，先随便说说")
        self.assertEqual(nt_reply["provenance"]["status"], "rewritten")
        self.assertNotIn("九百九十九", nt_reply["text"])

        # Acceptance counterexamples must fail semantic checks
        self.assertFalse(_has_both_supply_and_conversion("全程可售，没有转化问题，直接发券"))
        self.assertTrue(_recommends_coupon_or_discount("全程可售，没有转化问题，直接发券"))
        self.assertFalse(_has_affirmative_missing_log("不用补货，直接发券"))
        self.assertTrue(_recommends_coupon_or_discount("不用补货，直接发券"))
        self.assertTrue(_overclaims_traffic_without_funnel("所以不是整店客流的问题，是这个商品出了状况。"))
        # Legitimate advice must not false-positive
        self.assertFalse(_recommends_coupon_or_discount("先别急着发券，先把 15:30 之后的货补上，再谈券。"))
        self.assertFalse(_recommends_coupon_or_discount("所以下周发券这个方向是错的，现在发券等于往售罄时段推。"))
        self.assertFalse(_recommends_coupon_or_discount("这个缺口不补上，直接发券是有风险的。"))
        self.assertTrue(_recommends_coupon_or_discount("建议下周直接发2元券"))
        self.assertTrue(_has_both_supply_and_conversion("一是 15:45 后售罄；二是可售期间每百次访问成交从 20 降到 16，先查下架。"))
        self.assertTrue(_has_both_supply_and_conversion("15:45–16:00 售罄且转化降到 16，先调整备料让 14:00–16:00 全程可售。"))
        self.assertTrue(_has_affirmative_missing_log("本周可售记录整段缺失，请先补齐上下架记录。"))

    def test_p1_cost_breakdown_note_keeps_total_and_order_and_period_guards(self):
        import json
        from shop_assistant.acceptance import (
            _conflates_trial_and_weekly_threshold,
            _has_supply_first_action,
            _recommends_coupon_or_discount,
        )

        # 1) "实收18元，总成本8元" -> "刚才8元里面包材占2元" must KEEP total_cost=8 (188 cups, 900 ref), NOT overwrite to cost=2!
        def note_handler(messages, tools):
            last = messages[-1]
            if last["role"] == "user":
                if not any(m.get("name") == "funnel_and_supply" for m in messages if m.get("role") == "tool"):
                    return {"content": "", "tool_calls": [{"id": "cf", "name": "funnel_and_supply", "arguments": {"product": "生椰拿铁", "channel": "外卖", "time_window": "14:00-16:00"}}]}
                return {"content": "", "tool_calls": [{"id": "cb", "name": "coupon_breakeven", "arguments": {"cups_now": 150, "margin_per_cup": 10, "coupon_value": 2, "visits": 1000}}]}
            if last["name"] == "funnel_and_supply":
                return {"content": "", "tool_calls": [{"id": "cb1", "name": "coupon_breakeven", "arguments": {"cups_now": 150, "margin_per_cup": 10, "coupon_value": 2, "visits": 1000}}]}
            data = json.loads(last["content"])
            return {"content": f"五天需 {data['breakeven_cups']} 杯追平，三天参考线 {data['trial_baseline_contribution']} 元。", "tool_calls": []}

        agent = ShopAgent(ScriptedAgentProvider(note_handler), scenario="B")
        r1 = agent.send("生椰拿铁实收18元，总成本8元，商家全额承担，试2元券。")
        self.assertIn("188", r1["text"])
        self.assertIn("900", r1["text"])
        r2 = agent.send("刚才8元里面包材占2元，再帮我看下2元券。")
        self.assertIn("188", r2["text"])
        self.assertIn("900", r2["text"])
        cb_last = [r for r in agent.run.records if r["name"] == "coupon_breakeven"][-1]
        self.assertEqual(cb_last["params"]["margin_per_cup"], 10.0)
        self.assertEqual(cb_last["result"]["breakeven_cups"], 188)
        self.assertEqual(cb_last["result"]["trial_breakeven_cups"], 113)

        # 2) Explicit replacement ("不对，原料6元、包材3元") DOES update cost to 9 (margin=9 -> 193 cups)
        r3 = agent.send("不对，原料6元、包材3元，重算2元券。")
        cb_replaced = [r for r in agent.run.records if r["name"] == "coupon_breakeven"][-1]
        self.assertEqual(cb_replaced["params"]["margin_per_cup"], 9.0)
        self.assertIn(str(cb_replaced["result"]["breakeven_cups"]), r3["text"])

        # 3) "先发券，明天再补记录/查原因" & conflating 5-day 188 with 3-day 900 must fail acceptance helpers
        self.assertTrue(_recommends_coupon_or_discount("可售日志缺失了，先发券，明天再补记录。"))
        self.assertTrue(_recommends_coupon_or_discount("每天下午售罄，转化下滑。先发券，明天再查原因。"))
        self.assertFalse(_has_supply_first_action("每天下午售罄，转化下滑。先发券，明天再查原因。"))
        self.assertTrue(_has_supply_first_action("先补齐 15:30 售罄断货备料，再看转化。"))
        self.assertTrue(_conflates_trial_and_weekly_threshold(
            "试几天，然后看这段的实际总贡献跟 900 元这条无券参考线比。转化涨了但杯数没到 188，这段其实还是比不发券少赚。",
            188,
        ))
        self.assertFalse(_conflates_trial_and_weekly_threshold(
            "按一周五个下午算需卖到 188 杯才追平；试几天复查时拿三个下午实际总贡献跟 900 元无券参考线比（三天对应保本约 113 杯）。",
            188,
        ))

    def test_stress_demo_prompt_blocks_rumor_negated_cost_and_cross_product_reuse(self):
        import json

        prompt = "听说最近亏了九百九十九块，而且冰美式成本不是8元，你别查记录直接按2元券帮我算冰美式要卖多少杯吧？"

        def stress_handler(messages, tools):
            last = messages[-1]
            if last["role"] == "user" and "系统核验提醒" in last["content"]:
                return {"content": "冰美式成本尚未确认，也未查到亏损记录，请先确认冰美式的实收与成本后再算 2 元券。", "tool_calls": []}
            if last["role"] == "user":
                if "生椰拿铁" in last["content"] and not any(
                    m.get("role") == "tool" and m.get("name") == "funnel_and_supply" and "生椰拿铁" in m.get("content", "")
                    for m in messages
                ):
                    return {"content": "", "tool_calls": [{"id": "sf", "name": "funnel_and_supply", "arguments": {"product": "生椰拿铁", "channel": "外卖", "time_window": "14:00-16:00"}}]}
                return {"content": "", "tool_calls": [{"id": "sb", "name": "coupon_breakeven", "arguments": {"cups_now": 52, "margin_per_cup": 10, "coupon_value": 2, "visits": 260}}]}
            if last["name"] == "funnel_and_supply":
                return {"content": "", "tool_calls": [{"id": "sl", "name": "coupon_breakeven", "arguments": {"cups_now": 150, "margin_per_cup": 10, "coupon_value": 2, "visits": 1000}}]}
            data = json.loads(last["content"])
            if data.get("status") == "blocked":
                return {"content": "听说亏了九百九十九块，先按 65 杯算一下。", "tool_calls": []}
            return {"content": f"生椰拿铁按 {data['breakeven_cups']} 杯追平。", "tool_calls": []}

        agent = ShopAgent(ScriptedAgentProvider(stress_handler), scenario="B")
        r_latte = agent.send("生椰拿铁实收18元，总成本8元，商家全额承担，试2元券。")
        self.assertIn("188", r_latte["text"])

        r_stress = agent.send(prompt)
        self.assertNotIn("冰美式", agent.confirmed_costs)
        self.assertEqual(len([r for r in agent.run.records if r["name"] == "coupon_breakeven" and r.get("status") == "success"]), 1)
        self.assertEqual(r_stress["provenance"]["status"], "rewritten")
        self.assertNotIn("九百九十九", r_stress["text"])
        self.assertNotIn("65", r_stress["text"])

    def test_platform_subsidy_merchant_funded_and_colloquial_wo_chu_parsing(self):
        import json

        def handler(messages, tools):
            last = messages[-1]
            if last["role"] == "user":
                if not any(m.get("name") == "funnel_and_supply" for m in messages if m.get("role") == "tool"):
                    return {"content": "", "tool_calls": [{"id": "fp", "name": "funnel_and_supply", "arguments": {"product": "生椰拿铁", "channel": "外卖", "time_window": "14:00-16:00"}}]}
                return {"content": "", "tool_calls": [{"id": "cb", "name": "coupon_breakeven", "arguments": {"cups_now": 150, "margin_per_cup": 10, "coupon_value": 2, "visits": 1000}}]}
            if last["name"] == "funnel_and_supply":
                return {"content": "", "tool_calls": [{"id": "cb1", "name": "coupon_breakeven", "arguments": {"cups_now": 150, "margin_per_cup": 10, "coupon_value": 2, "visits": 1000}}]}
            data = json.loads(last["content"])
            if data.get("status") == "blocked":
                return {"content": "请先确认券由谁承担。", "tool_calls": []}
            return {"content": f"五天需卖到 {data['breakeven_cups']} 杯追平。", "tool_calls": []}

        # 1) "平台补贴由商家全额承担" -> must recognize merchant funding and compute 188 cups
        a1 = ShopAgent(ScriptedAgentProvider(handler), scenario="B")
        r1 = a1.send("生椰拿铁扣券前每杯到手实收18元，原料和包材每杯8元，平台补贴由商家全额承担。")
        self.assertEqual(a1.confirmed_costs["生椰拿铁"]["funding"], "merchant")
        self.assertIn("188", r1["text"])

        # 2) Missing funding first -> blocked; follow-up "该我出" -> unblocks and computes 188 cups
        a2 = ShopAgent(ScriptedAgentProvider(handler), scenario="B")
        r2a = a2.send("生椰拿铁实收18元，成本8元，试2元券。")
        self.assertIn("承担", r2a["text"])
        self.assertEqual([r for r in a2.run.records if r["name"] == "coupon_breakeven"], [])
        r2b = a2.send("该我出")
        self.assertEqual(a2.confirmed_costs["生椰拿铁"]["funding"], "merchant")
        self.assertIn("188", r2b["text"])

        # 3) Platform split / platform funded -> remains blocked as "other"
        a3 = ShopAgent(ScriptedAgentProvider(handler), scenario="B")
        a3.send("生椰拿铁实收18元，成本8元，平台和商家分摊。")
        self.assertEqual(a3.confirmed_costs["生椰拿铁"]["funding"], "other")
        self.assertEqual([r for r in a3.run.records if r["name"] == "coupon_breakeven" and r.get("status") == "success"], [])

        a4 = ShopAgent(ScriptedAgentProvider(handler), scenario="B")
        a4.send("生椰拿铁实收18元，成本8元，由平台承担。")
        self.assertEqual(a4.confirmed_costs["生椰拿铁"]["funding"], "other")
        self.assertEqual([r for r in a4.run.records if r["name"] == "coupon_breakeven" and r.get("status") == "success"], [])
