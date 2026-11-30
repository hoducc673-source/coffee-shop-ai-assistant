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
