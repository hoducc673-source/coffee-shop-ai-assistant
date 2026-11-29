import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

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
