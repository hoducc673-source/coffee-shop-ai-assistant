import unittest
from shop_assistant.dialogue import Dialogue
from shop_assistant.providers import ModelError


class Stub:
    label = "test-double"
    def __init__(self):
        self.next_terms = {}
        self.goal = "profit"
        self.optional = {"facts": [], "steps": []}
        self.fail_card = False

    def complete(self, system, payload, schema=None):
        if "options" in payload:
            if self.fail_card:
                raise ModelError("模拟模型暂时离线")
            return self.optional
        if "catalog" in payload:
            return {"tool": "sales_breakdown", "product": None, "goal": None}
        if "funding" in system:
            return self.next_terms.copy()
        return {"goal": self.goal}


class DialogueTests(unittest.TestCase):
    def setUp(self):
        self.p = Stub()
        self.chat = Dialogue(self.p)
        self.chat.send("最近生椰拿铁销量变差，明天要发券吗？")

    def test_reanalysis_preserves_question_and_goal_but_not_evidence(self):
        a = self.chat.send("想多赚点")
        self.assertEqual(a["card"]["action"], "supply")
        b, answer = self.chat.reanalyse("B")
        self.assertEqual(answer["card"]["action"], "unknown_cost")
        self.assertNotEqual(b.run.run_id, self.chat.run.run_id)
        self.assertEqual(b.goal, self.chat.goal)
        self.assertEqual(b.question, self.chat.question)
        self.p.next_terms = {"net":18, "cost":8, "funding":"merchant", "face":None}
        reply = b.send("每杯到手18元，原料包材成本8元，商家出")
        self.assertEqual(reply["card"]["action"], "coupon")
        self.p.next_terms = {"net":None,"cost":None,"funding":None,"face":1}
        second = b.send("那就只发一元券呢？")
        facts = {f["key"]:f["value"] for f in second["card"]["facts"]}
        self.assertEqual((facts["threshold"], facts["previous_threshold"]), (167,188))
        self.assertEqual(facts["trial_status"], "pending")
        c, answer = b.reanalyse("C")
        self.assertEqual(answer["card"]["action"], "mixed")
        self.assertEqual(c.cost, {})
        self.assertNotIn("机会约", answer["text"])

    def test_missing_owner_costs_and_untrusted_model_output(self):
        self.chat.send("优先利润")
        b, _ = self.chat.reanalyse("B")
        self.p.next_terms = {"net":18,"cost":8,"funding":"merchant","face":3}
        answer = b.send("我还没查到成本")
        self.assertEqual(answer["card"]["action"], "unknown_cost")
        self.assertFalse(any(r["name"]=="coupon_breakeven" for r in b.run.records))
        self.p.optional = {"facts":["invented_500"], "steps":[]}
        reply = self.chat.send("那直接打八折？")
        self.assertEqual(reply["card"]["selection_source"], "required_only_invalid_model_selection")
        self.assertNotIn("500", reply["text"])

    def test_retry_and_unknown_goal(self):
        chat = Dialogue(self.p, "A", faults={"funnel_and_supply":"timeout"})
        self.assertIn("52", chat.send("怎么回事")["text"])
        self.p.goal = None
        self.assertEqual(chat.send("还不清楚")["kind"], "clarification")
        self.p.goal = "profit"
        self.assertEqual(chat.send("多赚")["card"]["action"], "failure")
        self.assertEqual(chat.send("请重试")["card"]["action"], "supply")
        self.assertEqual([r["status"] for r in chat.run.records if r["name"]=="funnel_and_supply"],
                         ["timeout","success"])

    def test_model_service_recovers_without_losing_confirmed_question(self):
        self.p.fail_card = True
        with self.assertRaises(ModelError):
            self.chat.send("我要多赚一点")
        self.assertEqual(self.chat.stage, "goal")
        self.assertEqual(self.chat.inferences[-1]["kind"], "choose_card")
        self.assertIn("error", self.chat.inferences[-1])
        self.p.fail_card = False
        self.assertEqual(self.chat.send("我要多赚一点")["card"]["action"], "supply")

    def test_money_cannot_be_swapped_or_double_counted_as_coupon_value(self):
        self.chat.send("优先利润")
        chat, _ = self.chat.reanalyse("B")
        self.p.next_terms = {"net":8,"cost":18,"face":8,"funding":"merchant"}
        reply = chat.send("每杯到手18元，原料成本8元，券商家承担")
        self.assertEqual(reply["card"]["action"], "unknown_cost")
        self.assertEqual(chat.cost, {"funding":"merchant"})
        self.assertEqual(chat.face, 2)
        self.p.next_terms = {"net":18,"cost":None,"face":None,"funding":None}
        chat.send("单杯到手18元")
        self.p.next_terms = {"net":None,"cost":8,"face":None,"funding":None}
        self.assertEqual(chat.send("原料每杯8元")["card"]["action"], "coupon")
        self.assertEqual(chat.send("直接打八折呢")["kind"], "clarification")

    def test_cli_supports_scenario_d_choice_and_traffic_diagnosis(self):
        from pathlib import Path
        import subprocess
        import sys

        proc = subprocess.run(
            [sys.executable, "-m", "shop_assistant.chat", "--scenario", "D"],
            input=":quit\n",
            capture_output=True,
            text=True,
            cwd=str(Path(__file__).resolve().parent.parent),
            check=False,
        )
        # If local Ollama isn't running, check parser accepted D cleanly before provider connection
        self.assertNotIn("invalid choice: 'D'", proc.stderr)
        chat_d = Dialogue(self.p, "D")
        self.assertEqual(chat_d.scenario, "D")
        chat_d.send("最近生椰拿铁卖不动了，帮我看看原因")
        self.p.goal = "profit"
        res = chat_d.send("想多赚点")
        self.assertEqual(res["card"]["action"], "traffic")
