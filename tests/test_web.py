import io
import json
import re
import threading
import unittest
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener

from shop_assistant.data import PERIOD_B
from shop_assistant.web import DemoController, STATIC_INDEX, create_server, make_handler


class AgentWebStub:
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
                        "content": "全店里生椰拿铁掉得最多，比上周少了 52 杯；冰美式卖了 518 杯很稳。你更在意多卖几杯还是多赚钱？",
                        "tool_calls": [],
                    }
                return {"content": "下降主要在外卖 14:00–16:00，少了 50 杯。", "tool_calls": []}
            if name == "funnel_and_supply":
                if data.get("status") in ("timeout", "error"):
                    return {
                        "content": "刚才查可售和访问明细时接口超时了，不过先前已查到销量 150 杯，你可以点一下重试再查。",
                        "tool_calls": [],
                    }
                f = data["funnel"]
                cur = f["current"]
                if cur.get("missing_reason"):
                    return {
                        "content": f"这段时间卖了 {cur['cups_sold']} 杯、访问 {cur['total_visits']} 次，但可售日志有缺口，目前无法计算可售时长。",
                        "tool_calls": [],
                    }
                if cur["available_minutes"] == 450:
                    return {"content": "先别发券。连续五天下午三点半后售罄，可售只有 450 分钟，能买时每百次访问仍卖 20 杯。", "tool_calls": []}
                return {"content": "两周都 600 分钟全程可售，每百次访问从 20 降到 15。补充一下单杯实收和成本我帮你算账。", "tool_calls": []}
            if name == "coupon_breakeven":
                return {
                    "content": f"按每杯用 {data['post_coupon_margin']} 元毛利余量算，至少要卖 {data['breakeven_cups']} 杯才能追平，也就是多卖 {data['extra_cups_needed']} 杯。",
                    "tool_calls": [],
                }
        text = last.get("content", "")
        if "冰美式" in text:
            return {
                "content": "",
                "tool_calls": [{"id": "c1", "name": "sales_breakdown", "arguments": {"product": None, "group_by": ["product"]}}],
            }
        if "18" in text and "8" in text:
            return {
                "content": "",
                "tool_calls": [{"id": "c2", "name": "coupon_breakeven", "arguments": {"cups_now": 150, "margin_per_cup": 10, "coupon_value": 2, "visits": 1000}}],
            }
        if "贡献改成20元" in text:
            return {
                "content": "",
                "tool_calls": [{"id": "c_m20", "name": "coupon_breakeven", "arguments": {"cups_now": 150, "margin_per_cup": 20, "coupon_value": 1, "visits": 1000}}],
            }
        if "1元" in text:
            return {
                "content": "",
                "tool_calls": [{"id": "c3", "name": "coupon_breakeven", "arguments": {"cups_now": 150, "margin_per_cup": 10, "coupon_value": 1, "visits": 1000}}],
            }
        if any(k in text for k in ("赚", "重新分析", "再查一次", "重新查证")) or any(m.get("role") == "system" and "新快照" in m.get("content", "") for m in messages):
            return {
                "content": "",
                "tool_calls": [{"id": "c4", "name": "funnel_and_supply", "arguments": {"product": "生椰拿铁", "channel": "外卖", "time_window": "14:00-16:00"}}],
            }
        if "仅按渠道" in text:
            return {
                "content": "",
                "tool_calls": [{"id": "c_ch", "name": "sales_breakdown", "arguments": {"product": None, "group_by": ["channel"]}}],
            }
        if "15:30" in text:
            return {
                "content": "",
                "tool_calls": [{"id": "c_tw", "name": "funnel_and_supply", "arguments": {"product": "生椰拿铁", "channel": "外卖", "time_window": "15:30-16:00"}}],
            }
        return {
            "content": "",
            "tool_calls": [{"id": "c0", "name": "sales_breakdown", "arguments": {"product": None, "group_by": ["product"]}}],
        }


class WebControllerTests(unittest.TestCase):
    def setUp(self):
        self.stub = AgentWebStub()
        self.ctrl = DemoController(provider_factory=lambda: self.stub, max_turns_per_hour=50)

    def test_stream_three_acts_freeform_and_reanalysis_diff(self):
        # Act 1: auto-locate
        ev1 = list(self.ctrl.stream_chat("s1", "最近生椰拿铁卖不动了，下周要不要发券？"))
        types1 = [e["type"] for e in ev1]
        self.assertIn("model_start", types1)
        self.assertIn("tool_start", types1)
        self.assertIn("tool_end", types1)
        self.assertEqual(types1[-1], "done")
        st1 = ev1[-1]["state"]
        self.assertEqual(len(st1["turns"]), 1)
        self.assertEqual(st1["turns"][0]["turn_visuals"]["breakdown"]["product"][0]["change"], -52)

        # Act 2 (part 1): Scenario A -> 450 min
        ev2 = list(self.ctrl.stream_chat("s1", "下午这段时间多赚钱优先。"))
        st2 = ev2[-1]["state"]
        v2 = st2["turns"][-1]["turn_visuals"]
        self.assertEqual(v2["funnel"]["current"]["available_minutes"], 450)
        self.assertEqual(v2["funnel"]["current"]["conv_per_100_avail_visits"], 20)

        # Free-form product query mid-session
        ev_free = list(self.ctrl.stream_chat("s1", "冰美式这周卖得怎么样？"))
        st_free = ev_free[-1]["state"]
        self.assertIn("518", st_free["turns"][-1]["assistant"]["text"])
        self.assertEqual(len(st_free["turns"][-1]["turn_records"]), 1)

        # Act 2 (part 2): Switch to Scenario B & reanalyse with same question
        ev3 = list(self.ctrl.stream_reanalyse("s1", scenario="B"))
        st3 = ev3[-1]["state"]
        self.assertEqual(st3["scenario"], "B")
        self.assertNotEqual(st3["run_id"], st2["run_id"])
        self.assertEqual(st3["turns"][0]["turn_visuals"]["funnel"]["current"]["available_minutes"], 600)
        self.assertEqual(st3["diff_summary"]["total_buckets"], 40)
        self.assertEqual(st3["diff_summary"]["availability_changes"], 10)
        self.assertEqual(st3["previous_run"]["scenario"], "A")

        # Cost clarification -> 2元券 (188)
        ev4 = list(self.ctrl.stream_chat("s1", "扣券前每杯到手实收18元，原料和包材每杯8元，券由我们商家全额承担。"))
        st4 = ev4[-1]["state"]
        self.assertEqual([q["result"]["breakeven_cups"] for q in st4["turns"][-1]["turn_visuals"]["coupon_comparisons"]], [188])

        # Act 3: 1元券 follow-up -> in-place comparison (188 -> 167)
        ev5 = list(self.ctrl.stream_chat("s1", "那我只发1元呢？"))
        st5 = ev5[-1]["state"]
        self.assertEqual(
            [q["result"]["breakeven_cups"] for q in st5["turns"][-1]["turn_visuals"]["coupon_comparisons"]],
            [188, 167],
        )

    def test_live_bucket_edit_and_monday_coverage_masking(self):
        self.ctrl.reset_session("s2", scenario="B")
        list(self.ctrl.stream_chat("s2", "最近生椰拿铁卖不动了，下周要不要发券？"))
        list(self.ctrl.stream_chat("s2", "多赚钱优先"))

        self.ctrl.edit_current_bucket("s2", date=PERIOD_B[0], start="14:00", cups=5)
        ev = list(self.ctrl.stream_reanalyse("s2", use_working_dataset=True))
        st = ev[-1]["state"]
        self.assertEqual(st["diff_summary"]["total_buckets"], 1)
        cur = st["turns"][0]["turn_visuals"]["funnel"]["current"]
        self.assertEqual(cur["cups_sold"], 151)
        self.assertEqual(cur["conv_per_100_avail_visits"], 15.1)

        self.ctrl.mask_day_coverage("s2", date=PERIOD_B[0])
        ev_mask = list(self.ctrl.stream_reanalyse("s2", use_working_dataset=True))
        cur_m = ev_mask[-1]["state"]["turns"][0]["turn_visuals"]["funnel"]["current"]
        self.assertEqual(cur_m["log_coverage"], 0.8)
        self.assertEqual(cur_m["missing_reason"], "partial_log_missing")
        self.assertEqual(cur_m["cups_sold"], 151)
        self.assertIsNone(cur_m["available_minutes"])

    def test_timeout_fault_injection_and_same_run_retry(self):
        self.ctrl.reset_session("t3", scenario="A", timeout_once=True)
        list(self.ctrl.stream_chat("t3", "最近生椰拿铁卖不动了"))
        ev_fail = list(self.ctrl.stream_chat("t3", "多赚钱"))
        st_fail = ev_fail[-1]["state"]
        self.assertEqual(st_fail["turns"][-1]["turn_visuals"]["failed_tool"]["status"], "timeout")
        run_id_before = st_fail["run_id"]

        ev_retry = list(self.ctrl.stream_chat("t3", "请用刚才的范围再查一次"))
        st_retry = ev_retry[-1]["state"]
        self.assertEqual(st_retry["run_id"], run_id_before)
        self.assertIsNone(st_retry["turns"][-1]["turn_visuals"]["failed_tool"])
        self.assertEqual(st_retry["turns"][-1]["turn_visuals"]["funnel"]["current"]["available_minutes"], 450)

    def test_rate_limiter_and_length_guard(self):
        limited = DemoController(provider_factory=lambda: self.stub, max_turns_per_hour=2)
        list(limited.stream_chat("r1", "冰美式怎么样？", client_key="ip1"))
        list(limited.stream_chat("r1", "冰美式怎么样？", client_key="ip1"))
        ev3 = list(limited.stream_chat("r1", "冰美式怎么样？", client_key="ip1"))
        self.assertEqual(ev3[-1]["type"], "error")
        self.assertIn("最多体验", ev3[-1]["message"])

        ev_long = list(self.ctrl.stream_chat("s_long", "a" * 501))
        self.assertEqual(ev_long[-1]["type"], "error")
        self.assertIn("500", ev_long[-1]["message"])

    def test_multi_session_history_preserves_old_conversations(self):
        s1 = self.ctrl.create_session(scenario="A")
        id1 = s1["session_id"]
        list(self.ctrl.stream_chat(id1, "冰美式这周卖得怎么样？"))

        s2 = self.ctrl.create_session(scenario="B")
        id2 = s2["session_id"]
        self.assertNotEqual(id1, id2)
        list(self.ctrl.stream_chat(id2, "最近生椰拿铁卖不动了"))

        # Old conversation stays intact and switchable
        back = self.ctrl.get_state(id1)
        self.assertEqual(len(back["turns"]), 1)
        self.assertIn("518", back["turns"][0]["assistant"]["text"])
        self.assertEqual({item["id"] for item in back["sessions"]}, {id1, id2})

        after_del = self.ctrl.delete_session(id2)
        self.assertEqual(after_del["session_id"], id1)
        self.assertEqual(len(after_del["sessions"]), 1)

    def test_replay_endpoints_and_static_html_self_contained(self):
        from shop_assistant.web import ROOT_DIR

        listing = self.ctrl.list_replay_cases()
        self.assertEqual(listing["source_file"], "验收/Web智能体复测.json")
        self.assertEqual(listing["planned_runs"], 6)
        self.assertEqual(listing["passed_runs"], 6)
        self.assertEqual(len(listing["cases"]), 6)
        self.assertEqual([c["case"] for c in listing["cases"]], ["main", "T1", "T2", "T3", "T4", "T5"])
        self.assertTrue(all(c["pass_summary"] == "1/1 通过" for c in listing["cases"]))

        case = self.ctrl.get_replay_case("main", repeat=1)
        self.assertEqual(case["source_file"], "验收/Web智能体复测.json")
        self.assertTrue(case["passed"])
        self.assertEqual(len(case["steps"]), 5)
        last_state = case["steps"][-1]["state"]
        self.assertEqual(last_state["previous_run"]["scenario"], "A")
        self.assertEqual(last_state["turns"][-1]["assistant"]["provenance"]["status"], "verified")
        quotes = last_state["turns"][-1]["turn_visuals"]["coupon_comparisons"]
        self.assertEqual([q["result"]["breakeven_cups"] for q in quotes], [188, 167])
        self.assertEqual([q["result"]["trial_breakeven_cups"] for q in quotes], [113, 100])

        # Legacy multi-repeat Stage 2 record remains cleanly loadable when explicitly selected
        legacy = DemoController(replay_path=ROOT_DIR / "验收" / "第二阶段复测.json")
        legacy_list = legacy.list_replay_cases()
        self.assertEqual(legacy_list["planned_runs"], 18)
        self.assertEqual(legacy_list["passed_runs"], 18)
        self.assertTrue(all(c["pass_summary"] == "3/3 通过" for c in legacy_list["cases"]))

        html = STATIC_INDEX.read_text(encoding="utf-8")
        self.assertIn("街角咖啡", html)
        self.assertIsNone(re.search(r"https?://", html))
        for internal in ("第一阶段", "第二阶段", "第三阶段"):
            self.assertNotIn(internal, html)

    def test_innovation_ui_elements_and_copy_compliance(self):
        html = STATIC_INDEX.read_text(encoding="utf-8")
        for expected in (
            "门店巡检",
            "经营助手",
            "至少卖多少杯",
            "假设能卖多少杯",
            "实际卖了多少杯",
            "试券盈亏沙盘",
            "实绩复查",
            "今日门店动作单",
            "一键复制发店员群",
            "现有访问量不足",
            "条件已变，待重新确认",
            "提问纠正示例",
            "口径校验",
            "决策依据和核验过程",
            "STRESS_DEMO_PROMPT",
            "区域轻连锁",
            "外卖占 65%",
            "供给可售",
            "进店访问",
            "可售转化",
            "决策权归门店",
            "样本 D",
            "叠加满减另担",
            "calcCouponLedgerModel",
            "parseExtraBearInput",
            "reconcileAdoptedReviews",
            "buildStaffCopyText",
        ):
            self.assertIn(expected, html)
        for forbidden in ("防胡说", "风控轨迹", "第一阶段", "第二阶段", "第三阶段", "口碑没掉", "老客", "AC-01", "AC-04", "写字楼独立店"):
            self.assertNotIn(forbidden, html)
        self.assertIsNone(re.search(r"https?://", html))

    def test_proactive_alert_scans_all_scenarios_and_filters_calm_store(self):
        st_a = self.ctrl.reset_session("pa_a", scenario="A")["proactive_alert"]
        self.assertTrue(st_a["has_alert"])
        self.assertEqual(st_a["tone"], "rust")
        self.assertEqual(len(st_a["calm_products"]), 3)
        self.assertIn("55", st_a["substitution_note"])
        self.assertIn("无明显店内替代", st_a["substitution_note"])
        self.assertIn("15:30", st_a["summary"])
        self.assertEqual(st_a["cta_label"], "一起查原因")
        self.assertNotIn("口碑没掉", st_a["summary"])

        st_b = self.ctrl.reset_session("pa_b", scenario="B")["proactive_alert"]
        self.assertTrue(st_b["has_alert"])
        self.assertIn("转化", st_b["kicker"])

        st_c = self.ctrl.reset_session("pa_c", scenario="C")["proactive_alert"]
        self.assertTrue(st_c["has_alert"])
        self.assertIn("混合异常", st_c["kicker"])
        self.assertIn("supply", st_c["anomalies"])
        self.assertIn("conversion", st_c["anomalies"])

        st_d = self.ctrl.reset_session("pa_d", scenario="D")["proactive_alert"]
        self.assertTrue(st_d["has_alert"])
        self.assertEqual(st_d["anomalies"], ["traffic"])
        self.assertIn("访问", st_d["kicker"])
        self.assertNotIn("老客", st_d["summary"])

        st_t2 = self.ctrl.reset_session("pa_t2", scenario="T2")["proactive_alert"]
        self.assertTrue(st_t2["has_alert"])
        self.assertIn("日志缺失", st_t2["kicker"])
        self.assertEqual(st_t2["cta_label"], "查看日志缺口")

        # Edit all 40 current afternoon buckets of Scenario B back to 5 cups (=200 total -> 0% drop) -> alert clears cleanly
        self.ctrl.reset_session("pa_calm", scenario="B")
        buckets = self.ctrl.get_buckets("pa_calm")["current_buckets"]
        for row in buckets:
            if row["cups"] != 5:
                self.ctrl.edit_current_bucket("pa_calm", date=row["date"], start=row["start"], cups=5)
        st_calm = self.ctrl.get_state("pa_calm")["proactive_alert"]
        self.assertFalse(st_calm["has_alert"])
        self.assertIn("平稳", st_calm["title"])

        # All UI button cost/subsidy prompts must parse cleanly into merchant funding and succeed in coupon_breakeven
        from shop_assistant.agent import ShopAgent
        from shop_assistant.web import _suggest_quick_replies

        quick_cost = _suggest_quick_replies(
            [{"turn_visuals": {}}],
            [{"name": "assess_funnel", "status": "success", "result": {"anomalies": ["conversion"]}}],
        )[0]
        for prompt in (st_b["secondary_action"]["prompt"], quick_cost):
            agent = ShopAgent(self.stub, scenario="B")
            agent.send("多赚钱优先")
            reply = agent.send(prompt)
            entry = agent.confirmed_costs.get("生椰拿铁") or {}
            self.assertEqual(entry.get("funding"), "merchant", prompt)
            self.assertEqual(float(entry.get("net")), 18.0, prompt)
            self.assertEqual(float(agent._entry_cost(entry)), 8.0, prompt)
            cbs = [r for r in agent.run.records if r["name"] == "coupon_breakeven" and r.get("status") == "success"]
            self.assertTrue(cbs and cbs[-1]["result"]["breakeven_cups"] == 188, (prompt, reply))

    def test_http_handler_in_process(self):
        handler_cls = make_handler(self.ctrl)

        def invoke(method, path, body=None):
            raw_body = json.dumps(body).encode("utf-8") if body is not None else b""
            req_lines = [f"{method} {path} HTTP/1.1", "Host: localhost"]
            if body is not None:
                req_lines.append("Content-Type: application/json")
                req_lines.append(f"Content-Length: {len(raw_body)}")
            raw_req = ("\r\n".join(req_lines) + "\r\n\r\n").encode("utf-8") + raw_body
            out = io.BytesIO()

            class _FakeSock:
                def makefile(self, mode, *args, **kwargs):
                    return io.BytesIO(raw_req) if "r" in mode else out

                def sendall(self, data):
                    out.write(data)

            handler_cls(_FakeSock(), ("127.0.0.1", 0), None)
            raw_resp = out.getvalue().decode("utf-8")
            head, resp_body = raw_resp.split("\r\n\r\n", 1)
            return head, resp_body

        head, html_body = invoke("GET", "/")
        self.assertIn("200 OK", head)
        self.assertIn("街角咖啡", html_body)

        head, state_body = invoke("GET", "/api/state")
        self.assertIn("200 OK", head)
        self.assertEqual(json.loads(state_body)["scenario"], "A")

        head, sse_body = invoke("POST", "/api/chat/stream", {"message": "冰美式这周卖得怎么样？"})
        self.assertIn("text/event-stream", head)
        self.assertIn("X-Accel-Buffering: no", head)
        events = [json.loads(line[6:]) for line in sse_body.splitlines() if line.startswith("data: ")]
        self.assertEqual(events[-1]["type"], "done")
        self.assertIn("518", events[-1]["state"]["turns"][0]["assistant"]["text"])

    def test_public_deployment_visitor_isolation_and_sse_no_buffering(self):
        handler_cls = make_handler(self.ctrl)

        def invoke(method, path, body=None, visitor_id=None):
            raw_body = json.dumps(body).encode("utf-8") if body is not None else b""
            req_lines = [f"{method} {path} HTTP/1.1", "Host: localhost"]
            if visitor_id:
                req_lines.append(f"X-Visitor-Id: {visitor_id}")
            if body is not None:
                req_lines.append("Content-Type: application/json")
                req_lines.append(f"Content-Length: {len(raw_body)}")
            raw_req = ("\r\n".join(req_lines) + "\r\n\r\n").encode("utf-8") + raw_body
            out = io.BytesIO()

            class _FakeSock:
                def makefile(self, mode, *args, **kwargs):
                    return io.BytesIO(raw_req) if "r" in mode else out

                def sendall(self, data):
                    out.write(data)

            handler_cls(_FakeSock(), ("127.0.0.1", 0), None)
            raw_resp = out.getvalue().decode("utf-8")
            head, resp_body = raw_resp.split("\r\n\r\n", 1)
            return head, resp_body

        head, sse_body = invoke(
            "POST",
            "/api/chat/stream",
            {"session_id": "s_a", "message": "冰美式这周卖得怎么样？"},
            visitor_id="v_judge_1",
        )
        self.assertIn("X-Accel-Buffering: no", head)
        self.assertIn("518", sse_body)

        _, state_v1 = invoke("GET", "/api/state?session_id=s_a", visitor_id="v_judge_1")
        parsed_v1 = json.loads(state_v1)
        self.assertEqual(len(parsed_v1["turns"]), 1)
        self.assertEqual([s["id"] for s in parsed_v1["sessions"]], ["s_a"])

        _, state_v2 = invoke("GET", "/api/state?session_id=s_other", visitor_id="v_judge_2")
        parsed_v2 = json.loads(state_v2)
        self.assertEqual(parsed_v2["turns"], [])
        self.assertEqual([s["id"] for s in parsed_v2["sessions"]], ["s_other"])

        _, state_v2_same_sid = invoke("GET", "/api/state?session_id=s_a", visitor_id="v_judge_2")
        self.assertEqual(json.loads(state_v2_same_sid)["turns"], [])

    def test_p2_coupon_comparison_separates_changed_cost_baselines(self):
        self.ctrl.reset_session("s_cmp", scenario="B")
        list(self.ctrl.stream_chat("s_cmp", "多赚钱优先"))
        ev1 = list(self.ctrl.stream_chat("s_cmp", "扣券前实收18元，原料成本8元，商家全额承担。"))
        self.assertEqual(
            [q["result"]["breakeven_cups"] for q in ev1[-1]["state"]["turns"][-1]["turn_visuals"]["coupon_comparisons"]],
            [188],
        )
        # Update contribution baseline to 20 yuan -> must NOT keep old margin=10 188-cup row in comparison table
        ev2 = list(self.ctrl.stream_chat("s_cmp", "单杯贡献改成20元，发1元券呢？"))
        quotes = ev2[-1]["state"]["turns"][-1]["turn_visuals"]["coupon_comparisons"]
        self.assertEqual([q["result"]["breakeven_cups"] for q in quotes], [158])
        self.assertEqual([q["params"]["margin_per_cup"] for q in quotes], [20.0])

    def test_p2_edit_before_first_question_and_base_scenario_session_actions(self):
        self.ctrl.reset_session("s_pre", scenario="A")
        self.ctrl.mask_day_coverage("s_pre", date=PERIOD_B[0])
        ev1 = list(self.ctrl.stream_chat("s_pre", "多赚钱优先"))
        st1 = ev1[-1]["state"]
        self.assertEqual(st1["scenario"], "自定义记录")
        self.assertEqual(st1["base_scenario"], "A")
        cur = st1["turns"][-1]["turn_visuals"]["funnel"]["current"]
        self.assertEqual(cur["log_coverage"], 0.8)
        self.assertEqual(cur["missing_reason"], "partial_log_missing")

        # Using base_scenario for new session & reset works without HTTP 400
        s_new = self.ctrl.create_session(scenario=st1["base_scenario"])
        self.assertEqual(s_new["base_scenario"], "A")
        s_reset = self.ctrl.reset_session(s_new["session_id"], scenario=st1["base_scenario"], timeout_once=True)
        self.assertTrue(s_reset["timeout_once"])

    def test_p2_custom_time_window_and_channel_only_breakdown_metadata(self):
        ev_bd = list(self.ctrl.stream_chat("s_meta", "仅按渠道汇总全店销量"))
        bd_groups = ev_bd[-1]["state"]["turns"][-1]["turn_visuals"]["breakdown"]["product"]
        self.assertTrue(bd_groups)
        self.assertIn("channel", bd_groups[0])
        self.assertNotIn("timeslot", bd_groups[0])

        ev_tw = list(self.ctrl.stream_chat("s_meta2", "查一下15:30这段外卖"))
        v_tw = ev_tw[-1]["state"]["turns"][-1]["turn_visuals"]
        self.assertEqual(v_tw["funnel_params"]["time_window"], "15:30-16:00")
        self.assertEqual(v_tw["funnel"]["current"]["available_minutes"], 0)

    def test_p2_coupon_is_latest_replay_summary_and_html_guards(self):
        # Same-baseline 2元 -> 1元 -> 2元 must mark 2元 as is_latest=True, not 1元
        self.ctrl.reset_session("s_latest", scenario="B")
        list(self.ctrl.stream_chat("s_latest", "多赚钱优先"))
        list(self.ctrl.stream_chat("s_latest", "扣券前实收18元，原料成本8元，商家全额承担。"))
        list(self.ctrl.stream_chat("s_latest", "那我只发1元呢？"))
        ev_back2 = list(self.ctrl.stream_chat("s_latest", "再按实收18元、成本8元算回2元券"))
        quotes = ev_back2[-1]["state"]["turns"][-1]["turn_visuals"]["coupon_comparisons"]
        flags = {q["params"]["coupon_value"]: q["is_latest"] for q in quotes}
        self.assertEqual(flags, {2.0: True, 1.0: False})

        # Replay main step with coupon_breakeven must still carry funnel cups/available_minutes/conv in current_summary
        case = self.ctrl.get_replay_case("main", repeat=1)
        last_summary = case["steps"][-1]["state"]["current_summary"]
        self.assertEqual(last_summary["cups_sold"], 150)
        self.assertEqual(last_summary["available_minutes"], 600)
        self.assertEqual(last_summary["conv_per_100_avail_visits"], 15.0)

        # Static HTML includes dynamic --slot-count timeline & viewEpoch/edit guards
        html = STATIC_INDEX.read_text(encoding="utf-8")
        self.assertIn("--slot-count", html)
        self.assertIn("nextViewEpoch", html)
        self.assertIn("streamEpoch !== app.viewEpoch", html)

    def test_p2_summary_matches_latest_product_scope_without_mixing_coupon_headline(self):
        from shop_assistant.web import _summary_from_records

        records = [
            {
                "name": "funnel_and_supply", "status": "success",
                "params": {"product": "生椰拿铁", "channel": "外卖", "time_window": "14:00-16:00"},
                "result": {"current": {"cups_sold": 150, "total_visits": 1000, "available_minutes": 600, "conv_per_100_avail_visits": 15.0}},
            },
            {
                "name": "assess_funnel", "status": "success", "source_record_index": 0,
                "result": {"next_action": "check_conversion_context"},
            },
            {
                "name": "coupon_breakeven", "status": "success",
                "params": {"cups_now": 150, "margin_per_cup": 10, "coupon_value": 2, "visits": 1000},
                "result": {"breakeven_cups": 188},
            },
            {
                "name": "funnel_and_supply", "status": "success",
                "params": {"product": "冰美式", "channel": "外卖", "time_window": "14:00-16:00"},
                "result": {"current": {"cups_sold": 52, "total_visits": 260, "available_minutes": 600, "conv_per_100_avail_visits": 20.0}},
            },
            {
                "name": "assess_funnel", "status": "success", "source_record_index": 3,
                "result": {"next_action": "monitor"},
            },
        ]
        summary = _summary_from_records(records, "B", "run_mix")
        self.assertEqual(summary["cups_sold"], 52)
        self.assertNotIn("188", summary["headline"])
        self.assertEqual(summary["headline"], "指标平稳，继续观察")

    def test_proactive_alert_dynamic_for_traffic_plus_conversion_fixture(self):
        from shop_assistant.data import AVAILABLE, PERIOD_B, PRODUCT, build_dataset, edit_bucket
        from shop_assistant.web import _build_proactive_alert

        ds_tc = build_dataset("B")
        for idx_b, b in enumerate(ds_tc.buckets):
            if b.product == PRODUCT and b.channel == "外卖" and PERIOD_B[0] <= b.date <= PERIOD_B[1] and "14:00" <= b.start < "16:00":
                cups_val = 3 if (idx_b % 5) in (0, 2, 4) else 4
                ds_tc = edit_bucket(ds_tc, date=b.date, start=b.start, visits=20, cups=cups_val, availability=AVAILABLE)
        pa = _build_proactive_alert(ds_tc, "TC")
        self.assertTrue(pa["has_alert"])
        self.assertEqual(pa["anomalies"], ["traffic", "conversion"])
        self.assertNotIn("supply", pa["anomalies"])
        self.assertTrue(pa["mixed_signals"])
        self.assertIn("混合异常", pa["kicker"])
        for txt in (pa["title"], pa["summary"], pa["primary_action"]["prompt"]):
            self.assertNotIn("售罄", txt)
            self.assertNotIn("补货", txt)
            self.assertNotIn("下架", txt)

    def test_dataset_sig_updates_across_edit_stage_and_reanalyse(self):
        st_b = self.ctrl.reset_session("sig_s", scenario="B")
        sig_b = st_b["dataset_sig"]
        self.assertEqual(sig_b, st_b["working_dataset_sig"])
        list(self.ctrl.stream_chat("sig_s", "最近生椰拿铁卖不动了"))
        list(self.ctrl.stream_chat("sig_s", "多赚钱优先"))

        edited = self.ctrl.edit_current_bucket("sig_s", date=PERIOD_B[0], start="14:00", cups=5)
        self.assertTrue(edited["has_working_edits"])
        st_dirty = self.ctrl.get_state("sig_s")
        self.assertEqual(st_dirty["dataset_sig"], sig_b)
        self.assertNotEqual(st_dirty["working_dataset_sig"], sig_b)

        self.ctrl.stage_scenario("sig_s", "T2")
        ev_t2 = list(self.ctrl.stream_reanalyse("sig_s", use_working_dataset=True))
        st_t2 = ev_t2[-1]["state"]
        self.assertNotEqual(st_t2["dataset_sig"], sig_b)
        self.assertEqual(st_t2["dataset_sig"], st_t2["working_dataset_sig"])

        self.ctrl.stage_scenario("sig_s", "B")
        ev_back = list(self.ctrl.stream_reanalyse("sig_s", use_working_dataset=True))
        st_back = ev_back[-1]["state"]
        self.assertEqual(st_back["dataset_sig"], sig_b)
        self.assertNotEqual(st_back["run_id"], st_t2["run_id"])

    def test_static_js_ledger_actuals_isolation_and_staff_copy_via_jsc(self):
        import shutil
        import subprocess
        import tempfile

        jsc_path = "/System/Library/Frameworks/JavaScriptCore.framework/Versions/A/Helpers/jsc"
        if not shutil.which(jsc_path):
            self.skipTest("JavaScriptCore jsc unavailable")

        html = STATIC_INDEX.read_text(encoding="utf-8")
        m_script = re.search(r"<script>([\s\S]*)</script>", html)
        self.assertIsNotNone(m_script)
        script = m_script.group(1)
        start_marker = "    function roundMoney(v) {"
        end_marker = "    /* Client State & Session Storage */"
        self.assertIn(start_marker, script)
        self.assertIn(end_marker, script)
        pure_js = script[script.index(start_marker):script.index(end_marker)]

        driver = pure_js + """
        const baseQuote2 = {
          params: { coupon_value: 2, margin_per_cup: 10, cups_now: 150, visits: 1000, days: 5, trial_days: 3 },
          result: { period_days: 5, trial_days: 3, baseline_contribution: 1500, trial_baseline_contribution: 900, post_coupon_margin: 8, breakeven_cups: 188, trial_breakeven_cups: 113 }
        };
        const m2 = calcCouponLedgerModel(baseQuote2, 0);
        const m2Extra = calcCouponLedgerModel(baseQuote2, 2);
        const mCent1 = calcCouponLedgerModel(baseQuote2, 1.01);
        const mCent4 = calcCouponLedgerModel(baseQuote2, 1.04);
        const key101 = buildOfferKey(0, 2, 1.01);
        const key104 = buildOfferKey(0, 2, 1.04);
        const fmt699 = formatNum(mCent1.postMargin);
        const fmt696 = formatNum(mCent4.postMargin);
        const mUnreachable = calcCouponLedgerModel(baseQuote2, 7);
        const mBlocked = calcCouponLedgerModel(baseQuote2, 8);
        const parsedNums = ["", ".", "1", "1.", "1.5", ".5", "-1", "abc", "1..5"].map(parseExtraBearInput);
        const vBlank = buildReconcileVerdictData(m2, "");
        const v112 = buildReconcileVerdictData(m2, "112");
        const v120 = buildReconcileVerdictData(m2, "120");
        const ownerLines = buildOwnerActionLines(m2Extra, { product: "生椰拿铁", channel: "外卖", timeWindow: "14:00-16:00" });
        const ownerUnreachable = buildOwnerActionLines(mUnreachable, { product: "生椰拿铁", channel: "外卖", timeWindow: "14:00-16:00" });
        const staffText = buildStaffCopyText({ product: "生椰拿铁", channel: "外卖", timeWindow: "14:00-16:00", anomalies: ["conversion"], soldOutWindows: [] });

        const q1Old = {
          params: { coupon_value: 1, margin_per_cup: 10, cups_now: 150, visits: 1000, days: 5, trial_days: 3 },
          result: { period_days: 5, trial_days: 3, baseline_contribution: 1500, trial_baseline_contribution: 900, post_coupon_margin: 9, breakeven_cups: 167, trial_breakeven_cups: 100 }
        };
        const q1NewMargin = {
          params: { coupon_value: 1, margin_per_cup: 20, cups_now: 150, visits: 1000, days: 5, trial_days: 3 },
          result: { period_days: 5, trial_days: 3, baseline_contribution: 3000, trial_baseline_contribution: 1800, post_coupon_margin: 19, breakeven_cups: 158, trial_breakeven_cups: 95 }
        };
        const m1Old = calcCouponLedgerModel(q1Old, 0);
        const adoptedMap = {
          "sigB::0::100::0": {
            reviewKey: "sigB::0::100::0",
            offerKey: "0::100::0",
            scopeKey: "生椰拿铁::外卖::14:00-16:00",
            accountingSig: buildAccountingFingerprint(m1Old),
            datasetSig: "sigB",
            turnIdx: 0,
            product: "生椰拿铁",
            channel: "外卖",
            timeWindow: "14:00-16:00",
            faceVal: 1,
            extraBear: 0,
            model: m1Old,
            status: "active",
          }
        };
        const turnsOtherProd = [
          { turn_visuals: { funnel_params: { product: "生椰拿铁", channel: "外卖", time_window: "14:00-16:00" }, coupon_comparisons: [q1Old] } },
          { turn_visuals: { breakdown: { product: [{ product: "冰美式", cups_a: 520, cups_b: 518 }] } } }
        ];
        const turnsChangedCost = [
          { turn_visuals: { funnel_params: { product: "生椰拿铁", channel: "外卖", time_window: "14:00-16:00" }, coupon_comparisons: [q1Old] } },
          { turn_visuals: { coupon_comparisons: [q1NewMargin] } }
        ];
        const recKeptActive = reconcileAdoptedReviews(adoptedMap, turnsOtherProd, "sigB", "生椰拿铁");
        const recInvalidated = reconcileAdoptedReviews(adoptedMap, turnsChangedCost, "sigB", "生椰拿铁");
        print(JSON.stringify({ m2, m2Extra, mCent1, mCent4, key101, key104, fmt699, fmt696, mUnreachable, mBlocked, parsedNums, vBlank, v112, v120, ownerLines, ownerUnreachable, staffText, recKeptActive, recInvalidated }));
        """
        with tempfile.NamedTemporaryFile("w", suffix=".js", encoding="utf-8") as tmp:
            tmp.write(driver)
            tmp.flush()
            proc = subprocess.run([jsc_path, tmp.name], capture_output=True, text=True, check=True)
        out = json.loads(proc.stdout.strip())

        self.assertEqual((out["m2"]["postMargin"], out["m2"]["breakevenCups"], out["m2"]["trialBreakevenCups"]), (8, 188, 113))
        self.assertEqual((out["m2Extra"]["postMargin"], out["m2Extra"]["breakevenCups"], out["m2Extra"]["trialBreakevenCups"]), (6, 250, 150))
        self.assertNotEqual(out["key101"], out["key104"])
        self.assertEqual((out["key101"], out["key104"]), ("0::200::101", "0::200::104"))
        self.assertEqual((out["mCent1"]["postMargin"], out["mCent1"]["breakevenCups"], out["fmt699"]), (6.99, 215, "6.99"))
        self.assertEqual((out["mCent4"]["postMargin"], out["mCent4"]["breakevenCups"], out["fmt696"]), (6.96, 216, "6.96"))
        self.assertFalse(out["mUnreachable"]["feasible"])
        self.assertFalse(out["mUnreachable"]["reachableAtCurrentTraffic"])
        self.assertEqual(out["mUnreachable"]["infeasibleReason"], "insufficient_current_traffic")
        self.assertEqual((out["mUnreachable"]["breakevenCups"], out["mUnreachable"]["visitsPeriod"]), (1500, 1000))
        self.assertLessEqual(out["mUnreachable"]["maxRate"], 100)
        self.assertLessEqual(out["m2"]["maxRate"], 100)
        self.assertIn("现有访问量不足", "".join(out["ownerUnreachable"]))
        self.assertFalse(out["mBlocked"]["feasible"])
        self.assertEqual(out["mBlocked"]["infeasibleReason"], "nonpositive_post_coupon_margin")
        self.assertEqual(
            [(p["valid"], p["incomplete"], p["value"]) for p in out["parsedNums"]],
            [
                (True, False, 0),
                (False, True, 0),
                (True, False, 1),
                (False, True, 0),
                (True, False, 1.5),
                (True, False, 0.5),
                (False, False, 0),
                (False, False, 0),
                (False, False, 0),
            ],
        )
        self.assertEqual(out["recKeptActive"]["sigB::0::100::0"]["status"], "active")
        self.assertEqual(out["recInvalidated"]["sigB::0::100::0"]["status"], "needs_reconfirm")
        self.assertEqual(out["recInvalidated"]["sigB::0::100::0"]["latestBaseMargin"], 20)
        self.assertEqual(out["recInvalidated"]["sigB::0::100::0"]["latestBreakevenCups"], 158)
        self.assertFalse(out["vBlank"]["filled"])
        self.assertEqual(out["vBlank"]["shortLabel"], "待填报")
        self.assertFalse(out["v112"]["ok"])
        self.assertEqual(out["v112"]["actualContrib"], 896)
        self.assertEqual(out["v112"]["diff"], -4)
        self.assertIn("¥896", out["v112"]["detail"])
        self.assertIn("¥900", out["v112"]["detail"])
        self.assertIn("少 ¥4", out["v112"]["detail"])
        self.assertNotIn("发券造成损失", out["v112"]["detail"])
        self.assertTrue(out["v120"]["ok"])
        self.assertIn("达到无券参考期单品贡献线，可继续观察", out["v120"]["headline"])
        self.assertNotIn("证明新增客流", out["v120"]["detail"])
        self.assertNotIn("说明增量客流覆盖了让利成本", out["v120"]["detail"])
        self.assertIn("250", "".join(out["ownerLines"]))
        staff_text = out["staffText"]
        for forbidden in ("¥", "元", "成本", "毛利", "贡献", "追平", "门槛", "900", "188", "113", "提示语", "两成", "20%", "6 杯"):
            self.assertNotIn(forbidden, staff_text)

    def test_http_server_loopback(self):
        try:
            server = create_server("127.0.0.1", 0, controller=self.ctrl)
        except OSError as exc:
            self.skipTest(f"环境不允许绑定本地端口：{exc}")
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        opener = build_opener(ProxyHandler({}))
        try:
            with opener.open(f"http://127.0.0.1:{port}/", timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                self.assertIn("街角咖啡", resp.read().decode("utf-8"))
        except (OSError, URLError) as exc:
            self.skipTest(f"环境不允许本地回环连接：{exc}")
        finally:
            server.shutdown()
            server.server_close()
