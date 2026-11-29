import io
import json
import re
import threading
import unittest
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener

from shop_assistant.data import PERIOD_B
from shop_assistant.web import DemoController, STATIC_INDEX, create_server, make_handler


class WebStub:
    label = "stub/demo"

    def __init__(self):
        self.next_terms = {}
        self.goal = "profit"

    def complete(self, system, payload, schema=None):
        if "options" in payload:
            return {"facts": [], "steps": []}
        if "catalog" in payload:
            return {"tool": "sales_breakdown", "product": None, "goal": None}
        if "funding" in system:
            return self.next_terms.copy()
        return {"goal": self.goal}


class WebControllerTests(unittest.TestCase):
    def setUp(self):
        self.stub = WebStub()
        self.ctrl = DemoController(provider_factory=lambda: self.stub)

    def test_stream_three_acts_and_reanalysis_diff(self):
        # Act 1: auto-locate & clarify goal
        ev1 = list(self.ctrl.stream_chat("s1", "最近生椰拿铁卖不动了，下周要不要发券？"))
        types1 = [e["type"] for e in ev1]
        self.assertIn("model_start", types1)
        self.assertIn("tool_start", types1)
        self.assertIn("tool_end", types1)
        self.assertEqual(types1[-1], "done")
        self.assertLess(types1.index("tool_start"), types1.index("done"))
        st1 = ev1[-1]["state"]
        self.assertEqual(st1["stage"], "goal")
        self.assertEqual(st1["latest_breakdown"]["channel_timeslot"][0]["change"], -50)

        # Act 2 (part 1): Scenario A -> supply card
        ev2 = list(self.ctrl.stream_chat("s1", "下午这段时间多赚钱优先。"))
        st2 = ev2[-1]["state"]
        self.assertEqual(st2["latest_card"]["action"], "supply")
        self.assertEqual(st2["latest_funnel"]["current"]["available_minutes"], 450)
        self.assertEqual(st2["latest_funnel"]["current"]["conv_per_100_avail_visits"], 20)

        # Act 2 (part 2): Switch to Scenario B & reanalyse with same question
        ev3 = list(self.ctrl.stream_reanalyse("s1", scenario="B"))
        st3 = ev3[-1]["state"]
        self.assertEqual(st3["scenario"], "B")
        self.assertNotEqual(st3["run_id"], st2["run_id"])
        self.assertEqual(st3["latest_card"]["action"], "unknown_cost")
        self.assertEqual(st3["diff_summary"]["total_buckets"], 40)
        self.assertEqual(st3["diff_summary"]["availability_changes"], 10)
        self.assertEqual(st3["diff_summary"]["sales_only_changes"], 30)
        self.assertEqual(st3["previous_run"]["scenario"], "A")
        self.assertEqual(st3["previous_run"]["available_minutes"], 450)

        # Cost clarification -> 2元券 (188 / +38)
        self.stub.next_terms = {"net": 18, "cost": 8, "funding": "merchant", "face": None}
        ev4 = list(self.ctrl.stream_chat("s1", "扣券前每杯到手实收18元，原料和包材每杯8元，券由我们商家全额承担。"))
        st4 = ev4[-1]["state"]
        self.assertEqual(st4["latest_card"]["action"], "coupon")
        self.assertEqual(len(st4["coupon_comparisons"]), 1)
        self.assertEqual(st4["coupon_comparisons"][0]["result"]["breakeven_cups"], 188)

        # Act 3: 1元券 follow-up -> in-place comparison table (188 -> 167)
        self.stub.next_terms = {"net": None, "cost": None, "funding": None, "face": 1}
        ev5 = list(self.ctrl.stream_chat("s1", "那我只发1元呢？"))
        st5 = ev5[-1]["state"]
        faces = [q["params"]["coupon_value"] for q in st5["coupon_comparisons"]]
        cups = [q["result"]["breakeven_cups"] for q in st5["coupon_comparisons"]]
        self.assertEqual(faces, [2, 1])
        self.assertEqual(cups, [188, 167])

    def test_live_bucket_edit_and_monday_coverage_masking(self):
        self.ctrl.reset_session("s2", scenario="B")
        list(self.ctrl.stream_chat("s2", "最近生椰拿铁卖不动了，下周要不要发券？"))
        list(self.ctrl.stream_chat("s2", "多赚钱优先"))

        # Edit one bucket: 4 -> 5 cups
        self.ctrl.edit_current_bucket("s2", date=PERIOD_B[0], start="14:00", cups=5)
        ev = list(self.ctrl.stream_reanalyse("s2", use_working_dataset=True))
        st = ev[-1]["state"]
        self.assertEqual(st["diff_summary"]["total_buckets"], 1)
        self.assertEqual(st["latest_funnel"]["current"]["cups_sold"], 151)
        self.assertEqual(st["latest_funnel"]["current"]["conv_per_100_avail_visits"], 15.1)

        # Mask Monday afternoon coverage -> 80% coverage, unknown minutes/conv, sales preserved
        self.ctrl.mask_day_coverage("s2", date=PERIOD_B[0])
        ev_mask = list(self.ctrl.stream_reanalyse("s2", use_working_dataset=True))
        st_mask = ev_mask[-1]["state"]
        cur = st_mask["latest_funnel"]["current"]
        self.assertEqual(cur["log_coverage"], 0.8)
        self.assertEqual(cur["missing_reason"], "partial_log_missing")
        self.assertEqual(cur["cups_sold"], 151)
        self.assertIsNone(cur["available_minutes"])
        self.assertIsNone(cur["conv_per_100_avail_visits"])
        self.assertEqual(st_mask["latest_card"]["action"], "missing")

    def test_timeout_fault_injection_and_same_run_retry(self):
        self.ctrl.reset_session("t3", scenario="A", timeout_once=True)
        list(self.ctrl.stream_chat("t3", "最近生椰拿铁卖不动了"))
        ev_fail = list(self.ctrl.stream_chat("t3", "多赚钱"))
        st_fail = ev_fail[-1]["state"]
        self.assertEqual(st_fail["latest_card"]["action"], "failure")
        self.assertEqual(st_fail["failed_tool"]["status"], "timeout")
        run_id_before = st_fail["run_id"]

        ev_retry = list(self.ctrl.stream_chat("t3", "请用刚才的范围重新查询。"))
        st_retry = ev_retry[-1]["state"]
        self.assertEqual(st_retry["run_id"], run_id_before)
        self.assertEqual(st_retry["latest_card"]["action"], "supply")
        self.assertIsNone(st_retry["failed_tool"])

    def test_replay_endpoints_and_static_html_self_contained(self):
        listing = self.ctrl.list_replay_cases()
        self.assertEqual(listing["planned_runs"], 18)
        self.assertEqual(listing["passed_runs"], 18)
        case = self.ctrl.get_replay_case("main", repeat=1)
        self.assertTrue(case["passed"])
        self.assertEqual(len(case["steps"]), 5)
        self.assertEqual(case["steps"][-1]["state"]["previous_run"]["scenario"], "A")
        self.assertEqual(
            [q["result"]["breakeven_cups"] for q in case["steps"][-1]["state"]["coupon_comparisons"]],
            [188, 167],
        )

        html = STATIC_INDEX.read_text(encoding="utf-8")
        self.assertIn("街角咖啡", html)
        self.assertIsNone(re.search(r"https?://", html))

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

        head, sse_body = invoke("POST", "/api/chat/stream", {"message": "最近生椰拿铁卖不动了"})
        self.assertIn("text/event-stream", head)
        events = [json.loads(line[6:]) for line in sse_body.splitlines() if line.startswith("data: ")]
        self.assertEqual(events[-1]["type"], "done")
        self.assertEqual(events[-1]["state"]["stage"], "goal")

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
