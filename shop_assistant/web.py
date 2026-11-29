"""Zero-dependency HTTP/SSE backend and controller for the Phase 3 web demo."""

import argparse
from copy import deepcopy
from functools import partial
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import queue
import threading
from urllib.error import URLError
from urllib.parse import parse_qs, urlsplit
from urllib.request import ProxyHandler, Request, build_opener

from .data import (
    AFTERNOON, PERIOD_A, PERIOD_B, PRODUCT, STORE,
    build_dataset, diff_snapshots, edit_bucket, remove_coverage,
)
from .dialogue import Dialogue
from .providers import ModelError, from_env


ROOT_DIR = Path(__file__).resolve().parent.parent
STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"
RETEST_PATH = ROOT_DIR / "验收" / "第二阶段复测.json"
INITIAL_TEST_PATH = ROOT_DIR / "验收" / "第二阶段初测.json"

CASE_LABELS = {
    "main": "主线演示（A → B → 1元券追问）",
    "T1": "T1 诉求模糊（先全店定位再问目标）",
    "T2": "T2 数据不足（可售日志缺失）",
    "T3": "T3 工具失败（超时后同轮重试）",
    "T4": "T4 店主先入为主（坚持打八折）",
    "T5": "T5 混合原因（售罄 + 转化双下降）",
}


def _summarize_diff(raw_diff):
    buckets = raw_diff.get("buckets", [])
    avail_changes = sum(
        1 for b in buckets
        if (b.get("before") or {}).get("availability") != (b.get("after") or {}).get("availability")
        and ("availability" in (b.get("before") or {}) or "availability" in (b.get("after") or {}))
    )
    sales_only = len(buckets) - avail_changes
    return {
        "total_buckets": len(buckets),
        "availability_changes": avail_changes,
        "sales_only_changes": sales_only,
        "buckets": buckets,
        "promotions": raw_diff.get("promotions", {"removed": [], "added": []}),
    }


def _extract_derived(records, turns, stage="start", last_action=None):
    product_bd = None
    channel_bd = None
    funnel = None
    assessment = None
    coupon_map = {}
    coupon_order = []
    failed_tool = None

    for rec in records:
        name = rec.get("name")
        status = rec.get("status")
        if name == "sales_breakdown" and status in ("success", "partial") and rec.get("result"):
            if rec["params"].get("product") is None:
                product_bd = rec["result"]
            else:
                channel_bd = rec["result"]
        elif name == "funnel_and_supply":
            if status in ("success", "partial") and rec.get("result"):
                funnel = rec["result"]
                failed_tool = None
            elif status in ("timeout", "error", "failed"):
                failed_tool = {
                    "name": name,
                    "status": status,
                    "error": rec.get("error"),
                }
        elif name == "assess_funnel" and status in ("success", "partial"):
            assessment = rec.get("result")
        elif name == "coupon_breakeven" and status in ("success", "partial") and rec.get("result"):
            face = rec["params"].get("coupon_value")
            if face not in coupon_map:
                coupon_order.append(face)
            coupon_map[face] = {
                "params": rec["params"],
                "result": rec["result"],
                "status": status,
            }

    latest_card = None
    latest_reply = turns[-1]["assistant"] if turns else None
    for turn in reversed(turns):
        assistant = turn.get("assistant") or {}
        if assistant.get("kind") == "card" and assistant.get("card"):
            latest_card = assistant["card"]
            break

    if stage == "start":
        quick = [
            "最近生椰拿铁卖不动了，下周要不要发券？",
            "最近生意不行，怎么办？",
        ]
    elif stage == "goal":
        quick = [
            "下午这段时间多赚钱优先。",
            "先尽量多卖几杯。",
        ]
    elif stage == "cost":
        quick = [
            "扣券前每杯到手实收18元，原料和包材每杯8元，券由我们商家全额承担。",
        ]
    elif stage == "quote":
        quick = [
            "那我只发1元呢？",
            "那我发3元呢？",
        ]
    elif stage == "retry":
        quick = ["请用刚才的范围重新查询。"]
    elif stage == "followup" and last_action in ("supply", "mixed"):
        quick = ["肯定是太贵了，直接打八折吧？"]
    else:
        quick = []

    return {
        "latest_reply": latest_reply,
        "latest_card": latest_card,
        "latest_breakdown": {
            "product": (product_bd or {}).get("groups", []),
            "channel_timeslot": (channel_bd or {}).get("groups", []),
        },
        "latest_funnel": funnel,
        "latest_assessment": assessment,
        "failed_tool": failed_tool,
        "coupon_comparisons": [coupon_map[f] for f in coupon_order],
        "quick_replies": quick,
    }


def _run_summary(dialogue, scenario):
    derived = _extract_derived(dialogue.run.records, dialogue.turns, dialogue.stage, dialogue.last_action)
    funnel = derived["latest_funnel"] or {}
    current = funnel.get("current") or {}
    card = derived["latest_card"] or {}
    return {
        "scenario": scenario,
        "run_id": dialogue.run.run_id,
        "title": card.get("title"),
        "action": card.get("action"),
        "cups_sold": current.get("cups_sold"),
        "total_visits": current.get("total_visits"),
        "available_minutes": current.get("available_minutes"),
        "conv_per_100_avail_visits": current.get("conv_per_100_avail_visits"),
        "sold_out_windows": current.get("sold_out_windows"),
    }


def _focus_buckets(dataset):
    baseline = []
    current = []
    for row in dataset.buckets:
        if (row.store, row.product, row.channel) != (STORE, PRODUCT, "外卖"):
            continue
        if not (AFTERNOON[0] <= row.start < AFTERNOON[1]):
            continue
        item = {
            "date": row.date,
            "start": row.start,
            "cups": row.cups,
            "visits": row.visits,
            "availability": row.availability,
        }
        if PERIOD_A[0] <= row.date <= PERIOD_A[1]:
            baseline.append(item)
        elif PERIOD_B[0] <= row.date <= PERIOD_B[1]:
            current.append(item)
    return baseline, current


class _Session:
    def __init__(self, provider, scenario="A", timeout_once=False):
        self.scenario = scenario
        self.timeout_once = bool(timeout_once)
        self.dataset = build_dataset(scenario)
        self.working_dataset = self.dataset
        self.working_label = scenario
        faults = {"funnel_and_supply": "timeout"} if self.timeout_once else None
        self.dialogue = Dialogue(provider, scenario, faults=faults, dataset=self.dataset)
        self.previous_run = None
        self.diff_summary = None
        self.lock = threading.Lock()


class DemoController:
    """In-process controller powering both the HTTP server and integration tests."""

    def __init__(self, provider_factory=from_env, replay_path=RETEST_PATH):
        self._provider_factory = provider_factory
        self._replay_path = Path(replay_path)
        self._sessions = {}
        self._sessions_lock = threading.Lock()
        self._replay_cache = None

    def _get_session(self, session_id="default"):
        with self._sessions_lock:
            session = self._sessions.get(session_id)
            if session is None:
                provider = self._provider_factory()
                session = _Session(provider, "A", False)
                self._sessions[session_id] = session
            return session

    def reset_session(self, session_id="default", *, scenario="A", timeout_once=False):
        if scenario not in ("A", "B", "C", "T2"):
            raise ValueError("情境仅支持 A、B、C 或 T2")
        provider = self._provider_factory()
        new_session = _Session(provider, scenario, timeout_once)
        with self._sessions_lock:
            self._sessions[session_id] = new_session
        return self.get_state(session_id)

    def _state_payload(self, session):
        d = session.dialogue
        derived = _extract_derived(d.run.records, d.turns, d.stage, d.last_action)
        return {
            "mode": "live",
            "source_label": f"现场实时运行 · {d.provider.label}",
            "store": STORE,
            "product": PRODUCT,
            "period_a": list(PERIOD_A),
            "period_b": list(PERIOD_B),
            "afternoon": list(AFTERNOON),
            "scenario": session.scenario,
            "working_label": session.working_label,
            "has_working_edits": session.working_dataset != session.dataset,
            "timeout_once": session.timeout_once,
            "run_id": d.run.run_id,
            "provider_label": d.provider.label,
            "stage": d.stage,
            "goal": d.goal,
            "question": d.question,
            "product_selected": d.product,
            "last_action": d.last_action,
            "owner_inputs": dict(d.cost),
            "turns": deepcopy(d.turns),
            "records": deepcopy(d.run.records),
            "model_calls": deepcopy(d.inferences),
            "previous_run": deepcopy(session.previous_run),
            "diff_summary": deepcopy(session.diff_summary),
            **derived,
        }

    def get_state(self, session_id="default"):
        session = self._get_session(session_id)
        with session.lock:
            return self._state_payload(session)

    def stream_chat(self, session_id="default", message=""):
        session = self._get_session(session_id)
        event_queue = queue.Queue()

        def worker():
            with session.lock:
                prev_cb = session.dialogue._on_event
                session.dialogue._on_event = event_queue.put
                session.dialogue.run._on_event = event_queue.put
                try:
                    reply = session.dialogue.send(message)
                    state = self._state_payload(session)
                    event_queue.put({"type": "done", "reply": deepcopy(reply), "state": state})
                except (ModelError, ValueError) as exc:
                    state = self._state_payload(session)
                    event_queue.put({"type": "error", "message": str(exc), "state": state})
                except Exception as exc:
                    state = self._state_payload(session)
                    event_queue.put({"type": "error", "message": f"运行异常：{exc}", "state": state})
                finally:
                    session.dialogue._on_event = prev_cb
                    session.dialogue.run._on_event = prev_cb
                    event_queue.put(None)

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        while True:
            item = event_queue.get()
            if item is None:
                break
            yield item

    def stream_reanalyse(self, session_id="default", *, scenario=None, use_working_dataset=False, timeout_once=False):
        session = self._get_session(session_id)
        event_queue = queue.Queue()

        def worker():
            with session.lock:
                prev_dialogue = session.dialogue
                if not prev_dialogue.question:
                    event_queue.put({
                        "type": "error",
                        "message": "请先在左侧提出一个经营问题，再使用同一问题重新分析。",
                        "state": self._state_payload(session),
                    })
                    event_queue.put(None)
                    return

                if use_working_dataset:
                    target_ds = session.working_dataset
                    target_label = session.working_label
                elif scenario in ("A", "B", "C", "T2"):
                    target_ds = build_dataset(scenario)
                    target_label = scenario
                else:
                    target_ds = session.working_dataset
                    target_label = session.working_label

                prev_summary = _run_summary(prev_dialogue, session.scenario)
                prev_ds = session.dataset
                prev_cb = prev_dialogue._on_event
                prev_dialogue._on_event = event_queue.put
                faults = {"funnel_and_supply": "timeout"} if timeout_once else None
                try:
                    new_dialogue, reply = prev_dialogue.reanalyse(
                        target_label, dataset=target_ds, faults=faults
                    )
                    new_dialogue._on_event = None
                    new_dialogue.run._on_event = None
                    session.previous_run = prev_summary
                    session.diff_summary = _summarize_diff(diff_snapshots(prev_ds, target_ds))
                    session.dialogue = new_dialogue
                    session.dataset = target_ds
                    session.working_dataset = target_ds
                    session.scenario = target_label
                    session.working_label = target_label
                    session.timeout_once = bool(timeout_once)
                    state = self._state_payload(session)
                    event_queue.put({"type": "done", "reply": deepcopy(reply), "state": state})
                except (ModelError, ValueError) as exc:
                    state = self._state_payload(session)
                    event_queue.put({"type": "error", "message": str(exc), "state": state})
                except Exception as exc:
                    state = self._state_payload(session)
                    event_queue.put({"type": "error", "message": f"重新分析失败：{exc}", "state": state})
                finally:
                    prev_dialogue._on_event = prev_cb
                    event_queue.put(None)

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        while True:
            item = event_queue.get()
            if item is None:
                break
            yield item

    def get_buckets(self, session_id="default", compare_scenario=None):
        session = self._get_session(session_id)
        with session.lock:
            baseline, current = _focus_buckets(session.working_dataset)
            working_diff = _summarize_diff(diff_snapshots(session.dataset, session.working_dataset))
            compare_diff = None
            if compare_scenario in ("A", "B", "C", "T2"):
                compare_diff = _summarize_diff(diff_snapshots(session.dataset, build_dataset(compare_scenario)))
            return {
                "scenario": session.scenario,
                "working_label": session.working_label,
                "has_working_edits": session.working_dataset != session.dataset,
                "baseline_buckets": baseline,
                "current_buckets": current,
                "working_diff": working_diff,
                "compare_scenario": compare_scenario,
                "compare_diff": compare_diff,
            }

    def stage_scenario(self, session_id="default", scenario="B"):
        if scenario not in ("A", "B", "C", "T2"):
            raise ValueError("情境仅支持 A、B、C 或 T2")
        session = self._get_session(session_id)
        with session.lock:
            session.working_dataset = build_dataset(scenario)
            session.working_label = scenario
        return self.get_buckets(session_id, compare_scenario=scenario)

    def edit_current_bucket(self, session_id="default", *, date, start, cups=None, visits=None, availability=None):
        session = self._get_session(session_id)
        with session.lock:
            updated = edit_bucket(
                session.working_dataset, date=date, start=start,
                cups=cups, visits=visits, availability=availability,
            )
            session.working_dataset = updated
            session.working_label = "自定义记录"
        return self.get_buckets(session_id)

    def mask_day_coverage(self, session_id="default", *, date=PERIOD_B[0]):
        session = self._get_session(session_id)
        with session.lock:
            updated = remove_coverage(session.working_dataset, period=(date, date), time_window=AFTERNOON)
            session.working_dataset = updated
            session.working_label = "自定义记录"
        return self.get_buckets(session_id)

    def check_health(self):
        try:
            provider = self._provider_factory()
        except ModelError as exc:
            return {"live_available": False, "provider": "未配置", "hint": str(exc)}
        url = urlsplit(provider.base_url)
        local = url.hostname in ("127.0.0.1", "::1", "localhost")
        opener = build_opener(ProxyHandler({})) if local else build_opener()
        probe_path = "/api/tags" if provider.kind == "ollama" else "/models"
        req = Request(provider.base_url.rstrip("/") + probe_path, method="GET")
        if provider.kind == "openai" and provider.api_key:
            req.add_header("Authorization", "Bearer " + provider.api_key)
        try:
            with opener.open(req, timeout=1.5) as resp:
                ok = 200 <= resp.status < 400
                return {
                    "live_available": ok,
                    "provider": provider.label,
                    "hint": "本地或远程模型服务在线，可直接实时对话。" if ok else "模型服务响应异常，可先用历史运行回放。",
                }
        except (URLError, OSError, TimeoutError) as exc:
            return {
                "live_available": False,
                "provider": provider.label,
                "hint": f"模型服务暂未响应（{exc}），可点击顶部「回放模式」查看第二阶段真实模型运行实录。",
            }

    def _load_replay(self):
        if self._replay_cache is None:
            if not self._replay_path.exists():
                raise FileNotFoundError(f"未找到回放文件：{self._replay_path}")
            self._replay_cache = json.loads(self._replay_path.read_text(encoding="utf-8"))
        return self._replay_cache

    def list_replay_cases(self):
        report = self._load_replay()
        items = []
        for entry in report.get("cases", []):
            name = entry["case"]
            items.append({
                "case": name,
                "repeat": entry.get("repeat", 1),
                "label": CASE_LABELS.get(name, name),
                "expected": entry.get("expected", ""),
                "passed": bool(entry.get("passed")),
                "model": entry.get("model", ""),
                "turn_count": len(entry.get("actual", [])),
                "model_attempt_count": entry.get("model_attempt_count", 0),
                "fallback_count": entry.get("fallback_count", 0),
            })
        return {
            "source_file": str(self._replay_path.relative_to(ROOT_DIR)) if self._replay_path.is_relative_to(ROOT_DIR) else str(self._replay_path),
            "started_at": report.get("started_at"),
            "passed_runs": report.get("passed_runs"),
            "planned_runs": report.get("planned_runs"),
            "cases": items,
        }

    def get_replay_case(self, case_name="main", repeat=1):
        report = self._load_replay()
        match = next(
            (c for c in report.get("cases", []) if c["case"] == case_name and c.get("repeat", 1) == repeat),
            None,
        )
        if match is None:
            raise KeyError(f"未找到回放用例 {case_name} #{repeat}")

        transcript_by_run = {t["run_id"]: t for t in match.get("transcripts", [])}
        a_to_b_diff = _summarize_diff(diff_snapshots(build_dataset("A"), build_dataset("B")))

        steps = []
        turns_by_run = {}
        last_summary_by_run = {}
        previous_for_run = {}
        prev_run_id = None
        for idx, event in enumerate(match.get("actual", [])):
            run_id = event["run_id"]
            t = transcript_by_run.get(run_id, {})
            records = deepcopy(t.get("tool_records", [])[:event.get("record_count", 0)])
            if prev_run_id is not None and run_id != prev_run_id:
                previous_for_run[run_id] = deepcopy(last_summary_by_run.get(prev_run_id))
            prev_run_id = run_id

            run_turns = turns_by_run.setdefault(run_id, [])
            turn_obj = {"user": event["input"], "assistant": deepcopy(event["reply"])}
            if event.get("operation") == "reanalyse":
                turn_obj["reanalysis"] = True
            run_turns.append(turn_obj)

            derived = _extract_derived(records, run_turns)
            prev_summary = previous_for_run.get(run_id)
            diff_summary = a_to_b_diff if (case_name == "main" and prev_summary is not None) else None

            funnel = derived["latest_funnel"] or {}
            cur_f = funnel.get("current") or {}
            card = derived["latest_card"] or {}
            last_summary_by_run[run_id] = {
                "scenario": event.get("scenario", t.get("scenario", "A")),
                "run_id": run_id,
                "title": card.get("title"),
                "action": card.get("action"),
                "cups_sold": cur_f.get("cups_sold"),
                "total_visits": cur_f.get("total_visits"),
                "available_minutes": cur_f.get("available_minutes"),
                "conv_per_100_avail_visits": cur_f.get("conv_per_100_avail_visits"),
            }

            steps.append({
                "step_index": idx,
                "input": event["input"],
                "operation": event.get("operation", "send"),
                "evidence_errors": event.get("evidence_errors", []),
                "state": {
                    "mode": "replay",
                    "source_label": f"历史运行回放 · 来源：验收/第二阶段复测.json（{match.get('model', '')}，非现场调用）",
                    "store": STORE,
                    "product": PRODUCT,
                    "period_a": list(PERIOD_A),
                    "period_b": list(PERIOD_B),
                    "afternoon": list(AFTERNOON),
                    "scenario": event.get("scenario", t.get("scenario", "A")),
                    "working_label": event.get("scenario", t.get("scenario", "A")),
                    "has_working_edits": False,
                    "timeout_once": case_name == "T3",
                    "run_id": run_id,
                    "provider_label": match.get("model", ""),
                    "stage": "replay",
                    "goal": t.get("goal"),
                    "question": run_turns[0]["user"] if run_turns else "",
                    "turns": deepcopy(run_turns),
                    "records": records,
                    "model_calls": deepcopy(t.get("model_calls", [])),
                    "previous_run": deepcopy(prev_summary),
                    "diff_summary": deepcopy(diff_summary),
                    **derived,
                },
            })

        return {
            "source_file": "验收/第二阶段复测.json",
            "case": case_name,
            "repeat": repeat,
            "label": CASE_LABELS.get(case_name, case_name),
            "expected": match.get("expected", ""),
            "passed": bool(match.get("passed")),
            "model": match.get("model", ""),
            "steps": steps,
        }


def make_handler(controller):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format, *args):
            return

        def _send_bytes(self, status, content_type, data):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _send_json(self, status, payload):
            data = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self._send_bytes(status, "application/json; charset=utf-8", data)

        def _read_json(self):
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                obj = json.loads(raw.decode("utf-8"))
                return obj if isinstance(obj, dict) else {}
            except (ValueError, UnicodeDecodeError):
                raise ValueError("请求体须为有效 JSON 对象") from None

        def _send_sse(self, events):
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            for item in events:
                line = f"data: {json.dumps(item, ensure_ascii=False, allow_nan=False)}\n\n".encode("utf-8")
                self.wfile.write(line)
                self.wfile.flush()

        def do_GET(self):
            parsed = urlsplit(self.path)
            qs = parse_qs(parsed.query)
            sid = qs.get("session_id", ["default"])[0]
            try:
                if parsed.path in ("/", "/index.html"):
                    html = STATIC_INDEX.read_bytes()
                    self._send_bytes(HTTPStatus.OK, "text/html; charset=utf-8", html)
                elif parsed.path == "/api/health":
                    self._send_json(HTTPStatus.OK, controller.check_health())
                elif parsed.path == "/api/state":
                    self._send_json(HTTPStatus.OK, controller.get_state(sid))
                elif parsed.path == "/api/data/buckets":
                    compare = qs.get("compare", [None])[0]
                    self._send_json(HTTPStatus.OK, controller.get_buckets(sid, compare_scenario=compare))
                elif parsed.path == "/api/replay/cases":
                    self._send_json(HTTPStatus.OK, controller.list_replay_cases())
                elif parsed.path == "/api/replay/case":
                    case = qs.get("case", ["main"])[0]
                    repeat = int(qs.get("repeat", ["1"])[0])
                    self._send_json(HTTPStatus.OK, controller.get_replay_case(case, repeat))
                else:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "未找到接口"})
            except (KeyError, ValueError, FileNotFoundError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

        def do_POST(self):
            parsed = urlsplit(self.path)
            try:
                body = self._read_json()
                sid = body.get("session_id") or "default"
                if parsed.path == "/api/session/reset":
                    state = controller.reset_session(
                        sid,
                        scenario=body.get("scenario", "A"),
                        timeout_once=bool(body.get("timeout_once", False)),
                    )
                    self._send_json(HTTPStatus.OK, state)
                elif parsed.path == "/api/chat/stream":
                    self._send_sse(controller.stream_chat(sid, str(body.get("message", ""))))
                elif parsed.path == "/api/reanalyse/stream":
                    self._send_sse(controller.stream_reanalyse(
                        sid,
                        scenario=body.get("scenario"),
                        use_working_dataset=bool(body.get("use_working_dataset", False)),
                        timeout_once=bool(body.get("timeout_once", False)),
                    ))
                elif parsed.path == "/api/data/stage":
                    res = controller.stage_scenario(sid, scenario=body.get("scenario", "B"))
                    self._send_json(HTTPStatus.OK, res)
                elif parsed.path == "/api/data/edit":
                    if body.get("mask_date"):
                        res = controller.mask_day_coverage(sid, date=body["mask_date"])
                    else:
                        res = controller.edit_current_bucket(
                            sid,
                            date=body["date"],
                            start=body["start"],
                            cups=body.get("cups"),
                            visits=body.get("visits"),
                            availability=body.get("availability"),
                        )
                    self._send_json(HTTPStatus.OK, res)
                else:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "未找到接口"})
            except (KeyError, ValueError, TypeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

    return Handler


def create_server(host="127.0.0.1", port=8765, controller=None):
    ctrl = controller or DemoController()
    return ThreadingHTTPServer((host, port), make_handler(ctrl))


def main(argv=None):
    parser = argparse.ArgumentParser(description="启动小店 AI 经营助手单页演示服务")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址（默认 127.0.0.1）")
    parser.add_argument("--port", type=int, default=8765, help="监听端口（默认 8765）")
    parser.add_argument("--scenario", choices=["A", "B", "C", "T2"], default="A", help="初始样本（默认 A）")
    parser.add_argument("--timeout-once", action="store_true", help="首次漏斗查询注入一次超时")
    args = parser.parse_args(argv)

    controller = DemoController()
    controller.reset_session("default", scenario=args.scenario, timeout_once=args.timeout_once)
    server = create_server(args.host, args.port, controller=controller)
    health = controller.check_health()
    print(f"街角咖啡 AI 经营助手已启动：http://{args.host}:{args.port}")
    print(f"模型配置：{health['provider']}（{health['hint']}）")
    print("按 Ctrl+C 停止服务。")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n服务已停止。")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
