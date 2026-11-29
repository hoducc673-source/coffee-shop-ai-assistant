import io
import json
import os
import unittest
from unittest.mock import patch
from urllib.error import HTTPError, URLError

from shop_assistant.providers import ChatProvider, ModelError, from_env


def wire_reply(obj):
    return io.BytesIO(json.dumps(obj, ensure_ascii=False).encode("utf-8"))


class ProvidersTest(unittest.TestCase):
    def test_default_local_transport(self):
        with patch.dict(os.environ, {}, clear=True):
            provider = from_env()
        self.assertEqual(provider.label, "ollama/qwen2.5:3b")
        reply = {"message": {"content": '{"tool":"sales_breakdown"}'}, "done": True}
        payload = {"question": "这周少卖了吗？"}
        with patch.object(provider._http, "open", return_value=wire_reply(reply)) as send:
            result = provider.complete("帮我查数据", payload)
        self.assertEqual(result, {"tool": "sales_breakdown"})
        request, = send.call_args.args
        self.assertEqual(request.full_url, "http://127.0.0.1:11434/api/chat")
        self.assertEqual(request.method, "POST")
        body = json.loads(request.data)
        self.assertEqual(body["format"], "json")
        self.assertFalse(body["stream"])
        self.assertEqual(body["model"], "qwen2.5:3b")
        self.assertIn("JSON", body["messages"][0]["content"])
        self.assertEqual(json.loads(body["messages"][1]["content"]), payload)
        self.assertIsNone(request.get_header("Authorization"))

    def test_compatible_endpoint(self):
        env = {"SHOP_PROVIDER": "openai", "SHOP_MODEL": "local-test",
               "SHOP_BASE_URL": "http://localhost:8080/v1/", "SHOP_API_KEY": "private-test",
               "SHOP_TIMEOUT": "3.5"}
        with patch.dict(os.environ, env, clear=True):
            provider = from_env()
        wire = {"choices": [{"finish_reason": "stop", "message": {"content": '{"ok":true}'}}]}
        with patch.object(provider._http, "open", return_value=wire_reply(wire)) as send:
            self.assertEqual(provider.complete("", {}), {"ok": True})
        request, = send.call_args.args
        self.assertEqual(request.full_url, "http://localhost:8080/v1/chat/completions")
        self.assertEqual(request.get_header("Authorization"), "Bearer private-test")
        self.assertEqual(json.loads(request.data)["response_format"], {"type": "json_object"})
        self.assertEqual(send.call_args.kwargs["timeout"], 3.5)
        self.assertNotIn("private-test", repr(provider))

    def test_invalid_output_is_not_repaired_or_substituted(self):
        provider = ChatProvider("ollama", "sample", "http://localhost")
        invalid = ["不是 JSON", '[]', 'null', '{"x": Infinity}', '```json\n{}\n```']
        for content in invalid:
            with self.subTest(content=content):
                with patch.object(provider._http, "open", return_value=wire_reply({"message": {"content": content}})):
                    with self.assertRaises(ModelError):
                        provider.complete("test", {})
        for reply in [{"error": "oops"}, {"done_reason": "length", "message": {"content": "{}"}}]:
            with patch.object(provider._http, "open", return_value=wire_reply(reply)):
                with self.assertRaises(ModelError):
                    provider.complete("test", {})

    def test_error_and_timeout_do_not_expose_request_or_server_body(self):
        provider = ChatProvider("openai", "sample", "https://example.invalid", "private-test")
        errors = [TimeoutError(), URLError(TimeoutError()), URLError("private-test"),
                  HTTPError("https://example.invalid", 401, "error", {}, wire_reply("private-test"))]
        for exc, expected in zip(errors, ["超时", "超时", "连接", "401"]):
            with patch.object(provider._http, "open", side_effect=exc):
                with self.assertRaisesRegex(ModelError, expected) as error:
                    provider.complete("test", {})
                self.assertNotIn("private-test", str(error.exception))

    def test_configuration_errors_are_actionable(self):
        for env in [{"SHOP_PROVIDER": "wrong"}, {"SHOP_PROVIDER": "openai"},
                    {"SHOP_TIMEOUT": "nan"}, {"SHOP_TIMEOUT": "0"},
                    {"SHOP_BASE_URL": "http://example.invalid"},
                    {"SHOP_BASE_URL": "https://example.invalid/v1?token=private"}]:
            with patch.dict(os.environ, env, clear=True), self.assertRaises(ModelError):
                from_env()


if __name__ == "__main__":
    unittest.main()
