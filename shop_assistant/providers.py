"""JSON chat over a local Ollama or explicitly selected OpenAI-compatible service."""

import json
import math
import os
from dataclasses import dataclass, field
from http.client import HTTPException
import json
import math
import os
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

ROOT_DIR = Path(__file__).resolve().parent.parent


def load_dotenv(path=None):
    """Load simple KEY=VALUE pairs from .env without overriding existing environment variables."""
    candidates = [Path(path)] if path is not None else [ROOT_DIR / ".env", ROOT_DIR / ".env.local"]
    for env_path in candidates:
        if not env_path.is_file():
            continue
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.startswith("export "):
                line = line[7:].strip()
            key, _, val = line.partition("=")
            key = key.strip()
            val = val.strip()
            if len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
                val = val[1:-1]
            if key:
                os.environ.setdefault(key, val)


class ModelError(Exception):
    """Configuration, transport, or structured response error safe to display."""


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # The payload and API credentials belong only to the configured endpoint.
        return None


def _reject_constant(value):
    raise ValueError("non-finite JSON number")


def _json_object(value):
    try:
        obj = json.loads(value, parse_constant=_reject_constant)
    except (TypeError, ValueError, UnicodeError):
        raise ModelError("模型服务应返回有效的 JSON 对象") from None
    if not isinstance(obj, dict):
        raise ModelError("模型服务返回的 JSON 顶层须为对象")
    return obj


@dataclass
class ChatProvider:
    kind: str
    model: str
    base_url: str
    api_key: str = field(default="", repr=False)
    timeout: float = 120.0

    def __post_init__(self):
        if self.kind not in ("ollama", "openai") or not self.model.strip():
            raise ModelError("请配置有效的 SHOP_PROVIDER 和 SHOP_MODEL")
        try:
            url = urlsplit(self.base_url)
            local = url.hostname in ("127.0.0.1", "::1", "localhost")
            valid = url.scheme in ("https", "http") and url.hostname and not (
                url.username or url.password or url.fragment or url.query)
            if not valid or (url.scheme == "http" and not local):
                raise ValueError
            _ = url.port
            self.timeout = float(self.timeout)
            if not math.isfinite(self.timeout) or self.timeout <= 0:
                raise ValueError
        except (ValueError, TypeError):
            raise ModelError("请检查模型服务地址与 SHOP_TIMEOUT（正数秒）；远程服务须使用 HTTPS") from None
        handlers = [_NoRedirect()]
        if local:
            handlers.append(ProxyHandler({}))
        self._http = build_opener(*handlers)

    @property
    def label(self):
        return f"{self.kind}/{self.model}"

    def _post_json(self, path: str, body: dict) -> dict:
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.kind == "openai" and self.api_key:
            headers["Authorization"] = "Bearer " + self.api_key
        request = Request(
            self.base_url.rstrip("/") + path,
            headers=headers,
            data=json.dumps(body, ensure_ascii=False, allow_nan=False).encode("utf-8"),
            method="POST",
        )
        try:
            with self._http.open(request, timeout=self.timeout) as response:
                return _json_object(response.read())
        except HTTPError as exc:
            exc.close()
            raise ModelError(f"模型服务返回 HTTP {exc.code}，请检查模型名、接口与权限") from None
        except (TimeoutError, URLError, OSError, HTTPException) as exc:
            timed_out = isinstance(getattr(exc, "reason", exc), TimeoutError)
            raise ModelError("模型响应超时" if timed_out else "无法连接模型服务或读取响应") from None

    def complete(self, system: str, payload: dict, schema=None) -> dict:
        try:
            content = json.dumps(payload, ensure_ascii=False, allow_nan=False)
        except (TypeError, ValueError):
            raise ModelError("模型输入须可编码为 JSON") from None
        body = {"model": self.model, "stream": False, "messages": [
            {"role": "system", "content": system + "\n仅输出一个有效的 JSON 对象。"},
            {"role": "user", "content": content},
        ]}
        if self.kind == "ollama":
            path = "/api/chat"
            body.update(format=schema or "json", think=False, options={"temperature": 0})
        else:
            path = "/chat/completions"
            body.update(response_format={"type": "json_object"}, temperature=0)
            if schema:
                body["messages"][0]["content"] += "\n输出约束：" + json.dumps(schema, ensure_ascii=False)

        reply = self._post_json(path, body)
        try:
            if self.kind == "ollama":
                if reply.get("done") is False or reply.get("done_reason") == "length":
                    raise ModelError("模型输出未完成")
                output = reply["message"]["content"]
            else:
                choice = reply["choices"][0]
                if choice.get("finish_reason") in ("length", "content_filter"):
                    raise ModelError("模型输出未完成")
                output = choice["message"]["content"]
        except (KeyError, TypeError, IndexError, AttributeError):
            raise ModelError("模型服务响应缺少助手消息") from None
        return _json_object(output)

    def complete_messages(self, messages: list, tools=None) -> dict:
        """Send multi-turn messages with optional OpenAI-style Function Calling tools."""
        if self.kind == "ollama":
            path = "/api/chat"
            body = {
                "model": self.model,
                "stream": False,
                "think": False,
                "messages": messages,
                "options": {"temperature": 0.2},
            }
            if tools:
                body["tools"] = tools
        else:
            path = "/chat/completions"
            body = {
                "model": self.model,
                "messages": messages,
                "temperature": 0.0,
            }
            if tools:
                body["tools"] = tools
                body["tool_choice"] = "auto"
                body["parallel_tool_calls"] = False

        reply = self._post_json(path, body)
        try:
            if self.kind == "ollama":
                if reply.get("done") is False or reply.get("done_reason") == "length":
                    raise ModelError("模型输出未完成")
                msg = reply["message"]
            else:
                choice = reply["choices"][0]
                if choice.get("finish_reason") in ("length", "content_filter"):
                    raise ModelError("模型输出未完成")
                msg = choice["message"]
            content = msg.get("content") or ""
            raw_calls = msg.get("tool_calls") or []
        except (KeyError, TypeError, IndexError, AttributeError):
            raise ModelError("模型服务响应缺少助手消息") from None

        parsed_calls = []
        for idx, call in enumerate(raw_calls):
            try:
                fn = call["function"]
                name = fn["name"]
                raw_args = fn.get("arguments")
                if isinstance(raw_args, str):
                    args = json.loads(raw_args.strip() or "{}", parse_constant=_reject_constant)
                elif isinstance(raw_args, dict):
                    args = raw_args
                elif raw_args is None:
                    args = {}
                else:
                    raise ValueError("invalid arguments type")
                if not isinstance(args, dict):
                    raise ValueError("arguments must be JSON object")
                parsed_calls.append({
                    "id": call.get("id") or f"call_{idx}",
                    "name": name,
                    "arguments": args,
                })
            except (KeyError, TypeError, ValueError):
                raise ModelError("模型返回的工具调用参数格式无效") from None

        return {
            "content": content,
            "tool_calls": parsed_calls,
            "raw_message": msg,
        }


def from_env():
    """Read configuration without connecting or loading/downloading weights."""
    kind = os.getenv("SHOP_PROVIDER", "ollama").lower().strip()
    timeout = os.getenv("SHOP_TIMEOUT", "120")
    if kind == "ollama":
        model = os.getenv("SHOP_MODEL") or os.getenv("OLLAMA_MODEL") or "qwen2.5:3b"
        base = os.getenv("SHOP_BASE_URL") or os.getenv("OLLAMA_HOST") or "http://127.0.0.1:11434"
        if "://" not in base:
            base = "http://" + base
        return ChatProvider(kind, model, base, timeout=timeout)
    if kind == "openai":
        model = os.getenv("SHOP_MODEL") or os.getenv("OPENAI_MODEL") or ""
        base = os.getenv("SHOP_BASE_URL") or os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1"
        key = os.getenv("SHOP_API_KEY") or os.getenv("OPENAI_API_KEY") or ""
        return ChatProvider(kind, model, base, key, timeout)
    raise ModelError("SHOP_PROVIDER 可选 ollama 或 openai")


def agent_provider_from_env():
    """Load .env and prefer DeepSeek / OpenAI-compatible API when configured, else Ollama."""
    load_dotenv()
    timeout = os.getenv("SHOP_TIMEOUT", "120")
    explicit = os.getenv("SHOP_PROVIDER", "").lower().strip()
    if explicit == "deepseek":
        model = os.getenv("SHOP_MODEL") or "deepseek-chat"
        base = os.getenv("SHOP_BASE_URL") or "https://api.deepseek.com/v1"
        key = os.getenv("SHOP_API_KEY") or os.getenv("DEEPSEEK_API_KEY") or ""
        return ChatProvider("openai", model, base, key, timeout=timeout)
    if explicit in ("ollama", "openai"):
        return from_env()
    deepseek_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if deepseek_key:
        model = os.getenv("SHOP_MODEL") or "deepseek-chat"
        base = os.getenv("SHOP_BASE_URL") or "https://api.deepseek.com/v1"
        return ChatProvider("openai", model, base, deepseek_key, timeout=timeout)
    api_key = os.getenv("SHOP_API_KEY") or os.getenv("OPENAI_API_KEY") or ""
    if api_key.strip():
        model = os.getenv("SHOP_MODEL") or os.getenv("OPENAI_MODEL") or "deepseek-chat"
        base = os.getenv("SHOP_BASE_URL") or os.getenv("OPENAI_BASE_URL") or "https://api.deepseek.com/v1"
        return ChatProvider("openai", model, base, api_key.strip(), timeout=timeout)
    return from_env()
