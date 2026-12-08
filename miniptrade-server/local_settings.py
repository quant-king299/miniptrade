"""Local MiniPTrade configuration. Secret values stay on the backend."""
import io
import json
import os
import tempfile
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

import pandas as pd

ROOT = Path(os.environ.get("MINIPTRADE_HOME", "~/.miniptrade")).expanduser()
FILE = ROOT / "settings.json"
IWA_DB = ROOT / "iwa.duckdb"
IWA_URL = "http://183.129.200.74:3338/query"


def read_settings():
    if FILE.exists():
        return json.loads(FILE.read_text(encoding="utf-8"))
    return {}


def save_settings(values):
    ROOT.mkdir(parents=True, exist_ok=True)
    temp = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=ROOT, delete=False)
    try:
        with temp:
            json.dump(values, temp, ensure_ascii=False)
        os.replace(temp.name, FILE)
    finally:
        Path(temp.name).unlink(missing_ok=True)


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def request(url, key="", payload=None, timeout=15, extra_headers=None, error_messages=None):
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    headers.update(extra_headers or {})
    body = json.dumps(payload).encode() if payload is not None else None
    try:
        with build_opener(NoRedirect()).open(Request(url, body, headers), timeout=timeout) as response:
            return response.read()
    except HTTPError as exc:
        code = ""
        try:
            value = json.loads(exc.read(8192)).get("error", {}).get("code", "")
            if str(value).isascii() and str(value).isdigit():
                code = str(value)[:12]
        except (AttributeError, OSError, TypeError, ValueError):
            pass
        message = {
            401: "服务拒绝认证，请检查 API Key 和服务地址",
            403: "服务拒绝访问，请检查模型权限或套餐",
            429: "服务拒绝本次请求，请检查调用频率、并发和套餐额度",
        } | (error_messages or {})
        message = message.get(exc.code, "服务拒绝请求")
        if urlsplit(url).hostname == "open.bigmodel.cn" and exc.code == 429:
            message = {
                "1113": "智谱余额不足或资源包已用完，请检查普通 API 额度或改用已订阅的 Coding Plan",
                "1302": "智谱触发并发限制，请稍后再试",
            }.get(code, message + "，并确认普通 API 与 Coding Plan 入口选对")
        suffix = f"，厂商码 {code}" if code else ""
        raise ValueError(f"{message}（HTTP {exc.code}{suffix}）") from None
    except (URLError, TimeoutError):
        raise ValueError("连接失败或超时，请检查服务地址和网络") from None


def model_config(values):
    base = values.get("model_url", "").strip().rstrip("/").removesuffix("/chat/completions")
    url = urlsplit(base)
    if not url.hostname or url.username or url.password or url.query or url.fragment:
        raise ValueError("请输入有效的模型 API Base URL")
    if url.scheme != "https" and not (
        url.scheme == "http" and url.hostname in {"localhost", "127.0.0.1", "::1"}
    ):
        raise ValueError("模型地址请使用 HTTPS，本机服务可用 HTTP")
    key = values.get("model_key") or os.getenv("MINIPTRADE_LLM_API_KEY", "")
    model = values.get("model_name", "").strip()
    if (not key and url.hostname not in {"localhost", "127.0.0.1", "::1"}) or not model:
        raise ValueError("请填写模型名称和 API Key")
    return {"baseURL": base, "apiKey": key, "model": model}


def verify_model(values):
    config = model_config(values)
    if is_kimi_coding(config["baseURL"]):
        kimi_coding_chat(config["baseURL"], config["apiKey"], config["model"],
                         [{"role": "user", "content": "Reply OK"}], 32)
        return
    result = json.loads(request(config["baseURL"] + "/chat/completions", config["apiKey"], {
        "model": config["model"], "messages": [{"role": "user", "content": "Reply OK"}],
        "max_tokens": 8,
    }))
    if not isinstance(result, dict) or not result.get("choices"):
        raise ValueError("服务未返回有效的聊天结果")


def is_kimi_coding(base):
    return base in {"https://api.kimi.com/coding", "https://api.kimi.com/coding/v1"}


def kimi_coding_chat(base, key, model, messages, max_tokens=4096):
    system = "\n".join(m["content"] for m in messages if m["role"] == "system")
    payload = {"model": model, "max_tokens": max_tokens,
               "messages": [m for m in messages if m["role"] != "system"]}
    if system:
        payload["system"] = system
    result = json.loads(request(base.removesuffix("/v1") + "/v1/messages",
                                payload=payload, timeout=20 if max_tokens <= 32 else 120,
                                extra_headers={"x-api-key": key, "anthropic-version": "2023-06-01"}))
    if not isinstance(result, dict) or not isinstance(result.get("content"), list):
        raise ValueError("Kimi 未返回有效的 Messages 响应")
    if result.get("stop_reason") == "max_tokens" and max_tokens > 32:
        raise ValueError("模型输出达到长度上限")
    return "".join(block.get("text", "") for block in result["content"] if block.get("type") == "text")


def iwa_endpoint(value=""):
    endpoint = value.strip() or IWA_URL
    parsed = urlsplit(endpoint)
    if (parsed.scheme not in {"http", "https"} or not parsed.hostname
            or parsed.username or parsed.password or parsed.query or parsed.fragment
            or parsed.path.rstrip("/") != "/query"):
        raise ValueError("请输入完整的伊瓦数据接口地址，以 /query 结尾")
    return endpoint


def configured_iwa_endpoint():
    endpoint = read_settings().get("iwa_endpoint") or os.getenv("MINIPTRADE_IWA_ENDPOINT", "")
    if endpoint.strip().rstrip("/") == "https://data.myiwa.com/query":
        return IWA_URL
    return iwa_endpoint(endpoint)


def read_iwa_login_token(path=None):
    path = path or Path.home() / ".iwaos" / "storage" / "db-connections.json"
    try:
        connections = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return ""
    if not isinstance(connections, list):
        return ""
    for entry in connections:
        if isinstance(entry, dict) and entry.get("id") == "iwaos-cloud-default":
            token = entry.get("yuhuToken")
            return token.strip() if isinstance(token, str) else ""
    return ""


def resolve_iwa_key(values, endpoint):
    # Automatically loaded login tokens are only sent to the built-in endpoint.
    if endpoint.rstrip("/") == IWA_URL.rstrip("/"):
        token = read_iwa_login_token()
        if token:
            return token
    return values.get("iwa_key") or os.getenv("MINIPTRADE_IWA_KEY") or ""


def iwa_query(sql, key, endpoint=None):
    if not key:
        raise ValueError("请先配置伊瓦数据 Key")
    if endpoint is None:
        endpoint = configured_iwa_endpoint()
    endpoint = iwa_endpoint(endpoint)
    raw = request(endpoint, payload={"token": key, "sql": sql}, timeout=65,
                  error_messages={
                      401: "伊瓦拒绝认证，请在设置中检查伊瓦数据 Key 和接口地址",
                      403: "伊瓦拒绝访问，请检查当前 Key 的行情数据权限",
                  })
    try:
        result = pd.read_parquet(io.BytesIO(raw))
    except Exception:
        raise ValueError("伊瓦未返回有效行情，请检查 Key 和数据权限") from None
    if len(result) >= 1_000_000:
        raise ValueError("查询达到伊瓦行数上限，请缩小日期范围")
    return result
