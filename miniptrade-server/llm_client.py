# -*- coding: utf-8 -*-
"""MiniPTrade 模型客户端，使用显式配置的模型服务。
用于"自然语言 -> PTrade 策略代码"生成与"聚宽 -> PTrade"模型转换。
仅用标准库实现 HTTP 调用。
"""
from __future__ import annotations
import json, os
import urllib.request, urllib.error
from typing import Optional, List, Dict, Any


def _configured_model() -> dict:
    from local_settings import model_config, read_settings

    values = read_settings()
    if os.environ.get("STRATEGY_MODEL_URL"):
        values = {
            "model_url": os.environ["STRATEGY_MODEL_URL"],
            "model_key": os.environ.get("STRATEGY_MODEL_KEY", ""),
            "model_name": os.environ.get("STRATEGY_MODEL_NAME", ""),
        }
    return model_config(values)



class OutputTruncatedError(RuntimeError):
    """模型输出达到长度上限。"""


class DeepSeekClient:
    """轻量 OpenAI 兼容客户端。

    用法：
        llm = DeepSeekClient()
        code = llm.chat([{"role":"system","content":"..."},
                         {"role":"user","content":"..."}])
    """

    def __init__(self, config: Optional[dict] = None):
        cfg = config if config is not None else _configured_model()
        self.base_url = cfg["baseURL"].rstrip("/").removesuffix("/chat/completions")
        self.api_key = cfg["apiKey"]
        self.model = cfg["model"]
        self.timeout = float(os.environ.get("DEEPSEEK_TIMEOUT", 120))
        self.source = cfg.get("source", "")

    # ---------- 底层 HTTP ----------
    def _post(self, path: str, payload: dict) -> dict:
        url = f"{self.base_url}{path}"
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=body, method="POST")
        req.add_header("Content-Type", "application/json")
        req.add_header("User-Agent", "MiniPTrade/1.0")
        if self.api_key:
            req.add_header("Authorization", f"Bearer {self.api_key}")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                return json.loads(raw)
        except urllib.error.HTTPError as e:
            detail = ""
            try:
                detail = e.read().decode("utf-8", errors="replace")
            except Exception:
                pass
            raise RuntimeError(f"模型请求失败 HTTP {e.code}: {detail[:200]}") from e

    # ---------- 非流式 ----------
    def chat(self, messages: List[dict], *, max_tokens: Optional[int] = None,
             temperature: float = 0.2) -> str:
        from local_settings import is_kimi_coding, kimi_coding_chat
        if is_kimi_coding(self.base_url):
            return kimi_coding_chat(self.base_url, self.api_key, self.model, messages, max_tokens or 4096)
        payload = {"model": self.model, "messages": messages, "temperature": temperature}
        if max_tokens:
            payload["max_tokens"] = max_tokens
        data = self._post("/chat/completions", payload)
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError("模型未返回内容")
        return (choices[0].get("message") or {}).get("content", "")

    # ---------- 流式 ----------
    def stream_chat(self, messages: List[dict], on_delta, *,
                    max_tokens: Optional[int] = None) -> str:
        from http.client import RemoteDisconnected
        from local_settings import is_kimi_coding
        if is_kimi_coding(self.base_url):
            text = self.chat(messages, max_tokens=max_tokens)
            on_delta(text)
            return text
        payload = {"model": self.model, "messages": messages,
                   "temperature": 0.2, "stream": True}
        if max_tokens:
            payload["max_tokens"] = max_tokens
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions", json.dumps(payload).encode(),
            {"Content-Type": "application/json", "Accept": "text/event-stream",
             "User-Agent": "MiniPTrade/1.0"}, method="POST",
        )
        if self.api_key:
            request.add_header("Authorization", f"Bearer {self.api_key}")
        chunks = []
        completed = False
        try:
            response = urllib.request.urlopen(request, timeout=self.timeout)
        except RemoteDisconnected:
            status = getattr(on_delta, "status", None)
            if status:
                status("流式连接中断，正在等待普通请求的完整回复")
            text = self.chat(messages, max_tokens=max_tokens)
            on_delta(text)
            return text
        with response:
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    completed = True
                    break
                event = json.loads(data)
                if event.get("error"):
                    raise RuntimeError("模型流返回错误")
                choices = event.get("choices") or []
                if not choices:
                    continue
                choice = choices[0]
                reason = choice.get("finish_reason")
                if reason == "length":
                    raise OutputTruncatedError("模型输出达到长度上限，请缩小任务范围或提高输出上限")
                if reason and reason != "stop":
                    raise RuntimeError("模型未正常结束")
                completed = completed or reason == "stop"
                text = (choice.get("delta") or {}).get("content")
                if isinstance(text, str) and text:
                    chunks.append(text)
                    on_delta(text)
        if not completed:
            raise OutputTruncatedError("模型流式输出未正常结束")
        return "".join(chunks)

    # ---------- 连通性 ----------
    def ping(self) -> bool:
        try:
            self._post("/models", {})
            return True
        except Exception:
            return False


def extract_code(text: str) -> str:
    """从模型输出中提取 ```python 代码块内容；无代码块则原样返回。"""
    import re
    trimmed = text.strip()
    blocks = re.findall(r"(?ms)^ *```[^\n]*\n(.*?)^ *```[ \t]*$", trimmed)
    return blocks[0].rstrip() if len(blocks) == 1 else trimmed
