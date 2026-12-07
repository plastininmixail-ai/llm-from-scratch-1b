"""
Ollama-бэкенд: нативный function calling (tools / tool_calls).

Проверено вручную до написания кода:
    POST /api/chat {model: qwen3-nothink, tools: [calculator]}
    -> tool_calls: [{"id": "...", "function": {"name": "calculator",
                                                "arguments": {...}}}]
    -> content: ""
Capability "tools" есть у qwen3-nothink, qwen3-8b-nothink,
qwen3-8b-128k, qwen3:8b и gemma4:26b.
"""
import json
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional

from .base import ChatResponse, ModelBackend, ToolCall


class OllamaBackend(ModelBackend):
    name = "ollama"

    def __init__(self, host: str = "http://127.0.0.1:11434",
                 model: str = "qwen3-nothink",
                 timeout_s: float = 120.0,
                 num_ctx: int = 8192,
                 think: bool = False,
                 keep_alive: str = "10m"):
        self.host = host.rstrip("/")
        self.model = model
        self.timeout_s = timeout_s
        self.num_ctx = num_ctx
        # Ф (msg_029): think=False - без thinking-блока. Нужно, потому
        # что СИСТЕМНЫЙ ПРОМПТ включает thinking у Qwen3 (замерено:
        # 0,3 с -> 13 с, think_len 0 -> 1134 символов).
        self.think = think
        # keep_alive: сколько держать модель в RAM (RAM модели ~5,9 ГБ).
        self.keep_alive = keep_alive

    # ---------- низкий уровень ----------
    def _post(self, path: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.host}{path}", data=data, method="POST",
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
            return json.loads(r.read().decode("utf-8"))

    def _get(self, path: str) -> Dict[str, Any]:
        req = urllib.request.Request(f"{self.host}{path}",
                                     method="GET")
        with urllib.request.urlopen(req, timeout=15) as r:
            return json.loads(r.read().decode("utf-8"))

    # ---------- интерфейс ----------
    def available(self) -> bool:
        try:
            tags = self._get("/api/tags")
            names = {m.get("name", "") for m in tags.get("models", [])}
            base = self.model.split(":")[0]
            return any(n == self.model or n.split(":")[0] == base
                       for n in names)
        except Exception:
            return False

    def describe(self) -> Dict[str, Any]:
        d = super().describe()
        d.update({"host": self.host, "model": self.model})
        return d

    def chat(self, messages: List[Dict[str, Any]],
             tools: Optional[List[Dict[str, Any]]] = None,
             temperature: float = 0.0,
             max_tokens: int = 1024) -> ChatResponse:
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
                "num_ctx": self.num_ctx,
            },
            # Ф (msg_029): явный think=False - иначе system prompt
            # включает thinking (think_len до 1759, +13 с к ответу).
            "think": self.think,
            # keep_alive: модель остаётся в RAM между сообщениями.
            "keep_alive": self.keep_alive,
        }
        if tools:
            payload["tools"] = tools
        try:
            data = self._post("/api/chat", payload)
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")[:400]
            return ChatResponse(error=f"HTTP {e.code}: {body}")
        except Exception as e:
            return ChatResponse(error=f"{type(e).__name__}: {e}")

        msg = data.get("message", {}) or {}
        calls = []
        for raw in (msg.get("tool_calls") or []):
            fn = raw.get("function", {}) or {}
            args = fn.get("arguments")
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    args = {"_raw": args}
            calls.append(ToolCall(id=raw.get("id", ""),
                                  name=fn.get("name", ""),
                                  arguments=args or {}))
        return ChatResponse(content=msg.get("content") or "",
                            tool_calls=calls,
                            raw=data,
                            finish_reason=data.get("done_reason", ""))
