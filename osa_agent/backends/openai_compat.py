"""
OpenAI-совместимый бэкенд (llama.cpp /v1/chat/completions, узел улья).

Интерфейс готов заранее: переключение = смена kind в конфиге.
Секреты берутся из .env (llm-from-scratch/.env), никогда не пишутся в лог.
"""
import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

from .base import ChatResponse, ModelBackend, ToolCall


def load_env_value(key: str, env_file: Path) -> Optional[str]:
    """Чтение одного значения из .env без логирования секрета."""
    if not env_file.exists():
        return os.environ.get(key)
    for line in env_file.read_text(encoding="utf-8",
                                  errors="replace").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, _, v = line.partition("=")
        if k.strip() == key:
            return v.strip().strip('"').strip("'")
    return os.environ.get(key)


class OpenAICompatBackend(ModelBackend):
    name = "openai_compat"

    def __init__(self, api_base: str = "http://127.0.0.1:8080/v1",
                 model: str = "osa",
                 api_key: Optional[str] = None,
                 timeout_s: float = 120.0):
        self.api_base = api_base.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout_s = timeout_s

    def _headers(self) -> Dict[str, str]:
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        return h

    def available(self) -> bool:
        try:
            req = urllib.request.Request(f"{self.api_base}/models",
                                         headers=self._headers())
            with urllib.request.urlopen(req, timeout=10) as r:
                json.loads(r.read().decode("utf-8"))
            return True
        except Exception:
            return False

    def chat(self, messages: List[Dict[str, Any]],
             tools: Optional[List[Dict[str, Any]]] = None,
             temperature: float = 0.0,
             max_tokens: int = 1024) -> ChatResponse:
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools:
            payload["tools"] = [{"type": "function", "function": t}
                                for t in tools]
        try:
            req = urllib.request.Request(
                f"{self.api_base}/chat/completions",
                data=json.dumps(payload).encode("utf-8"), method="POST",
                headers=self._headers())
            with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
                data = json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")[:400]
            return ChatResponse(error=f"HTTP {e.code}: {body}")
        except Exception as e:
            return ChatResponse(error=f"{type(e).__name__}: {e}")

        choices = data.get("choices") or [{}]
        msg = choices[0].get("message", {}) or {}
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
                            finish_reason=choices[0].get("finish_reason", ""))
