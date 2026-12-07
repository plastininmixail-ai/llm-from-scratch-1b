"""Настройки osa_agent. Токены читаются из .env только в бэкендах."""
import os
from dataclasses import dataclass, field
from pathlib import Path

AGENT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = AGENT_DIR.parent
REPO_DIR = PROJECT_DIR.parent

# .env проекта (llm-from-scratch/.env) - единственный источник секретов
ENV_FILE = REPO_DIR / ".env"


@dataclass
class Limits:
    """Лимиты цикла агента (TZ_AGENT_v1, п.2)."""
    max_tool_steps: int = 8          # ≤ 8 шагов инструментов на запрос
    max_repeat_same_call: int = 3    # 3 одинаковых подряд -> стоп
    total_timeout_s: float = 120.0  # общий таймаут на запрос
    max_result_bytes: int = 8 * 1024  # 8 КБ на результат инструмента
    max_history_messages: int = 40
    # Ф (msg_029): передавать ли историю диалога в модель.
    # Без этого «в градусах» после вопроса про тангенс теряло связь
    # с предыдущей репликой (модель видела только текущий вопрос).
    use_history: bool = True
    history_turns: int = 10          # сколько последних пар «вопрос-ответ»
    max_tokens: int = 1024           # лимит ответа модели


@dataclass
class BackendConfig:
    """Конфигурация ModelBackend."""
    kind: str = "ollama"            # "ollama" | "openai"
    model: str = "qwen3-nothink"
    host: str = "http://127.0.0.1:11434"
    api_base: str = "http://127.0.0.1:8080/v1"
    api_key_env: str = "OPENAI_API_KEY"
    temperature: float = 0.0
    num_ctx: int = 8192
    timeout_s: float = 120.0
    # Ф (msg_029): think=False убирает thinking-блок. Без system prompt
    # Qwen3-Nothink и так не думает, но СИСТЕМНЫЙ ПРОМПТ включает
    # thinking (замерено: 0,3 с -> 13 с, think_len 0 -> 1134).
    think: bool = False
    # keep_alive: сколько держать модель в RAM после ответа.
    # "5m" (дефолт Ollama) - модель выгружается через 5 минут простоя.
    # "30m" - держим дольше: холодный старст ~5 с против 0,2 с.
    # RAM модели: ~5,9 ГБ (qwen3-nothink 8B).
    keep_alive: str = "10m"


@dataclass
class Config:
    limits: Limits = field(default_factory=Limits)
    backend: BackendConfig = field(default_factory=BackendConfig)
    # Пути
    memory_db: Path = field(
        default_factory=lambda: AGENT_DIR / "data" / "memory.sqlite3")
    log_dir: Path = field(
        default_factory=lambda: AGENT_DIR / "data" / "logs")
    # Индексы Википедии (для wiki_*)
    wiki_summaries: Path = field(
        default_factory=lambda: REPO_DIR / "data" / "wiki_summaries.jsonl")
    wiki_cache: Path = field(
        default_factory=lambda: REPO_DIR / "data" / "wiki_live_cache.jsonl")

    def ensure_dirs(self):
        self.memory_db.parent.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        return self


def load_config(**overrides) -> Config:
    """Конфиг из переменных окружения + дефолтов."""
    cfg = Config()
    for name in ("max_tool_steps", "max_repeat_same_call",
                 "max_result_bytes"):
        env = os.environ.get(f"OSA_AGENT_{name.upper()}")
        if env and env.isdigit():
            setattr(cfg.limits, name, int(env))
    env = os.environ.get("OSA_AGENT_TIMEOUT_S")
    if env:
        try:
            cfg.limits.total_timeout_s = float(env)
        except ValueError:
            pass
    env = os.environ.get("OSA_AGENT_MODEL")
    if env:
        cfg.backend.model = env
    env = os.environ.get("OSA_AGENT_BACKEND")
    if env:
        cfg.backend.kind = env
    for k, v in overrides.items():
        if hasattr(cfg, k):
            setattr(cfg, k, v)
    return cfg.ensure_dirs()
