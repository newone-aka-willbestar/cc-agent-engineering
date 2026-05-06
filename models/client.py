"""
models/client.py
----------------
模型层：降级链 + 熔断机制

降级顺序（面试核心考点）：
  DeepSeek（主）→ Qwen（备）→ Ollama（本地）→ 规则引擎（兜底）

熔断逻辑：
  连续失败 failure_threshold 次 → 熔断（停用 recovery_seconds 秒）
  熔断期结束 → 半开，允许试探一次
  试探成功 → 恢复；失败 → 继续熔断

任务续跑保障：
  模型挂掉时中间状态已持久化到 WorkingMemory（JSON文件），
  恢复后从断点继续，不从头开始。
"""

import os
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from dotenv import load_dotenv

load_dotenv()


class Status(Enum):
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    OPEN = "open"          # 熔断中


@dataclass
class ModelConfig:
    name: str
    provider: str          # "openai_compat" | "rule"
    base_url: str
    api_key: str
    model_id: str
    failure_threshold: int = 3
    recovery_seconds: int = 60
    timeout: int = 30


@dataclass
class CircuitBreaker:
    cfg: ModelConfig
    _failures: int = field(default=0, init=False)
    _status: Status = field(default=Status.HEALTHY, init=False)
    _open_since: float = field(default=0.0, init=False)

    def record_success(self):
        self._failures = 0
        self._status = Status.HEALTHY

    def record_failure(self):
        self._failures += 1
        if self._failures >= self.cfg.failure_threshold:
            self._status = Status.OPEN
            self._open_since = time.monotonic()

    def available(self) -> bool:
        if self._status == Status.OPEN:
            if time.monotonic() - self._open_since >= self.cfg.recovery_seconds:
                self._status = Status.DEGRADED  # 半开，允许试探
                return True
            return False
        return True

    @property
    def status(self) -> str:
        return self._status.value


@dataclass
class ModelResponse:
    content: str
    model_used: str
    is_fallback: bool = False
    prompt_tokens: int = 0
    completion_tokens: int = 0


class ModelClient:
    """
    统一模型调用入口。
    调用方只管调 chat()，降级和熔断完全透明。
    """

    def __init__(self, configs: Optional[list[ModelConfig]] = None):
        self._chain: list[tuple[ModelConfig, CircuitBreaker]] = [
            (cfg, CircuitBreaker(cfg)) for cfg in (configs or self._default_chain())
        ]

    @staticmethod
    def _default_chain() -> list[ModelConfig]:
        return [
            ModelConfig(
                name="deepseek-primary",
                provider="openai_compat",
                base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1"),
                api_key=os.getenv("DEEPSEEK_API_KEY", ""),
                model_id=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
                failure_threshold=3,
                recovery_seconds=60,
            ),
            ModelConfig(
                name="qwen-backup",
                provider="openai_compat",
                base_url=os.getenv("QWEN_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
                api_key=os.getenv("QWEN_API_KEY", ""),
                model_id=os.getenv("QWEN_MODEL", "qwen-turbo"),
                failure_threshold=3,
                recovery_seconds=30,
            ),
            ModelConfig(
                name="ollama-local",
                provider="openai_compat",
                base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
                api_key="ollama",
                model_id=os.getenv("OLLAMA_MODEL", "qwen2:7b"),
                failure_threshold=2,
                recovery_seconds=15,
            ),
            ModelConfig(
                name="rule-fallback",
                provider="rule",
                base_url="",
                api_key="",
                model_id="rule",
                failure_threshold=9999,
                recovery_seconds=0,
            ),
        ]

    def chat(
        self,
        messages: list[dict],
        temperature: float = 0.7,
        max_tokens: int = 2048,
    ) -> ModelResponse:
        last_err = ""
        for cfg, breaker in self._chain:
            if not breaker.available():
                continue
            if cfg.provider == "rule":
                return ModelResponse(
                    content=f"[系统] 所有模型暂不可用（最后错误：{last_err}），请稍后重试。",
                    model_used="rule-fallback",
                    is_fallback=True,
                )
            try:
                content, pt, ct = self._call_openai(cfg, messages, temperature, max_tokens)
                breaker.record_success()
                is_fallback = cfg.name != self._chain[0][0].name
                return ModelResponse(
                    content=content,
                    model_used=cfg.name,
                    is_fallback=is_fallback,
                    prompt_tokens=pt,
                    completion_tokens=ct,
                )
            except Exception as e:
                last_err = str(e)
                breaker.record_failure()
                print(f"  [ModelClient] {cfg.name} 失败 → {e} | 状态: {breaker.status}")

        return ModelResponse(
            content=f"[系统] 所有模型不可用：{last_err}",
            model_used="rule-fallback",
            is_fallback=True,
        )

    @staticmethod
    def _call_openai(
        cfg: ModelConfig,
        messages: list[dict],
        temperature: float,
        max_tokens: int,
    ) -> tuple[str, int, int]:
        from openai import OpenAI
        client = OpenAI(
            api_key=cfg.api_key,
            base_url=cfg.base_url,
            timeout=cfg.timeout,
        )
        # 跳过没有配置 API Key 的模型
        if not cfg.api_key or cfg.api_key in ("", "ollama"):
            if cfg.name != "ollama-local":
                raise ValueError(f"API Key 未配置: {cfg.name}")

        resp = client.chat.completions.create(
            model=cfg.model_id,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        content = resp.choices[0].message.content or ""
        pt = resp.usage.prompt_tokens if resp.usage else 0
        ct = resp.usage.completion_tokens if resp.usage else 0
        return content, pt, ct

    def status_report(self) -> list[dict]:
        return [
            {"model": cfg.name, "status": b.status, "available": b.available()}
            for cfg, b in self._chain
        ]
