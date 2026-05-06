"""
memory/manager.py
-----------------
三层记忆，各司其职：

  WorkingMemory      当前任务中间状态（JSON持久化，模型挂了能续跑）
  ConversationMemory 对话上下文（滑动窗口裁剪，Token 优化）
  LongTermMemory     用户画像 / 历史经验（持久化，关键词召回）
"""

import json
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional


# ── 1. 工作记忆 ──────────────────────────────────────────────────

class WorkingMemory:
    """任务执行中间状态。JSON 文件持久化，模型崩溃后可从断点续跑。"""

    def __init__(self, workdir: Path, task_id: str):
        self._path = workdir / f".wm_{task_id}.json"
        self._state: dict = self._load()

    def _load(self) -> dict:
        if self._path.exists():
            try:
                return json.loads(self._path.read_text())
            except Exception:
                pass
        return {"steps_done": [], "data": {}, "created_at": time.time()}

    def _save(self):
        self._path.write_text(json.dumps(self._state, ensure_ascii=False, indent=2))

    def set(self, key: str, value: Any):
        self._state["data"][key] = value
        self._save()

    def get(self, key: str, default=None) -> Any:
        return self._state["data"].get(key, default)

    def mark_done(self, step: str):
        if step not in self._state["steps_done"]:
            self._state["steps_done"].append(step)
        self._save()

    def is_done(self, step: str) -> bool:
        return step in self._state["steps_done"]

    @property
    def steps_done(self) -> list[str]:
        return self._state["steps_done"]

    def clear(self):
        self._state = {"steps_done": [], "data": {}, "created_at": time.time()}
        self._save()


# ── 2. 对话记忆（含 Token 优化）────────────────────────────────

@dataclass
class Message:
    role: str
    content: str
    ts: float = field(default_factory=time.time)
    tokens: int = 0

    def __post_init__(self):
        if not self.tokens:
            # 粗估：中文约 1.5 字/token
            self.tokens = max(1, len(self.content) // 2)


class ConversationMemory:
    """
    滑动窗口对话历史。

    Token 优化策略：
      超出 budget 时从最旧的非-system 消息开始丢弃。
      可传入 summarizer 函数，先摘要再丢（可选）。
    """

    def __init__(
        self,
        max_turns: int = 20,
        token_budget: int = 6000,
        summarizer=None,
    ):
        self.max_turns = max_turns
        self.token_budget = token_budget
        self._summarizer = summarizer
        self._msgs: deque[Message] = deque()
        self._summary: Optional[str] = None

    def add(self, role: str, content: str):
        self._msgs.append(Message(role=role, content=content))
        self._trim()

    def _trim(self):
        while self._total_tokens() > self.token_budget and len(self._msgs) > 2:
            for i, m in enumerate(self._msgs):
                if m.role != "system":
                    if self._summarizer and i < 4:
                        self._summary = self._summarizer(list(self._msgs)[:i+1])
                    del self._msgs[i]
                    break
            else:
                break

    def _total_tokens(self) -> int:
        return sum(m.tokens for m in self._msgs)

    def to_api_messages(self) -> list[dict]:
        result = []
        if self._summary:
            result.append({"role": "system", "content": f"[历史摘要]\n{self._summary}"})
        result.extend({"role": m.role, "content": m.content} for m in self._msgs)
        return result

    def token_stats(self) -> dict:
        return {
            "used": self._total_tokens(),
            "budget": self.token_budget,
            "turns": len(self._msgs),
            "has_summary": self._summary is not None,
        }

    def clear(self):
        self._msgs.clear()
        self._summary = None


# ── 3. 长期记忆 ──────────────────────────────────────────────────

@dataclass
class MemoryEntry:
    content: str
    tags: list[str]
    importance: float = 0.5
    access_count: int = 0
    created_at: float = field(default_factory=time.time)


class LongTermMemory:
    """
    持久化用户画像与历史经验。
    存为 JSONL；检索用关键词匹配（生产环境换向量检索）。
    自动淘汰重要性低且长期未访问的条目（容量超限时）。
    """

    def __init__(self, path: Path, max_entries: int = 200):
        self._path = path
        self._max = max_entries
        self._entries: list[MemoryEntry] = self._load()

    def _load(self) -> list[MemoryEntry]:
        if not self._path.exists():
            return []
        entries = []
        for line in self._path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                try:
                    entries.append(MemoryEntry(**json.loads(line)))
                except Exception:
                    pass
        return entries

    def _save(self):
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(
            "\n".join(json.dumps(asdict(e), ensure_ascii=False) for e in self._entries),
            encoding="utf-8",
        )

    def remember(self, content: str, tags: list[str], importance: float = 0.5):
        self._entries.append(MemoryEntry(content=content, tags=tags, importance=importance))
        if len(self._entries) > self._max:
            self._entries.sort(
                key=lambda e: e.importance * (1 + e.access_count * 0.1), reverse=True
            )
            self._entries = self._entries[:self._max]
        self._save()

    def recall(self, query: str, top_k: int = 3) -> list[MemoryEntry]:
        words = set(query.lower().split())
        scored = []
        for e in self._entries:
            tag_hits = sum(2 for t in e.tags if t.lower() in words)
            content_hits = sum(1 for w in words if w in e.content.lower())
            score = (tag_hits + content_hits) * (0.5 + e.importance) * (1 + e.access_count * 0.1)
            if score > 0:
                scored.append((score, e))
        scored.sort(key=lambda x: -x[0])
        results = [e for _, e in scored[:top_k]]
        for e in results:
            e.access_count += 1
        if results:
            self._save()
        return results

    def to_prompt(self, entries: list[MemoryEntry]) -> str:
        if not entries:
            return ""
        lines = ["## 相关历史记忆"]
        for e in entries:
            lines.append(f"- {e.content}")
        return "\n".join(lines)


# ── 4. 统一入口 ──────────────────────────────────────────────────

class MemoryManager:
    """Agent 只和这一个类交互，三层记忆统一管理。"""

    def __init__(self, workdir: Path, user_id: str, task_id: str, ltm_dir: Path):
        self.working = WorkingMemory(workdir, task_id)
        self.conv = ConversationMemory(max_turns=20, token_budget=6000)
        self.ltm = LongTermMemory(ltm_dir / f"{user_id}.jsonl")

    def context_prefix(self, query: str) -> str:
        """组装注入 system prompt 的记忆上下文（只包含相关内容）"""
        parts = []
        memories = self.ltm.recall(query, top_k=3)
        if memories:
            parts.append(self.ltm.to_prompt(memories))
        if self.working.steps_done:
            done = "\n".join(f"- {s}" for s in self.working.steps_done[-5:])
            parts.append(f"## 本次任务已完成步骤\n{done}")
        return "\n\n".join(parts)

    def token_stats(self) -> dict:
        return self.conv.token_stats()
