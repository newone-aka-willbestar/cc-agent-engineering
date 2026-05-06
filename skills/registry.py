"""
skills/registry.py
------------------
Skill 系统：能力单元，不是简单的 Tool 函数。

Skill 和 MCP Tool 的核心区别（面试要点）：
  Tool  — 告诉模型"用什么"，但"怎么用"靠模型猜
  Skill — 携带完整的"怎么用"（描述+参数Schema+示例），
          且只按需注入，不全量塞进 context，
          避免 MCP 工具太多干扰模型注意力的问题

生产环境：match_for_task 换成向量检索；
          from_cloud() 从远端拉取 Skill 定义
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

BUILTIN_DIR = Path(__file__).parent / "builtin"


@dataclass
class Skill:
    name: str
    description: str           # 自然语言描述，注入 system prompt
    parameters: dict           # JSON Schema，供模型构造调用参数
    examples: list[str]        # 1-2 条 few-shot 示例（省 Token）
    code: str = ""             # 注入沙箱的可执行代码
    tags: list[str] = field(default_factory=list)

    def prompt_block(self) -> str:
        """生成注入 system prompt 的描述块（不含代码，省 Token）"""
        ex = "\n".join(f"  示例: {e}" for e in self.examples[:2])
        params = json.dumps(self.parameters, ensure_ascii=False, indent=2)
        return f"""### Skill: {self.name}
{self.description}

参数 Schema:
{params}

{ex}""".strip()

    @classmethod
    def from_dir(cls, directory: Path) -> Optional["Skill"]:
        meta_file = directory / "skill.json"
        code_file = directory / "run.py"
        if not meta_file.exists():
            return None
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        code = code_file.read_text(encoding="utf-8") if code_file.exists() else ""
        return cls(code=code, **meta)

    @classmethod
    def from_files(cls, json_path: Path) -> Optional["Skill"]:
        if not json_path.exists():
            return None
        meta = json.loads(json_path.read_text(encoding="utf-8"))
        py_path = json_path.with_suffix(".py")
        code = py_path.read_text(encoding="utf-8") if py_path.exists() else ""
        return cls(code=code, **meta)


class SkillRegistry:
    """Skill 注册中心，支持本地加载和运行时注册。"""

    def __init__(self, builtin_dir: Optional[Path] = None):
        self._skills: dict[str, Skill] = {}
        self._load_builtin(builtin_dir or BUILTIN_DIR)

    def _load_builtin(self, directory: Path):
        if not directory.exists():
            return
        for f in directory.glob("*.json"):
            skill = Skill.from_files(f)
            if skill:
                self._skills[skill.name] = skill
                print(f"  [SkillRegistry] 加载: {skill.name}")

    def register(self, skill: Skill):
        self._skills[skill.name] = skill

    def get(self, name: str) -> Optional[Skill]:
        return self._skills.get(name)

    def all(self) -> list[Skill]:
        return list(self._skills.values())

    def match(self, task: str, top_k: int = 3) -> list[Skill]:
        """
        根据任务描述关键词匹配最相关的 Skill（top_k 个）。
        生产环境替换为向量相似度检索。
        核心原则：只返回当前任务需要的，不是全部。
        """
        task_lower = task.lower()
        scored: list[tuple[float, Skill]] = []
        for skill in self._skills.values():
            score = 0.0
            for tag in skill.tags:
                if tag.lower() in task_lower:
                    score += 3
            for word in skill.description.split():
                if len(word) > 1 and word.lower() in task_lower:
                    score += 0.5
            if score > 0:
                scored.append((score, skill))
        scored.sort(key=lambda x: -x[0])
        return [s for _, s in scored[:top_k]]

    def system_prompt_section(self, skills: list[Skill]) -> str:
        if not skills:
            return ""
        blocks = "\n\n".join(s.prompt_block() for s in skills)
        return f"## 当前可用技能\n\n{blocks}"
