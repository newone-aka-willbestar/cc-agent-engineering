"""
agent/core.py
-------------
数字员工 Agent 主循环。

架构原则：
  1. 不用 LangGraph —— 手搓 think→act→observe 三步循环，行为完全可控
  2. Skill 按需加载，top-k 匹配后只注入相关 Skill，不全量污染 context
  3. 三层记忆：工作记忆持久化保障续跑，对话记忆滑窗裁剪省 Token
  4. 模型调用全走 ModelClient，降级和熔断对 Agent 完全透明
  5. 两套文件系统：sandbox.workdir（临时）+ sandbox.delivery_dir（持久交付）
"""

import json
import re
import time
import uuid
from pathlib import Path
from typing import Iterator, Optional

from dotenv import load_dotenv

load_dotenv()

from memory.manager import MemoryManager
from models.client import ModelClient
from sandbox.executor import Sandbox
from skills.registry import SkillRegistry, Skill

LTM_DIR = Path("./data/ltm")

# ── System Prompt ──────────────────────────────────────────────────

_SYSTEM = """你是一名数字员工，负责帮助企业完成数据分析、报告生成、信息整理等任务。

## 工作协议
每次回复必须是以下 JSON 格式之一，不要输出任何其他内容：

调用技能：
```json
{{"action":"use_skill","skill":"<skill_name>","params":{{...}},"thought":"<你的推理>"}}
```

执行 Shell：
```json
{{"action":"shell","command":"<bash命令>","thought":"<你的推理>"}}
```

执行 Python：
```json
{{"action":"python","code":"<python代码>","thought":"<你的推理>"}}
```

任务完成：
```json
{{"action":"finish","result":"<给用户的最终答复>","artifacts":["<文件路径>"],"thought":"<总结>"}}
```

## 约束
- 每次只输出一个 JSON 块
- thought 字段必须说清楚为什么这样做
- 不确定环境时先用 shell 探查，再行动
- 生成文件后记得在 finish 的 artifacts 里列出

{memory_context}

{skill_section}"""


class AgentStep:
    """单步执行结果，用于流式输出"""
    def __init__(self, step: int, action: str, thought: str, observation: str, success: bool):
        self.step = step
        self.action = action
        self.thought = thought
        self.observation = observation
        self.success = success


class AgentResult:
    def __init__(self, success: bool, result: str, artifacts: list[str],
                 steps: int, model_used: str, session_id: str):
        self.success = success
        self.result = result
        self.artifacts = artifacts
        self.steps = steps
        self.model_used = model_used
        self.session_id = session_id


class DigitalEmployee:
    """
    数字员工 Agent。

    用法：
        agent = DigitalEmployee(user_id="alice")
        result = agent.run("分析 sales.csv 的销售趋势")
        # 或流式：
        for step in agent.stream("分析 sales.csv"): print(step)
    """

    MAX_STEPS = int(__import__("os").environ.get("MAX_STEPS", "15"))

    def __init__(
        self,
        user_id: str = "default",
        session_id: Optional[str] = None,
        model_client: Optional[ModelClient] = None,
        skill_registry: Optional[SkillRegistry] = None,
        env_vars: Optional[dict] = None,
    ):
        self.user_id = user_id
        self.session_id = session_id or uuid.uuid4().hex[:8]
        self.task_id = uuid.uuid4().hex[:8]

        self.model = model_client or ModelClient()
        self.skills = skill_registry or SkillRegistry()
        self.sandbox = Sandbox(session_id=self.session_id, env_vars=env_vars)
        self.memory = MemoryManager(
            workdir=self.sandbox.workdir,
            user_id=user_id,
            task_id=self.task_id,
            ltm_dir=LTM_DIR,
        )

        self._step_count = 0
        self._last_model: str = "unknown"
        self._t0 = time.monotonic()

    # ── 公开接口 ──────────────────────────────────────────────────

    def run(self, task: str, verbose: bool = True) -> AgentResult:
        """同步执行，返回最终结果"""
        steps = list(self.stream(task, verbose=verbose))
        last = steps[-1] if steps else None
        # 从最后一个 finish step 里拿结果
        for s in reversed(steps):
            if s.action == "finish":
                artifacts = json.loads(s.observation).get("artifacts", [])
                return AgentResult(
                    success=s.success,
                    result=json.loads(s.observation).get("result", ""),
                    artifacts=artifacts,
                    steps=self._step_count,
                    model_used=self._last_model,
                    session_id=self.session_id,
                )
        return AgentResult(
            success=False,
            result=last.observation if last else "未知错误",
            artifacts=[],
            steps=self._step_count,
            model_used=self._last_model,
            session_id=self.session_id,
        )

    def stream(self, task: str, verbose: bool = False) -> Iterator[AgentStep]:
        """流式执行，每步 yield 一个 AgentStep"""
        # 1. 按任务匹配 Skill
        matched = self.skills.match(task, top_k=3)
        for sk in matched:
            if sk.code:
                self.sandbox.inject_skill(sk.name, sk.code)

        # 2. 组装 system prompt
        system = _SYSTEM.format(
            memory_context=self.memory.context_prefix(task),
            skill_section=self.skills.system_prompt_section(matched),
        )
        self.memory.conv.add("system", system)
        self.memory.conv.add("user", task)

        # 3. 主循环
        while self._step_count < self.MAX_STEPS:
            self._step_count += 1

            # 调用模型
            resp = self.model.chat(self.memory.conv.to_api_messages())
            self._last_model = resp.model_used

            # 解析 action
            action_dict = self._parse(resp.content)
            act = action_dict.get("action", "finish")
            thought = action_dict.get("thought", "")

            if verbose:
                print(f"\n[Step {self._step_count}] {act} — {thought}")

            # 执行
            obs, success = self._execute(action_dict, verbose)

            # 更新记忆
            self.memory.conv.add("assistant", resp.content)
            self.memory.conv.add("user", f"[执行结果]\n{json.dumps(obs, ensure_ascii=False)}")
            self.memory.working.mark_done(f"step_{self._step_count}")

            step_result = AgentStep(
                step=self._step_count,
                action=act,
                thought=thought,
                observation=json.dumps(obs, ensure_ascii=False),
                success=success,
            )
            yield step_result

            if act == "finish":
                # 把有价值的经验存长期记忆
                self.memory.ltm.remember(
                    content=f"完成任务: {task[:60]}，技能: {[s.name for s in matched]}",
                    tags=task.split()[:6],
                    importance=0.6 if success else 0.3,
                )
                return

            # 步骤过多时提醒模型收尾
            if self._step_count >= self.MAX_STEPS - 2:
                self.memory.conv.add(
                    "system",
                    "注意：已接近最大步骤数，请尽快用 finish action 给出最终结果。",
                )

        yield AgentStep(
            step=self._step_count,
            action="finish",
            thought="超出最大步骤",
            observation=json.dumps({"result": f"任务超出最大步骤数 {self.MAX_STEPS}，已终止。", "artifacts": []}),
            success=False,
        )

    def destroy(self):
        self.sandbox.destroy()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.destroy()

    # ── 解析 & 执行 ────────────────────────────────────────────────

    def _parse(self, content: str) -> dict:
        """从模型输出中提取 JSON action"""
        m = re.search(r"```json\s*(\{.*?\})\s*```", content, re.DOTALL)
        if m:
            try:
                return json.loads(m.group(1))
            except json.JSONDecodeError:
                pass
        # 直接尝试整段解析
        stripped = content.strip()
        if stripped.startswith("{"):
            try:
                return json.loads(stripped)
            except json.JSONDecodeError:
                pass
        # 兜底：视为 finish
        return {"action": "finish", "result": content, "thought": "无法解析为结构化 action", "artifacts": []}

    def _execute(self, action: dict, verbose: bool) -> tuple[dict, bool]:
        act = action.get("action", "")

        if act == "use_skill":
            return self._exec_skill(action, verbose)

        elif act == "shell":
            cmd = action.get("command", "")
            r = self.sandbox.run_shell(cmd)
            if verbose:
                print(f"  stdout: {r.stdout[:300]}")
            return {"stdout": r.stdout, "stderr": r.stderr, "exit_code": r.exit_code}, r.success

        elif act == "python":
            code = action.get("code", "")
            r = self.sandbox.run_python(code)
            if verbose:
                out = (r.stdout or r.stderr)[:300]
                print(f"  output: {out}")
            return {
                "stdout": r.stdout, "stderr": r.stderr,
                "exit_code": r.exit_code, "artifacts": r.artifacts,
            }, r.success

        elif act == "finish":
            artifacts = action.get("artifacts", [])
            delivered = []
            for art in artifacts:
                try:
                    dst = self.sandbox.deliver(art)
                    delivered.append(str(dst))
                except FileNotFoundError:
                    pass
            return {
                "result": action.get("result", ""),
                "artifacts": delivered,
            }, True

        return {"error": f"未知 action: {act}"}, False

    def _exec_skill(self, action: dict, verbose: bool) -> tuple[dict, bool]:
        skill_name = action.get("skill", "")
        params = action.get("params", {})
        skill = self.skills.get(skill_name)
        if not skill:
            return {"error": f"Skill '{skill_name}' 不存在，可用: {list(self.skills._skills)}"}, False

        # 通过沙箱 Python 执行 skill
        code = f"""
import sys, json
sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent / '_skills'))
from {skill_name} import run
result = run(**{repr(params)})
print(json.dumps(result, ensure_ascii=False))
"""
        r = self.sandbox.run_python(code)
        if verbose:
            print(f"  skill output: {r.stdout[:300]}")
        try:
            output = json.loads(r.stdout)
        except Exception:
            output = {"raw": r.stdout, "stderr": r.stderr}
        return {"output": output, "artifacts": r.artifacts}, r.success
