"""
sandbox/executor.py
-------------------
每个 Session 分配一个独立沙箱。

两套文件系统（面试重点）：
  workdir     — 沙箱临时目录，Session 销毁后自动清理
  delivery_dir — 云端持久目录，存放交付给用户的产物（报告/Excel/PPT）

生产环境把 _run() 里的 subprocess 换成真实容器 API 即可，
对外接口完全不变。
"""

import os
import shutil
import subprocess
import tempfile
import textwrap
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

DELIVERY_ROOT = Path(os.environ.get("DELIVERY_ROOT", "./outputs"))


@dataclass
class ExecResult:
    success: bool
    stdout: str
    stderr: str
    exit_code: int
    elapsed: float
    artifacts: list[str] = field(default_factory=list)


class Sandbox:
    """一个 Session 对应一个 Sandbox 实例。"""

    def __init__(
        self,
        session_id: Optional[str] = None,
        env_vars: Optional[dict] = None,
    ):
        self.session_id = session_id or uuid.uuid4().hex[:8]
        # 临时工作目录
        self._tmpdir = Path(tempfile.mkdtemp(prefix=f"de_{self.session_id}_"))
        self.workdir = self._tmpdir / "workspace"
        self.workdir.mkdir()
        # 持久交付目录
        self.delivery_dir = DELIVERY_ROOT / self.session_id
        self.delivery_dir.mkdir(parents=True, exist_ok=True)
        # 注入环境变量
        self._env = {
            **os.environ,
            **(env_vars or {}),
            "SANDBOX_WORKDIR": str(self.workdir),
            "SANDBOX_DELIVERY": str(self.delivery_dir),
            "SESSION_ID": self.session_id,
        }

    # ── 核心执行接口 ────────────────────────────────────────────

    def run_shell(self, command: str, timeout: int = 30) -> ExecResult:
        """执行 Shell 命令"""
        return self._run(["bash", "-c", command], timeout)

    def run_python(self, code: str, timeout: int = 60) -> ExecResult:
        """执行 Python 代码片段"""
        script = self.workdir / "_exec.py"
        script.write_text(textwrap.dedent(code), encoding="utf-8")
        result = self._run(["python3", str(script)], timeout)
        script.unlink(missing_ok=True)
        result.artifacts = self._scan_artifacts()
        return result

    def write_file(self, path: str, content: str) -> Path:
        """向沙箱内写入文件"""
        target = self.workdir / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return target

    def read_file(self, path: str) -> str:
        """读取沙箱内文件"""
        return (self.workdir / path).read_text(encoding="utf-8")

    def deliver(self, relative_path: str) -> Path:
        """
        将沙箱临时文件提升为持久交付产物。
        对应"两套文件系统"里从 workdir → delivery_dir 的操作。
        """
        src = self.workdir / relative_path
        if not src.exists():
            raise FileNotFoundError(f"文件不存在于沙箱: {relative_path}")
        dst = self.delivery_dir / relative_path
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        return dst

    def inject_skill(self, skill_name: str, skill_code: str):
        """把 Skill 代码注入沙箱，供执行时 import"""
        skills_dir = self.workdir / "_skills"
        skills_dir.mkdir(exist_ok=True)
        (skills_dir / f"{skill_name}.py").write_text(skill_code, encoding="utf-8")
        # 写入 sitecustomize.py，让 subprocess 启动时自动把 _skills 加入 sys.path
        sitecustom = self.workdir / "sitecustomize.py"
        sitecustom.write_text(
            f"import sys; sys.path.insert(0, {str(skills_dir)!r})\n"
        )
        self._env["PYTHONPATH"] = str(self.workdir) + ":" + self._env.get("PYTHONPATH", "")

    def destroy(self):
        """销毁沙箱临时目录（保留 delivery_dir）"""
        shutil.rmtree(self._tmpdir, ignore_errors=True)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.destroy()

    # ── 内部工具 ────────────────────────────────────────────────

    def _run(self, cmd: list, timeout: int) -> ExecResult:
        t0 = time.monotonic()
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(self.workdir),
                env=self._env,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            return ExecResult(
                success=proc.returncode == 0,
                stdout=self._clip(proc.stdout),
                stderr=self._clip(proc.stderr),
                exit_code=proc.returncode,
                elapsed=round(time.monotonic() - t0, 2),
            )
        except subprocess.TimeoutExpired:
            return ExecResult(False, "", f"[超时] 执行超过 {timeout}s", -1, timeout)
        except Exception as e:
            return ExecResult(False, "", f"[异常] {e}", -2, time.monotonic() - t0)

    def _scan_artifacts(self) -> list[str]:
        """扫描沙箱内生成的可交付文件"""
        exts = {".pdf", ".pptx", ".xlsx", ".docx", ".csv", ".png", ".jpg", ".md", ".html"}
        return [
            str(p.relative_to(self.workdir))
            for p in self.workdir.rglob("*")
            if p.is_file() and p.suffix in exts and not p.name.startswith("_")
        ]

    @staticmethod
    def _clip(text: str, limit: int = 3000) -> str:
        if len(text) <= limit:
            return text
        h = limit // 2
        return text[:h] + f"\n…[共{len(text)}字符，已截断]…\n" + text[-h:]
