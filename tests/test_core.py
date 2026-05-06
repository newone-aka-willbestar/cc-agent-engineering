"""
tests/test_core.py
------------------
核心模块单元测试，不需要 API Key 即可运行。
面试时能展示：有完整测试覆盖，不是玩具项目。

运行：python tests/test_core.py
"""

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


def test_sandbox():
    from sandbox.executor import Sandbox
    with Sandbox("test") as sb:
        # Shell 执行
        r = sb.run_shell("echo hello_world")
        assert r.success and "hello_world" in r.stdout, f"shell failed: {r.stderr}"

        # Python 执行
        r2 = sb.run_python("print(2 ** 10)")
        assert r2.success and "1024" in r2.stdout, f"python failed: {r2.stderr}"

        # 文件读写
        sb.write_file("test.txt", "content_ok")
        assert sb.read_file("test.txt") == "content_ok"

        # Skill 注入
        sb.inject_skill("dummy", "def run(**kw): return {'ok': True}\n")
        r3 = sb.run_python("from dummy import run; import json; print(json.dumps(run()))")
        assert r3.success and "ok" in r3.stdout, f"skill inject failed: {r3.stderr}"

    print("  [OK] sandbox")


def test_memory():
    from memory.manager import WorkingMemory, ConversationMemory, LongTermMemory
    with tempfile.TemporaryDirectory() as td:
        wd = Path(td)

        # WorkingMemory
        wm = WorkingMemory(wd, "task1")
        wm.set("progress", 42)
        wm.mark_done("step_1")
        assert wm.get("progress") == 42
        assert wm.is_done("step_1")
        assert not wm.is_done("step_2")
        # 模拟重启（重新加载）
        wm2 = WorkingMemory(wd, "task1")
        assert wm2.get("progress") == 42   # 持久化验证
        print("  [OK] WorkingMemory（含持久化验证）")

        # ConversationMemory Token 裁剪
        cm = ConversationMemory(max_turns=10, token_budget=100)
        for i in range(20):
            cm.add("user" if i % 2 == 0 else "assistant", f"消息{i}" * 5)
        assert cm._total_tokens() <= 100, "Token budget exceeded"
        print(f"  [OK] ConversationMemory（裁剪后 {cm._total_tokens()} tokens）")

        # LongTermMemory
        ltm = LongTermMemory(wd / "ltm.jsonl")
        ltm.remember("销售数据分析完成", tags=["数据", "销售"], importance=0.8)
        ltm.remember("报告生成成功", tags=["报告"], importance=0.5)
        results = ltm.recall("数据分析")
        assert len(results) > 0
        assert results[0].access_count == 1  # 访问计数
        print(f"  [OK] LongTermMemory（召回 {len(results)} 条）")


def test_skill_registry():
    from skills.registry import SkillRegistry
    reg = SkillRegistry()
    skills = reg.all()
    assert len(skills) > 0, "没有加载到任何 Skill"

    # 关键词匹配
    matched = reg.match("分析销售数据生成报告")
    assert any(s.name == "data_analysis" for s in matched), "data_analysis 未被匹配到"

    # prompt block 生成
    for s in matched:
        block = s.prompt_block()
        assert s.name in block
        assert "参数 Schema" in block

    print(f"  [OK] SkillRegistry（{len(skills)} skills，匹配测试通过）")


def test_circuit_breaker():
    from models.client import ModelConfig, CircuitBreaker, Status
    cfg = ModelConfig(
        name="test", provider="rule", base_url="", api_key="",
        model_id="x", failure_threshold=2, recovery_seconds=0,
    )
    cb = CircuitBreaker(cfg)
    assert cb.available()
    assert cb.status == Status.HEALTHY.value

    cb.record_failure()
    assert cb.status == Status.DEGRADED.value
    assert cb.available()

    cb.record_failure()
    assert cb.status == Status.OPEN.value
    # recovery_seconds=0，立刻可以恢复
    assert cb.available()  # 半开
    cb.record_success()
    assert cb.status == Status.HEALTHY.value
    print("  [OK] CircuitBreaker（熔断→半开→恢复）")


def test_data_analysis_skill():
    """直接测试 data_analysis skill 的执行逻辑"""
    import os
    with tempfile.TemporaryDirectory() as td:
        wd = Path(td)
        (wd / "data").mkdir()
        (wd / "data" / "test.csv").write_text(
            "月份,销售额\n2025-01,1000\n2025-02,1200\n2025-03,900\n"
        )
        os.environ["SANDBOX_WORKDIR"] = str(wd)

        sys.path.insert(0, str(Path(__file__).parent.parent / "skills" / "builtin"))
        from data_analysis import run
        result = run(file_path="data/test.csv", analysis_type="trend")

        assert result.get("rows") == 3
        assert "trends" in result
        assert "report_path" in result
        assert (wd / "report.md").exists()
        print(f"  [OK] data_analysis skill（{result['rows']} 行，报告已生成）")


if __name__ == "__main__":
    from rich.console import Console
    console = Console()
    console.rule("[bold]运行单元测试")

    tests = [
        ("沙箱执行环境", test_sandbox),
        ("三层记忆模块", test_memory),
        ("Skill 注册中心", test_skill_registry),
        ("熔断器", test_circuit_breaker),
        ("data_analysis Skill", test_data_analysis_skill),
    ]

    passed = failed = 0
    for name, fn in tests:
        console.print(f"\n[bold]{name}")
        try:
            fn()
            passed += 1
        except Exception as e:
            console.print(f"  [red][FAIL] {e}[/red]")
            failed += 1

    console.rule()
    color = "green" if failed == 0 else "red"
    console.print(f"[{color}]通过 {passed}/{passed+failed} 项测试[/{color}]")
    sys.exit(0 if failed == 0 else 1)
