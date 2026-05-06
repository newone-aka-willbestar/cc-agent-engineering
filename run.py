"""
run.py
------
项目入口，直接 python run.py 即可运行演示。

用于验证：
  1. 环境配置正确（API Key 有效）
  2. 所有模块正常导入
  3. Agent 能接任务、执行、返回结果

面试演示时也用这个文件。
"""

import sys
from pathlib import Path

from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

load_dotenv()

sys.path.insert(0, str(Path(__file__).parent))

from agent.core import DigitalEmployee
from models.client import ModelClient
from skills.registry import SkillRegistry

console = Console()


def demo_basic():
    """演示1：基础任务 - 生成一份工作计划"""
    console.rule("[bold]演示 1：生成工作计划（无需数据文件）")

    with DigitalEmployee(user_id="demo") as agent:
        console.print(f"Session: [cyan]{agent.session_id}[/cyan]")

        for step in agent.stream("帮我生成一份本周的工作计划模板，包含日程安排和优先级，保存为 weekly_plan.md", verbose=False):
            status = "✓" if step.success else "✗"
            console.print(f"  [{status}] Step {step.step}: [yellow]{step.action}[/yellow] — {step.thought[:60]}")
            if step.action == "finish":
                obs = __import__("json").loads(step.observation)
                console.print(Panel(obs.get("result", "")[:500], title="最终结果", border_style="green"))


def demo_data_analysis():
    """演示2：数据分析任务"""
    console.rule("[bold]演示 2：数据分析")

    with DigitalEmployee(user_id="demo") as agent:
        # 先在沙箱里写入测试数据
        agent.sandbox.write_file("data/sales.csv", """\
月份,销售额,订单数,客单价
2025-01,120000,450,266.7
2025-02,98000,380,257.9
2025-03,145000,520,278.8
2025-04,162000,590,274.6
2025-05,178000,640,278.1
2025-06,195000,700,278.6
""")
        console.print(f"Session: [cyan]{agent.session_id}[/cyan]")

        for step in agent.stream("分析 data/sales.csv 的销售趋势，生成分析报告", verbose=False):
            status = "✓" if step.success else "✗"
            console.print(f"  [{status}] Step {step.step}: [yellow]{step.action}[/yellow] — {step.thought[:60]}")
            if step.action == "finish":
                obs = __import__("json").loads(step.observation)
                console.print(Panel(obs.get("result", "")[:600], title="分析结果", border_style="green"))
                if obs.get("artifacts"):
                    console.print(f"  交付文件: {obs['artifacts']}")


def demo_model_status():
    """展示模型降级链状态"""
    console.rule("[bold]模型降级链状态")
    client = ModelClient()
    table = Table(show_header=True, header_style="bold")
    table.add_column("模型", style="cyan")
    table.add_column("状态")
    table.add_column("可用")
    for item in client.status_report():
        avail = "✓" if item["available"] else "✗"
        color = "green" if item["available"] else "red"
        table.add_row(item["model"], item["status"], f"[{color}]{avail}[/{color}]")
    console.print(table)


def demo_skill_registry():
    """展示已加载的 Skill"""
    console.rule("[bold]Skill 注册中心")
    reg = SkillRegistry()
    table = Table(show_header=True, header_style="bold")
    table.add_column("Skill", style="cyan")
    table.add_column("标签")
    for skill in reg.all():
        table.add_row(skill.name, ", ".join(skill.tags[:5]))
    console.print(table)


if __name__ == "__main__":
    console.print(Panel.fit("[bold cyan]数字员工 Agent[/bold cyan]\n面向 TOB 场景的通用 Agent 框架",
                            border_style="cyan"))

    demo_model_status()
    demo_skill_registry()

    # 根据参数选择演示
    mode = sys.argv[1] if len(sys.argv) > 1 else "basic"
    if mode == "data":
        demo_data_analysis()
    else:
        demo_basic()
