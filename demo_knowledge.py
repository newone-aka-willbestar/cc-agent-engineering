"""
demo_knowledge.py
------------------
AI 知识助手演示入口。

面试演示脚本——运行方式：
  python demo_knowledge.py                    # 运行默认演示
  python demo_knowledge.py --topic "React hooks"    # 自定义主题
  python demo_knowledge.py --url "https://..."      # 抓取具体 URL
  python demo_knowledge.py --bilingual              # 双语对照输出

架构说明（面试现场展示）：
  ┌─────────────────────────────────────────────────────┐
  │                 KnowledgePipeline                   │
  │                                                     │
  │  用户输入 → [FetcherAgent] → [SummarizerAgent] →   │
  │            web_search      Prompt Caching           │
  │            web_fetch       结构化摘要               │
  │                                                     │
  │            → [TranslatorAgent] → 输出 Markdown      │
  │              技术文档翻译        保存知识库          │
  └─────────────────────────────────────────────────────┘

技术选型说明：
  - Anthropic Claude API：最强代码/技术理解能力
  - web_search_20260209：Dynamic Filtering，节省 token
  - Prompt Caching：重复 system prompt 节省 90% 费用
  - Streaming：防止长请求超时，实时展示进度
  - Rich：终端可视化，演示效果好
"""

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.syntax import Syntax

load_dotenv()

# 把项目根目录加入 Python 路径
sys.path.insert(0, str(Path(__file__).parent))

from knowledge_pipeline import KnowledgePipeline
from knowledge_pipeline.pipeline import PipelineConfig

console = Console()


def show_architecture():
    """展示系统架构图（面试演示用）"""
    arch = """
╔══════════════════════════════════════════════════════════════╗
║              AI 数字员工 · 知识助手流水线                      ║
╠══════════════════════════════════════════════════════════════╣
║                                                              ║
║  输入: 技术主题 / URL                                         ║
║    │                                                         ║
║    ▼                                                         ║
║  ┌─────────────────────────────────────────────────────┐     ║
║  │  FetcherAgent                                       │     ║
║  │  ▸ web_search_20260209  搜索相关技术页面             │     ║
║  │  ▸ web_fetch_20260209   抓取页面内容                 │     ║
║  │  ▸ Dynamic Filtering    Claude 自动过滤无关内容       │     ║
║  └─────────────────────────────────────────────────────┘     ║
║    │                                                         ║
║    ▼  FetchResult（原始文本）                                 ║
║  ┌─────────────────────────────────────────────────────┐     ║
║  │  SummarizerAgent                                    │     ║
║  │  ▸ Prompt Caching       system prompt 缓存节省费用   │     ║
║  │  ▸ Streaming            流式输出防超时               │     ║
║  │  ▸ 结构化 Markdown 摘要  核心概念/代码/最佳实践       │     ║
║  └─────────────────────────────────────────────────────┘     ║
║    │                                                         ║
║    ▼  SummaryResult（技术摘要）                               ║
║  ┌─────────────────────────────────────────────────────┐     ║
║  │  TranslatorAgent                                    │     ║
║  │  ▸ 智能检测语言方向      EN→ZH / ZH→EN               │     ║
║  │  ▸ 保留代码块/术语       专业技术翻译                 │     ║
║  │  ▸ 双语对照模式          学习友好                    │     ║
║  └─────────────────────────────────────────────────────┘     ║
║    │                                                         ║
║    ▼  输出 Markdown 文件                                      ║
║  知识库 / 内部文档系统 / 企业 Wiki                             ║
╚══════════════════════════════════════════════════════════════╝
    """
    console.print(arch, style="cyan")


def demo_single_topic(topic: str, bilingual: bool = False, no_translate: bool = False):
    """单主题演示"""
    config = PipelineConfig(
        max_sources=3,
        translate=not no_translate,
        target_lang="zh",
        bilingual=bilingual,
        save_output=True,
        output_dir="./outputs/knowledge",
    )

    pipeline = KnowledgePipeline(config=config)
    result = pipeline.run(topic)

    if result.success:
        # 预览输出内容（前 2000 字符）
        preview = result.final_content[:2000]
        console.print("\n")
        console.print(Panel(
            preview + ("\n...[更多内容请查看输出文件]" if len(result.final_content) > 2000 else ""),
            title=f"[bold green]✅ 内容预览：{topic[:40]}",
            border_style="green",
        ))
    else:
        console.print(f"[red]❌ 流水线失败：{result.errors}[/red]")

    return result


def demo_batch():
    """批量主题演示（面试展示横向能力）"""
    topics = [
        "Python asyncio 异步编程最佳实践",
        "Docker 容器化部署指南",
    ]

    console.print(Panel(
        f"[bold]批量演示：处理 {len(topics)} 个技术主题[/bold]\n"
        + "\n".join(f"  {i+1}. {t}" for i, t in enumerate(topics)),
        title="批量模式",
        border_style="yellow",
    ))

    config = PipelineConfig(
        max_sources=2,          # 批量模式减少来源数量（节省成本）
        translate=True,
        target_lang="zh",
        save_output=True,
        output_dir="./outputs/knowledge",
    )

    pipeline = KnowledgePipeline(config=config)
    results = pipeline.batch_run(topics)

    console.print(Panel(
        "\n".join(
            f"{'✅' if r.success else '❌'} {r.query[:40]} → {r.output_file or '失败'}"
            for r in results
        ),
        title="批量结果汇总",
        border_style="green",
    ))


def main():
    parser = argparse.ArgumentParser(
        description="AI 知识助手 - 技术文档抓取/摘要/翻译",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例：
  python demo_knowledge.py                              # 默认演示
  python demo_knowledge.py --topic "Vue 3 Composition API"
  python demo_knowledge.py --url "https://vuejs.org/guide/extras/composition-api-faq.html"
  python demo_knowledge.py --bilingual                  # 双语对照
  python demo_knowledge.py --batch                      # 批量演示
  python demo_knowledge.py --arch                       # 只展示架构图
        """,
    )
    parser.add_argument("--topic", type=str, help="技术主题")
    parser.add_argument("--url", type=str, help="具体 URL")
    parser.add_argument("--bilingual", action="store_true", help="双语对照输出")
    parser.add_argument("--no-translate", action="store_true", help="不翻译，只生成英文摘要")
    parser.add_argument("--batch", action="store_true", help="批量演示模式")
    parser.add_argument("--arch", action="store_true", help="展示系统架构图")

    args = parser.parse_args()

    # 展示架构图
    if args.arch:
        show_architecture()
        return

    show_architecture()

    if args.batch:
        demo_batch()
        return

    # 确定查询内容
    if args.url:
        query = args.url
    elif args.topic:
        query = args.topic
    else:
        # 默认演示主题（适合面试展示）
        query = "Python asyncio 异步编程 async await 使用指南"
        console.print(f"\n[dim]未指定主题，使用默认演示: {query}[/dim]\n")

    demo_single_topic(
        topic=query,
        bilingual=args.bilingual,
        no_translate=args.no_translate,
    )


if __name__ == "__main__":
    main()
