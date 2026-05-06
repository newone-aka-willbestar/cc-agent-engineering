"""
knowledge_pipeline/pipeline.py
--------------------------------
KnowledgePipeline：整合 Fetcher + Summarizer + Translator 的主流水线。

面试核心亮点（这是最重要的文件）：

  1. 流水线设计模式（Pipeline Pattern）
     → 每个 Agent 是独立的处理节点
     → 节点之间通过数据对象传递（FetchResult → SummaryResult → TranslationResult）
     → 任何节点失败都有明确的错误处理，不影响其他节点

  2. 为什么叫"工程级落地"？
     → 配置化：通过参数控制是否翻译、是否双语
     → 可观测：每步都有进度输出
     → 持久化：结果保存为 Markdown 文件，可直接放入知识库
     → 错误隔离：某步失败不阻断整条链路

  3. 成本控制策略（面试必说）
     → DeepSeek 比 GPT-4 便宜 ~10x（0.14¥/1M tokens vs $10/1M）
     → 内容截断：防止单次请求 token 超限
     → temperature 分级：摘要 0.3，翻译 0.1，各取所需

  4. 扩展方向（面试加分）
     → 异步并发：多 URL 同时 fetch（asyncio + semaphore）
     → 向量存储：摘要入 Qdrant/Chroma，支持语义搜索
     → 定时任务：定期抓取订阅的技术源（RSS）
     → Web UI：Streamlit 界面，一键生成技术报告
"""

import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

from openai import OpenAI
from rich.console import Console
from rich.panel import Panel

from knowledge_pipeline.llm_client import get_client
from knowledge_pipeline.fetcher import FetcherAgent, FetchResult
from knowledge_pipeline.summarizer import SummarizerAgent, SummaryResult
from knowledge_pipeline.translator import TranslatorAgent, TranslationResult

console = Console()


@dataclass
class PipelineConfig:
    """流水线配置"""
    max_sources: int = 3            # 最多抓取几个来源
    translate: bool = True          # 是否翻译
    target_lang: str = "zh"         # 目标翻译语言
    bilingual: bool = False         # 是否双语对照
    save_output: bool = True        # 是否保存到文件
    output_dir: str = "./outputs"   # 输出目录


@dataclass
class PipelineResult:
    """完整流水线结果"""
    query: str
    fetch: Optional[FetchResult] = None
    summary: Optional[SummaryResult] = None
    translation: Optional[TranslationResult] = None
    output_file: str = ""
    elapsed_seconds: float = 0.0
    errors: list[str] = field(default_factory=list)

    @property
    def success(self) -> bool:
        return bool(self.summary and self.summary.summary_markdown)

    @property
    def final_content(self) -> str:
        """返回最终内容（翻译结果 > 摘要 > 空）"""
        if self.translation and self.translation.translated:
            return self.translation.translated
        if self.summary and self.summary.summary_markdown:
            return self.summary.summary_markdown
        return ""


class KnowledgePipeline:
    """
    AI 知识助手主流水线。

    使用示例：
        pipeline = KnowledgePipeline()
        result = pipeline.run("Python asyncio 并发编程最佳实践")
        print(result.final_content)

    面试描述：
        "KnowledgePipeline 是一个三阶段 AI 流水线：
        FetcherAgent 用 DuckDuckGo + requests + BeautifulSoup 抓取网页，
        SummarizerAgent 用 DeepSeek 生成结构化技术摘要（temperature=0.3），
        TranslatorAgent 进行专业技术文档翻译（temperature=0.1）。
        每个 Agent 职责单一，通过数据对象传递，任何阶段出错不影响其他阶段。"
    """

    def __init__(
        self,
        config: Optional[PipelineConfig] = None,
        client: Optional[OpenAI] = None,
    ):
        self.config = config or PipelineConfig()
        self.client = client or get_client()

        # 三个 Agent 共用同一个 DeepSeek 客户端（连接复用）
        self.fetcher = FetcherAgent(client=self.client)
        self.summarizer = SummarizerAgent(client=self.client)
        self.translator = TranslatorAgent(client=self.client)

    def run(self, query: str) -> PipelineResult:
        """
        执行完整知识抓取流水线。

        参数：
            query: 技术主题（如 "React Server Components 原理"）
                   或 URL（如 "https://react.dev/blog/..."）

        返回：
            PipelineResult 包含所有阶段结果和最终输出
        """
        t0 = time.monotonic()
        result = PipelineResult(query=query)

        console.print(Panel(
            f"[bold cyan]🚀 AI 知识助手流水线启动[/bold cyan]\n"
            f"查询: [yellow]{query}[/yellow]\n"
            f"配置: 抓取 {self.config.max_sources} 个来源 | "
            f"翻译: {'是' if self.config.translate else '否'} | "
            f"双语: {'是' if self.config.bilingual else '否'} | "
            f"保存: {'是' if self.config.save_output else '否'}",
            border_style="cyan",
        ))

        # ── 阶段 1：抓取 ─────────────────────────────────────────
        console.rule("[bold green]阶段 1/3：内容抓取")
        fetch_result = self.fetcher.fetch(
            query=query,
            max_sources=self.config.max_sources,
        )
        result.fetch = fetch_result

        if fetch_result.error:
            result.errors.append(f"抓取失败: {fetch_result.error}")
            console.print(f"[red]⚠️  抓取阶段出错，尝试继续...[/red]")

        if not fetch_result.raw_text:
            result.errors.append("抓取结果为空，终止流水线")
            result.elapsed_seconds = time.monotonic() - t0
            return result

        # ── 阶段 2：摘要 ─────────────────────────────────────────
        console.rule("[bold green]阶段 2/3：技术摘要")
        summary_result = self.summarizer.summarize(
            topic=query,
            raw_content=fetch_result.raw_text,
        )
        result.summary = summary_result

        if summary_result.error:
            result.errors.append(f"摘要失败: {summary_result.error}")

        if summary_result.key_concepts:
            console.print(
                f"  📚 识别到 {len(summary_result.key_concepts)} 个核心概念: "
                f"{', '.join(summary_result.key_concepts[:5])}"
            )

        # ── 阶段 3：翻译（可选）──────────────────────────────────
        if self.config.translate and summary_result.summary_markdown:
            console.rule("[bold green]阶段 3/3：技术翻译")
            translation_result = self.translator.translate(
                content=summary_result.summary_markdown,
                target_lang=self.config.target_lang,
                bilingual=self.config.bilingual,
            )
            result.translation = translation_result

            if translation_result.error:
                result.errors.append(f"翻译失败: {translation_result.error}")
        else:
            console.rule("[bold green]阶段 3/3：翻译（已跳过）")

        # ── 保存输出 ─────────────────────────────────────────────
        if self.config.save_output and result.final_content:
            result.output_file = self._save_output(result)
            console.print(f"\n  💾 已保存到: [cyan]{result.output_file}[/cyan]")

        result.elapsed_seconds = time.monotonic() - t0
        self._print_summary(result)

        return result

    def batch_run(self, queries: list[str]) -> list[PipelineResult]:
        """
        批量处理多个主题。

        面试说明：
            "目前是串行处理，保证 API 速率不超限。
            工程优化方向：asyncio + Semaphore 控制并发数（建议 2-3 个并发）。"
        """
        results = []
        for i, query in enumerate(queries, 1):
            console.print(f"\n[bold]{'='*60}[/bold]")
            console.print(f"[bold]批量任务 {i}/{len(queries)}[/bold]")
            result = self.run(query)
            results.append(result)
        return results

    def _save_output(self, result: PipelineResult) -> str:
        """保存结果为 Markdown 文件"""
        output_dir = Path(self.config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        topic_slug = "".join(c if c.isalnum() else "_" for c in result.query[:30])
        filename = f"{timestamp}_{topic_slug}.md"
        filepath = output_dir / filename

        header = (
            f"---\n"
            f"title: {result.query}\n"
            f"date: {datetime.now().isoformat()}\n"
            f"source: AI 知识助手（DeepSeek）\n"
            f"elapsed: {result.elapsed_seconds:.1f}s\n"
            f"---\n\n"
        )
        full_content = header + result.final_content

        # 双语模式：追加原始摘要
        if result.translation and result.translation.bilingual and result.summary:
            full_content += (
                f"\n\n---\n\n"
                f"## 原文摘要（未翻译）\n\n"
                f"{result.summary.summary_markdown}"
            )

        filepath.write_text(full_content, encoding="utf-8")
        return str(filepath)

    def _print_summary(self, result: PipelineResult):
        """打印执行摘要"""
        status = "✅ 成功" if result.success else "❌ 失败"
        lines = [
            f"[bold]{status}[/bold]",
            f"耗时: {result.elapsed_seconds:.1f}s",
            f"输出: {result.output_file or '未保存'}",
        ]
        if result.errors:
            lines.append(f"[yellow]警告: {' | '.join(result.errors)}[/yellow]")

        console.print(Panel(
            "\n".join(lines),
            title="执行摘要",
            border_style="green" if result.success else "red",
        ))

        if result.summary and result.summary.key_concepts:
            console.print(
                f"\n[bold cyan]核心概念：[/bold cyan]"
                + " | ".join(f"[yellow]{c}[/yellow]" for c in result.summary.key_concepts)
            )
