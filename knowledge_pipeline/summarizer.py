"""
knowledge_pipeline/summarizer.py
----------------------------------
SummarizerAgent：将抓取的原始技术内容提炼为结构化摘要。

面试核心技术点：

  1. 为什么 temperature=0.3？
     → 技术摘要要求准确性 > 创意性
     → 0.0 完全确定，但有时太死板
     → 0.3 略有变化，适应不同内容，但不会乱说

  2. System Prompt 设计原则（面试可展开）
     → 角色定义："你是X"比"请帮我"效果好
     → 格式约束：给出 Markdown 模板，输出更稳定
     → 质量标准：明确说"不要出现XX废话"
     → 这是 Prompt Engineering 的基本功

  3. 内容截断策略
     → 问题：原始内容可能有 30000+ 字符，超出 DeepSeek 单次上限
     → 方案1（当前）：硬截断 + 提示 Claude
     → 方案2（进阶）：Map-Reduce，分段摘要再合并
     → 面试说："目前用截断，后续可以用 Map-Reduce 策略处理超长文档"

  4. DeepSeek context 上限
     → deepseek-chat：最大 64K tokens 输入
     → 实际安全限制：~40000 字符输入（留 output 空间）
     → 我们用 30000 字符 ≈ 7500 tokens，很安全
"""

from dataclasses import dataclass, field
from typing import Optional

from openai import OpenAI

from knowledge_pipeline.llm_client import get_client, chat_with_retry, MODEL_CHAT

_SUMMARIZER_SYSTEM = """你是一名资深技术文档分析专家，专门为企业技术团队生成高质量技术摘要。

## 你的目标
将原始技术内容（可能混乱、重复、包含无关内容）提炼为结构清晰、直接可用的技术摘要。

## 输出格式（严格遵守 Markdown）

# 技术摘要：[技术名称]

## 概述
[2-3 句话说明这是什么技术、解决什么问题、适合什么场景]

## 核心概念
- **[概念1]**：[简短解释]
- **[概念2]**：[简短解释]
（3-6 个核心概念）

## 关键 API / 用法

```[语言]
[最重要的代码示例，保留原始代码，不要改动]
```

## 最佳实践
1. [实践1]
2. [实践2]
（3-5 条）

## 注意事项 / 常见陷阱
- ⚠️ [注意1]
- ⚠️ [注意2]

## 适用场景
- ✅ [场景1]
- ✅ [场景2]
- ❌ [不适合的场景]

## 参考来源
- [来源标题](URL)

---

## 质量要求
- 代码示例必须保留原始格式，不得修改
- 技术术语保留英文（如 async/await, Promise, hook）
- 摘要长度：800-1500 字（含代码）
- 禁止出现"根据文档"、"如上所述"、"综上所述"等废话
- 如果原始内容质量差或信息不足，在概述后说明并尽力提取有价值信息"""


@dataclass
class SummaryResult:
    """摘要结果"""
    topic: str
    summary_markdown: str
    key_concepts: list[str] = field(default_factory=list)
    error: str = ""

    @property
    def success(self) -> bool:
        return bool(self.summary_markdown) and not self.error


class SummarizerAgent:
    """
    技术摘要 Agent。

    面试描述：
        "SummarizerAgent 接收 FetcherAgent 抓取的原始文本，
        通过精心设计的 System Prompt 让 DeepSeek 生成结构化 Markdown 摘要。
        关键设计：低 temperature（0.3）保证准确性，流式输出确保不超时，
        内容截断防止超出 token 上限。"
    """

    def __init__(self, client: Optional[OpenAI] = None):
        self.client = client or get_client()

    def summarize(self, topic: str, raw_content: str) -> SummaryResult:
        """
        将原始内容生成结构化技术摘要。

        参数：
            topic: 技术主题（用于摘要标题）
            raw_content: FetcherAgent 返回的原始文本
        """
        print(f"\n📝 SummarizerAgent 开始: {topic[:50]}...")

        if not raw_content.strip():
            return SummaryResult(
                topic=topic,
                summary_markdown="",
                error="原始内容为空，无法生成摘要",
            )

        # 内容截断（防止超出 token 上限）
        # 面试说：30000 字符 ≈ 7500 tokens，加上 system prompt 约 10000 tokens
        # DeepSeek 支持 64K tokens，我们只用了 ~15%，非常安全
        MAX_CHARS = 30000
        if len(raw_content) > MAX_CHARS:
            raw_content = raw_content[:MAX_CHARS] + "\n\n[...内容较长，已截取前段...]"
            print(f"  ⚠️  内容超长，已截断至 {MAX_CHARS} 字符")

        messages = [
            {
                "role": "user",
                "content": (
                    f"请为以下关于「{topic}」的技术内容生成结构化摘要：\n\n"
                    f"{'='*60}\n"
                    f"{raw_content}\n"
                    f"{'='*60}"
                ),
            }
        ]

        try:
            print("  🤖 DeepSeek 生成摘要中（流式输出）：")
            print("  " + "─" * 50)
            summary = chat_with_retry(
                client=self.client,
                messages=messages,
                system=_SUMMARIZER_SYSTEM,
                model=MODEL_CHAT,
                max_tokens=4096,
                temperature=0.3,  # 技术摘要：准确优先
            )
            print("  " + "─" * 50)
            print(f"  ✅ 摘要完成，{len(summary)} 字符")

            return SummaryResult(
                topic=topic,
                summary_markdown=summary,
                key_concepts=self._extract_concepts(summary),
            )

        except Exception as e:
            print(f"  ❌ 摘要失败: {e}")
            return SummaryResult(topic=topic, summary_markdown="", error=str(e))

    def _extract_concepts(self, markdown: str) -> list[str]:
        """从摘要 Markdown 中提取核心概念列表"""
        concepts = []
        in_concepts = False
        for line in markdown.split("\n"):
            if "## 核心概念" in line:
                in_concepts = True
                continue
            if in_concepts and line.startswith("## "):
                break
            if in_concepts and "**" in line:
                # 提取 **概念名** 格式
                parts = line.split("**")
                if len(parts) >= 2:
                    concepts.append(parts[1])
        return concepts[:6]  # 最多返回 6 个
