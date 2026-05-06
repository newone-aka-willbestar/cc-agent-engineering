"""
knowledge_pipeline/summarizer.py
----------------------------------
SummarizerAgent：将抓取的原始技术内容提炼为结构化摘要。

面试核心技术点：
  1. Prompt Caching（成本优化）
     → system prompt 固定部分用 cache_control 缓存
     → 抓取的文档内容放在 messages 里（每次不同，不缓存）
     → 实际效果：系统提示 ~2000 tokens，缓存后节省 90% 成本

  2. 为什么 Summarizer 不用 web 工具？
     → 职责分离：Fetcher 负责获取，Summarizer 只做分析
     → 单一职责 = 更好的可测试性、更清晰的错误排查

  3. 输出结构设计（面试可展开说）
     → 核心概念：帮助快速理解技术边界
     → 代码示例：保留实际可用的代码片段（最有价值）
     → 最佳实践：企业落地最关心的内容
     → 适用场景：帮助判断是否值得深入学习

  4. max_tokens 设置策略
     → Summarizer 输出控制在 4000 tokens（约 3000 字），够用且不浪费
     → 用流式防止超时（内容较长时 30s 非流式容易超时）
"""

from dataclasses import dataclass, field

import anthropic

from knowledge_pipeline.claude_client import get_client, stream_text, MODEL_WORKER

# Summarizer 系统提示（这部分会被缓存，每次调用都命中缓存）
_SUMMARIZER_SYSTEM = """你是一名资深技术文档分析专家，专门为企业技术团队生成高质量技术摘要。

## 你的目标
将原始技术内容（可能混乱、重复、包含无关内容）提炼为结构清晰、直接可用的技术摘要。

## 输出格式（严格遵守）

```markdown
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
（如有）

## 适用场景
- ✅ [场景1]
- ✅ [场景2]
- ❌ [不适合的场景]

## 参考来源
- [来源标题](URL)
```

## 质量要求
- 代码示例必须保留原始格式，不得修改
- 技术术语保留英文（如 async/await, Promise, hook）
- 摘要长度：800-1500 字（含代码）
- 不要出现"根据文档"、"如上所述"等废话
- 如果原始内容质量差或信息不足，在概述后说明并尽力提取有价值信息
"""


@dataclass
class SummaryResult:
    """摘要结果"""
    topic: str
    summary_markdown: str       # 结构化 Markdown 摘要
    key_concepts: list[str] = field(default_factory=list)
    error: str = ""


class SummarizerAgent:
    """
    技术摘要 Agent。

    面试描述：
        "SummarizerAgent 接收 FetcherAgent 的原始文本，使用 Prompt Caching
        缓存固定的系统提示词（节省 90% token 成本），对内容进行结构化提炼。
        输出标准 Markdown 格式，可直接放入知识库或企业内网文档系统。"
    """

    def __init__(self, client: anthropic.Anthropic = None):
        self.client = client or get_client()

    def summarize(self, topic: str, raw_content: str) -> SummaryResult:
        """
        将原始内容生成结构化技术摘要。

        参数：
            topic: 技术主题（用于标题）
            raw_content: FetcherAgent 返回的原始文本

        面试加分点：
            说明 cache_control 在哪里起作用：
            - system 里的 _SUMMARIZER_SYSTEM 会被缓存（每次命中）
            - messages 里的 raw_content 每次不同，不缓存
        """
        print(f"\n📝 SummarizerAgent 开始摘要: {topic[:50]}...")

        if not raw_content.strip():
            return SummaryResult(
                topic=topic,
                summary_markdown="",
                error="原始内容为空，无法生成摘要",
            )

        # 内容太长时截断（防止超出 context window）
        # 实际工程中可以用 chunking 策略分段处理
        MAX_CONTENT_CHARS = 80000  # ~20000 tokens
        if len(raw_content) > MAX_CONTENT_CHARS:
            raw_content = raw_content[:MAX_CONTENT_CHARS] + "\n\n[...内容已截断...]"
            print(f"  ⚠️  内容超长，已截断至 {MAX_CONTENT_CHARS} 字符")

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
            summary = stream_text(
                client=self.client,
                system=_SUMMARIZER_SYSTEM,
                messages=messages,
                model=MODEL_WORKER,
                max_tokens=4096,
                use_cache=True,   # 开启 prompt caching（system 被缓存）
            )

            print(f"  ✅ 摘要完成，{len(summary)} 字符")

            return SummaryResult(
                topic=topic,
                summary_markdown=summary,
                key_concepts=self._extract_concepts(summary),
            )

        except Exception as e:
            print(f"  ❌ 摘要失败: {e}")
            return SummaryResult(
                topic=topic,
                summary_markdown="",
                error=str(e),
            )

    def _extract_concepts(self, markdown: str) -> list[str]:
        """从摘要中提取核心概念列表（简单解析）"""
        concepts = []
        in_concepts = False
        for line in markdown.split("\n"):
            if "## 核心概念" in line:
                in_concepts = True
                continue
            if in_concepts and line.startswith("## "):
                break
            if in_concepts and line.startswith("- **"):
                concept = line.split("**")[1] if "**" in line else ""
                if concept:
                    concepts.append(concept)
        return concepts
