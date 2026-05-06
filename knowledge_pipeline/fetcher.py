"""
knowledge_pipeline/fetcher.py
------------------------------
FetcherAgent：负责从网络抓取技术文档/博客内容。

核心技术亮点（面试必说）：
  1. 使用 Claude 服务端工具 web_search_20260209 + web_fetch_20260209
     → 不需要自己写爬虫、处理反爬、解析 HTML
     → Claude 直接搜索并返回清洁的文本内容
     → Dynamic Filtering：Claude 写代码过滤搜索结果，减少无用 token

  2. 为什么不用 requests + BeautifulSoup？
     → 需要处理 JS 渲染、反爬机制、编码问题
     → Claude 的 web_fetch 内置处理这些，工程成本更低
     → 企业场景：稳定性 > 灵活性

  3. 工具声明（type 版本号很重要）：
     → web_search_20260209 比旧版多了 Dynamic Filtering
     → 这意味着 Claude 会自动写代码过滤结果，节省 context window

  4. 多 URL 并发策略：
     → 单次 stream 调用可以让 Claude 串行 fetch 多个 URL
     → 企业级改进：可改为 asyncio 并发（面试加分点）
"""

from dataclasses import dataclass

import anthropic

from knowledge_pipeline.claude_client import get_client, call_with_tools, MODEL_WORKER

# Claude 服务端工具声明（不需要自己实现，Anthropic 服务器执行）
WEB_TOOLS = [
    {
        "type": "web_search_20260209",
        "name": "web_search",
        # 注意：服务端工具不需要 input_schema，Claude 知道如何调用
    },
    {
        "type": "web_fetch_20260209",
        "name": "web_fetch",
    },
]

_FETCHER_SYSTEM = """你是一个专业的技术内容抓取 Agent。

## 你的职责
给定技术主题或 URL 列表，从网络抓取相关的技术文档、博客、官方文档内容。

## 工作流程
1. 如果给的是主题词（如 "React hooks 最佳实践"）：
   - 先用 web_search 搜索 3-5 个高质量来源
   - 选择官方文档、知名技术博客（Medium、Dev.to、官方站点）
   - 再用 web_fetch 逐一抓取

2. 如果给的是具体 URL：
   - 直接用 web_fetch 抓取每个 URL

## 输出格式
对每个来源，输出：
```
### 来源 N：[标题]
URL: <url>
抓取时间: <datetime>

[原始内容的完整关键部分，保留代码块、API 定义、重要说明]

---
```

## 注意事项
- 保留所有代码示例（原样保留，不要修改）
- 保留 API 名称、函数签名、配置项
- 过滤掉导航栏、广告、版权声明等无关内容
- 如果内容超长，优先保留技术核心部分
"""


@dataclass
class FetchResult:
    """抓取结果"""
    query: str                  # 原始查询（主题或 URL）
    sources: list[dict]         # [{title, url, content}]
    raw_text: str               # 完整原始文本（供后续 Agent 使用）
    error: str = ""


class FetcherAgent:
    """
    网页抓取 Agent。

    面试描述：
        "FetcherAgent 使用 Claude 的内置 web_search 和 web_fetch 工具，
        无需自己维护爬虫基础设施。Dynamic Filtering 让 Claude 自动写代码
        过滤搜索结果，只保留相关内容，节省 context window 用量。"
    """

    def __init__(self, client: anthropic.Anthropic = None):
        self.client = client or get_client()

    def fetch(self, query: str, max_sources: int = 3) -> FetchResult:
        """
        抓取技术内容。

        参数：
            query: 技术主题（如 "Python asyncio 教程"）或 URL（如 "https://docs.python.org/..."）
            max_sources: 最多抓取几个来源（控制成本）

        返回：
            FetchResult 包含所有抓取到的内容
        """
        print(f"\n🔍 FetcherAgent 开始抓取: {query[:60]}...")

        # 构造用户消息
        if query.startswith("http"):
            user_content = f"请抓取以下 URL 的技术内容（最多 {max_sources} 个）：\n{query}"
        else:
            user_content = (
                f"请搜索并抓取关于「{query}」的技术文档或博客（最多 {max_sources} 个来源）。\n"
                f"优先选择官方文档、权威技术博客。"
            )

        messages = [{"role": "user", "content": user_content}]

        try:
            raw_text, _ = call_with_tools(
                client=self.client,
                system=_FETCHER_SYSTEM,
                messages=messages,
                tools=WEB_TOOLS,
                model=MODEL_WORKER,
                max_tokens=64000,  # 抓取内容可能很长，需要大 token 预算
            )

            print(f"  ✅ 抓取完成，获取 {len(raw_text)} 字符")

            return FetchResult(
                query=query,
                sources=[],  # 简化：完整实现可解析 sources 列表
                raw_text=raw_text,
            )

        except Exception as e:
            print(f"  ❌ 抓取失败: {e}")
            return FetchResult(
                query=query,
                sources=[],
                raw_text="",
                error=str(e),
            )
