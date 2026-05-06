"""
knowledge_pipeline/
-------------------
企业 AI 知识助手流水线（DeepSeek 版）。

面试要点：
  - 多 Agent 协作：KnowledgePipeline 协调 Fetcher / Summarizer / Translator
  - DuckDuckGo + requests + BeautifulSoup：无 Key 搜索 + 自定义爬虫
  - DeepSeek OpenAI 兼容协议：同一套代码换 base_url 即可切换模型厂商
  - 流式输出：stream=True 防止长请求超时，用户实时看到生成过程
  - temperature 分级调优：摘要 0.3（准确）、翻译 0.1（忠实）
"""

from knowledge_pipeline.pipeline import KnowledgePipeline

__all__ = ["KnowledgePipeline"]
