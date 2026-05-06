"""
knowledge_pipeline/
-------------------
企业 AI 知识助手流水线。

面试要点：
  - 多 Agent 协作：Orchestrator 协调 Fetcher / Summarizer / Translator
  - Claude 服务端工具：web_search + web_fetch（不需要自己写爬虫）
  - Prompt Caching：系统提示词缓存，降低 90% 重复调用成本
  - 流式输出：stream=True 防止长请求超时
  - 结构化输出：Pydantic 模型保证输出格式稳定
"""

from knowledge_pipeline.pipeline import KnowledgePipeline

__all__ = ["KnowledgePipeline"]
