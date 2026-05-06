"""
knowledge_pipeline/llm_client.py
----------------------------------
DeepSeek LLM 客户端封装。

面试考点：
  1. 为什么用 OpenAI SDK 对接 DeepSeek？
     → DeepSeek 提供 OpenAI 兼容接口（base_url 换一下就行）
     → 这叫"OpenAI 兼容协议"，国内大多数模型都支持（Qwen、Yi、月之暗面等）
     → 一套代码，换个 base_url + api_key 就能切换模型

  2. DeepSeek 和 Claude 的功能差异
     → DeepSeek：没有内置 web_search/web_fetch 工具，需要自己实现
     → DeepSeek 也支持 Tool Use（function calling），但工具需要客户端执行
     → 面试说：所以我们自己实现了 FetcherAgent 的爬虫层

  3. 为什么封装而不直接用 openai.OpenAI？
     → 统一接口：后续切换 Qwen/Claude 只改这一个文件
     → 重试逻辑：一个地方统一处理 429 (Rate Limit) 错误
     → 面试加分：这是"适配器模式"（Adapter Pattern）

  4. 流式输出为什么重要？
     → DeepSeek 摘要/翻译长文时可能 30-60 秒
     → 非流式：等待期间没有任何输出，超时风险高
     → 流式：实时打印 token，用户知道在运行，体验好
"""

import os
import time
from typing import Iterator, Optional

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# 模型常量（面试时说出各模型的差异加分）
# deepseek-chat：通用对话模型，平衡速度和能力
# deepseek-reasoner：带 CoT 推理（类似 o1），复杂任务更准，但慢且贵
MODEL_CHAT = "deepseek-chat"
MODEL_REASONER = "deepseek-reasoner"  # 复杂推理任务可选用


def get_client() -> OpenAI:
    """
    获取 DeepSeek 客户端。

    关键点：DeepSeek 兼容 OpenAI 协议，只需换 base_url。
    面试说：这种兼容设计让我们的代码不绑定任何一家厂商。
    """
    api_key = os.getenv("DEEPSEEK_API_KEY")
    base_url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")

    if not api_key:
        raise ValueError(
            "DEEPSEEK_API_KEY 未设置。请在 .env 文件中配置：\n"
            "DEEPSEEK_API_KEY=sk-xxxxxxxx"
        )
    return OpenAI(api_key=api_key, base_url=base_url)


def chat(
    client: OpenAI,
    messages: list[dict],
    system: Optional[str] = None,
    model: str = MODEL_CHAT,
    max_tokens: int = 4096,
    temperature: float = 0.3,   # 技术摘要用低温度，减少"幻觉"
) -> str:
    """
    调用 DeepSeek 聊天接口，返回完整文本。

    参数：
        temperature: 0.0-1.0，越低越确定性，技术文档建议 0.1-0.3
            → 0.0：完全确定性（每次输出相同）
            → 0.7+：更有创意但可能不准确
            → 技术摘要选 0.3：略有灵活性但保持准确

    面试调优说明：
        - 摘要任务：temperature=0.3（准确优先）
        - 翻译任务：temperature=0.1（忠实原文）
        - 搜索关键词生成：temperature=0.5（多样性）
    """
    full_messages = []
    if system:
        full_messages.append({"role": "system", "content": system})
    full_messages.extend(messages)

    # 流式调用（收集所有 chunk 后返回完整文本）
    full_text = ""
    try:
        stream = client.chat.completions.create(
            model=model,
            messages=full_messages,
            max_tokens=max_tokens,
            temperature=temperature,
            stream=True,
        )
        for chunk in stream:
            delta = chunk.choices[0].delta
            if delta.content:
                full_text += delta.content
                print(delta.content, end="", flush=True)  # 实时打印（演示效果好）
        print()  # 换行
    except Exception as e:
        raise RuntimeError(f"DeepSeek 调用失败: {e}") from e

    return full_text


def chat_with_retry(
    client: OpenAI,
    messages: list[dict],
    system: Optional[str] = None,
    model: str = MODEL_CHAT,
    max_tokens: int = 4096,
    temperature: float = 0.3,
    max_retries: int = 3,
) -> str:
    """
    带重试的聊天接口，处理速率限制（429）和临时错误。

    面试考点：
        为什么需要重试？
        → DeepSeek 免费额度有 Rate Limit（每分钟请求数限制）
        → 指数退避（exponential backoff）：1s → 2s → 4s
        → 比固定等待更高效：轻负载时快速恢复，高负载时避免雪崩
    """
    last_error = None
    for attempt in range(max_retries):
        try:
            return chat(client, messages, system, model, max_tokens, temperature)
        except RuntimeError as e:
            last_error = e
            if "429" in str(e) or "rate limit" in str(e).lower():
                wait = 2 ** attempt  # 1, 2, 4 秒
                print(f"\n  ⏳ 速率限制，{wait}s 后重试（第 {attempt+1}/{max_retries} 次）...")
                time.sleep(wait)
            else:
                raise  # 非速率限制错误直接抛出
    raise RuntimeError(f"重试 {max_retries} 次后失败: {last_error}")
