"""
knowledge_pipeline/claude_client.py
------------------------------------
封装 Anthropic SDK 客户端。

面试考点：
  1. 为什么用 claude-sonnet-4-6 而不是 opus？
     → 企业落地首选性价比：Sonnet 速度快、成本低，适合高频调用
     → 面试说：opus 用于 orchestrator 复杂推理，sonnet 用于 summarizer/translator

  2. Prompt Caching 怎么用？
     → cache_control: {type: "ephemeral"} 放在 system 最后一个文本块
     → 首次请求写缓存（cache_creation_input_tokens），后续命中（cache_read_input_tokens）
     → 缓存命中费用只有原价的 10%，写缓存是 125%，回本只需 2 次命中

  3. 为什么要流式输出？
     → 防止长请求触发 SDK HTTP 超时（默认 10min，但网络超时更早）
     → 用 stream.get_final_message() 获取完整结果

  4. 什么时候用 adaptive thinking？
     → Orchestrator 这类需要复杂推理的 Agent 才开
     → Summarizer/Translator 不需要，节省 token
"""

import os
from typing import Optional

import anthropic
from dotenv import load_dotenv

load_dotenv()


def get_client() -> anthropic.Anthropic:
    """获取 Anthropic 客户端（单例，从环境变量读 API Key）"""
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise ValueError(
            "ANTHROPIC_API_KEY 未设置。请在 .env 文件中配置：\n"
            "ANTHROPIC_API_KEY=sk-ant-xxxxxxxx"
        )
    return anthropic.Anthropic(api_key=api_key)


# 模型常量（面试时能说出各模型差异加分）
MODEL_ORCHESTRATOR = "claude-opus-4-7"   # 最强推理，用于任务协调
MODEL_WORKER = "claude-sonnet-4-6"       # 速度快成本低，用于执行任务


def stream_text(
    client: anthropic.Anthropic,
    system: str,
    messages: list[dict],
    model: str = MODEL_WORKER,
    max_tokens: int = 16000,
    use_cache: bool = True,
    tools: Optional[list] = None,
) -> str:
    """
    流式调用 Claude，返回完整文本。

    参数：
        use_cache: 是否启用 Prompt Caching（system prompt > 1024 tokens 时有效）
        tools: 传入时启用 tool use（如 web_search, web_fetch）

    面试要点：
        - 流式 + get_final_message() 是工程最佳实践
        - cache_control 放在 system 的最后一个文本块
        - tools 是 Claude 服务端工具，不需要自己实现执行逻辑
    """
    # 构造带缓存标记的 system（工程级写法）
    if use_cache:
        system_blocks = [
            {
                "type": "text",
                "text": system,
                "cache_control": {"type": "ephemeral"},  # 缓存整个 system prompt
            }
        ]
    else:
        system_blocks = system

    # 构造请求参数
    create_kwargs = dict(
        model=model,
        max_tokens=max_tokens,
        system=system_blocks,
        messages=messages,
    )
    if tools:
        create_kwargs["tools"] = tools

    # 流式调用，防止超时
    with client.messages.stream(**create_kwargs) as stream:
        final = stream.get_final_message()

    # 拼接所有 text 块
    result_parts = []
    for block in final.content:
        if hasattr(block, "text"):
            result_parts.append(block.text)

    # 打印缓存效果（调试/演示用）
    usage = final.usage
    if hasattr(usage, "cache_read_input_tokens") and usage.cache_read_input_tokens:
        print(
            f"  💰 缓存命中 {usage.cache_read_input_tokens} tokens "
            f"（节省 ~{usage.cache_read_input_tokens * 0.9:.0f} tokens 费用）"
        )

    return "\n".join(result_parts)


def call_with_tools(
    client: anthropic.Anthropic,
    system: str,
    messages: list[dict],
    tools: list[dict],
    model: str = MODEL_WORKER,
    max_tokens: int = 64000,
) -> tuple[str, list[dict]]:
    """
    调用 Claude 并执行 tool use 循环，直到 stop_reason == end_turn。

    返回 (最终文本, 完整消息历史)

    面试考点：
        - 为什么循环？因为 Claude 可能调用多次工具（先 search 再 fetch）
        - pause_turn：服务端工具循环超过 10 次时返回，需要重新发送继续
        - tool_result 要回传给 Claude，它才能基于结果继续推理
    """
    system_blocks = [
        {
            "type": "text",
            "text": system,
            "cache_control": {"type": "ephemeral"},
        }
    ]

    current_messages = list(messages)
    full_text_parts = []
    max_continuations = 5  # 防止无限循环

    for _ in range(max_continuations):
        with client.messages.stream(
            model=model,
            max_tokens=max_tokens,
            system=system_blocks,
            messages=current_messages,
            tools=tools,
        ) as stream:
            response = stream.get_final_message()

        # 收集本轮文本
        for block in response.content:
            if hasattr(block, "text") and block.text:
                full_text_parts.append(block.text)

        if response.stop_reason == "end_turn":
            break

        # pause_turn：服务端工具轮次超限，继续发送
        if response.stop_reason == "pause_turn":
            current_messages = [
                {"role": "user", "content": messages[0]["content"]},
                {"role": "assistant", "content": response.content},
            ]
            continue

        # tool_use：Claude 请求工具，但对服务端工具（web_search/web_fetch）
        # Anthropic 服务器自动执行，不需要我们处理
        if response.stop_reason == "tool_use":
            current_messages = [
                {"role": "user", "content": messages[0]["content"]},
                {"role": "assistant", "content": response.content},
            ]
            continue

        break

    return "\n".join(full_text_parts), current_messages
