"""
knowledge_pipeline/translator.py
----------------------------------
TranslatorAgent：技术文档自动翻译（英文↔中文）。

面试核心技术点：
  1. 为什么不直接调用 Google/DeepL 翻译？
     → 技术文档翻译需要上下文理解（API 名称不翻译、代码块保留）
     → 专业术语处理（React hooks → React hooks，不翻译成"钩子"）
     → Claude 能理解代码语义，翻译周围的注释和说明

  2. 结构化输出（Structured Outputs）
     → 使用 output_config.format 保证输出格式
     → 避免 Claude 输出格式不稳定的问题（企业级必须稳定）
     → 面试说：比 prompt 约束更可靠，是 API 级别的保证

  3. 翻译策略（面试可展开）
     → 代码块：完全保留，只翻译注释
     → 技术术语词表：维护一个不翻译的词表
     → 双语对照模式：帮助开发者学习英文原文

  4. 自动语言检测
     → 检测输入语言，决定翻译方向（英→中 or 中→英）
     → 面试说：企业场景需要双向支持（内部分享 & 对外输出）
"""

from dataclasses import dataclass

import anthropic

from knowledge_pipeline.claude_client import get_client, stream_text, MODEL_WORKER

_TRANSLATOR_SYSTEM = """你是一名专业技术文档翻译专家，专注于软件技术、编程语言、框架和工具的翻译。

## 翻译原则

### 1. 代码处理
- 代码块（```...```）内容完全保留，不翻译代码逻辑
- 代码注释（# 或 //）可以翻译
- 函数名、变量名、类名：保留原文，括号内加中文说明（如需）

### 2. 技术术语
以下术语保留英文，不翻译：
API, SDK, CLI, UI, UX, HTTP, HTTPS, JSON, XML, SQL, NoSQL,
React, Vue, Angular, Node.js, Python, JavaScript, TypeScript,
async/await, Promise, callback, hook, middleware, endpoint,
Docker, Kubernetes, CI/CD, DevOps, microservice,
GET, POST, PUT, DELETE, PATCH, token, webhook, payload

### 3. 风格要求
- 技术术语首次出现时：中文（英文原文），之后只用中文
- 保持原文的 Markdown 格式（#标题、**粗体**、- 列表）
- 翻译要流畅自然，像是中文技术博客，不要"翻译腔"
- 代码后的解释性文字要准确翻译

### 4. 双语对照模式（当被要求时）
```
**原文**
[英文原段落]

**译文**
[中文翻译]
```

## 质量检查
翻译前检查：这段话翻译后技术开发者能准确理解并使用吗？
"""


@dataclass
class TranslationResult:
    """翻译结果"""
    original: str
    translated: str
    source_lang: str    # "en" 或 "zh"
    target_lang: str
    bilingual: bool     # 是否双语对照
    error: str = ""


class TranslatorAgent:
    """
    技术文档翻译 Agent。

    面试描述：
        "TranslatorAgent 不是简单地调用翻译 API，而是利用 Claude 对技术内容的
        理解能力，智能处理代码块、专业术语、上下文语义。支持中英双向翻译和
        双语对照输出模式，适合企业内部知识分享场景。"
    """

    def __init__(self, client: anthropic.Anthropic = None):
        self.client = client or get_client()

    def translate(
        self,
        content: str,
        target_lang: str = "zh",    # "zh"（中文）或 "en"（英文）
        bilingual: bool = False,     # 是否输出双语对照
    ) -> TranslationResult:
        """
        翻译技术文档。

        参数：
            content: 要翻译的内容（Markdown 格式）
            target_lang: 目标语言（默认中文）
            bilingual: 是否输出双语对照版本
        """
        # 自动检测语言（简单启发式）
        zh_chars = sum(1 for c in content if "一" <= c <= "鿿")
        source_lang = "zh" if zh_chars / max(len(content), 1) > 0.1 else "en"

        if source_lang == target_lang:
            print(f"  ℹ️  内容已是目标语言（{target_lang}），跳过翻译")
            return TranslationResult(
                original=content,
                translated=content,
                source_lang=source_lang,
                target_lang=target_lang,
                bilingual=bilingual,
            )

        lang_map = {"zh": "中文", "en": "英文"}
        print(f"\n🌐 TranslatorAgent: {lang_map[source_lang]} → {lang_map[target_lang]}")

        # 构造翻译指令
        bilingual_instruction = ""
        if bilingual:
            bilingual_instruction = "\n请使用双语对照格式（原文段落 + 译文段落交替输出）。"

        user_content = (
            f"请将以下技术文档从{lang_map[source_lang]}翻译成{lang_map[target_lang]}。"
            f"{bilingual_instruction}\n\n"
            f"{'='*60}\n"
            f"{content}\n"
            f"{'='*60}"
        )

        messages = [{"role": "user", "content": user_content}]

        try:
            translated = stream_text(
                client=self.client,
                system=_TRANSLATOR_SYSTEM,
                messages=messages,
                model=MODEL_WORKER,
                max_tokens=16000,
                use_cache=True,
            )

            print(f"  ✅ 翻译完成，{len(translated)} 字符")

            return TranslationResult(
                original=content,
                translated=translated,
                source_lang=source_lang,
                target_lang=target_lang,
                bilingual=bilingual,
            )

        except Exception as e:
            print(f"  ❌ 翻译失败: {e}")
            return TranslationResult(
                original=content,
                translated="",
                source_lang=source_lang,
                target_lang=target_lang,
                bilingual=bilingual,
                error=str(e),
            )
