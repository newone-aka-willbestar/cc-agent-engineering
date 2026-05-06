"""
knowledge_pipeline/fetcher.py
------------------------------
FetcherAgent：搜索 + 抓取技术内容。

技术栈：
  - DuckDuckGo Search API（免费，无需 Key）→ 搜索相关 URL
  - requests + BeautifulSoup → 抓取网页正文
  - DeepSeek → 从原始 HTML 提炼关键内容（可选二次精炼）

面试对比说明（这是重点）：
  ┌────────────────────────────────────────────────────────┐
  │         方案对比                                        │
  ├────────────────┬───────────────────────────────────────┤
  │  Claude 版     │  DeepSeek 版（当前）                   │
  ├────────────────┼───────────────────────────────────────┤
  │  web_search 工具│  DuckDuckGo Python 库（免费）          │
  │  web_fetch 工具 │  requests + BeautifulSoup（自己写）    │
  │  Anthropic 执行 │  本地执行（可控、可调试）              │
  │  无法定制过滤   │  可自定义过滤规则（噪声清洗）          │
  │  有内置缓存     │  需自己实现缓存（可加 diskcache）      │
  └────────────────┴───────────────────────────────────────┘

  → 两种方案各有优劣，面试时说"我做了技术选型权衡"是加分项

关键技术点：
  1. DuckDuckGo：不需要 API Key，适合原型开发和低成本部署
  2. BeautifulSoup：解析 HTML，提取正文（过滤导航、广告等噪声）
  3. User-Agent 模拟：防止被目标网站识别为爬虫
  4. 超时控制：防止某个慢网站阻塞整个流程
  5. 内容清洗：去掉 script/style，只保留有意义的文本
"""

import re
import time
from dataclasses import dataclass, field
from typing import Optional
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup
from openai import OpenAI

from knowledge_pipeline.llm_client import get_client

# HTTP 请求头（模拟真实浏览器，减少被反爬的概率）
_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
}

# 抓取时跳过的域名（通常需要登录或反爬很强）
_SKIP_DOMAINS = {
    "twitter.com", "x.com", "facebook.com", "instagram.com",
    "linkedin.com", "zhihu.com",  # 知乎反爬严格
    "weixin.qq.com",              # 微信限制外部访问
}


@dataclass
class PageContent:
    """单个网页的抓取结果"""
    url: str
    title: str
    text: str           # 清洗后的正文
    word_count: int
    error: str = ""

    @property
    def success(self) -> bool:
        return not self.error and bool(self.text)


@dataclass
class FetchResult:
    """整体抓取结果（供 SummarizerAgent 使用）"""
    query: str
    pages: list[PageContent] = field(default_factory=list)
    raw_text: str = ""      # 所有页面内容拼接（主要传给下游 Agent）
    error: str = ""

    @property
    def success(self) -> bool:
        return bool(self.raw_text)


class FetcherAgent:
    """
    网页抓取 Agent。

    工作流程：
        1. search()  → DuckDuckGo 搜索，得到 URL 列表
        2. fetch_url() → 逐个抓取 URL，解析正文
        3. 拼接所有内容，交给 SummarizerAgent

    面试描述：
        "FetcherAgent 使用 DuckDuckGo 无 Key 搜索获取相关技术页面，
        用 requests + BeautifulSoup 抓取并清洗正文内容。
        相比依赖特定 LLM 厂商的工具，这种实现更可控、成本更低，
        也方便后续加入缓存、并发等优化。"
    """

    def __init__(self, client: Optional[OpenAI] = None):
        self.client = client or get_client()
        self.session = requests.Session()
        self.session.headers.update(_HEADERS)

    def search(self, query: str, max_results: int = 5) -> list[str]:
        """
        用 DuckDuckGo 搜索，返回 URL 列表。

        面试说明：
            DuckDuckGo 不需要 API Key，适合快速原型。
            生产环境可以换成 Bing Search API 或 Google Custom Search
            （付费但更稳定、结果更好）。
        """
        try:
            from duckduckgo_search import DDGS
            with DDGS() as ddgs:
                results = list(ddgs.text(
                    query,
                    max_results=max_results,
                    region="cn-zh",    # 中文区域结果
                ))
            urls = [r["href"] for r in results if r.get("href")]
            print(f"  🔎 搜索 '{query[:40]}' → {len(urls)} 个结果")
            return urls
        except Exception as e:
            print(f"  ⚠️  DuckDuckGo 搜索失败: {e}")
            return []

    def fetch_url(self, url: str, timeout: int = 10) -> PageContent:
        """
        抓取单个 URL 的正文内容。

        面试技术点：
            1. BeautifulSoup 解析流程：
               HTML → 去掉 script/style → 提取 <article>/<main>/<p>
               → 清理空白 → 得到干净文本
            2. 为什么优先选 <article>/<main>？
               → 这些标签是 HTML5 语义化标签，通常包含页面主体内容
               → 能有效过滤掉导航栏、侧边栏、页脚等噪声
            3. lxml vs html.parser？
               → lxml 速度更快、容错更好（推荐生产环境用）
               → html.parser 是 Python 内置，不需要额外安装
        """
        # 检查是否需要跳过
        domain = urlparse(url).netloc.replace("www.", "")
        if domain in _SKIP_DOMAINS:
            return PageContent(url=url, title="", text="", word_count=0,
                               error=f"跳过受限域名: {domain}")

        try:
            resp = self.session.get(url, timeout=timeout, allow_redirects=True)
            resp.raise_for_status()
            resp.encoding = resp.apparent_encoding or "utf-8"

            soup = BeautifulSoup(resp.text, "lxml")

            # 提取标题
            title = ""
            if soup.title:
                title = soup.title.get_text(strip=True)

            # 删除噪声标签（script、style、广告 div 等）
            for tag in soup(["script", "style", "nav", "footer",
                              "header", "aside", "iframe", "noscript"]):
                tag.decompose()

            # 优先提取语义化内容区域
            content_area = (
                soup.find("article")
                or soup.find("main")
                or soup.find(class_=re.compile(r"content|article|post|entry", re.I))
                or soup.find("body")
            )

            if content_area:
                # 提取段落文本，过滤掉太短的行（通常是导航按钮等）
                paragraphs = []
                for elem in content_area.find_all(["p", "h1", "h2", "h3",
                                                    "h4", "li", "pre", "code"]):
                    text = elem.get_text(separator=" ", strip=True)
                    if len(text) > 20:  # 过滤极短文本
                        paragraphs.append(text)
                text = "\n\n".join(paragraphs)
            else:
                text = soup.get_text(separator="\n", strip=True)

            # 清理多余空行
            text = re.sub(r"\n{3,}", "\n\n", text).strip()

            # 截断太长的内容（单页最多 15000 字符 ≈ 3750 tokens）
            MAX_CHARS = 15000
            if len(text) > MAX_CHARS:
                text = text[:MAX_CHARS] + "\n\n[...内容已截断...]"

            return PageContent(
                url=url,
                title=title,
                text=text,
                word_count=len(text),
            )

        except requests.exceptions.Timeout:
            return PageContent(url=url, title="", text="", word_count=0,
                               error=f"请求超时（>{timeout}s）")
        except requests.exceptions.HTTPError as e:
            return PageContent(url=url, title="", text="", word_count=0,
                               error=f"HTTP {e.response.status_code}")
        except Exception as e:
            return PageContent(url=url, title="", text="", word_count=0,
                               error=str(e)[:100])

    def fetch(self, query: str, max_sources: int = 3) -> FetchResult:
        """
        搜索 + 抓取，返回整合后的 FetchResult。

        参数：
            query: 技术主题（如 "Python asyncio 教程"）或 URL
            max_sources: 最多抓几个来源（越多越贵，内容越全）

        面试说明：
            max_sources=3 是经验值：
            - 1个来源：内容可能片面
            - 3个来源：覆盖度够用，成本可控
            - 5+个来源：内容重复，token 浪费
        """
        print(f"\n🔍 FetcherAgent 开始: {query[:60]}...")

        # 判断是 URL 还是主题词
        if query.startswith(("http://", "https://")):
            urls = [query]
        else:
            # 搜索多获取一些，因为有些 URL 可能抓取失败
            urls = self.search(query, max_results=max_sources + 2)

        if not urls:
            return FetchResult(query=query, error="搜索无结果，请检查网络或换个关键词")

        # 逐个抓取（加延迟，减少被封风险）
        pages = []
        successful = 0
        for url in urls[:max_sources + 2]:
            if successful >= max_sources:
                break
            print(f"  📄 抓取: {url[:70]}...")
            page = self.fetch_url(url)
            pages.append(page)
            if page.success:
                successful += 1
                print(f"     ✅ {page.word_count} 字符 | {page.title[:40]}")
            else:
                print(f"     ❌ {page.error}")
            time.sleep(0.5)  # 礼貌延迟，避免对目标站造成压力

        # 拼接成一个大文本，供下游 Agent 处理
        parts = []
        for i, page in enumerate(pages, 1):
            if page.success:
                parts.append(
                    f"### 来源 {i}：{page.title}\n"
                    f"URL: {page.url}\n\n"
                    f"{page.text}\n\n{'─'*60}"
                )

        raw_text = "\n\n".join(parts)
        print(f"  ✅ 共抓取 {successful}/{len(urls[:max_sources+2])} 个来源，"
              f"{len(raw_text)} 字符")

        return FetchResult(
            query=query,
            pages=pages,
            raw_text=raw_text,
            error="" if raw_text else "所有来源均抓取失败",
        )
