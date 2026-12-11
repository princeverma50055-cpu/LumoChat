from __future__ import annotations

import asyncio
import html
import logging
import os
import re
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qs, quote_plus, unquote, urlparse

import httpx

from app.net.safe_fetch import SSRFBlockedError, safe_fetch_text, validate_and_resolve_url
from app.schemas.search_code import SearchResultItem

logger = logging.getLogger("lumo.search.engine")
SEARXNG_BASE_URL = (
    os.getenv("LUMO_SEARXNG_URL", "").strip()
    or os.getenv("LUMO_SEARXNG_BASE_URL", "").strip()
)
URL_RE = re.compile(
    r"https?://[^\s\"'<>]+|\b(?:[a-z0-9-]+\.)+(?:in|com|org|io|ai|dev|net|app)(?:/[^\s\"'<>]*)?",
    re.I,
)
_DDG_LINK_RE = re.compile(
    r'<a[^>]*class="[^"]*result__a[^"]*"[^>]*href="([^"]+)"[^>]*>(.*?)</a>',
    re.I | re.S,
)
_DDG_SNIPPET_RE = re.compile(
    r'<a[^>]*class="[^"]*result__snippet[^"]*"[^>]*>(.*?)</a>|<div[^>]*class="[^"]*result__snippet[^"]*"[^>]*>(.*?)</div>',
    re.I | re.S,
)


class LumoSearchEngine:
    """
    SSRF-hardened multi-provider web search engine.
    Search Cascade:
      1. Self-hosted SearXNG (when LUMO_SEARXNG_URL is configured)
      2. Direct URL inspection (when query contains a URL)
      3. Zero-config DuckDuckGo HTML public search
      4. Zero-config Wikipedia Search API (for educational/factual coverage)
    """

    def __init__(
        self,
        searxng_url: str = SEARXNG_BASE_URL,
        timeout: float = 8.0,
        max_scraped_chars: int = 3200,
    ) -> None:
        self.searxng_url = searxng_url.rstrip("/") if searxng_url else ""
        self.timeout = timeout
        self.max_scraped_chars = max_scraped_chars

    def active_provider(self) -> str:
        return "searxng" if self.searxng_url else "duckduckgo+wikipedia"

    @staticmethod
    def _is_safe_public_url(url: str) -> bool:
        try:
            validate_and_resolve_url(url)
            return True
        except SSRFBlockedError:
            return False

    @staticmethod
    def _clean_html_text(raw_html: str) -> str:
        if not raw_html:
            return ""
        c = re.sub(
            r"<(script|style|noscript|svg|iframe|object)[^>]*>.*?</\1>",
            " ",
            raw_html,
            flags=re.DOTALL | re.I,
        )
        return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", c))).strip()

    @staticmethod
    def _unwrap_ddg_url(raw_href: str) -> str:
        href = html.unescape(raw_href.strip())
        if href.startswith("//"):
            href = "https:" + href
        parsed = urlparse(href)
        if "duckduckgo.com" in (parsed.netloc or "") and parsed.path.startswith("/l/"):
            qs = parse_qs(parsed.query)
            if "uddg" in qs and qs["uddg"]:
                return unquote(qs["uddg"][0])
        return href

    async def _fetch_and_clean_page(self, url: str) -> Optional[str]:
        try:
            resp = await safe_fetch_text(url, timeout_seconds=6.0, max_bytes=250_000)
            if resp.status_code != 200 or "text/html" not in resp.content_type:
                return None
            cleaned = self._clean_html_text(resp.text)
            return cleaned[: self.max_scraped_chars] if cleaned else None
        except (SSRFBlockedError, Exception):
            return None

    async def search(
        self, query: str, max_results: int = 6
    ) -> List[SearchResultItem]:
        """Backward-compatible alias for lightweight search without full-page scraping."""
        return await self.search_and_extract(
            query=query, max_results=max_results, scrape_top_n=0
        )

    async def search_and_extract(
        self,
        query: str,
        max_results: int = 6,
        scrape_top_n: int = 3,
        fetch_pages: Optional[bool] = None,
    ) -> List[SearchResultItem]:
        if fetch_pages is False:
            scrape_top_n = 0

        hits: List[SearchResultItem] = []
        seen_urls: set[str] = set()

        def _append_unique(items: List[SearchResultItem]) -> None:
            for item in items:
                if not item.url or item.url in seen_urls:
                    continue
                seen_urls.add(item.url)
                item.index = len(hits) + 1
                hits.append(item)
                if len(hits) >= max_results:
                    break

        # 1. If query explicitly references a URL, fetch it directly first
        url_match = URL_RE.search(query or "")
        if url_match:
            direct = await self.research_website(url_match.group(0), max_pages=1)
            _append_unique(direct.get("items", []))

        # 2. Primary SearXNG if configured
        if len(hits) < max_results and self.searxng_url:
            _append_unique(await self._query_searxng(query, max_results - len(hits)))

        # 3. Zero-config DuckDuckGo HTML + Wikipedia fallback
        if len(hits) < max_results:
            ddg_task = self._query_duckduckgo_html(query, max_results)
            wiki_task = self._query_wikipedia(query, min(4, max_results))
            ddg_res, wiki_res = await asyncio.gather(
                ddg_task, wiki_task, return_exceptions=True
            )
            if isinstance(ddg_res, list):
                _append_unique(ddg_res)
            if len(hits) < max_results and isinstance(wiki_res, list):
                _append_unique(wiki_res)

        if scrape_top_n > 0 and hits:
            targets = [h for h in hits[:scrape_top_n] if not h.extracted_content]
            if targets:
                scraped = await asyncio.gather(
                    *(self._fetch_and_clean_page(i.url) for i in targets),
                    return_exceptions=True,
                )
                for item, ext in zip(targets, scraped):
                    if isinstance(ext, str) and ext:
                        item.extracted_content = ext

        return hits[:max_results]

    async def _query_searxng(self, query: str, max_results: int) -> List[SearchResultItem]:
        if not self.searxng_url:
            return []
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                r = await client.get(
                    f"{self.searxng_url}/search",
                    params={"q": query, "format": "json", "language": "en"},
                )
                if r.status_code == 200:
                    items, seen = [], set()
                    for raw in r.json().get("results", []):
                        u = raw.get("url", "").strip()
                        if not u or u in seen or not self._is_safe_public_url(u):
                            continue
                        seen.add(u)
                        items.append(
                            SearchResultItem(
                                index=len(items) + 1,
                                title=raw.get("title", "Untitled").strip(),
                                url=u,
                                snippet=self._clean_html_text(raw.get("content", "")),
                                source_engine=raw.get("engine", "searxng"),
                            )
                        )
                        if len(items) >= max_results:
                            break
                    return items
        except Exception as exc:
            logger.warning("SearXNG query failed: %s", exc)
        return []

    async def _query_duckduckgo_html(
        self, query: str, max_results: int
    ) -> List[SearchResultItem]:
        """Zero-config live web search via DuckDuckGo public HTML endpoint."""
        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(self.timeout, connect=4.0),
                follow_redirects=True,
                headers={
                    "User-Agent": (
                        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                        "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
                    ),
                    "Accept-Language": "en-US,en;q=0.9",
                },
            ) as client:
                r = await client.post(
                    "https://html.duckduckgo.com/html/",
                    data={"q": query[:240], "kl": "wt-wt"},
                )
                if r.status_code != 200:
                    return []
                body = r.text
                links = _DDG_LINK_RE.findall(body)
                snippets = [
                    self._clean_html_text(s1 or s2)
                    for s1, s2 in _DDG_SNIPPET_RE.findall(body)
                ]
                items: List[SearchResultItem] = []
                seen: set[str] = set()
                for idx, (raw_href, raw_title) in enumerate(links):
                    url = self._unwrap_ddg_url(raw_href)
                    if (
                        not url.startswith(("http://", "https://"))
                        or url in seen
                        or not self._is_safe_public_url(url)
                    ):
                        continue
                    seen.add(url)
                    title = self._clean_html_text(raw_title) or urlparse(url).netloc
                    snippet = snippets[idx] if idx < len(snippets) else ""
                    items.append(
                        SearchResultItem(
                            index=len(items) + 1,
                            title=title[:180],
                            url=url,
                            snippet=snippet[:400],
                            source_engine="duckduckgo",
                        )
                    )
                    if len(items) >= max_results:
                        break
                return items
        except Exception as exc:
            logger.debug("DuckDuckGo HTML fallback failed: %s", exc)
            return []

    async def _query_wikipedia(
        self, query: str, max_results: int
    ) -> List[SearchResultItem]:
        """Zero-config authoritative encyclopedia fallback via Wikipedia REST/MediaWiki API."""
        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(self.timeout, connect=4.0),
                headers={"User-Agent": "LUMO-Search/1.1 (+https://projectxhub.in)"},
            ) as client:
                r = await client.get(
                    "https://en.wikipedia.org/w/api.php",
                    params={
                        "action": "query",
                        "list": "search",
                        "srsearch": query[:200],
                        "srlimit": max(1, min(max_results, 6)),
                        "format": "json",
                        "utf8": 1,
                    },
                )
                if r.status_code != 200:
                    return []
                results = ((r.json().get("query") or {}).get("search")) or []
                items: List[SearchResultItem] = []
                for entry in results:
                    title = str(entry.get("title") or "").strip()
                    if not title:
                        continue
                    slug = quote_plus(title.replace(" ", "_"))
                    url = f"https://en.wikipedia.org/wiki/{slug}"
                    snippet = self._clean_html_text(str(entry.get("snippet") or ""))
                    items.append(
                        SearchResultItem(
                            index=len(items) + 1,
                            title=f"{title} — Wikipedia",
                            url=url,
                            snippet=snippet[:400],
                            source_engine="wikipedia",
                        )
                    )
                    if len(items) >= max_results:
                        break
                return items
        except Exception as exc:
            logger.debug("Wikipedia search fallback failed: %s", exc)
            return []

    async def research_website(
        self,
        url_or_query: str,
        conversation_history: Optional[List[Dict[str, str]]] = None,
        max_pages: int = 3,
    ) -> Dict[str, Any]:
        cands = URL_RE.findall(url_or_query)
        if not cands and conversation_history:
            for msg in reversed(conversation_history):
                found = URL_RE.findall(str(msg.get("content", "")))
                if found:
                    cands = found
                    break
        if not cands:
            return {"status": "NO_URL_FOUND", "accessible": False, "items": [], "inaccessible_pages": []}

        u = cands[0] if cands[0].startswith(("http://", "https://")) else f"https://{cands[0]}"
        try:
            resp = await safe_fetch_text(u, timeout_seconds=7.0, max_bytes=250_000)
        except SSRFBlockedError:
            return {"status": "BLOCKED_SSRF", "accessible": False, "items": [], "inaccessible_pages": [u]}
        except Exception:
            return {"status": "INACCESSIBLE", "accessible": False, "items": [], "inaccessible_pages": [u]}

        if resp.status_code != 200:
            return {"status": "INACCESSIBLE", "accessible": False, "items": [], "inaccessible_pages": [u]}

        resolved_url = getattr(resp, "final_url", None) or resp.url or u
        tm = re.search(r"<title[^>]*>(.*?)</title>", resp.text, re.I | re.S)
        cl = self._clean_html_text(resp.text)[: self.max_scraped_chars]
        item = SearchResultItem(
            index=1,
            title=self._clean_html_text(tm.group(1)) if tm else resolved_url,
            url=resolved_url,
            snippet=cl[:280],
            extracted_content=cl,
            source_engine="direct-web-research",
        )
        return {"status": "OK", "accessible": True, "items": [item], "inaccessible_pages": []}


lumo_search_engine = LumoSearchEngine()
