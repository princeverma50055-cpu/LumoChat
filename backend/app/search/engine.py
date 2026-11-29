from __future__ import annotations

import asyncio
import html
import logging
import os
import re
from typing import Any, Dict, List, Optional

import httpx

from app.net.safe_fetch import SSRFBlockedError, safe_fetch_text, validate_and_resolve_url
from app.schemas.search_code import SearchResultItem

logger = logging.getLogger("lumo.search.engine")
SEARXNG_BASE_URL = (
    os.getenv("LUMO_SEARXNG_URL", "").strip()
    or os.getenv("LUMO_SEARXNG_BASE_URL", "").strip()
)
URL_RE = re.compile(
    r"https?://[^\s\"'<>]+|\b(?:[a-z0-9-]+\.)+(?:in|com|org|io|ai|dev|net)(?:/[^\s\"'<>]*)?",
    re.I,
)


class LumoSearchEngine:
    def __init__(
        self,
        searxng_url: str = SEARXNG_BASE_URL,
        timeout: float = 8.0,
        max_scraped_chars: int = 3200,
    ) -> None:
        self.searxng_url = searxng_url.rstrip("/") if searxng_url else ""
        self.timeout = timeout
        self.max_scraped_chars = max_scraped_chars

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

    async def _fetch_and_clean_page(self, url: str) -> Optional[str]:
        try:
            resp = await safe_fetch_text(url, timeout_seconds=6.0, max_bytes=250_000)
            if resp.status_code != 200 or "text/html" not in resp.content_type:
                return None
            cleaned = self._clean_html_text(resp.text)
            return cleaned[: self.max_scraped_chars] if cleaned else None
        except (SSRFBlockedError, Exception):
            return None

    async def search_and_extract(
        self, query: str, max_results: int = 6, scrape_top_n: int = 3
    ) -> List[SearchResultItem]:
        hits = await self._query_searxng(query, max_results)
        if not hits:
            m = URL_RE.search(query)
            if m:
                res = await self.research_website(m.group(0), max_pages=min(max_results, 3))
                return res.get("items", [])
        if scrape_top_n > 0 and hits:
            targets = hits[:scrape_top_n]
            scraped = await asyncio.gather(
                *(self._fetch_and_clean_page(i.url) for i in targets),
                return_exceptions=True,
            )
            for item, ext in zip(targets, scraped):
                if isinstance(ext, str) and ext:
                    item.extracted_content = ext
        return hits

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
            resp = await safe_fetch_text(u, timeout_seconds=6.0, max_bytes=250_000)
        except SSRFBlockedError:
            return {"status": "BLOCKED_SSRF", "accessible": False, "items": [], "inaccessible_pages": [u]}
        except Exception:
            return {"status": "INACCESSIBLE", "accessible": False, "items": [], "inaccessible_pages": [u]}

        if resp.status_code != 200:
            return {"status": "INACCESSIBLE", "accessible": False, "items": [], "inaccessible_pages": [u]}

        tm = re.search(r"<title[^>]*>(.*?)</title>", resp.text, re.I | re.S)
        cl = self._clean_html_text(resp.text)[: self.max_scraped_chars]
        item = SearchResultItem(
            index=1,
            title=self._clean_html_text(tm.group(1)) if tm else resp.url,
            url=resp.url,
            snippet=cl[:280],
            extracted_content=cl,
            source_engine="direct-web-research",
        )
        return {"status": "OK", "accessible": True, "items": [item], "inaccessible_pages": []}


lumo_search_engine = LumoSearchEngine()
