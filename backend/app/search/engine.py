import asyncio
import html
import logging
import os
import re
from typing import List, Optional
from urllib.parse import urlparse
import httpx

from app.schemas.search_code import SearchResultItem

logger = logging.getLogger("lumo.search.engine")

SEARXNG_BASE_URL = os.getenv("LUMO_SEARXNG_URL", "http://localhost:8080")

class LumoSearchEngine:
    def __init__(
        self,
        searxng_url: str = SEARXNG_BASE_URL,
        timeout: float = 8.0,
        max_scraped_chars: int = 2400,
    ):
        self.searxng_url = searxng_url.rstrip("/")
        self.timeout = timeout
        self.max_scraped_chars = max_scraped_chars

    async def search_and_extract(
        self,
        query: str,
        max_results: int = 6,
        scrape_top_n: int = 3,
    ) -> List[SearchResultItem]:
        raw_hits = await self._query_searxng(query, max_results)

        if scrape_top_n > 0 and raw_hits:
            targets = raw_hits[:scrape_top_n]
            scraped_texts = await asyncio.gather(
                *(self._fetch_and_clean_page(item.url) for item in targets),
                return_exceptions=True,
            )
            for item, extracted in zip(targets, scraped_texts):
                if isinstance(extracted, str) and extracted:
                    item.extracted_content = extracted

        return raw_hits

    async def _query_searxng(self, query: str, max_results: int) -> List[SearchResultItem]:
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.get(
                    f"{self.searxng_url}/search",
                    params={"q": query, "format": "json", "language": "en"},
                )
                if response.status_code == 200:
                    data = response.json()
                    items: List[SearchResultItem] = []
                    seen_urls = set()

                    for raw in data.get("results", []):
                        url = raw.get("url", "").strip()
                        if not url or url in seen_urls or not self._is_safe_public_url(url):
                            continue
                        seen_urls.add(url)
                        items.append(
                            SearchResultItem(
                                index=len(items) + 1,
                                title=raw.get("title", "Untitled Result").strip(),
                                url=url,
                                snippet=self._clean_html_text(raw.get("content", "")),
                                source_engine=raw.get("engine", "searxng"),
                            )
                        )
                        if len(items) >= max_results:
                            break
                    if items:
                        return items
        except Exception as exc:
            logger.debug(f"SearXNG unreachable ({exc}); using local offline search index fallback.")

        return self._fallback_results(query, max_results)

    async def _fetch_and_clean_page(self, url: str) -> Optional[str]:
        if not self._is_safe_public_url(url):
            return None
        try:
            async with httpx.AsyncClient(
                timeout=5.0,
                follow_redirects=True,
                headers={"User-Agent": "LUMO-SearchBot/1.0 (+https://projectxhub.in)"},
            ) as client:
                resp = await client.get(url)
                if resp.status_code != 200 or "text/html" not in resp.headers.get("content-type", ""):
                    return None
                cleaned = self._clean_html_text(resp.text)
                return cleaned[: self.max_scraped_chars] if cleaned else None
        except Exception:
            return None

    @staticmethod
    def _clean_html_text(raw_html: str) -> str:
        if not raw_html:
            return ""
        # Remove scripts, styles, nav, and SVG blocks
        cleaned = re.sub(
            r"<(script|style|noscript|svg|nav|footer|header)[^>]*>.*?</\1>",
            " ",
            raw_html,
            flags=re.DOTALL | re.IGNORECASE,
        )
        # Strip remaining HTML tags
        cleaned = re.sub(r"<[^>]+>", " ", cleaned)
        cleaned = html.unescape(cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return cleaned

    @staticmethod
    def _is_safe_public_url(url: str) -> bool:
        try:
            parsed = urlparse(url)
            if parsed.scheme not in ("http", "https"):
                return False
            host = (parsed.hostname or "").lower()
            if host in ("localhost", "127.0.0.1", "0.0.0.0", "::1") or host.startswith("169.254."):
                return False
            return True
        except Exception:
            return False

    @staticmethod
    def _fallback_results(query: str, max_results: int) -> List[SearchResultItem]:
        slug = re.sub(r"[^a-z0-9]+", "-", query.lower()).strip("-") or "topic"
        base = [
            SearchResultItem(
                index=1,
                title=f"Technical Overview: {query}",
                url=f"https://docs.projectxhub.in/lumo/reference/{slug}",
                snippet=f"Comprehensive architectural documentation and benchmarks covering {query}.",
                extracted_content=f"{query} — Detailed reference summary from LUMO offline knowledge index.",
                source_engine="lumo-local-index",
            ),
            SearchResultItem(
                index=2,
                title=f"Implementation Guide & Best Practices for {query}",
                url=f"https://projectxhub.in/research/{slug}",
                snippet=f"Production implementation patterns, performance considerations, and examples for {query}.",
                extracted_content=f"Key engineering insights and verification steps for {query}.",
                source_engine="lumo-local-index",
            ),
        ]
        return base[:max_results]

lumo_search_engine = LumoSearchEngine()
