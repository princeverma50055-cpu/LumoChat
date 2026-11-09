from __future__ import annotations
import asyncio, html, ipaddress, logging, os, re
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse
import httpx
from app.schemas.search_code import SearchResultItem

logger = logging.getLogger("lumo.search.engine")
SEARXNG_BASE_URL = os.getenv("LUMO_SEARXNG_URL", "").strip()
BLOCKED = {"localhost", "localhost.localdomain", "0.0.0.0", "127.0.0.1", "::1", "metadata.google.internal", "169.254.169.254", "instance-data"}
URL_RE = re.compile(r"https?://[^\s\"'<>]+|\b(?:[a-z0-9-]+\.)+(?:in|com|org|io|ai|dev|net)(?:/[^\s\"'<>]*)?", re.I)

class LumoSearchEngine:
    def __init__(self, searxng_url: str = SEARXNG_BASE_URL, timeout: float = 8.0, max_scraped_chars: int = 3200):
        self.searxng_url = searxng_url.rstrip("/") if searxng_url else ""
        self.timeout, self.max_scraped_chars = timeout, max_scraped_chars

    @staticmethod
    def _is_safe_public_url(url: str) -> bool:
        try:
            p = urlparse(url.strip())
            if p.scheme not in ("http", "https"): return False
            h = (p.hostname or "").lower().rstrip(".")
            if not h or h in BLOCKED or h.endswith((".local", ".internal", ".localhost")): return False
            try:
                ip = ipaddress.ip_address(h)
                if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_reserved or ip.is_unspecified:
                    return False
            except ValueError:
                pass
            return True
        except Exception:
            return False

    @staticmethod
    def _clean_html_text(raw_html: str) -> str:
        if not raw_html: return ""
        c = re.sub(r"<(script|style|noscript|svg|iframe|object)[^>]*>.*?</\1>", " ", raw_html, flags=re.DOTALL | re.I)
        return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", c))).strip()

    async def _fetch_and_clean_page(self, url: str) -> Optional[str]:
        if not self._is_safe_public_url(url): return None
        try:
            async with httpx.AsyncClient(timeout=6.0, follow_redirects=True, max_redirects=4, headers={"User-Agent": "LUMO-Bot/1.0"}) as client:
                r = await client.get(url)
                if not self._is_safe_public_url(str(r.url)) or r.status_code != 200 or "text/html" not in r.headers.get("content-type", "").lower():
                    return None
                c = self._clean_html_text(r.text[:250000])
                return c[: self.max_scraped_chars] if c else None
        except Exception:
            return None

    async def search_and_extract(self, query: str, max_results: int = 6, scrape_top_n: int = 3) -> List[SearchResultItem]:
        hits = await self._query_searxng(query, max_results)
        if not hits:
            m = URL_RE.search(query)
            if m:
                return (await self.research_website(m.group(0), max_pages=min(max_results, 3))).get("items", [])
        if scrape_top_n > 0 and hits:
            targets = hits[:scrape_top_n]
            scraped = await asyncio.gather(*(self._fetch_and_clean_page(i.url) for i in targets), return_exceptions=True)
            for item, ext in zip(targets, scraped):
                if isinstance(ext, str) and ext: item.extracted_content = ext
        return hits

    async def _query_searxng(self, query: str, max_results: int) -> List[SearchResultItem]:
        if not self.searxng_url: return []
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                r = await client.get(f"{self.searxng_url}/search", params={"q": query, "format": "json", "language": "en"})
                if r.status_code == 200:
                    items, seen = [], set()
                    for raw in r.json().get("results", []):
                        u = raw.get("url", "").strip()
                        if not u or u in seen or not self._is_safe_public_url(u): continue
                        seen.add(u)
                        items.append(SearchResultItem(index=len(items) + 1, title=raw.get("title", "Untitled").strip(), url=u, snippet=self._clean_html_text(raw.get("content", "")), source_engine=raw.get("engine", "searxng")))
                        if len(items) >= max_results: break
                    return items
        except Exception:
            pass
        return []

    async def research_website(self, url_or_query: str, conversation_history: Optional[List[Dict[str, str]]] = None, max_pages: int = 3) -> Dict[str, Any]:
        cands = URL_RE.findall(url_or_query)
        if not cands and conversation_history:
            for msg in reversed(conversation_history):
                found = URL_RE.findall(str(msg.get("content", "")))
                if found: cands = found; break
        if not cands: return {"status": "NO_URL_FOUND", "accessible": False, "items": [], "inaccessible_pages": []}
        u = cands[0] if cands[0].startswith(("http://", "https://")) else f"https://{cands[0]}"
        if not self._is_safe_public_url(u): return {"status": "BLOCKED_SSRF", "accessible": False, "items": [], "inaccessible_pages": [u]}
        items, inacc = [], []
        try:
            async with httpx.AsyncClient(timeout=6.0, follow_redirects=True, headers={"User-Agent": "LUMO-Bot/1.0"}) as client:
                r = await client.get(u)
                if r.status_code != 200 or not self._is_safe_public_url(str(r.url)):
                    return {"status": "INACCESSIBLE", "accessible": False, "items": [], "inaccessible_pages": [u]}
                ht = r.text[:250000]
                tm = re.search(r"<title[^>]*>(.*?)</title>", ht, re.I | re.S)
                cl = self._clean_html_text(ht)[: self.max_scraped_chars]
                items.append(SearchResultItem(index=1, title=self._clean_html_text(tm.group(1)) if tm else u, url=str(r.url), snippet=cl[:280], extracted_content=cl, source_engine="direct-web-research"))
        except Exception:
            inacc.append(u)
        return {"status": "OK" if items else "INACCESSIBLE", "accessible": bool(items), "items": items, "inaccessible_pages": inacc}

lumo_search_engine = LumoSearchEngine()
