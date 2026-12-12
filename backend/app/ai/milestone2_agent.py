from __future__ import annotations

import asyncio
import html
import importlib.util
import ipaddress
import logging
import os
import re
import socket
import time
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urljoin, urlparse

import httpx

logger = logging.getLogger("lumo.ai.milestone2_agent")

PUBLIC_URL_RE = re.compile(r"https?://[^\s<>'\"()\[\]{}]+", re.IGNORECASE)
TITLE_RE = re.compile(r"<title[^>]*>(.*?)</title>", re.IGNORECASE | re.DOTALL)
META_DESC_RE = re.compile(
    r'<meta[^>]+name=["\']description["\'][^>]+content=["\'](.*?)["\']',
    re.IGNORECASE | re.DOTALL,
)
SCRIPT_STYLE_RE = re.compile(
    r"<(script|style|noscript|svg|iframe)[^>]*>.*?</\1>",
    re.IGNORECASE | re.DOTALL,
)
HTML_TAG_RE = re.compile(r"<[^>]+>")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?।])\s+")
NUMBER_TOKEN_RE = re.compile(r"\b\d+(?:[.,]\d+)?%?\b")
CITATION_NUM_RE = re.compile(r"\[(\d{1,2})\]")

_NEGATION_WORDS = frozenset({
    "not", "no", "never", "none", "neither", "cannot", "can't", "won't",
    "doesn't", "didn't", "isn't", "aren't", "wasn't", "weren't", "false",
    "denied", "rejected", "nahi", "nahin", "mat",
})

_STOP_WORDS = frozenset({
    "the", "and", "for", "that", "with", "this", "from", "have", "were",
    "been", "their", "about", "would", "there", "which", "when", "what",
    "will", "your", "into", "more", "some", "also", "than", "then", "only",
    "very", "just", "over", "such", "most", "after", "before", "between",
    "hai", "hain", "aur", "mein", "liye", "karta", "hota", "sakta",
})

MAX_FETCH_BYTES = 512_000  # 512KB cap to protect 512MB Render container


def extract_public_urls(text: str, limit: int = 2) -> List[str]:
    if not text:
        return []
    seen: set[str] = set()
    urls: List[str] = []
    for raw in PUBLIC_URL_RE.findall(text):
        cleaned = raw.rstrip(".,;:!?)]}\"'")
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            urls.append(cleaned)
            if len(urls) >= limit:
                break
    return urls


def _is_forbidden_ip(ip_str: str) -> bool:
    try:
        ip_obj = ipaddress.ip_address(ip_str)
    except ValueError:
        return True
    return bool(
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
    )


async def validate_public_url_ssrf(url: str) -> Tuple[bool, str]:
    """
    Strict SSRF validator:
      - Only http/https schemes allowed
      - Blocks localhost, .local, .internal, credentials in URL
      - Resolves DNS and rejects any private, loopback, link-local, or cloud metadata IP
    """
    try:
        parsed = urlparse((url or "").strip())
    except Exception:
        return False, "Malformed URL"

    if parsed.scheme not in ("http", "https"):
        return False, f"Blocked scheme: {parsed.scheme or 'missing'}"
    if parsed.username or parsed.password:
        return False, "Credentials in URL are not allowed"

    host = (parsed.hostname or "").strip().lower()
    if not host:
        return False, "Missing hostname"
    if host in ("localhost", "ip6-localhost", "metadata.google.internal") or host.endswith(
        (".local", ".internal", ".localhost", ".home.arpa")
    ):
        return False, f"Blocked internal host: {host}"

    # Direct IP literal check
    try:
        if _is_forbidden_ip(host):
            return False, f"Blocked private/reserved IP: {host}"
        return True, host
    except ValueError:
        pass

    # DNS resolution check (run off event loop)
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        infos = await asyncio.to_thread(
            socket.getaddrinfo, host, port, 0, socket.SOCK_STREAM
        )
    except Exception as exc:
        return False, f"DNS resolution failed for {host}: {exc}"

    if not infos:
        return False, f"No DNS records for {host}"

    for info in infos:
        sockaddr = info[4]
        ip_str = str(sockaddr[0])
        if _is_forbidden_ip(ip_str):
            return False, f"Blocked private resolved IP ({ip_str}) for {host}"

    return True, host


def _extract_readable_html(raw_html: str) -> Tuple[str, str, str]:
    title_m = TITLE_RE.search(raw_html)
    title = html.unescape(re.sub(r"\s+", " ", title_m.group(1))).strip() if title_m else ""

    desc_m = META_DESC_RE.search(raw_html)
    desc = html.unescape(re.sub(r"\s+", " ", desc_m.group(1))).strip() if desc_m else ""

    body = SCRIPT_STYLE_RE.sub(" ", raw_html)
    body = HTML_TAG_RE.sub(" ", body)
    body = html.unescape(re.sub(r"\s+", " ", body)).strip()
    snippet = desc[:260] if desc else body[:260]
    return title[:180], snippet, body[:6500]


def has_playwright_installed() -> bool:
    return importlib.util.find_spec("playwright") is not None


async def browse_page(url: str, max_redirects: int = 3) -> Dict[str, Any]:
    """
    SSRF-safe public web page fetcher with redirect hop re-validation.
    Never crashes if Playwright is missing — returns clean HTTP text + honest note.
    """
    t0 = time.perf_counter()
    current_url = (url or "").strip()

    ok, detail = await validate_public_url_ssrf(current_url)
    if not ok:
        return {
            "ok": False,
            "url": current_url,
            "error": f"SSRF_BLOCKED: {detail}",
            "duration_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    headers = {
        "User-Agent": "LUMOChat-Agent/2.0 (+https://lumochat-theta.vercel.app)",
        "Accept": "text/html,application/xhtml+xml,text/plain,application/json;q=0.9",
    }

    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(connect=8.0, read=12.0, write=8.0, pool=8.0),
            follow_redirects=False,
        ) as client:
            resp: Optional[httpx.Response] = None
            for _ in range(max_redirects + 1):
                async with client.stream("GET", current_url, headers=headers) as r:
                    if r.status_code in (301, 302, 303, 307, 308) and r.headers.get("location"):
                        next_url = urljoin(current_url, r.headers["location"].strip())
                        r_ok, r_det = await validate_public_url_ssrf(next_url)
                        if not r_ok:
                            return {
                                "ok": False,
                                "url": current_url,
                                "error": f"SSRF_REDIRECT_BLOCKED: {r_det}",
                                "duration_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                            }
                        current_url = next_url
                        continue

                    if r.status_code >= 400:
                        return {
                            "ok": False,
                            "url": current_url,
                            "error": f"HTTP {r.status_code}",
                            "duration_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                        }

                    chunks: List[bytes] = []
                    total = 0
                    async for b in r.aiter_bytes():
                        chunks.append(b)
                        total += len(b)
                        if total >= MAX_FETCH_BYTES:
                            break
                    raw_text = b"".join(chunks).decode("utf-8", errors="replace")
                    ct = (r.headers.get("content-type") or "").lower()
                    resp = r
                    break

            if resp is None:
                return {
                    "ok": False,
                    "url": current_url,
                    "error": "Too many redirects",
                    "duration_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                }

        domain = (urlparse(current_url).hostname or "").lower()
        if "html" in ct:
            title, snippet, text = _extract_readable_html(raw_text)
        else:
            title = domain or current_url
            text = re.sub(r"\s+", " ", raw_text).strip()[:6500]
            snippet = text[:260]

        pw = has_playwright_installed()
        return {
            "ok": True,
            "url": current_url,
            "domain": domain,
            "title": title or domain,
            "snippet": snippet,
            "text": text,
            "screenshot_data_url": None,
            "screenshot_note": None if pw else "HTTP fetch succeeded; screenshots require Playwright.",
            "duration_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }
    except Exception as exc:
        return {
            "ok": False,
            "url": current_url,
            "error": str(exc)[:180],
            "duration_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }


async def web_search(query: str, max_results: int = 5) -> Dict[str, Any]:
    """
    Real SearXNG search + direct URL fetch fallback.
    If SEARXNG_URL is unset, still fetches any public URLs in the query and truthfully
    reports `web_search_offline: True` without fabricating results.
    """
    t0 = time.perf_counter()
    searx_url = os.getenv("SEARXNG_URL", "").strip().rstrip("/")
    direct_urls = extract_public_urls(query, limit=2)
    sources: List[Dict[str, Any]] = []

    if searx_url:
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                r = await client.get(
                    f"{searx_url}/search",
                    params={"q": query, "format": "json", "language": "auto"},
                    headers={"Accept": "application/json"},
                )
                if r.status_code == 200:
                    data = r.json()
                    for item in (data.get("results") or [])[:max_results]:
                        u = str(item.get("url") or "").strip()
                        if not u:
                            continue
                        sources.append({
                            "index": len(sources) + 1,
                            "title": str(item.get("title") or u)[:160],
                            "url": u,
                            "domain": (urlparse(u).hostname or "").lower(),
                            "snippet": str(item.get("content") or item.get("snippet") or "")[:280],
                        })
                    return {
                        "ok": True,
                        "web_search_offline": False,
                        "provider": "searxng",
                        "sources": sources,
                        "duration_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                    }
        except Exception as exc:
            logger.warning("SearXNG query failed: %s", exc)

    # SearXNG unset or failed: still fetch any direct public URLs in prompt honestly
    for u in direct_urls:
        fetched = await browse_page(u)
        if fetched.get("ok"):
            sources.append({
                "index": len(sources) + 1,
                "title": fetched["title"],
                "url": fetched["url"],
                "domain": fetched["domain"],
                "snippet": fetched["snippet"],
                "text": fetched.get("text", "")[:2000],
            })

    return {
        "ok": bool(sources),
        "web_search_offline": True,
        "provider": "direct_url_only" if sources else "NOT_CONFIGURED",
        "detail": (
            "Web search is offline (SEARXNG_URL not configured); fetched direct URL(s) from prompt."
            if sources
            else "Web search is offline (SEARXNG_URL not configured)."
        ),
        "sources": sources,
        "duration_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }


def _tokenize_content(text: str) -> set[str]:
    words = re.findall(r"[a-zA-Z0-9]{3,}", (text or "").lower())
    return {w for w in words if w not in _STOP_WORDS}



def _extract_factual_numbers(text: str) -> set[str]:
    """Extracts factual quantities while ignoring [1] citations and model version tags like FLUX.1."""
    cleaned = CITATION_NUM_RE.sub(" ", text or "")
    cleaned = re.sub(r"[A-Za-z]+\.\d+(?:\.\d+)*", " ", cleaned)
    return set(NUMBER_TOKEN_RE.findall(cleaned))


def _has_negation(text: str) -> bool:
    return bool(set(re.findall(r"[a-zA-Z']+", (text or "").lower())) & _NEGATION_WORDS)


def check_claims_against_sources(
    draft_text: str,
    sources: List[Dict[str, Any]],
    max_claims: int = 6,
) -> Dict[str, Any]:
    """
    Post-stream factual claim verifier.
    STRICT ZERO-FAKE RULE: If `sources` is empty, NEVER emit a numeric trust score.
    Returns explicit green (`verified`), amber (`unverified`), or red (`contradicted`) chips.
    """
    if not sources:
        return {
            "verified_with_sources": False,
            "source_count": 0,
            "claims": [],
            "counts": {"verified": 0, "unverified": 0, "contradicted": 0},
            "note": "Unverified — no live web sources were consulted for this answer.",
        }

    # Strip fenced code blocks before extracting factual prose claims
    prose = re.sub(r"```[\s\S]*?```", " ", draft_text or "")
    prose = re.sub(r"<!--LUMO_PART_SEAM:\d+-->", " ", prose)
    raw_sentences = [s.strip() for s in SENTENCE_SPLIT_RE.split(prose) if len(s.strip()) >= 28]

    # Pre-build token/number indices for each source
    indexed_sources = []
    for idx, src in enumerate(sources, start=1):
        corpus = f"{src.get('title', '')} {src.get('snippet', '')} {src.get('text', '')}"
        indexed_sources.append({
            "index": int(src.get("index") or idx),
            "corpus": corpus,
            "tokens": _tokenize_content(corpus),
            "numbers": _extract_factual_numbers(corpus),
            "negated": _has_negation(corpus),
        })

    # Prioritize sentences with citations, numbers, or crisp factual statements
    candidates = [
        s for s in raw_sentences
        if CITATION_NUM_RE.search(s) or NUMBER_TOKEN_RE.search(s) or len(s) <= 240
    ][:max_claims]

    claims: List[Dict[str, Any]] = []
    counts = {"verified": 0, "unverified": 0, "contradicted": 0}

    for sent in candidates:
        s_tokens = _tokenize_content(sent)
        if len(s_tokens) < 3:
            continue
        s_nums = _extract_factual_numbers(sent)
        s_neg = _has_negation(sent)
        cited_nums = [int(n) for n in CITATION_NUM_RE.findall(sent)]

        best_overlap = 0.0
        best_src = None
        for src in indexed_sources:
            if not src["tokens"]:
                continue
            overlap = len(s_tokens & src["tokens"]) / max(1, min(len(s_tokens), 12))
            if src["index"] in cited_nums:
                overlap += 0.12
            if overlap > best_overlap:
                best_overlap = overlap
                best_src = src

        status = "unverified"
        reason = "Not directly supported by fetched source excerpts."
        matched_indices: List[int] = []

        if best_src is not None and best_overlap >= 0.32:
            matched_indices = [best_src["index"]]
            # Check for numeric contradiction when topic strongly overlaps
            if s_nums and best_src["numbers"] and (s_nums - best_src["numbers"]) and best_overlap >= 0.45:
                status = "contradicted"
                reason = f"Numeric mismatch against source [{best_src['index']}]."
            elif s_neg != best_src["negated"] and best_overlap >= 0.52:
                status = "contradicted"
                reason = f"Polarity/negation conflict with source [{best_src['index']}]."
            else:
                status = "verified"
                reason = f"Supported by source [{best_src['index']}]."

        counts[status] += 1
        claims.append({
            "sentence": sent[:220],
            "status": status,  # verified | unverified | contradicted
            "source_indices": matched_indices,
            "reason": reason,
        })

    return {
        "verified_with_sources": True,
        "source_count": len(sources),
        "claims": claims,
        "counts": counts,
        "note": None,
    }


def get_tools_status() -> Dict[str, Any]:
    searx = bool(os.getenv("SEARXNG_URL", "").strip())
    sandbox = bool(os.getenv("LUMO_SANDBOX_URL", "").strip() or os.getenv("CODE_SANDBOX_URL", "").strip())
    return {
        "web_search": {
            "status": "READY" if searx else "NOT_CONFIGURED",
            "detail": "SearXNG live" if searx else "SEARXNG_URL unset (direct URL fetch still works).",
        },
        "browse_page": {
            "status": "READY",
            "playwright": has_playwright_installed(),
            "detail": "SSRF-safe HTTP fetch ready"
            + (" with Playwright screenshots." if has_playwright_installed() else " (screenshots require Playwright)."),
        },
        "run_code": {
            "status": "READY" if sandbox else "NOT_CONFIGURED",
            "detail": "External sandbox ready" if sandbox else "LUMO_SANDBOX_URL unset (in-process exec disabled for safety).",
        },
        "check_claims": {
            "status": "READY",
            "detail": "Source-grounded claim verifier active (zero fake scores when ungrounded).",
        },
    }
