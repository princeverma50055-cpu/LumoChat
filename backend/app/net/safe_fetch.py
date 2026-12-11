from __future__ import annotations

import asyncio
import ipaddress
import socket
from dataclasses import dataclass
from typing import Set
from urllib.parse import urljoin, urlparse

import httpx

ALLOWED_SCHEMES: Set[str] = {"http", "https"}
ALLOWED_CONTENT_PREFIXES = (
    "text/",
    "application/json",
    "application/xml",
    "application/xhtml+xml",
)
MAX_REDIRECT_HOPS = 5
DEFAULT_MAX_BYTES = 350_000
DEFAULT_TIMEOUT_SECONDS = 8.0


class SSRFBlockedError(ValueError):
    """Raised when a URL targets a non-global, private, loopback, or disallowed destination."""


@dataclass
class SafeFetchResponse:
    url: str
    status_code: int
    content_type: str
    text: str
    final_url: str = ""

    def __post_init__(self) -> None:
        if not self.final_url:
            self.final_url = self.url


def _is_global_ip(ip_str: str) -> bool:
    try:
        ip = ipaddress.ip_address(ip_str)
        # Unwrap IPv4-mapped IPv6 addresses (e.g. ::ffff:127.0.0.1)
        if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
            ip = ip.ipv4_mapped
        return bool(
            ip.is_global
            and not ip.is_private
            and not ip.is_loopback
            and not ip.is_link_local
            and not ip.is_multicast
            and not ip.is_reserved
            and not ip.is_unspecified
        )
    except ValueError:
        return False


def validate_and_resolve_url(url: str) -> str:
    """
    Validates scheme and resolves DNS for the hostname, rejecting any host that
    resolves to a non-global IP (loopback, RFC1918, link-local, metadata, IPv4-mapped IPv6).
    Returns the normalized URL if safe; raises SSRFBlockedError otherwise.
    """
    cleaned = (url or "").strip()
    parsed = urlparse(cleaned)
    if parsed.scheme.lower() not in ALLOWED_SCHEMES:
        raise SSRFBlockedError(f"Disallowed URL scheme: {parsed.scheme!r}")

    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host or host in ("localhost", "localhost.localdomain", "metadata.google.internal"):
        raise SSRFBlockedError(f"Disallowed hostname: {host!r}")
    if host.endswith((".local", ".internal", ".localhost")):
        raise SSRFBlockedError(f"Disallowed internal domain: {host!r}")

    # Direct IP literal check
    try:
        ipaddress.ip_address(host)
        if not _is_global_ip(host):
            raise SSRFBlockedError(f"Blocked non-global IP literal: {host}")
    except ValueError:
        pass

    port = parsed.port or (443 if parsed.scheme.lower() == "https" else 80)
    try:
        addr_infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise SSRFBlockedError(f"DNS resolution failed for {host!r}") from exc

    if not addr_infos:
        raise SSRFBlockedError(f"No DNS records resolved for {host!r}")

    for _, _, _, _, sockaddr in addr_infos:
        resolved_ip = sockaddr[0]
        if not _is_global_ip(resolved_ip):
            raise SSRFBlockedError(
                f"Hostname {host!r} resolved to non-global IP {resolved_ip}"
            )

    return cleaned


async def safe_fetch_text(
    url: str,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    max_bytes: int = DEFAULT_MAX_BYTES,
    user_agent: str = "Mozilla/5.0 (compatible; LUMO-SafeFetch/1.1; +https://projectxhub.in)",
) -> SafeFetchResponse:
    """
    Performs an SSRF-hardened HTTP GET:
    - Re-validates DNS and global IP on every redirect hop.
    - Streams response body with a strict byte cap.
    - Sends no cookies and permits only text/JSON/XML content types.
    """
    current_url = await asyncio.to_thread(validate_and_resolve_url, url)

    async with httpx.AsyncClient(
        timeout=httpx.Timeout(timeout_seconds, connect=4.0),
        follow_redirects=False,
        headers={
            "User-Agent": user_agent,
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,application/json;q=0.8,*/*;q=0.5",
            "Accept-Language": "en-US,en;q=0.9",
        },
    ) as client:
        for _hop in range(MAX_REDIRECT_HOPS + 1):
            async with client.stream("GET", current_url) as resp:
                if resp.status_code in (301, 302, 303, 307, 308):
                    location = resp.headers.get("location")
                    if not location:
                        raise SSRFBlockedError("Redirect response missing Location header.")
                    next_url = urljoin(current_url, location)
                    current_url = await asyncio.to_thread(validate_and_resolve_url, next_url)
                    continue

                content_type = (resp.headers.get("content-type") or "").lower()
                if content_type and not any(
                    content_type.startswith(p) for p in ALLOWED_CONTENT_PREFIXES
                ):
                    raise SSRFBlockedError(f"Disallowed content-type: {content_type!r}")

                chunks: list[bytes] = []
                total = 0
                async for chunk in resp.aiter_bytes():
                    remaining = max_bytes - total
                    if remaining <= 0:
                        break
                    chunks.append(chunk[:remaining])
                    total += min(len(chunk), remaining)
                    if total >= max_bytes:
                        break

                body_text = b"".join(chunks).decode("utf-8", errors="replace")
                resolved_url = str(resp.url)
                return SafeFetchResponse(
                    url=resolved_url,
                    final_url=resolved_url,
                    status_code=resp.status_code,
                    content_type=content_type or "text/plain",
                    text=body_text,
                )

    raise SSRFBlockedError(f"Exceeded maximum redirect hops ({MAX_REDIRECT_HOPS}).")
