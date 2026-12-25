"""Web tools with SSRF protection: web_fetch, web_search."""

from __future__ import annotations

import asyncio
import contextlib
import ipaddress
import re
from typing import Any
from urllib.parse import parse_qs, unquote, urljoin, urlparse

import html2text
import httpx

from agent_code.llm import CancellationSignal

from ..filesystem import truncate_output
from .context import ToolContext
from .tool import Tool

WEB_USER_AGENT = "agent-code/0.1 (+https://example.com/agent-code)"
WEB_FETCH_MAX_BYTES = 10 * 1024 * 1024
WEB_FETCH_MAX_CHARS = 20_000
WEB_URL_MAX_LENGTH = 2000
WEB_FETCH_TIMEOUT_S = 30.0
WEB_SEARCH_TIMEOUT_S = 15.0
DNS_TIMEOUT_S = 3.0
_POLL_INTERVAL_S = 0.05
_MAX_REDIRECTS = 5

_BLOCKED_HOSTNAMES: frozenset[str] = frozenset({"localhost", "metadata.google.internal"})

_BLOCKED_NETWORKS = (
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("169.254.0.0/16"),
    ipaddress.ip_network("::1/128"),
    ipaddress.ip_network("fc00::/7"),
    ipaddress.ip_network("fe80::/10"),
)


def _is_blocked_address(address: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Return True if ``address`` (including IPv4-mapped IPv6) falls in a private/loopback range."""
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
        address = address.ipv4_mapped
    return any(address in network for network in _BLOCKED_NETWORKS)


async def _poll_abort(signal: CancellationSignal) -> None:
    """Sleep until ``signal`` is set."""
    while not signal.is_set():
        await asyncio.sleep(_POLL_INTERVAL_S)


async def _resolve_host(host: str, signal: CancellationSignal | None = None) -> list[str]:
    """Resolve ``host`` via ``loop.getaddrinfo`` bounded by ``DNS_TIMEOUT_S``."""
    if signal is not None and signal.is_set():
        raise ValueError("request interrupted by user")

    loop = asyncio.get_running_loop()
    lookup = asyncio.ensure_future(loop.getaddrinfo(host, None))
    watcher: asyncio.Future[None] | None = None
    if signal is not None:
        watcher = asyncio.ensure_future(_poll_abort(signal))
    try:
        waiters: list[asyncio.Future[Any]] = [lookup]
        if watcher is not None:
            waiters.append(watcher)
        done, _ = await asyncio.wait(
            waiters,
            timeout=DNS_TIMEOUT_S,
            return_when=asyncio.FIRST_COMPLETED,
        )
        if signal is not None and signal.is_set():
            raise ValueError("request interrupted by user")
        if lookup not in done:
            raise ValueError(f"dns resolution timed out for host: {host}")
        infos = lookup.result()
        return [str(info[4][0]) for info in infos]
    except (OSError, UnicodeError) as exc:
        raise ValueError(f"could not resolve host: {host}") from exc
    finally:
        leftovers: list[asyncio.Future[Any]] = []
        if not lookup.done():
            lookup.cancel()
            leftovers.append(lookup)
        if watcher is not None and not watcher.done():
            watcher.cancel()
            leftovers.append(watcher)
        if leftovers:
            with contextlib.suppress(BaseException):
                await asyncio.gather(*leftovers, return_exceptions=True)


async def _validate_url(url: str, signal: CancellationSignal | None = None) -> None:
    """Validate URL syntax and block private, loopback, or internal addresses (SSRF guard)."""
    if signal is not None and signal.is_set():
        raise ValueError("request interrupted by user")
    if len(url) > WEB_URL_MAX_LENGTH:
        raise ValueError(f"url too long: {len(url)} > {WEB_URL_MAX_LENGTH}")
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"unsupported scheme: {parsed.scheme or '(none)'}")
    if parsed.username or parsed.password:
        raise ValueError("url with credentials is not allowed")
    if not parsed.hostname or "." not in parsed.hostname:
        raise ValueError(f"invalid hostname: {parsed.hostname}")

    host = parsed.hostname.rstrip(".").lower()
    if host in _BLOCKED_HOSTNAMES or host.endswith(".local") or host.endswith(".internal"):
        raise ValueError(f"blocked host: {host}")

    try:
        literal = ipaddress.ip_address(host)
    except ValueError:
        literal = None
    if literal is not None:
        if _is_blocked_address(literal):
            raise ValueError(f"blocked private address: {host}")
        return

    resolved = await _resolve_host(host, signal=signal)
    for address in resolved:
        if _is_blocked_address(ipaddress.ip_address(address)):
            raise ValueError(f"url resolves to a private address: {address}")


async def _get_once_with_abort(
    client: httpx.AsyncClient,
    url: str,
    *,
    headers: dict[str, str],
    params: dict[str, str] | None,
    signal: CancellationSignal | None,
) -> httpx.Response:
    """Perform one HTTP GET (no redirect following), aborting stalled reads by polling ``signal``."""
    get_task = asyncio.ensure_future(client.get(url, headers=headers, params=params))
    watcher: asyncio.Future[None] | None = None
    if signal is not None:
        watcher = asyncio.ensure_future(_poll_abort(signal))
    try:
        waiters: list[asyncio.Future[Any]] = [get_task]
        if watcher is not None:
            waiters.append(watcher)
        done, _ = await asyncio.wait(waiters, return_when=asyncio.FIRST_COMPLETED)
        if signal is not None and signal.is_set():
            raise ValueError("request interrupted by user")
        return get_task.result()
    finally:
        leftovers: list[asyncio.Future[Any]] = []
        if not get_task.done():
            get_task.cancel()
            leftovers.append(get_task)
        if watcher is not None and not watcher.done():
            watcher.cancel()
            leftovers.append(watcher)
        if leftovers:
            with contextlib.suppress(BaseException):
                await asyncio.gather(*leftovers, return_exceptions=True)


async def _http_get_with_abort(
    url: str,
    *,
    headers: dict[str, str],
    timeout: float,
    params: dict[str, str] | None = None,
    signal: CancellationSignal | None = None,
) -> httpx.Response:
    """Perform an HTTP GET, validating every redirect target against the SSRF guard."""
    if signal is not None and signal.is_set():
        raise ValueError("request interrupted by user")

    async with httpx.AsyncClient(timeout=timeout, follow_redirects=False) as client:
        current_url = url
        current_params = params
        for redirect_count in range(_MAX_REDIRECTS + 1):
            response = await _get_once_with_abort(
                client,
                current_url,
                headers=headers,
                params=current_params,
                signal=signal,
            )
            if response.is_redirect:
                location = response.headers.get("location")
                if not location:
                    response.raise_for_status()
                    return response
                next_url = urljoin(str(response.url), location)
                await response.aclose()
                if redirect_count >= _MAX_REDIRECTS:
                    raise ValueError("too many redirects")
                await _validate_url(next_url, signal=signal)
                current_url = next_url
                current_params = None
                continue
            response.raise_for_status()
            return response
        raise ValueError("too many redirects")


def _html_to_markdown(html: str) -> str:
    """Convert raw HTML into unwrapped Markdown text."""
    converter = html2text.HTML2Text()
    converter.body_width = 0
    converter.ignore_images = True
    converter.ignore_emphasis = False
    return converter.handle(html).strip()


async def web_fetch(args: dict[str, Any], ctx: ToolContext) -> str:
    """Fetch an HTTP(S) URL and return its content as Markdown or plain text."""
    url = args.get("url", "")
    if not url:
        return "error: missing required argument 'url'"
    signal = ctx.state.abort_event if ctx.state is not None else None
    try:
        await _validate_url(url, signal=signal)
    except ValueError as exc:
        return f"error: {exc}"

    headers = {"User-Agent": WEB_USER_AGENT, "Accept": "text/html,text/*;q=0.9,*/*;q=0.5"}
    try:
        resp = await _http_get_with_abort(
            url,
            headers=headers,
            timeout=WEB_FETCH_TIMEOUT_S,
            signal=signal,
        )
    except (httpx.HTTPError, ValueError) as exc:
        return f"error: {exc}"

    if len(resp.content) > WEB_FETCH_MAX_BYTES:
        return f"error: response too large: {len(resp.content)} > {WEB_FETCH_MAX_BYTES}"

    content_type = resp.headers.get("content-type", "").lower()
    if "text/html" in content_type or "application/xhtml" in content_type:
        body = _html_to_markdown(resp.text)
    elif content_type.startswith("text/") or "json" in content_type or "xml" in content_type:
        body = resp.text
    else:
        return f"error: unsupported content-type: {content_type or '(none)'}"

    return truncate_output(body, max_chars=WEB_FETCH_MAX_CHARS)


def _unwrap_ddg_url(href: str) -> str:
    """Extract the target URL from a DuckDuckGo ``/l/?uddg=...`` redirect link."""
    if "/l/" not in href:
        return href
    if href.startswith("//"):
        parsed = urlparse(f"https:{href}")
    elif href.startswith("/"):
        parsed = urlparse(f"https://duckduckgo.com{href}")
    else:
        parsed = urlparse(href)
    params = parse_qs(parsed.query)
    if "uddg" in params:
        return unquote(params["uddg"][0])
    return href


async def _duckduckgo_search(
    query: str,
    max_results: int,
    *,
    signal: CancellationSignal | None = None,
) -> list[dict[str, str]]:
    """Query DuckDuckGo's HTML endpoint and return ``[{"title": ..., "url": ...}]``."""
    headers = {"User-Agent": WEB_USER_AGENT}
    resp = await _http_get_with_abort(
        "https://html.duckduckgo.com/html/",
        headers=headers,
        params={"q": query},
        timeout=WEB_SEARCH_TIMEOUT_S,
        signal=signal,
    )

    pattern = re.compile(
        r'<a[^>]+class="[^"]*result__a[^"]*"[^>]+href="([^"]+)"[^>]*>(.*?)</a>',
        re.DOTALL,
    )
    results: list[dict[str, str]] = []
    for href, title_html in pattern.findall(resp.text):
        title = re.sub(r"<[^>]+>", "", title_html).strip()
        url = _unwrap_ddg_url(href)
        if not title or not url:
            continue
        results.append({"title": title, "url": url})
        if len(results) >= max_results:
            break
    return results


async def web_search(args: dict[str, Any], ctx: ToolContext) -> str:
    """Search the web via DuckDuckGo and format the top results."""
    query = args.get("query", "")
    if not query:
        return "error: missing required argument 'query'"
    max_results = max(1, min(int(args.get("max_results", 5)), 10))
    signal = ctx.state.abort_event if ctx.state is not None else None
    try:
        results = await _duckduckgo_search(query, max_results=max_results, signal=signal)
    except (httpx.HTTPError, ValueError) as exc:
        return f"error: {exc}"
    if not results:
        return "(no results)"
    lines = [f"- {r['title']}\n  {r['url']}" for r in results]
    return truncate_output("\n".join(lines))


def tools() -> list[Tool]:
    """Return web Tool definitions."""
    return [
        Tool(
            name="web_fetch",
            description="Fetch a URL and return its content as markdown (or raw text).",
            run=web_fetch,
            requires_ask=True,
            parameters={
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "Absolute http(s) URL."},
                },
                "required": ["url"],
            },
        ),
        Tool(
            name="web_search",
            description="Search the web (DuckDuckGo) and return top results.",
            run=web_search,
            requires_ask=True,
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query."},
                    "max_results": {
                        "type": "integer",
                        "description": "How many results to return (1-10).",
                        "default": 5,
                    },
                },
                "required": ["query"],
            },
        ),
    ]
