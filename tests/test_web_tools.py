"""SSRF protection and URL validation tests for the web tools.

URL validation happens before any network request, so these tests exercise the gate
directly with IP literals and a monkeypatched resolver -- never real DNS or HTTP.
"""

from __future__ import annotations

import httpx
import pytest

from agent_code.coding_agent.core.tools import web as web_module
from agent_code.coding_agent.core.tools.web import _validate_url, web_fetch


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1/",
        "http://10.0.0.1/",
        "http://172.16.0.1/",
        "http://192.168.1.1/",
        "http://169.254.169.254/latest/meta-data/",
        "http://[::1]/",
        "http://[fe80::1]/",
        "http://[fc00::1]/",
        "http://[::ffff:127.0.0.1]/",
        "http://[::ffff:169.254.169.254]/",
    ],
)
async def test_validate_url_blocks_private_and_loopback_literals(url: str) -> None:
    with pytest.raises(ValueError):
        await _validate_url(url)


async def test_validate_url_blocks_blocked_hostnames() -> None:
    for url in (
        "http://metadata.google.internal/",
        "http://foo.local/",
        "http://foo.internal/",
        "http://localhost/",
    ):
        with pytest.raises(ValueError):
            await _validate_url(url)


async def test_validate_url_allows_public_ip_literal() -> None:
    await _validate_url("http://8.8.8.8/")


async def test_validate_url_blocks_hostname_resolving_to_private_ip(monkeypatch) -> None:
    async def _fake_resolve(host: str, signal: object = None) -> list[str]:
        return ["10.0.0.5"]

    monkeypatch.setattr(web_module, "_resolve_host", _fake_resolve)
    with pytest.raises(ValueError):
        await _validate_url("http://evil.example.com/")


async def test_validate_url_allows_hostname_resolving_to_public_ip(monkeypatch) -> None:
    async def _fake_resolve(host: str, signal: object = None) -> list[str]:
        return ["93.184.216.34"]

    monkeypatch.setattr(web_module, "_resolve_host", _fake_resolve)
    await _validate_url("http://example.com/")


async def test_web_fetch_returns_clear_error_for_private_url(tmp_path) -> None:
    from agent_code.coding_agent import ToolContext

    out = await web_fetch({"url": "http://127.0.0.1/"}, ToolContext(cwd=tmp_path))
    assert out.startswith("error:")
    assert "127.0.0.1" in out


async def test_web_fetch_blocks_redirect_to_private_address(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from agent_code.coding_agent import ToolContext

    async def _fake_resolve(host: str, signal: object = None) -> list[str]:
        return ["93.184.216.34"]

    monkeypatch.setattr(web_module, "_resolve_host", _fake_resolve)

    calls: list[str] = []

    class _RedirectingClient:
        def __init__(self, **kwargs: object) -> None:
            pass

        async def __aenter__(self) -> "_RedirectingClient":
            return self

        async def __aexit__(self, *exc: object) -> None:
            pass

        async def get(self, url: str, **kwargs: object) -> httpx.Response:
            calls.append(url)
            request = httpx.Request("GET", url)
            return httpx.Response(
                302,
                headers={"location": "http://169.254.169.254/latest/meta-data/"},
                request=request,
            )

    monkeypatch.setattr(web_module.httpx, "AsyncClient", _RedirectingClient)
    out = await web_fetch({"url": "https://example.com/"}, ToolContext(cwd=tmp_path))
    assert out.startswith("error:")
    assert "169.254.169.254" in out
    assert calls == ["https://example.com/"]


async def test_http_get_follows_redirect_after_revalidating_target(monkeypatch) -> None:
    from agent_code.coding_agent.core.tools.web import _http_get_with_abort

    async def _fake_resolve(host: str, signal: object = None) -> list[str]:
        return ["93.184.216.34"]

    monkeypatch.setattr(web_module, "_resolve_host", _fake_resolve)

    calls: list[str] = []

    class _FakeClient:
        def __init__(self, **kwargs: object) -> None:
            pass

        async def __aenter__(self) -> "_FakeClient":
            return self

        async def __aexit__(self, *exc: object) -> None:
            pass

        async def get(self, url: str, **kwargs: object) -> httpx.Response:
            calls.append(url)
            request = httpx.Request("GET", url)
            if len(calls) == 1:
                return httpx.Response(
                    302, headers={"location": "/final"}, request=request
                )
            return httpx.Response(200, text="ok", request=request)

    monkeypatch.setattr(web_module.httpx, "AsyncClient", _FakeClient)
    resp = await _http_get_with_abort(
        "https://example.com/start", headers={}, timeout=5.0
    )
    assert resp.text == "ok"
    assert calls == ["https://example.com/start", "https://example.com/final"]


async def test_web_fetch_aborts_promptly_when_abort_event_is_set(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio
    import threading
    import time

    from agent_code.coding_agent import RuntimeState, ToolContext

    release = threading.Event()

    async def _fake_resolve(host: str, signal: object = None) -> list[str]:
        return ["93.184.216.34"]

    monkeypatch.setattr(web_module, "_resolve_host", _fake_resolve)

    class _StallingAsyncClient:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc: object) -> None:
            release.set()

        def get(self, *args, **kwargs):
            return _stalled_get()

    async def _stalled_get():
        await asyncio.to_thread(release.wait, 10.0)
        raise RuntimeError("unreachable")

    monkeypatch.setattr(web_module.httpx, "AsyncClient", _StallingAsyncClient)

    state = RuntimeState()
    threading.Timer(0.1, state.abort_event.set).start()
    started = time.monotonic()
    out = await web_fetch(
        {"url": "https://example.com/"}, ToolContext(cwd=tmp_path, state=state)
    )
    elapsed = time.monotonic() - started
    release.set()

    assert out == "error: request interrupted by user"
    assert elapsed < 1.5
