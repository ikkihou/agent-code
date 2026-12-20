"""Tests for hook command execution and subprocess encoding fallback."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from agent_code.coding_agent.core.hooks import _run_hook_command
from agent_code.coding_agent.core.shell import decode_subprocess_output


async def test_run_hook_command_uses_utf8_for_non_gbk_stdin_and_stdout(tmp_path: Path) -> None:
    text = "hello \U0001f60a"
    command = (
        f'"{sys.executable}" -c "import json,sys; '
        "data=json.load(sys.stdin); "
        "sys.stdout.write(data['tool_input']['text'])\""
    )

    success, output = await _run_hook_command(
        command,
        {"tool_input": {"text": text}},
        tmp_path,
    )

    assert success is True
    assert output == text


def test_decode_subprocess_output_falls_back_to_preferred_legacy_encoding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("locale.getpreferredencoding", lambda do_setlocale=True: "gbk")

    assert decode_subprocess_output("\u4e2d\u6587".encode("gbk")) == "\u4e2d\u6587"


async def test_run_hook_command_aborts_promptly_when_signal_is_set(tmp_path: Path) -> None:
    import threading
    import time

    signal = threading.Event()
    threading.Timer(0.1, signal.set).start()
    command = f'"{sys.executable}" -c "import time; time.sleep(10)"'
    started = time.monotonic()
    success, output = await _run_hook_command(
        command, {"event": "PreToolUse"}, tmp_path, signal=signal
    )
    elapsed = time.monotonic() - started

    assert success is False
    assert output == "hook interrupted by user"
    assert elapsed < 3.0
