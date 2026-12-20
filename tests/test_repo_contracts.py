"""Executable repository contracts.

These replace prose that used to live in ``AGENTS.md``/``CLAUDE.md``. If a rule can
be checked here, it should not be repeated in agent instructions.
"""

from __future__ import annotations

import ast
import json
import re
import tomllib
from pathlib import Path

import pytest

from agent_code import permissions
from agent_code.fs_safety import DEFAULT_MAX_CHARS, DEFAULT_SKIP_DIRS, MAX_READ_BYTES
from agent_code.memory import (
    INDEX_MAX_BYTES,
    INDEX_MAX_LINES,
    MEMORY_TYPES,
    load_agent_md,
)
from agent_code.runtime import PERMISSION_MODES
from agent_code.shell_runner import _BASH_OUTPUT_MAX_CHARS, MINIMAL_ENV
from agent_code.tools import default_tools

REPO_ROOT = Path(__file__).resolve().parents[1]
PACKAGE_ROOT = REPO_ROOT / "agent_code"
TEST_ROOT = REPO_ROOT / "tests"

_TYPE_IGNORE_RE = re.compile(r"#\s*type:\s*ignore")
_HAN_RE = re.compile(r"[\u4e00-\u9fff]")


def _python_files(root: Path) -> list[Path]:
    return sorted(
        path
        for path in root.rglob("*.py")
        if "__pycache__" not in path.parts and ".pytest_cache" not in path.parts
    )


def _module_name(path: Path) -> str:
    parts = list(path.relative_to(REPO_ROOT).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _package_name(path: Path) -> str:
    module = _module_name(path)
    return module if path.name == "__init__.py" else module.rsplit(".", 1)[0]


def _resolved_imports(path: Path) -> set[str]:
    """Return absolute module names imported by ``path`` (relative imports resolved)."""
    package = _package_name(path).split(".")
    imports: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            imports.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if node.level:
                keep = len(package) - (node.level - 1)
                base = package[:keep]
                module = ".".join([*base, module]) if module else ".".join(base)
            if module:
                imports.add(module)
    return imports


# ---- Python toolchain -------------------------------------------------------


def test_no_type_ignore_suppressions() -> None:
    """Type errors are fixed by narrowing, not silenced."""
    offenders = [
        str(path.relative_to(REPO_ROOT))
        for path in [*_python_files(PACKAGE_ROOT), *_python_files(TEST_ROOT)]
        if _TYPE_IGNORE_RE.search(path.read_text(encoding="utf-8"))
    ]
    assert offenders == []


def test_source_text_is_english() -> None:
    """Comments, docstrings, and user-facing strings stay English."""
    offenders = [
        str(path.relative_to(REPO_ROOT))
        for path in _python_files(PACKAGE_ROOT)
        if _HAN_RE.search(path.read_text(encoding="utf-8"))
    ]
    assert offenders == []


def test_python_version_pins_agree() -> None:
    """The interpreter version is pinned identically in all four places."""
    dot_version = (REPO_ROOT / ".python-version").read_text(encoding="utf-8").strip()
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    requires_python = str(pyproject["project"]["requires-python"])
    ty_version = str(pyproject["tool"]["ty"]["environment"]["python-version"])
    pyright = json.loads((REPO_ROOT / "pyrightconfig.json").read_text(encoding="utf-8"))
    pyright_version = str(pyright["pythonVersion"])

    match = re.search(r"\d+\.\d+", requires_python)
    assert match is not None, requires_python
    assert {match.group(0), ty_version, pyright_version} == {dot_version}


# ---- Tool registry and permissions -----------------------------------------


def test_readonly_tool_metadata_matches_permission_table() -> None:
    """``Tool.is_read_only`` and ``_READONLY_TOOLS`` are the same set."""
    tools = {tool.name: tool for tool in default_tools().list()}
    declared = {name for name, tool in tools.items() if tool.is_read_only}
    assert declared == permissions._READONLY_TOOLS


def test_permission_tables_only_name_registered_tools() -> None:
    tools = {tool.name for tool in default_tools().list()}
    named = (
        permissions._READONLY_TOOLS
        | permissions._PLAN_ALLOWED_WRITES
        | permissions._LOW_RISK_WRITES
        | permissions._ASK_TOOLS
    )
    assert named <= tools


def _decision(tool_name: str, mode: str) -> str:
    request = permissions.PermissionRequest(
        tool_name=tool_name,
        args={},
        mode=mode,
        cwd=REPO_ROOT,
    )
    return permissions.decide_permission(request).behavior


def test_permission_decision_matrix() -> None:
    """Read-only tools are allowed everywhere; writes are denied in plan mode."""
    tools = {tool.name for tool in default_tools().list()}
    for name in tools:
        if name in permissions._ASK_TOOLS:
            assert _decision(name, "default") == "ask", name
            assert _decision(name, "plan") == "ask", name
        elif name in permissions._READONLY_TOOLS:
            assert _decision(name, "default") == "allow", name
            assert _decision(name, "plan") == "allow", name
        elif name in permissions._PLAN_ALLOWED_WRITES:
            assert _decision(name, "default") == "allow", name
            assert _decision(name, "plan") == "allow", name
        elif name in permissions._LOW_RISK_WRITES:
            assert _decision(name, "default") == "allow", name
            assert _decision(name, "plan") == "deny", name
        else:
            assert _decision(name, "default") == "ask", name
            assert _decision(name, "plan") == "deny", name

        expected_full = "ask" if name == "ask_user_question" else "allow"
        assert _decision(name, "fullAccess") == expected_full, name

    assert _decision("not_a_tool", "default") == "ask"
    assert _decision("not_a_tool", "plan") == "deny"
    assert _decision("not_a_tool", "fullAccess") == "allow"


# ---- Layering ---------------------------------------------------------------


def test_theme_stays_a_leaf_module() -> None:
    imports = _resolved_imports(PACKAGE_ROOT / "theme.py")
    forbidden = {name for name in imports if name == "textual" or name.startswith("textual.")}
    assert forbidden == set()
    assert not any(name.startswith("agent_code.ui") for name in imports)


def test_console_path_never_imports_the_ui() -> None:
    for name in ("output.py", "slash.py"):
        imports = _resolved_imports(PACKAGE_ROOT / name)
        assert not any(module.startswith("agent_code.ui") for module in imports), name


def test_ui_theme_is_only_imported_from_ui() -> None:
    offenders: list[str] = []
    for path in _python_files(PACKAGE_ROOT):
        if "ui" in path.relative_to(PACKAGE_ROOT).parts:
            continue
        imports = _resolved_imports(path)
        if any(module == "agent_code.ui.theme" for module in imports):
            offenders.append(str(path.relative_to(REPO_ROOT)))
    assert offenders == []


def test_ui_is_split_into_subpackages() -> None:
    entries = {
        path.name
        for path in (PACKAGE_ROOT / "ui").iterdir()
        if path.name != "__pycache__" and not path.name.startswith(".")
    }
    assert entries == {
        "__init__.py",
        "app.py",
        "theme.py",
        "chrome",
        "input",
        "modals",
        "styles",
        "transcript",
    }


def test_three_layer_ui_session_loop_decoupling() -> None:
    """Enforce one-way layering across UI (AgentApp) -> AgentSession -> Agent -> AgentLoop."""
    import inspect

    from agent_code.agent import Agent
    from agent_code.ui.app import AgentApp

    # 1. AgentApp accepts AgentSession (+ optional initial_output banner) and delegates slash/turn logic.
    sig = inspect.signature(AgentApp.__init__)
    params = [name for name in sig.parameters if name != "self"]
    assert params == ["agent_session", "initial_output"]

    app_imports = _resolved_imports(PACKAGE_ROOT / "ui" / "app.py")
    assert "agent_code.agent_session" in app_imports
    assert "agent_code.slash" not in app_imports
    assert "agent_code.agent" not in app_imports
    assert "agent_code.context" not in app_imports

    # 2. AgentSession and Session are completely headless: zero Textual or agent_code.ui imports.
    for filename in ("agent_session.py", "session.py"):
        imports = _resolved_imports(PACKAGE_ROOT / filename)
        assert not any(
            name == "textual" or name.startswith("textual.") for name in imports
        ), filename
        assert not any(
            name == "agent_code.ui" or name.startswith("agent_code.ui.") for name in imports
        ), filename

    # 3. Agent state machine (agent.py) wraps stateless core.loop and never imports AgentSession or UI.
    assert inspect.isclass(Agent)
    assert callable(getattr(Agent, "run", None))
    agent_imports = _resolved_imports(PACKAGE_ROOT / "agent.py")
    assert "agent_code.core.loop" in agent_imports
    assert "agent_code.agent_session" not in agent_imports
    assert not any(name.startswith("agent_code.ui") for name in agent_imports)


# ---- Async runtime ----------------------------------------------------------


def _in_function_calls(path: Path) -> set[str]:
    """Return the dotted call names invoked as ``name(...)`` anywhere in ``path``."""
    calls: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Name):
            calls.add(func.id)
        elif isinstance(func, ast.Attribute):
            parts: list[str] = [func.attr]
            base = func.value
            while isinstance(base, ast.Attribute):
                parts.append(base.attr)
                base = base.value
            if isinstance(base, ast.Name):
                parts.append(base.id)
            calls.add(".".join(reversed(parts)))
    return calls


_THREAD_TYPES = {"threading.Thread", "threading.Timer"}


def test_package_spawns_no_threads() -> None:
    """Nothing in the package starts an OS thread: the CLI and TUI run on asyncio.

    Blocking library calls go through ``asyncio.to_thread`` (the default executor),
    and subprocesses through ``asyncio.create_subprocess_exec``.
    """
    offenders: list[str] = []
    for path in _python_files(PACKAGE_ROOT):
        calls = _in_function_calls(path)
        if calls & _THREAD_TYPES:
            offenders.append(str(path.relative_to(REPO_ROOT)))
    assert offenders == []


def test_thread_locks_live_only_in_pure_sync_modules() -> None:
    """A ``threading.Lock`` guards state that is reachable from more than one loop.

    Modules that always run on the live event loop keep no lock; the allowlist below
    is the set of modules that own data structures exercised by concurrent callers.
    """
    allowed = {
        "agent_code/fs_safety.py",
        "agent_code/session.py",
        "agent_code/file_history.py",
        "agent_code/memory.py",
        "agent_code/output.py",
        "agent_code/context.py",
    }
    offenders: list[str] = []
    for path in _python_files(PACKAGE_ROOT):
        imports = _resolved_imports(path)
        if "threading" not in imports:
            continue
        rel = path.relative_to(REPO_ROOT).as_posix()
        text = path.read_text(encoding="utf-8")
        if "threading.Event" in text:
            continue  # abort_event is shared with helper threads
        if rel not in allowed:
            offenders.append(rel)
    assert offenders == []


def test_asyncio_run_is_confined_to_the_cli() -> None:
    """Only the synchronous CLI entry may cross into an event loop with ``asyncio.run``."""
    for path in _python_files(PACKAGE_ROOT):
        if path.relative_to(REPO_ROOT) == Path("agent_code/cli.py"):
            continue
        assert "asyncio.run" not in path.read_text(encoding="utf-8"), path


def test_model_provider_stream_is_async() -> None:
    """The provider seam used by multi-LLM is an async iterator.

    Every ``complete_stream`` implementation must be an ``async def`` generator that
    yields ``ModelStreamEvent``; the agent loop consumes it with ``async for``.
    """
    def _iter_annotation(node: ast.expr | None) -> bool:
        if isinstance(node, ast.Subscript):
            node = node.value
        return isinstance(node, ast.Name) and node.id == "AsyncIterator"

    implementations = 0
    for path in _python_files(PACKAGE_ROOT / "llm"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == "complete_stream":
                if not _iter_annotation(node.returns):
                    raise AssertionError(
                        f"a complete_stream stub must return AsyncIterator: {path}"
                    )
            elif isinstance(node, ast.AsyncFunctionDef) and node.name == "complete_stream":
                implementations += 1
    assert implementations >= 2  # AnthropicProvider and MockProvider

    agent = ast.parse((PACKAGE_ROOT / "agent.py").read_text(encoding="utf-8"))
    async_for_targets = [n.iter for n in ast.walk(agent) if isinstance(n, ast.AsyncFor)]
    assert any(
        isinstance(target, ast.Call)
        and isinstance(target.func, ast.Attribute)
        and target.func.attr == "complete_stream"
        for target in async_for_targets
    ), "the agent loop must consume complete_stream with 'async for'"


# ---- Stable limits and local state -----------------------------------------


def test_documented_limits_are_stable() -> None:
    assert MAX_READ_BYTES == 256 * 1024
    assert DEFAULT_MAX_CHARS == 8000
    assert _BASH_OUTPUT_MAX_CHARS == 12000
    assert set(MINIMAL_ENV) == {"PATH", "HOME", "USER", "SHELL"}
    assert PERMISSION_MODES == ("default", "plan", "fullAccess")
    assert MEMORY_TYPES == ("user", "feedback", "project", "reference")
    assert (INDEX_MAX_LINES, INDEX_MAX_BYTES) == (200, 25 * 1024)
    assert {".git", ".agent", ".bg", ".venv"} <= DEFAULT_SKIP_DIRS


def test_runtime_loads_agent_md_singular_only(tmp_path: Path) -> None:
    """Only ``AGENT.md`` is injected; ``AGENTS.md`` stays a developer guide."""
    (tmp_path / "AGENT.md").write_text("RUNTIME_RULES", encoding="utf-8")
    (tmp_path / "AGENTS.md").write_text("DEVELOPER_RULES", encoding="utf-8")
    loaded = load_agent_md(tmp_path)
    assert loaded is not None
    assert "RUNTIME_RULES" in loaded
    assert "DEVELOPER_RULES" not in loaded


def test_local_state_is_gitignored() -> None:
    lines = {
        line.strip()
        for line in (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    }
    assert {".agent/*", ".bg/", "hooks.json"} <= lines


# ---- Context budget ---------------------------------------------------------


def test_agent_instructions_stay_minimal() -> None:
    """Root instructions are a pointer to contracts, not a second architecture doc."""
    assert (REPO_ROOT / "AGENTS.md").stat().st_size <= 4096
    assert (REPO_ROOT / "CLAUDE.md").stat().st_size <= 512
    assert sorted((REPO_ROOT / "docs").glob("*.md")) == []


def test_instruction_file_references_exist() -> None:
    """Every path cited by the instructions is real, so pointers cannot rot."""
    text = (REPO_ROOT / "AGENTS.md").read_text(encoding="utf-8")
    text += (REPO_ROOT / "CLAUDE.md").read_text(encoding="utf-8")
    referenced = {
        ref
        for ref in re.findall(r"`([^`]+)`", text)
        if ref.endswith((".py", ".md"))
        and not ref.startswith(("http://", "https://"))
        and ref != "AGENT.md"
    }
    missing = sorted(ref for ref in referenced if not (REPO_ROOT / ref).exists())
    assert missing == []


# ---- Canonical message format (multi-LLM seam) -------------------------------


def test_canonical_blocks_use_shared_constructors() -> None:
    """Agent loop and tool execution build canonical messages/blocks via llm.types, not dict literals.

    Hand-crafted ``tool_result``/``tool_use`` dicts in the loop and execution path would
    fork the canonical format; the constructors in ``llm/types.py`` are the single source.
    """
    for name in (
        "agent_code/agent.py",
        "agent_code/tool_execution.py",
        "agent_code/core/loop.py",
        "agent_code/core/tools.py",
    ):
        source = (PACKAGE_ROOT.parent / name).read_text(encoding="utf-8")
        assert '{"type": "tool_result"' not in source, name
        assert '{"type": "tool_use"' not in source, name
        assert '{"role": "tool_result"' not in source, name


def test_core_package_structure_and_layering() -> None:
    """``agent_code.core`` contains loop/events/tools/queues and never imports product modules."""
    entries = {
        path.name
        for path in (PACKAGE_ROOT / "core").iterdir()
        if path.name != "__pycache__" and not path.name.startswith(".")
    }
    assert {"__init__.py", "loop.py", "events.py", "tools.py", "queues.py"} <= entries

    forbidden_prefixes = (
        "agent_code.agent",
        "agent_code.agent_session",
        "agent_code.wire",
        "agent_code.session",
        "agent_code.compaction",
        "agent_code.memory",
        "agent_code.permissions",
        "agent_code.approval",
        "agent_code.hooks",
        "agent_code.tool_execution",
        "agent_code.ui",
        "agent_code.cli",
        "agent_code.slash",
        "agent_code.output",
    )
    for path in _python_files(PACKAGE_ROOT / "core"):
        module = _module_name(path)
        for imported in _resolved_imports(path):
            assert not any(
                imported == prefix or imported.startswith(prefix + ".")
                for prefix in forbidden_prefixes
            ), f"{module} must not import product module {imported}"


def test_wire_channel_stays_frontend_neutral() -> None:
    """``wire.py`` is shared event vocabulary and never imports UI or orchestrator layers."""
    imports = _resolved_imports(PACKAGE_ROOT / "wire.py")
    forbidden = (
        "textual",
        "agent_code.ui",
        "agent_code.agent",
        "agent_code.core",
        "agent_code.session",
        "agent_code.cli",
    )
    offenders = [
        name
        for name in imports
        if any(name == prefix or name.startswith(prefix + ".") for prefix in forbidden)
    ]
    assert offenders == []


def test_event_unions_have_explicit_handlers() -> None:
    """Every event in a layer union is handled or explicitly ignored at the next layer."""
    import inspect
    from typing import get_args

    from agent_code.agent import Agent
    from agent_code.agent_session import SessionEvent
    from agent_code.core.events import AgentEvent
    from agent_code.ui.app import AgentApp
    from agent_code.ui.transcript.events import event_to_chunks
    from agent_code.ui.transcript.live import preview_lines
    from agent_code.ui.transcript.sink import TranscriptSink
    from agent_code.wire import WireEvent

    agent_handlers = inspect.getsource(Agent._on_event)
    ignored_core_events = {"AgentStart", "AgentEnd", "StepStart", "StepEnd", "MessageStart"}
    for event_cls in get_args(AgentEvent):
        name = event_cls.__name__
        assert name in agent_handlers or name in ignored_core_events, name

    wire_renderers = (
        inspect.getsource(TranscriptSink._handle_event)
        + inspect.getsource(event_to_chunks)
        + inspect.getsource(preview_lines)
    )
    for event_cls in get_args(WireEvent):
        assert event_cls.__name__ in wire_renderers, event_cls.__name__

    session_handlers = inspect.getsource(AgentApp._on_session_event)
    for event_cls in get_args(SessionEvent):
        assert event_cls.__name__ in session_handlers, event_cls.__name__


def test_tool_pipeline_uses_metadata_instead_of_tool_name_branches() -> None:
    """Tool execution pipeline dispatches via tool policy metadata, not ``if call.name == ...``."""
    source = (PACKAGE_ROOT / "tool_execution.py").read_text(encoding="utf-8")
    assert "call.name ==" not in source
    assert "call.name in" not in source


def test_llm_package_layering() -> None:
    """The llm package stays a leaf: it never imports agent loop, UI, or tools layers.

    Inside the package only intra-llm imports and ``agent_code.context`` are allowed;
    the agent loop depends on llm, never the reverse.
    """
    for path in _python_files(PACKAGE_ROOT / "llm"):
        module = _module_name(path)
        for imported in _resolved_imports(path):
            if not imported.startswith("agent_code"):
                continue
            allowed = {
                "agent_code",
                "agent_code.context",
            }
            if imported == module or imported.startswith(module + "."):
                continue  # intra-module import (adapter files live in subpackages)
            if imported.startswith("agent_code.llm"):
                continue  # intra-package imports are fine
            assert imported in allowed, f"{module} imports {imported}"


# ---- LLM configuration contract ----------------------------------------------


def test_llm_config_schema_and_auth_chain(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Config schema and auth resolution order are the executable contract.

    ``~/.config/agent-code/settings.json`` is the only source: providers not
    declared there do not exist, there are no built-in provider defaults, and
    auth resolves plaintext -> api_key_env (settings env block, then process env).
    """
    from agent_code.llm import config as llm_config
    from agent_code.llm.config import ProviderConfig, load_settings, resolve_api_key

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    llm_config.reset_settings_cache()

    config_dir = tmp_path / ".config" / "agent-code"
    config_dir.mkdir(parents=True)
    (config_dir / "settings.json").write_text(
        json.dumps(
            {
                "env": {"VENDOR_KEY": "sk-settings"},
                "default_provider": "vendor",
                "providers": {
                    "vendor": {
                        "protocol": "openai-completions",
                        "base_url": "https://vendor.example/v1",
                        "api_key_env": "VENDOR_KEY",
                        "models": ["m1", "m2"],
                        "default_model": "m1",
                        "context_window": 65536,
                    },
                    "custom": {
                        "protocol": "openai-completions",
                        "base_url": "http://localhost:8000/v1",
                        "api_key": "none",
                        "models": ["Q"],
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    settings = load_settings(home=tmp_path)
    assert settings.default_provider == "vendor"
    assert set(settings.providers) == {"vendor", "custom"}  # nothing else exists
    vendor = settings.providers["vendor"]
    assert vendor.protocol == "openai-completions"
    assert vendor.base_url == "https://vendor.example/v1"
    assert vendor.default_model == "m1"
    assert vendor.context_window == 65536

    # Auth chain: plaintext beats api_key_env; env resolves from the settings env block.
    assert resolve_api_key(vendor) == "sk-settings"
    custom = settings.providers["custom"]
    assert resolve_api_key(custom) == "none"

    # An undeclared provider resolves no key and no config.
    undeclared = ProviderConfig(name="ghost", protocol="openai-completions", base_url="")
    assert resolve_api_key(undeclared) is None
    assert llm_config.get_provider("ghost") is None

    llm_config.reset_settings_cache()
