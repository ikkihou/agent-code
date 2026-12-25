"""Executable repository contracts.

These replace prose that used to live in ``AGENTS.md``/``CLAUDE.md``. If a rule can
be checked here, it should not be repeated in agent instructions.
"""

from __future__ import annotations

import ast
import importlib
import json
import re
import tomllib
from pathlib import Path

import pytest

from agent_code.coding_agent import (
    INDEX_MAX_BYTES,
    INDEX_MAX_LINES,
    MEMORY_TYPES,
    PERMISSION_MODES,
    default_tools,
    load_agent_md,
)
from agent_code.coding_agent.core import permissions
from agent_code.coding_agent.core.filesystem import (
    DEFAULT_MAX_CHARS,
    DEFAULT_SKIP_DIRS,
    MAX_READ_BYTES,
)
from agent_code.coding_agent.core.shell import _BASH_OUTPUT_MAX_CHARS, MINIMAL_ENV

REPO_ROOT = Path(__file__).resolve().parents[1]
PACKAGE_ROOT = REPO_ROOT / "agent_code"
TEST_ROOT = REPO_ROOT / "tests"
EXPECTED_PACKAGES = {
    "agent",
    "coding_agent",
    "llm",
    "presentation",
}
# Public import roots. Internal modules inside a package import each other
# relatively; code in other packages may only use these curated interfaces.
PUBLIC_INTERFACES = {
    "agent_code.agent",
    "agent_code.coding_agent",
    "agent_code.coding_agent.modes",
    "agent_code.llm",
    "agent_code.presentation",
}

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


def _resolved_imported_symbols(path: Path) -> set[str]:
    """Return absolute ``module.symbol`` names for every ``from ... import ...``."""
    package = _package_name(path).split(".")
    symbols: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if not isinstance(node, ast.ImportFrom):
            continue
        module = node.module or ""
        if node.level:
            keep = len(package) - (node.level - 1)
            base = package[:keep]
            module = ".".join([*base, module]) if module else ".".join(base)
        for alias in node.names:
            if alias.name != "*":
                symbols.add(f"{module}.{alias.name}" if module else alias.name)
    return symbols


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


def test_root_package_is_organized_into_facade_packages() -> None:
    """Root holds only the CLI entrypoints; domain code lives behind layered packages."""
    entries = {
        path.name
        for path in PACKAGE_ROOT.iterdir()
        if path.name != "__pycache__" and not path.name.startswith(".")
    }
    assert entries == EXPECTED_PACKAGES | {"__init__.py", "__main__.py", "cli.py"}

    for name in sorted(EXPECTED_PACKAGES):
        init = PACKAGE_ROOT / name / "__init__.py"
        assert init.exists(), f"missing facade: {name}"
        tree = ast.parse(init.read_text(encoding="utf-8"))
        all_node = next(
            (
                node
                for node in tree.body
                if isinstance(node, ast.Assign)
                and any(
                    isinstance(target, ast.Name) and target.id == "__all__"
                    for target in node.targets
                )
            ),
            None,
        )
        assert all_node is not None and isinstance(all_node.value, ast.List), name
        exported = [
            element.value
            for element in all_node.value.elts
            if isinstance(element, ast.Constant) and isinstance(element.value, str)
        ]
        assert exported == sorted(set(exported)), f"{name} __all__ must be unique and sorted"
        assert all(not symbol.startswith("_") for symbol in exported), (
            f"{name} __all__ must expose public names only"
        )

        module = importlib.import_module(f"agent_code.{name}")
        missing = [symbol for symbol in exported if not hasattr(module, symbol)]
        assert missing == [], f"{name} facade exports missing symbols: {missing}"


def test_public_interface_modules_have_curated_exports() -> None:
    for module_name in sorted(PUBLIC_INTERFACES):
        module = importlib.import_module(module_name)
        exported = getattr(module, "__all__", None)
        assert exported, f"{module_name} must declare __all__"
        assert exported == sorted(set(exported)), module_name
        missing = [symbol for symbol in exported if not hasattr(module, symbol)]
        assert missing == [], f"{module_name} exports missing symbols: {missing}"


def test_cross_package_imports_use_public_interfaces_only() -> None:
    """Packages import each other only through public roots; internals stay private."""
    for path in _python_files(PACKAGE_ROOT):
        rel = path.relative_to(PACKAGE_ROOT).parts
        if len(rel) == 1:
            continue  # root CLI entrypoints are the composition roots
        current_package = rel[0]
        for imported in _resolved_imports(path):
            if not imported.startswith("agent_code."):
                continue
            parts = imported.split(".")
            if parts[1] == current_package:
                continue  # intra-package imports may use internal modules directly
            if imported in PUBLIC_INTERFACES:
                continue
            raise AssertionError(
                f"{path.relative_to(REPO_ROOT)} imports private module {imported}; "
                f"import from a public interface ({', '.join(sorted(PUBLIC_INTERFACES))}) instead"
            )

    for path in _python_files(PACKAGE_ROOT):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        package = _package_name(path).split(".")
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom):
                continue
            module = node.module or ""
            if node.level:
                keep = len(package) - (node.level - 1)
                base = package[:keep]
                module = ".".join([*base, module]) if module else ".".join(base)
            if module not in PUBLIC_INTERFACES:
                continue
            facade = importlib.import_module(module)
            allowed = set(getattr(facade, "__all__", ()))
            for alias in node.names:
                assert alias.name in allowed, (
                    f"{path.relative_to(REPO_ROOT)} imports {alias.name!r} from {module}, "
                    "which is not exported by its public interface"
                )


def test_relative_imports_stay_within_top_level_package_and_shallow() -> None:
    """Relative imports never cross a top-level package and stay at most two levels deep."""
    for path in _python_files(PACKAGE_ROOT):
        rel = path.relative_to(PACKAGE_ROOT).parts
        if len(rel) == 1:
            continue  # root CLI entrypoints are composition roots
        current_package = rel[0]
        package = _package_name(path).split(".")
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.ImportFrom) or not node.level:
                continue
            assert node.level <= 2, (
                f"{path.relative_to(REPO_ROOT)} uses a {node.level}-dot relative import; "
                "import from a public interface instead"
            )
            keep = len(package) - (node.level - 1)
            base = package[:keep]
            module = ".".join([*base, node.module]) if node.module else ".".join(base)
            assert module == f"agent_code.{current_package}" or module.startswith(
                f"agent_code.{current_package}."
            ), (
                f"{path.relative_to(REPO_ROOT)} relatively imports {module}; "
                "cross-package imports must use absolute public interfaces"
            )


def test_modes_depend_on_product_facade_or_bootstrap_not_core_internals() -> None:
    """Frontend modes never reach into coding_agent.core internals."""
    for path in _python_files(PACKAGE_ROOT / "coding_agent" / "modes"):
        imports = _resolved_imports(path)
        offenders = sorted(
            name
            for name in imports
            if name == "agent_code.coding_agent.core"
            or name.startswith("agent_code.coding_agent.core.")
        )
        assert offenders == [], f"{path.relative_to(REPO_ROOT)} imports {offenders}"


def test_layer_dependency_direction() -> None:
    """llm -> agent -> presentation -> coding_agent is one-way; leaves stay independent."""
    allowed_layers: dict[str, tuple[str, ...]] = {
        "llm": (),
        "agent": ("agent_code.llm",),
        "presentation": (),
        "coding_agent": (
            "agent_code.agent",
            "agent_code.llm",
            "agent_code.presentation",
        ),
    }
    for package, allowed in allowed_layers.items():
        for path in _python_files(PACKAGE_ROOT / package):
            module = _module_name(path)
            for imported in _resolved_imports(path):
                if imported == "agent_code" or not imported.startswith("agent_code."):
                    continue
                if imported == module or imported.startswith(module + "."):
                    continue
                if imported.startswith(f"agent_code.{package}"):
                    continue  # intra-package imports are fine
                assert any(
                    imported == prefix or imported.startswith(prefix + ".") for prefix in allowed
                ), f"{module} must not import {imported}"


def test_theme_stays_a_leaf_module() -> None:
    imports = _resolved_imports(PACKAGE_ROOT / "presentation" / "theme.py")
    forbidden = {name for name in imports if name == "textual" or name.startswith("textual.")}
    assert forbidden == set()
    assert not any(name.startswith("agent_code") for name in imports)


def test_presentation_layer_stays_frontend_neutral() -> None:
    """The shared rendering toolkit must not import Textual or coding-agent code."""
    for path in _python_files(PACKAGE_ROOT / "presentation"):
        imports = _resolved_imports(path)
        assert not any(name == "textual" or name.startswith("textual.") for name in imports), path
        for name in imports:
            if not name.startswith("agent_code."):
                continue
            assert name == "agent_code" or name.startswith("agent_code.presentation"), (
                f"{path.relative_to(REPO_ROOT)} imports {name}"
            )


def test_console_path_never_imports_the_ui() -> None:
    for name in (
        "presentation/output.py",
        "coding_agent/core/slash.py",
        "coding_agent/modes/print_mode.py",
    ):
        imports = _resolved_imports(PACKAGE_ROOT / name)
        assert not any(module.startswith("textual") for module in imports), name
        assert not any(
            module.startswith("agent_code.coding_agent.modes.interactive") for module in imports
        ), name


def test_coding_agent_core_is_textual_free() -> None:
    """Headless product code never imports the interactive toolkit or mode package."""
    for path in _python_files(PACKAGE_ROOT / "coding_agent" / "core"):
        imports = _resolved_imports(path)
        assert not any(name == "textual" or name.startswith("textual.") for name in imports), (
            path.relative_to(REPO_ROOT)
        )
        assert not any(name.startswith("agent_code.coding_agent.modes") for name in imports), (
            path.relative_to(REPO_ROOT)
        )


def test_ui_theme_is_only_imported_from_ui() -> None:
    offenders: list[str] = []
    for path in _python_files(PACKAGE_ROOT):
        rel = path.relative_to(PACKAGE_ROOT).parts
        if "modes" in rel and "interactive" in rel:
            continue
        imports = _resolved_imports(path)
        if any(module == "agent_code.coding_agent.modes.interactive.theme" for module in imports):
            offenders.append(str(path.relative_to(REPO_ROOT)))
    assert offenders == []


def test_coding_agent_product_layout() -> None:
    core = PACKAGE_ROOT / "coding_agent" / "core"
    entries = {
        path.name
        for path in core.iterdir()
        if path.name != "__pycache__" and not path.name.startswith(".")
    }
    assert {
        "__init__.py",
        "agent.py",
        "agent_session.py",
        "approval.py",
        "command_safety.py",
        "file_history.py",
        "filesystem.py",
        "hooks.py",
        "memory.py",
        "permissions.py",
        "scheduler.py",
        "session_manager.py",
        "shell.py",
        "slash.py",
        "state.py",
        "system_prompt.py",
        "compaction",
        "tools",
    } <= entries

    tool_names = {
        path.stem
        for path in (core / "tools").glob("*.py")
        if path.name not in {"__init__.py", "context.py", "execution.py", "registry.py"}
    }
    assert {
        "cron",
        "edit",
        "memory",
        "plan",
        "question",
        "read",
        "search",
        "shell",
        "todo",
        "web",
    } <= tool_names

    modes = PACKAGE_ROOT / "coding_agent" / "modes"
    assert {
        path.name
        for path in modes.iterdir()
        if path.name != "__pycache__" and not path.name.startswith(".")
    } == {"__init__.py", "print_mode.py", "interactive"}


def test_ui_is_split_into_subpackages() -> None:
    entries = {
        path.name
        for path in (PACKAGE_ROOT / "coding_agent" / "modes" / "interactive").iterdir()
        if path.name != "__pycache__" and not path.name.startswith(".")
    }
    assert entries == {
        "__init__.py",
        "app.py",
        "layout.py",
        "mode.py",
        "modes.py",
        "prompts.py",
        "selection.py",
        "terminal.py",
        "theme.py",
        "chrome",
        "input",
        "modals",
        "presenters",
        "styles",
        "transcript",
    }


def test_interactive_view_packages_never_touch_core_state_or_other_views() -> None:
    """Views consume pure view-models and public facade types, never core internals or siblings."""
    interactive = PACKAGE_ROOT / "coding_agent" / "modes" / "interactive"
    view_packages = ("chrome", "input", "modals", "transcript")
    internal_prefix = "agent_code.coding_agent.modes.interactive."
    for package in view_packages:
        for path in _python_files(interactive / package):
            imports = _resolved_imports(path)
            symbols = _resolved_imported_symbols(path)
            for name in imports | symbols:
                assert not (
                    name == "agent_code.coding_agent.core"
                    or name.startswith("agent_code.coding_agent.core.")
                ), (path, name)
            for imported in imports | symbols:
                if not imported.startswith(internal_prefix):
                    continue
                target = imported[len(internal_prefix) :].split(".", 1)[0]
                if target in view_packages or target == "presenters":
                    assert target == package, (path, imported)


def test_live_area_has_a_single_ui_owner() -> None:
    """Only SessionPresenter may write LiveArea fields inside the interactive package."""
    interactive = PACKAGE_ROOT / "coding_agent" / "modes" / "interactive"
    allowed = interactive / "presenters" / "session_presenter.py"
    live_fields = {
        "pending_preview",
        "turn_active",
        "queued_prompts",
        "steering_prompts",
        "spinner_frame",
        "stream_pending",
        "open_paragraph",
        "turn_started_at",
        "active_tool",
        "turn_active_started_at",
        "_in_code_fence",
    }
    offenders: list[str] = []
    for path in _python_files(interactive):
        if path == allowed:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            targets: list[ast.expr] = []
            if isinstance(node, ast.Assign):
                targets = list(node.targets)
            elif isinstance(node, ast.AnnAssign | ast.AugAssign):
                targets = [node.target]
            line = getattr(node, "lineno", "?")
            for target in targets:
                if isinstance(target, ast.Attribute) and target.attr in live_fields:
                    offenders.append(f"{path}:{line} writes .{target.attr}")
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "setattr"
                and len(node.args) >= 2
                and isinstance(node.args[1], ast.Constant)
                and node.args[1].value in live_fields
            ):
                offenders.append(f"{path}:{line} setattr(.{node.args[1].value})")
    assert offenders == []
    presenter_tree = ast.parse(allowed.read_text(encoding="utf-8"))
    live_property = next(
        node
        for node in ast.walk(presenter_tree)
        if isinstance(node, ast.FunctionDef) and node.name == "live"
    )
    returns = [node for node in live_property.body if isinstance(node, ast.Return)]
    assert len(returns) == 1 and isinstance(returns[0].value, ast.Call)
    assert isinstance(returns[0].value.func, ast.Attribute)
    assert returns[0].value.func.attr == "live_snapshot"


def test_transcript_formatting_is_widget_free() -> None:
    interactive = PACKAGE_ROOT / "coding_agent" / "modes" / "interactive"
    path = interactive / "transcript" / "formatting.py"
    imports = _resolved_imports(path)
    symbols = _resolved_imported_symbols(path)
    assert not any(name == "textual" or name.startswith("textual.") for name in imports)
    assert not any(
        name == "agent_code.coding_agent.core.state"
        or name.startswith("agent_code.coding_agent.core.state.")
        for name in imports | symbols
    )


def test_prompt_input_has_no_hidden_app_contract() -> None:
    """PromptInput talks to injected router/handlers, never by probing App method names."""
    source = (
        PACKAGE_ROOT / "coding_agent" / "modes" / "interactive" / "input" / "prompt.py"
    ).read_text(encoding="utf-8")
    assert "getattr(self.app" not in source
    assert "action_steer_queued" not in source
    assert "set_terminal_cursor" not in source


def test_interactive_pure_modules_stay_textual_free() -> None:
    interactive = PACKAGE_ROOT / "coding_agent" / "modes" / "interactive"
    for relative in (
        "prompts.py",
        "modes.py",
        "layout.py",
        "transcript/formatting.py",
    ):
        imports = _resolved_imports(interactive / relative)
        assert not any(name == "textual" or name.startswith("textual.") for name in imports), (
            relative
        )


def test_chrome_status_is_io_free_and_terminal_escape_codes_are_isolated() -> None:
    interactive = PACKAGE_ROOT / "coding_agent" / "modes" / "interactive"
    status_imports = _resolved_imports(interactive / "chrome" / "status.py")
    assert "subprocess" not in status_imports
    assert "asyncio" not in status_imports
    for path in _python_files(interactive):
        if path.name == "terminal.py":
            continue
        source = path.read_text(encoding="utf-8")
        assert "\\x1b[?25" not in source, path
        assert '["pbcopy"]' not in source, path


def test_permission_mode_descriptors_cover_core_modes() -> None:
    from agent_code.coding_agent.core.state import PERMISSION_MODES
    from agent_code.coding_agent.modes.interactive.modes import permission_mode_view

    for mode in PERMISSION_MODES:
        view = permission_mode_view(mode)
        assert view.value == mode
        assert view.label
        assert view.status_token
        assert view.prompt_class


def test_three_layer_ui_session_loop_decoupling() -> None:
    """Enforce one-way layering: interactive mode -> AgentSession -> Agent -> agent engine."""
    import inspect

    from agent_code.coding_agent import Agent
    from agent_code.coding_agent.modes.interactive.app import AgentApp

    # 1. AgentApp accepts AgentSession (+ optional initial_output banner) and delegates slash/turn logic.
    sig = inspect.signature(AgentApp.__init__)
    params = [name for name in sig.parameters if name != "self"]
    assert params == ["agent_session", "initial_output"]

    app_imports = _resolved_imports(
        PACKAGE_ROOT / "coding_agent" / "modes" / "interactive" / "app.py"
    )
    assert "agent_code.coding_agent" in app_imports
    assert not any(
        name == "agent_code.coding_agent.core"
        or name.startswith("agent_code.coding_agent.core.")
        for name in app_imports
    ), app_imports
    assert "agent_code.agent" not in app_imports

    mode_imports = _resolved_imports(
        PACKAGE_ROOT / "coding_agent" / "modes" / "interactive" / "mode.py"
    )
    assert "agent_code.coding_agent.bootstrap" in mode_imports
    assert not any(
        name == "agent_code.coding_agent.core"
        or name.startswith("agent_code.coding_agent.core.")
        for name in mode_imports
    ), mode_imports

    # 2. AgentSession and Session persistence are headless: zero Textual / UI mode imports.
    for filename in (
        "coding_agent/core/agent_session.py",
        "coding_agent/core/session_manager.py",
    ):
        imports = _resolved_imports(PACKAGE_ROOT / filename)
        assert not any(name == "textual" or name.startswith("textual.") for name in imports), (
            filename
        )
        assert not any(
            name == "agent_code.coding_agent.modes"
            or name.startswith("agent_code.coding_agent.modes.")
            for name in imports
        ), filename

    # 3. Product Agent composes the generic engine and never imports the session/UI layers.
    assert inspect.isclass(Agent)
    assert callable(getattr(Agent, "run", None))
    agent_imports = _resolved_imports(PACKAGE_ROOT / "coding_agent" / "core" / "agent.py")
    assert "agent_code.agent" in agent_imports
    assert "agent_code.coding_agent.core.agent_session" not in agent_imports
    assert not any(
        name == "agent_code.coding_agent.modes" or name.startswith("agent_code.coding_agent.modes.")
        for name in agent_imports
    )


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
        "agent_code/coding_agent/core/filesystem.py",
        "agent_code/coding_agent/core/session_manager.py",
        "agent_code/coding_agent/core/file_history.py",
        "agent_code/coding_agent/core/memory.py",
        "agent_code/presentation/output.py",
        "agent_code/coding_agent/core/compaction/budget.py",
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

    agent = ast.parse(
        (PACKAGE_ROOT / "coding_agent" / "core" / "agent.py").read_text(encoding="utf-8")
    )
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
        "agent_code/coding_agent/core/agent.py",
        "agent_code/coding_agent/core/tools/execution.py",
        "agent_code/agent/loop.py",
        "agent_code/agent/tools.py",
    ):
        source = (PACKAGE_ROOT.parent / name).read_text(encoding="utf-8")
        assert '{"type": "tool_result"' not in source, name
        assert '{"type": "tool_use"' not in source, name
        assert '{"role": "tool_result"' not in source, name


def test_agent_engine_package_structure_and_layering() -> None:
    """``agent`` holds the generic loop/events/tools/queues and imports only ``llm``."""
    entries = {
        path.name
        for path in (PACKAGE_ROOT / "agent").iterdir()
        if path.name != "__pycache__" and not path.name.startswith(".")
    }
    assert entries == {
        "__init__.py",
        "events.py",
        "loop.py",
        "queues.py",
        "tools.py",
    }
    for path in _python_files(PACKAGE_ROOT / "agent"):
        module = _module_name(path)
        for imported in _resolved_imports(path):
            if imported == "agent_code" or not imported.startswith("agent_code."):
                continue
            if imported.startswith("agent_code.agent"):
                continue
            assert imported == "agent_code.llm" or imported.startswith("agent_code.llm."), (
                f"{module} must not import product module {imported}"
            )


def test_wire_channel_stays_frontend_neutral() -> None:
    """``wire.py`` is shared event vocabulary and stays inside the presentation package."""
    imports = _resolved_imports(PACKAGE_ROOT / "presentation" / "wire.py")
    offenders = [
        name
        for name in imports
        if name == "textual"
        or name.startswith("textual.")
        or (
            name.startswith("agent_code")
            and not (
                name == "agent_code"
                or name == "agent_code.presentation"
                or name.startswith("agent_code.presentation.")
            )
        )
    ]
    assert offenders == []


def test_event_unions_have_explicit_handlers() -> None:
    """Every event in a layer union is handled or explicitly ignored at the next layer."""
    import inspect
    from typing import get_args

    from agent_code.agent import AgentEvent
    from agent_code.coding_agent import Agent, SessionEvent
    from agent_code.coding_agent.modes.interactive.app import AgentApp
    from agent_code.presentation import (
        TranscriptSink,
        WireEvent,
        event_to_chunks,
        preview_lines,
    )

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
    source = (PACKAGE_ROOT / "coding_agent" / "core" / "tools" / "execution.py").read_text(
        encoding="utf-8"
    )
    assert "call.name ==" not in source
    assert "call.name in" not in source


def test_llm_package_layering() -> None:
    """The llm package is a pure leaf: it never imports any other agent_code package."""
    for path in _python_files(PACKAGE_ROOT / "llm"):
        module = _module_name(path)
        for imported in _resolved_imports(path):
            if imported == "agent_code" or not imported.startswith("agent_code."):
                continue
            if imported == module or imported.startswith(module + "."):
                continue
            assert imported.startswith("agent_code.llm"), f"{module} imports {imported}"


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
