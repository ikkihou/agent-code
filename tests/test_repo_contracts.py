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
