"""Tests for read-only bash classification and its permission-policy integration."""

from __future__ import annotations

from pathlib import Path

import pytest

from agent_code.coding_agent.core.command_safety import is_read_only_command
from agent_code.coding_agent.core.permissions import PermissionRequest, decide_permission


@pytest.mark.parametrize(
    "command",
    [
        "git status",
        "git status --short",
        "git diff --stat",
        "git log -n 5",
        "git show HEAD",
        "git grep TODO",
        "git branch -a",
        "git tag -l",
        "git remote -v",
        "git reflog show",
        "git stash list",
        "git config --get user.name",
        "git worktree list",
        "git submodule status",
        "git status && git diff",
        "git status || true",
        "git diff | head -20",
        "git diff; git status",
        "ls -la",
        "cat README.md",
        "head -20 file.txt",
        "tail -n 5 app.log",
        "grep -rn TODO src",
        "rg --glob '*.py' TODO",
        "find . -name '*.py'",
        "wc -l *.py",
        "pwd",
        "echo hello",
        "printf '%s\\n' hello",
        "diff a.txt b.txt",
        "sort -u names.txt",
        "uniq names.txt",
        "jq '.name' package.json",
        "dir",
        "type README.md",
        "findstr TODO file.txt",
        "where git",
        "git.exe status",
    ],
)
def test_read_only_commands_are_allowed(command: str) -> None:
    assert is_read_only_command(command) is True


@pytest.mark.parametrize(
    "command",
    [
        "",
        "   ",
        "git push origin main",
        "git commit -am x",
        "git checkout main",
        "git fetch",
        "git -c core.fsmonitor=evil status",
        "git log --output=out.txt",
        "git diff --ext-diff",
        "git cat-file --textconv HEAD",
        "git branch -d feature",
        "git branch feature",
        "git tag v1.0",
        "git remote add origin url",
        "git reflog expire --all",
        "git stash",
        "git config --global user.name x",
        "rm -rf /",
        "touch file",
        "mkdir build",
        "python -c 'print(1)'",
        "sed -i 's/a/b/' file",
        "awk '{print $1}' file",
        "find . -delete",
        "find . -exec rm {} ;",
        "rg --pre 'cat' TODO",
        "fd -x rm {}",
        "fd --exec=rm {}",
        "sort -o out.txt in.txt",
        "sort -oout.txt in.txt",
        "tree -o out.txt",
        "tree -oout.txt",
        "uniq input.txt output.txt",
        "GOOD=1 git status",
        "GIT_CONFIG_PARAMETERS=core.fsmonitor=evil git status",
        "cat file > out.txt",
        "cat < file",
        "echo $(whoami)",
        "echo `whoami`",
        "git status & rm -rf /",
        "git status\nrm -rf /",
        "/bin/ls -la",
        "./ls",
        "C:\\Windows\\System32\\cmd.exe /c dir",
        "tee out.txt",
        "xargs rm",
        "date",
        "less file.txt",
    ],
)
def test_unsafe_or_unclassifiable_commands_are_not_read_only(command: str) -> None:
    assert is_read_only_command(command) is False


def _bash_request(
    command: str, *, mode: str = "default", background: bool = False, cwd: Path | None = None
) -> PermissionRequest:
    return PermissionRequest(
        tool_name="bash",
        args={"command": command, "background": background},
        mode=mode,
        cwd=cwd or Path(),
    )


def test_default_mode_allows_read_only_bash() -> None:
    assert decide_permission(_bash_request("git status")).behavior == "allow"


def test_default_mode_asks_for_unclassified_bash() -> None:
    assert decide_permission(_bash_request("python -c 'print(1)'")).behavior == "ask"


def test_default_mode_still_denies_dangerous_bash() -> None:
    assert decide_permission(_bash_request("rm -rf /")).behavior == "deny"


def test_plan_mode_allows_read_only_bash() -> None:
    assert decide_permission(_bash_request("git status", mode="plan")).behavior == "allow"


def test_plan_mode_still_denies_writing_bash() -> None:
    assert decide_permission(_bash_request("touch file", mode="plan")).behavior == "deny"


def test_background_read_only_bash_still_asks() -> None:
    assert decide_permission(_bash_request("git status", background=True)).behavior == "ask"


def test_full_access_still_allows_everything() -> None:
    assert decide_permission(_bash_request("touch file", mode="fullAccess")).behavior == "allow"
