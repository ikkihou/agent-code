"""Best-effort classification of shell commands as read-only.

This module decides whether a ``bash`` call may skip the approval prompt. It is
an allowlist, not a security boundary: commands it cannot confidently classify
fall back to the normal ask/deny flow. Compound commands are split on shell
separators and every segment must be read-only; redirections, command
substitution, subshells, and background execution are always treated as unsafe.
"""

from __future__ import annotations

import re
import shlex
from collections.abc import Callable

_MAX_COMMAND_LENGTH = 4000
_SEGMENT_RE = re.compile(r"\|\||&&|;|\|")
_BARE_NAME_RE = re.compile(r"[a-z0-9._-]+")

# Commands with no write-capable flags worth worrying about. Pagers, editors,
# interpreters, and anything that can spawn another program are deliberately
# absent: they either hang or execute arbitrary code.
_PLAIN_READ_ONLY: frozenset[str] = frozenset(
    {
        # Unix
        "ls",
        "cat",
        "head",
        "tail",
        "wc",
        "pwd",
        "echo",
        "printf",
        "which",
        "whereis",
        "type",
        "stat",
        "file",
        "du",
        "df",
        "grep",
        "diff",
        "cmp",
        "comm",
        "cut",
        "tr",
        "nl",
        "rev",
        "base64",
        "md5sum",
        "sha1sum",
        "sha256sum",
        "sha512sum",
        "xxd",
        "od",
        "hexdump",
        "jq",
        "yq",
        "ps",
        "uname",
        "whoami",
        "id",
        "hostname",
        "printenv",
        "cal",
        "uptime",
        "free",
        "lscpu",
        "lsblk",
        "true",
        "false",
        # Windows cmd.exe
        "dir",
        "findstr",
        "where",
        "ver",
        "vol",
        "systeminfo",
        "tasklist",
    }
)

_GIT_READ_ONLY_SUBCOMMANDS: frozenset[str] = frozenset(
    {
        "status",
        "diff",
        "log",
        "show",
        "blame",
        "annotate",
        "shortlog",
        "describe",
        "rev-parse",
        "rev-list",
        "ls-files",
        "ls-tree",
        "show-ref",
        "for-each-ref",
        "grep",
        "whatchanged",
        "name-rev",
        "merge-base",
        "cherry",
        "count-objects",
        "cat-file",
        "version",
        "help",
    }
)

_GIT_UNSAFE_ARG_PREFIXES: tuple[str, ...] = (
    "--output",
    "--ext-diff",
    "--textconv",
    "--open-files-in-pager",
)

_GIT_BRANCH_READ_FLAGS: frozenset[str] = frozenset(
    {
        "-a",
        "-r",
        "-v",
        "-vv",
        "-l",
        "--all",
        "--remotes",
        "--verbose",
        "--list",
        "--show-current",
        "--color",
        "--no-color",
        "--column",
        "--no-column",
        "-i",
        "--ignore-case",
        "--omit-empty",
    }
)

_GIT_TAG_READ_FLAGS: frozenset[str] = frozenset(
    {
        "-l",
        "--list",
        "-n",
        "--color",
        "--no-color",
        "--column",
        "--no-column",
    }
)

_GIT_CONFIG_READ_FLAGS: frozenset[str] = frozenset(
    {"--get", "--get-all", "--get-regexp", "--list", "-l"}
)

_FIND_UNSAFE_ACTIONS: frozenset[str] = frozenset(
    {
        "-delete",
        "-exec",
        "-execdir",
        "-ok",
        "-okdir",
        "-fprint",
        "-fprint0",
        "-fprintf",
        "-fls",
    }
)


def _has_any_token(args: list[str], flags: frozenset[str]) -> bool:
    return any(arg in flags for arg in args)


def _find_is_read_only(args: list[str]) -> bool:
    """Reject find actions that delete files, execute commands, or write files."""
    return not any(arg in _FIND_UNSAFE_ACTIONS for arg in args)


def _rg_is_read_only(args: list[str]) -> bool:
    """``rg --pre`` runs an arbitrary preprocessor command."""
    return not any(arg == "--pre" or arg.startswith("--pre=") for arg in args)


def _fd_is_read_only(args: list[str]) -> bool:
    """``fd --exec`` / ``-x`` / ``-X`` run arbitrary commands."""
    return not any(arg.startswith(("-x", "-X", "--exec")) for arg in args)


def _sort_is_read_only(args: list[str]) -> bool:
    """``sort -o FILE`` / ``--output FILE`` writes a file."""
    for arg in args:
        if arg.startswith("--output"):
            return False
        if arg.startswith("-") and not arg.startswith("--") and "o" in arg[1:]:
            return False
    return True


def _tree_is_read_only(args: list[str]) -> bool:
    """``tree -o FILE`` writes the listing to a file."""
    for arg in args:
        if arg.startswith("--output"):
            return False
        if arg.startswith("-") and not arg.startswith("--") and "o" in arg[1:]:
            return False
    return True


def _uniq_is_read_only(args: list[str]) -> bool:
    """``uniq INPUT OUTPUT`` writes to OUTPUT; allow at most one positional arg."""
    positional = [arg for arg in args if not arg.startswith("-")]
    return len(positional) <= 1


_COMMAND_VALIDATORS: dict[str, Callable[[list[str]], bool]] = {
    "find": _find_is_read_only,
    "rg": _rg_is_read_only,
    "fd": _fd_is_read_only,
    "sort": _sort_is_read_only,
    "tree": _tree_is_read_only,
    "uniq": _uniq_is_read_only,
}


def _is_read_only_git(args: list[str]) -> bool:
    """Validate a ``git`` invocation by restricting it to read-only subcommands."""
    if not args:
        return False
    subcommand, rest = args[0], args[1:]
    if any(arg.startswith(prefix) for arg in rest for prefix in _GIT_UNSAFE_ARG_PREFIXES):
        return False

    if subcommand in _GIT_READ_ONLY_SUBCOMMANDS:
        return True
    if subcommand == "branch":
        return all(arg in _GIT_BRANCH_READ_FLAGS for arg in rest)
    if subcommand == "tag":
        return all(arg in _GIT_TAG_READ_FLAGS for arg in rest)
    if subcommand == "remote":
        return not rest or _has_any_token(rest, frozenset({"-v", "--verbose"})) or (
            rest[0] in {"show", "get-url"}
        )
    if subcommand == "reflog":
        return not rest or rest[0] == "show"
    if subcommand == "stash":
        return bool(rest) and rest[0] in {"list", "show"}
    if subcommand == "config":
        return _has_any_token(rest, _GIT_CONFIG_READ_FLAGS)
    if subcommand == "worktree":
        return rest[:1] == ["list"]
    if subcommand == "submodule":
        return rest[:1] in (["status"], ["summary"])
    return False


def _is_read_only_segment(segment: str) -> bool:
    """Classify one command between shell separators."""
    try:
        tokens = shlex.split(segment, posix=True)
    except ValueError:
        return False

    # Do not strip NAME=value prefixes: GIT_CONFIG_PARAMETERS / GIT_PAGER /
    # GIT_SSH_COMMAND and friends can turn an otherwise read-only command into
    # arbitrary code execution, so anything with an assignment asks for approval.
    if not tokens:
        return False

    # A bare '&' background the segment; shlex keeps it as its own token.
    if any(token == "&" for token in tokens):
        return False

    name = tokens[0].lower()
    if name.endswith(".exe"):
        name = name[:-4]
    # Only bare command names are allowed: './tool', '/bin/ls', and Windows
    # paths all bypass the allowlist and fall through to approval.
    if not _BARE_NAME_RE.fullmatch(name):
        return False

    args = tokens[1:]
    if name == "git":
        return _is_read_only_git(args)
    validator = _COMMAND_VALIDATORS.get(name)
    if validator is not None:
        return validator(args)
    return name in _PLAIN_READ_ONLY


def is_read_only_command(command: str) -> bool:
    """Return True when every segment of ``command`` is confidently read-only."""
    command = command.strip()
    if not command or len(command) > _MAX_COMMAND_LENGTH:
        return False
    if any(char in command for char in ("\n", "\r", "`", "$(", "<", ">", "(", ")")):
        return False
    segments = _SEGMENT_RE.split(command)
    return all(_is_read_only_segment(segment) for segment in segments)
