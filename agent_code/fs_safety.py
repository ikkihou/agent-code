"""Filesystem safety invariants: cwd confinement, encoding fallback, and read-before-edit checks."""

from __future__ import annotations

import locale
import threading
from dataclasses import dataclass, field
from pathlib import Path

import pathspec

TEXT_SUFFIXES: frozenset[str] = frozenset(
    {
        ".py",
        ".pyi",
        ".md",
        ".rst",
        ".txt",
        ".toml",
        ".yaml",
        ".yml",
        ".json",
        ".cfg",
        ".ini",
        ".env",
        ".sh",
        ".bash",
        ".zsh",
        ".js",
        ".ts",
        ".tsx",
        ".jsx",
        ".html",
        ".css",
        ".sql",
        ".lock",
        ".gitignore",
    }
)

MAX_READ_BYTES = 256 * 1024
DEFAULT_MAX_CHARS = 8000
SOURCE_FILE_ENCODINGS: tuple[str, ...] = ("utf-8", "gb18030", "cp936")

DEFAULT_SKIP_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".agent",
        ".bg",
        ".venv",
        "venv",
        "node_modules",
        "dist",
        "build",
        "__pycache__",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
    }
)


def decode_subprocess_output(data: bytes | None, *, encodings: list[str] | None = None) -> str:
    """Decode subprocess bytes trying UTF-8 first, then system locale encoding."""
    if not data:
        return ""
    candidates = encodings or ["utf-8", locale.getpreferredencoding(False)]
    for encoding in dict.fromkeys(candidates):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def read_text_file(
    path: Path,
    *,
    encodings: tuple[str, ...] | None = None,
) -> tuple[str, str]:
    """Read a source file tolerantly across candidate encodings and return ``(text, encoding)``."""
    raw = path.read_bytes()
    for encoding in encodings or SOURCE_FILE_ENCODINGS:
        try:
            return raw.decode(encoding), encoding
        except UnicodeDecodeError, LookupError:
            continue
    return raw.decode("utf-8", errors="replace"), "utf-8"


def write_text_file(path: Path, content: str, encoding: str = "utf-8") -> None:
    """Write ``content`` to ``path`` preserving exact line endings and encoding."""
    path.write_text(content, encoding=encoding, newline="")


@dataclass
class SkipPolicy:
    """Rules determining which directory names and gitignored paths to skip."""

    skip_dirs: frozenset[str] = DEFAULT_SKIP_DIRS
    gitignore: pathspec.PathSpec | None = None

    @classmethod
    def default(cls, gitignore: pathspec.PathSpec | None = None) -> SkipPolicy:
        """Create a policy with default skip directories and optional gitignore rules."""
        return cls(gitignore=gitignore)


@dataclass
class ReadFileState:
    """Thread-safe tracker of files read in the session (maps path to ``(mtime_ns, char_len)``)."""

    entries: dict[Path, tuple[int, int]] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def record(self, path: Path, content: str) -> None:
        """Record a file's current mtime_ns and character length after reading."""
        try:
            mtime_ns = path.stat().st_mtime_ns
        except OSError:
            return
        with self._lock:
            self.entries[path] = (mtime_ns, len(content))


def resolve_in_cwd(cwd: Path, user_path: str) -> Path:
    """Resolve ``user_path`` relative to ``cwd`` and raise ValueError if it escapes ``cwd``."""
    candidate = (cwd / user_path).resolve()
    cwd_resolved = cwd.resolve()
    try:
        candidate.relative_to(cwd_resolved)
    except ValueError as exc:
        raise ValueError(f"path escapes cwd: {user_path}") from exc
    return candidate


def ensure_text_file(path: Path) -> None:
    """Raise ValueError if ``path`` appears to be a binary file (contains NUL bytes in first 1 KiB)."""
    if path.suffix.lower() in TEXT_SUFFIXES:
        return
    with path.open("rb") as f:
        if b"\x00" in f.read(1024):
            raise ValueError(f"binary file: {path.name}")


def ensure_within_size(path: Path, max_bytes: int = MAX_READ_BYTES) -> None:
    """Raise ValueError if ``path`` exceeds ``max_bytes``."""
    size = path.stat().st_size
    if size > max_bytes:
        raise ValueError(
            f"file too large: {size} bytes > {max_bytes}; read a smaller file or use grep instead"
        )


def should_skip(rel_path: Path, policy: SkipPolicy) -> bool:
    """Return True if ``rel_path`` falls under a skipped directory or matches gitignore."""
    if any(part in policy.skip_dirs for part in rel_path.parts):
        return True
    if policy.gitignore is None:
        return False
    if policy.gitignore.match_file(str(rel_path)):
        return True
    return policy.gitignore.match_file(str(rel_path).rstrip("/") + "/")


def truncate_output(text: str, max_chars: int = DEFAULT_MAX_CHARS) -> str:
    """Truncate ``text`` to ``max_chars`` and append a truncation marker when exceeded."""
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + f"\n[truncated {len(text) - max_chars} chars]"


def load_gitignore(cwd: Path) -> pathspec.PathSpec | None:
    """Parse ``<cwd>/.gitignore`` into a GitIgnoreSpec, or return None if absent."""
    gitignore = cwd / ".gitignore"
    if not gitignore.exists():
        return None
    lines = gitignore.read_text(encoding="utf-8", errors="replace").splitlines()
    return pathspec.GitIgnoreSpec.from_lines(lines)


def ensure_read_before_edit(state: ReadFileState, path: Path) -> str | None:
    """Return an error string if ``path`` has not been read in this session."""
    if path not in state.entries:
        return f"error: file has not been read yet. Read {path.name} first before editing."
    return None


def check_mtime_conflict(state: ReadFileState, path: Path) -> str | None:
    """Return an error string if ``path`` was modified on disk after it was last read."""
    entry = state.entries.get(path)
    if entry is None:
        return None
    read_mtime_ns, _ = entry
    try:
        current_time_ns = path.stat().st_mtime_ns
    except OSError:
        return None
    if current_time_ns > read_mtime_ns:
        return f"error: file was modified after read. Read {path.name} again before editing."
    return None


def apply_single_replace(
    content: str,
    old: str,
    new: str,
    replace_all: bool = False,
) -> tuple[str | None, str | None]:
    """Replace ``old`` with ``new`` in ``content``, returning ``(new_content, error_message)``."""
    if old == "":
        return None, "error: old_string must not be empty."
    if old == new:
        return None, "error: old_string and new_string are exactly the same."

    count = content.count(old)
    if count == 0:
        return None, "error: string to replace not found in file."
    if count > 1 and not replace_all:
        return None, (
            f"error: found {count} matches for old_string. "
            "Use replace_all=True to replace all, or make old_string more specific."
        )

    if replace_all:
        return content.replace(old, new), None
    return content.replace(old, new, 1), None
