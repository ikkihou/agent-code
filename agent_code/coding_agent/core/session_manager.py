"""Append-only JSONL session persistence and structured transcript sidecar."""

from __future__ import annotations

import json
import threading
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

from agent_code.presentation import (
    OutputChunk,
    Span,
    ThinkingItem,
    ToolCallItem,
    TranscriptItem,
    render_user_prompt,
)

from .state import RuntimeState

PREFERENCES_KIND = "session_preferences"
_PREVIEW_MAX_CHARS = 60
_FILE_LOCKS_GUARD = threading.Lock()
_FILE_LOCKS: dict[Path, threading.RLock] = {}


def _get_file_lock(path: Path) -> threading.RLock:
    """Return a shared re-entrant lock for ``path`` across Session instances."""
    resolved = path.resolve()
    with _FILE_LOCKS_GUARD:
        lock = _FILE_LOCKS.get(resolved)
        if lock is None:
            lock = threading.RLock()
            _FILE_LOCKS[resolved] = lock
        return lock


@dataclass(frozen=True)
class SessionSummary:
    """Metadata summary for a persisted session file."""

    session_id: str
    message_count: int
    modified_at: float
    preview: str = ""


def _parse_transcript_item(data: dict[str, Any]) -> TranscriptItem:
    """Deserialize a JSONL transcript record into a TranscriptItem."""
    kind = data.get("kind", "text")
    if kind == "thinking":
        return ThinkingItem(
            str(data.get("text", "")),
            duration=float(data.get("duration", 0.0)),
        )
    if kind == "tool":
        return ToolCallItem(
            name=str(data.get("name", "")),
            args_preview=str(data.get("args_preview", "")),
            status=str(data.get("status", "ok")),
            args_full=str(data.get("args_full", "")),
            result=str(data.get("result", "")),
        )
    raw_spans = data.get("spans")
    return OutputChunk(
        str(data.get("text", "")),
        format=data.get("format", "plain"),
        full_width=bool(data.get("full_width", False)),
        spans=(
            tuple(Span(str(text), str(role)) for role, text in raw_spans) if raw_spans else ()
        ),
    )


def _serialize_transcript_item(item: TranscriptItem) -> dict[str, Any] | None:
    """Serialize a TranscriptItem to a JSON-compatible dict, or None if empty."""
    if isinstance(item, ThinkingItem):
        if not item.text.strip():
            return None
        return {
            "kind": "thinking",
            "text": item.text,
            "duration": item.duration,
        }
    if isinstance(item, ToolCallItem):
        return {
            "kind": "tool",
            "name": item.name,
            "args_preview": item.args_preview,
            "args_full": item.args_full,
            "status": item.status,
            "result": item.result,
        }
    if not item.text:
        return None
    record: dict[str, Any] = {"kind": "text", "text": item.text, "format": item.format}
    if item.spans:
        record["spans"] = [[span.role, span.text] for span in item.spans]
    if item.full_width:
        record["full_width"] = True
    return record


def _is_session_file(path: Path) -> bool:
    """Return True for a primary session ``.jsonl`` file (excluding ``.transcript.jsonl``)."""
    return not path.name.endswith(".transcript.jsonl")


def _sanitize_cwd(cwd: Path) -> str:
    """Convert an absolute working directory path into a flat directory name."""
    path_str = str(cwd.resolve())
    sanitized = path_str.replace("/", "_").replace(":", "_").replace("\\", "_")
    return sanitized.lstrip("_")


def _session_dir(cwd: Path) -> Path:
    """Return the session storage directory for ``cwd``, creating it if needed."""
    dir_path = cwd / ".agent" / "sessions" / _sanitize_cwd(cwd)
    dir_path.mkdir(parents=True, exist_ok=True)
    return dir_path


def list_sessions(cwd: Path) -> list[SessionSummary]:
    """Return ``SessionSummary`` records for ``cwd`` sorted newest first."""
    sessions_dir = _session_dir(cwd)
    if not sessions_dir.is_dir():
        return []

    summaries: list[SessionSummary] = []
    for file_path in sessions_dir.rglob("*.jsonl"):
        if not _is_session_file(file_path):
            continue
        message_count = 0
        preview = ""
        try:
            for line in file_path.read_text(encoding="utf-8").splitlines():
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(record, dict):
                    continue
                role = record.get("role")
                if role in {"user", "assistant"}:
                    message_count += 1
                if not preview and role == "user" and isinstance(record.get("content"), str):
                    text = " ".join(record["content"].split())
                    if text and not text.startswith("<compacted-history>"):
                        preview = (
                            text[: _PREVIEW_MAX_CHARS - 3] + "..."
                            if len(text) > _PREVIEW_MAX_CHARS
                            else text
                        )
            modified_at = file_path.stat().st_mtime
        except OSError, UnicodeError:
            continue
        summaries.append(
            SessionSummary(
                session_id=file_path.stem,
                message_count=message_count,
                modified_at=modified_at,
                preview=preview,
            )
        )

    return sorted(summaries, key=lambda item: item.modified_at, reverse=True)


def _session_summaries(cwd: Path) -> list[tuple[str, int, float]]:
    """Return ``(session_id, message_count, mtime)`` tuples sorted newest first."""
    return [(s.session_id, s.message_count, s.modified_at) for s in list_sessions(cwd)]


def format_session_label(
    summary: SessionSummary,
    *,
    current_id: str | None = None,
) -> str:
    """Format a single-line human-readable label for a session picker option."""
    updated = datetime.fromtimestamp(summary.modified_at).astimezone().strftime("%Y-%m-%d %H:%M")
    noun = "msg" if summary.message_count == 1 else "msgs"
    current = " (current)" if summary.session_id == current_id else ""
    preview = f' · "{summary.preview}"' if summary.preview else ""
    return f"{summary.session_id}{current} · {summary.message_count} {noun} · {updated}{preview}"


def _render_table_text(table: Table, width: int = 100) -> str:
    """Render a Rich Table to plain ANSI-free text."""
    console = Console(file=StringIO(), record=True, width=width, color_system=None)
    console.print(table)
    return "\n".join(line.rstrip() for line in console.export_text().splitlines())


def format_sessions_table(cwd: Path) -> str:
    """Format all sessions under ``cwd`` as a plain-text table (or a dim notice if empty)."""
    summaries = _session_summaries(cwd)
    if not summaries:
        return "No sessions found."

    table = Table(title="Sessions")
    table.add_column("session_id")
    table.add_column("messages", justify="right")
    table.add_column("last updated")
    for session_id, message_count, modified_at in summaries:
        updated = datetime.fromtimestamp(modified_at).astimezone().isoformat(timespec="seconds")
        table.add_row(session_id, str(message_count), updated)
    return _render_table_text(table)


def bind_session_preferences(state: RuntimeState, session: Session) -> None:
    """Persist ``state`` preferences into ``session`` on change and write the initial value.

    The model is stored as ``provider/model`` so the provider survives resumes.
    """
    state.on_preferences_changed = lambda: session.save_preferences(
        permission_mode=state.permission_mode,
        model=f"{state.provider}/{state.model}",
    )
    session.save_preferences(
        permission_mode=state.permission_mode,
        model=f"{state.provider}/{state.model}",
    )


class Session:
    """Manages an append-only conversation history file and its transcript sidecar."""

    def __init__(
        self,
        cwd: Path,
        session_id: str,
        file_path: Path,
        *,
        resumed: bool = False,
    ) -> None:
        self.cwd = cwd
        self.session_id = session_id
        self.file_path = file_path
        self.resumed = resumed
        self._lock = _get_file_lock(file_path)

    @classmethod
    def create(cls, cwd: Path) -> Session:
        """Create and touch a new session file under ``cwd``."""
        sid = uuid.uuid4().hex[:12]
        file_path = _session_dir(cwd) / f"{sid}.jsonl"
        file_path.touch()
        return cls(cwd=cwd, session_id=sid, file_path=file_path, resumed=False)

    @classmethod
    def load_latest(cls, cwd: Path) -> Session | None:
        """Load the most recently modified session under ``cwd``, or None if none exists."""
        sessions_dir = _session_dir(cwd)
        latest: Path | None = None
        latest_mtime = float("-inf")
        for path in sessions_dir.rglob("*.jsonl"):
            if not _is_session_file(path):
                continue
            try:
                mtime = path.stat().st_mtime
            except OSError:
                continue  # session vanished mid-scan
            if mtime > latest_mtime:
                latest_mtime = mtime
                latest = path
        if latest is None:
            return None
        return cls(cwd=cwd, session_id=latest.stem, file_path=latest, resumed=True)

    @classmethod
    def load_by_id(cls, cwd: Path, session_id: str) -> Session | None:
        """Load a session by ID under ``cwd``, or None if its file does not exist."""
        if (
            not session_id
            or session_id in (".", "..")
            or "/" in session_id
            or "\\" in session_id
            or session_id.endswith(".transcript")
        ):
            return None
        file_path = _session_dir(cwd) / f"{session_id}.jsonl"
        if not file_path.is_file():
            return None
        return cls(cwd=cwd, session_id=session_id, file_path=file_path, resumed=True)

    @classmethod
    def resolve(cls, cwd: Path, target: str) -> Session | None:
        """Resolve a session by exact ID, ``latest``, or unique ID prefix."""
        token = target.strip()
        if not token:
            return None
        if token == "latest":
            return cls.load_latest(cwd)
        exact = cls.load_by_id(cwd, token)
        if exact is not None:
            return exact
        matches = [
            summary.session_id
            for summary in list_sessions(cwd)
            if summary.session_id.startswith(token)
        ]
        if len(matches) == 1:
            return cls.load_by_id(cwd, matches[0])
        return None

    @property
    def preferences(self) -> dict[str, str] | None:
        """Return the latest persisted permission mode and model, if any."""
        with self._lock:
            if not self.file_path.exists():
                return None

            latest: dict[str, str] | None = None
            try:
                text = self.file_path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                return None
            for line in text.splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(data, dict) or data.get("kind") != PREFERENCES_KIND:
                    continue
                permission_mode = data.get("permission_mode")
                model = data.get("model")
                if isinstance(permission_mode, str) and isinstance(model, str):
                    latest = {"permission_mode": permission_mode, "model": model}
            return latest

    def save_preferences(self, *, permission_mode: str, model: str) -> None:
        """Persist the active permission mode and model, skipping unchanged values.

        The model string may carry its provider as ``provider/model``; the pair
        round-trips through the record unchanged.
        """
        with self._lock:
            preferences = {"permission_mode": permission_mode, "model": model}
            if self.preferences == preferences:
                return
            record = {
                "kind": PREFERENCES_KIND,
                "permission_mode": permission_mode,
                "model": model,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
            with self.file_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")

    @property
    def history(self) -> list[dict[str, Any]]:
        """Read valid ``role``/``content`` message dicts from the session JSONL file."""
        with self._lock:
            if not self.file_path.exists():
                return []

            messages: list[dict[str, Any]] = []
            try:
                text = self.file_path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                return []
            for line in text.splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(data, dict) or "role" not in data or "content" not in data:
                    continue
                record = {k: v for k, v in data.items() if k != "timestamp"}
                messages.append(record)
            return messages

    def append_messages(self, messages: Sequence[Mapping[str, Any]]) -> None:
        """Append messages with a UTC timestamp to the session JSONL file."""
        with self._lock:
            now = datetime.now(timezone.utc).isoformat()
            with self.file_path.open("a", encoding="utf-8") as f:
                for msg in messages:
                    record = {
                        **msg,
                        "role": msg["role"],
                        "content": msg["content"],
                        "timestamp": now,
                    }
                    f.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")

    @property
    def transcript_path(self) -> Path:
        """Path to the ``<session_id>.transcript.jsonl`` sidecar file."""
        return self.file_path.with_name(self.file_path.stem + ".transcript.jsonl")

    def append_transcript(self, item: TranscriptItem) -> None:
        """Append a render item to the structured transcript sidecar."""
        record = _serialize_transcript_item(item)
        if record is None:
            return
        with self._lock:
            with self.transcript_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")

    @property
    def transcript_items(self) -> list[TranscriptItem]:
        """Read back all structured render items from the transcript sidecar."""
        with self._lock:
            if not self.transcript_path.exists():
                return []
            items: list[TranscriptItem] = []
            try:
                text = self.transcript_path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                return []
            for line in text.splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    continue
                items.append(_parse_transcript_item(data))
            return items

    @property
    def transcript_chunks(self) -> list[OutputChunk]:
        """Return only the text OutputChunk items from the transcript sidecar."""
        return [item for item in self.transcript_items if isinstance(item, OutputChunk)]

    def replay_items(self) -> list[TranscriptItem]:
        """Return transcript sidecar items, or synthesize items from message history if absent."""
        with self._lock:
            items = self.transcript_items
            if items:
                return items

            synthesized: list[TranscriptItem] = []
            for msg in self.history:
                role = msg.get("role")
                content = msg.get("content")
                if role == "user":
                    if isinstance(content, str) and content.strip():
                        synthesized.append(render_user_prompt(content))
                    elif isinstance(content, list):
                        for block in content:
                            if not isinstance(block, dict) or block.get("type") != "text":
                                continue
                            text = str(block.get("text", "")).strip()
                            if text and not text.startswith("[system reminder]"):
                                synthesized.append(render_user_prompt(text))
                elif role == "assistant":
                    if isinstance(content, str) and content.strip():
                        synthesized.append(
                            OutputChunk(content.rstrip("\n") + "\n\n", format="markdown")
                        )
                    elif isinstance(content, list):
                        for block in content:
                            if not isinstance(block, dict):
                                continue
                            if block.get("type") == "text":
                                text = str(block.get("text", "")).strip()
                                if text:
                                    synthesized.append(
                                        OutputChunk(text + "\n\n", format="markdown")
                                    )
            return synthesized
