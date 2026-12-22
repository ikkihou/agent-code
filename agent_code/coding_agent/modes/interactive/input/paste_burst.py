"""Pure state machine for coalescing rapid key streams (ConPTY pastes) into one paste."""

from __future__ import annotations

from dataclasses import dataclass

# Terminals without working bracketed-paste support (notably Windows ConPTY) deliver
# a paste as a rapid stream of ordinary key events instead of one Paste event. Keys
# arriving closer together than this are treated as one pasted burst.
PASTE_BURST_GAP_S = 0.02

BurstPosition = tuple[int, int]


@dataclass(frozen=True)
class LastKey:
    """Most recent standalone text key eligible to start a paste burst."""

    at: float
    start: BurstPosition
    end: BurstPosition
    char: str


class PasteBurst:
    """Tracks rapid key timing and accumulates the burst text until flush."""

    def __init__(self, gap_s: float = PASTE_BURST_GAP_S) -> None:
        self._gap_s = gap_s
        self._last_key: LastKey | None = None
        self._active = False
        self._start: BurstPosition | None = None
        self._text = ""
        self._skip_lf = False

    @property
    def is_active(self) -> bool:
        """Return True while a paste burst is accumulating text."""
        return self._active

    def clear_last_key(self) -> None:
        """Forget the last standalone text key."""
        self._last_key = None

    def is_in_burst(self, now: float) -> bool:
        """Return True when ``now`` is within a burst or right after the last key."""
        if self._active:
            return True
        return self._last_key is not None and now - self._last_key.at <= self._gap_s

    def remember_key(
        self,
        now: float,
        start: BurstPosition,
        end: BurstPosition,
        raw: str,
    ) -> None:
        """Record a standalone inserted key that may begin a burst."""
        self._last_key = LastKey(at=now, start=start, end=end, char=raw)

    def take_last_key(self) -> LastKey | None:
        """Remove and return the recorded last key."""
        last = self._last_key
        self._last_key = None
        return last

    def begin_from_last_key(self, last: LastKey) -> bool:
        """Start a burst using the last key as its first character."""
        if not last.char:
            return False
        self._active = True
        self._start = last.start
        self._text = last.char
        self._skip_lf = False
        return True

    def append_raw(self, raw: str) -> None:
        """Accumulate one raw key character, collapsing CRLF into one newline."""
        if raw == "\n":
            if self._skip_lf:
                self._skip_lf = False
                return
            self._text += "\n"
        elif raw == "\r":
            self._text += "\n"
            self._skip_lf = True
        else:
            self._text += raw
            self._skip_lf = False

    def take(self) -> tuple[BurstPosition, str] | None:
        """Finish and return ``(start, text)`` for the active burst, or None."""
        if not self._active:
            return None
        start = self._start
        text = self._text
        self._active = False
        self._start = None
        self._text = ""
        self._skip_lf = False
        if start is None or not text:
            return None
        return start, text
