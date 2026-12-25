"""Coding-agent tool execution context bound to session policy and file-read state."""

from __future__ import annotations

from dataclasses import dataclass, field

from agent_code.agent import ToolContext as BaseToolContext

from ..filesystem import ReadFileState, SkipPolicy
from ..state import RuntimeState
from ..subagent_defs import SubagentRunner


@dataclass
class ToolContext(BaseToolContext):
    """Product tool context layered over the engine's generic execution context."""

    skip_policy: SkipPolicy = field(default_factory=SkipPolicy.default)
    read_state: ReadFileState = field(default_factory=ReadFileState)
    state: RuntimeState | None = None
    subagent_runner: SubagentRunner | None = None
