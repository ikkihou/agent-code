"""Built-in slash command registry and handlers (``/help``, ``/model``, ``/context``, etc.)."""

from __future__ import annotations

import shlex
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from agent_code.presentation import Span

from .compaction import DEFAULT_COMPACT_THRESHOLD, ratio_bar, resolve_window
from .state import PERMISSION_MODES, RuntimeState


@dataclass
class SlashContext:
    """Runtime context supplied to slash command handlers."""

    cwd: Path
    permission_mode: str
    model: str
    provider: str
    session_id: str | None
    state: RuntimeState | None = None
    registry: SlashRegistry | None = None
    context_window: int = 0


@dataclass
class SlashResult:
    """Outcome of dispatching a slash command."""

    handled: bool = True
    should_query: bool = False
    prompt: str = ""
    message: str = ""
    spans: tuple[Span, ...] = ()
    should_exit: bool = False
    resume_session_id: str | None = None
    choose_session: bool = False


SlashHandler = Callable[[list[str], SlashContext], SlashResult]


@dataclass
class SlashCommand:
    """Registered slash command metadata and callable handler."""

    name: str
    description: str
    handler: SlashHandler


class SlashRegistry:
    """Maps slash command names to their SlashCommand definitions."""

    def __init__(self) -> None:
        self._commands: dict[str, SlashCommand] = {}

    def register(self, name: str, description: str, handler: SlashHandler) -> None:
        """Register a slash command handler."""
        self._commands[name] = SlashCommand(name, description, handler)

    def commands(self) -> list[SlashCommand]:
        """Return all registered commands sorted alphabetically by name."""
        return [self._commands[name] for name in sorted(self._commands)]

    def get(self, name: str) -> SlashCommand | None:
        """Look up a slash command by name."""
        return self._commands.get(name)


def dispatch_slash(line: str, ctx: SlashContext) -> SlashResult:
    """Parse and execute a slash command line; return ``SlashResult(handled=False)`` if not a command."""
    if not line.startswith("/"):
        return SlashResult(handled=False)

    try:
        parts = shlex.split(line[1:].strip())
    except ValueError as exc:
        return SlashResult(handled=True, message=f"Invalid command syntax: {exc}")
    if not parts:
        return SlashResult(handled=False)

    name, args = parts[0], parts[1:]
    registry = ctx.registry or default_slash_registry()
    cmd = registry.get(name)
    if cmd is None:
        return SlashResult(handled=True, message=f"Unknown command: /{name}")
    return cmd.handler(args, ctx)


def _cmd_help(_args: list[str], ctx: SlashContext) -> SlashResult:
    """Format the list of available slash commands."""
    registry = ctx.registry or default_slash_registry()
    commands = registry.commands()
    pad = max((len(c.name) + 1 for c in commands), default=12)
    spans: list[Span] = [Span("Available commands:", "help.title")]
    for command in commands:
        name_col = f"/{command.name}".ljust(pad)
        spans.extend(
            [
                Span("\n"),
                Span(f"  {name_col}", "help.command"),
                Span("  "),
                Span(command.description, "help.description"),
            ]
        )
    message = "".join(span.text for span in spans)
    return SlashResult(handled=True, message=message, spans=tuple(spans))


def _cmd_model(args: list[str], ctx: SlashContext) -> SlashResult:
    """Display or update the active model name."""
    if not args:
        return SlashResult(
            handled=True,
            message=f"provider: {ctx.provider}  model: {ctx.model}",
        )
    target = args[0]
    if ctx.state is not None:
        ctx.state.set_model(target)
    return SlashResult(handled=True, message=f"model → {target} (applies next turn, not this one)")


def _cmd_models(args: list[str], ctx: SlashContext) -> SlashResult:
    """List configured provider/model pairs or switch to ``provider`` or ``provider/model``.

    Only providers declared in settings.json exist; switching updates ``state`` so
    the next turn builds the new provider from configuration. Cross-provider
    continuation is cleaned by the transform layer.
    """
    from agent_code.llm import load_settings

    configs = load_settings().providers

    if not args:
        lines: list[str] = []
        for name in sorted(configs):
            cfg = configs[name]
            marker = " *" if name == ctx.provider else ""
            models = ", ".join(cfg.models) if cfg.models else "(none)"
            lines.append(f"{name}{marker} [{cfg.protocol}]: {models}")
        lines.append("")
        lines.append("switch: /models <provider> or /models <provider>/<model>")
        return SlashResult(handled=True, message="\n".join(lines))

    target = args[0]
    provider_part, _, model_part = target.partition("/")
    cfg = configs.get(provider_part)
    if cfg is None:
        return SlashResult(
            handled=True,
            message=f"unknown provider: {provider_part} (see /models)",
        )
    if ctx.state is None:
        return SlashResult(handled=True, message="provider switch unavailable in this mode")

    state = ctx.state
    if model_part:
        if cfg.models and model_part not in cfg.models:
            return SlashResult(
                handled=True,
                message=f"{provider_part} has no model '{model_part}' "
                f"(known: {', '.join(cfg.models)})",
            )
        state.set_provider(provider_part)
        state.set_model(model_part)
        return SlashResult(
            handled=True,
            message=f"model → {provider_part}/{model_part} (applies next turn)",
        )

    default_model = cfg.default_model or (cfg.models[0] if cfg.models else "")
    state.set_provider(provider_part)
    if default_model:
        state.set_model(default_model)
    return SlashResult(
        handled=True,
        message=f"model → {provider_part}/{default_model or state.model} (applies next turn)",
    )


def _cmd_context(_args: list[str], ctx: SlashContext) -> SlashResult:
    """Display session metadata and current context token budget usage."""
    session = ctx.session_id or "(none)"
    lines = [
        f"cwd: {ctx.cwd}",
        f"session: {session}",
        f"permission: {ctx.permission_mode}",
        f"model: {ctx.provider}/{ctx.model}",
    ]

    budget = ctx.state.context_budget if ctx.state is not None else None
    if budget is None:
        window = resolve_window(ctx.provider, override=ctx.context_window)
        lines.extend(
            [
                f"context window: {window:,} tokens (provider default)",
                f"compact threshold: {DEFAULT_COMPACT_THRESHOLD:.0%}",
                "context usage: (no live budget in this mode)",
            ]
        )
    else:
        snap = budget.snapshot()
        lines.extend(
            [
                f"context window: {snap.window_tokens:,} tokens",
                (
                    f"context usage: {ratio_bar(snap.usage_ratio)} "
                    f"({snap.estimated_tokens:,} tokens estimated)"
                ),
                f"compact threshold: {snap.compact_threshold:.0%}",
            ]
        )
        if snap.compactions:
            lines.append(
                f"last compaction: {snap.last_before_ratio:.0%} → "
                f"{snap.last_after_ratio:.0%} "
                f"({snap.last_summarized_messages} messages summarized)"
            )
        else:
            lines.append("last compaction: (none)")

    return SlashResult(handled=True, message="\n".join(lines))


def _cmd_permissions(args: list[str], ctx: SlashContext) -> SlashResult:
    """Display or switch the active permission mode."""
    if not args:
        return SlashResult(
            handled=True,
            message=f"permission mode: {ctx.permission_mode}\navailable: {', '.join(PERMISSION_MODES)}",
        )
    target = args[0]
    if target not in PERMISSION_MODES:
        return SlashResult(
            handled=True,
            message=f"Unknown mode: {target}. Use: {', '.join(PERMISSION_MODES)}",
        )
    if ctx.state is not None:
        ctx.state.set_permission_mode(target)
    return SlashResult(handled=True, message=f"Agent permission switched to {target}")


def _cmd_sessions(_args: list[str], ctx: SlashContext) -> SlashResult:
    """Format a table of saved sessions in the current working directory."""
    from .session_manager import format_sessions_table, list_sessions

    if not list_sessions(ctx.cwd):
        text = "No sessions found."
        return SlashResult(handled=True, message=text, spans=(Span(text, "help.description"),))
    return SlashResult(handled=True, message=format_sessions_table(ctx.cwd))


def _cmd_resume(args: list[str], ctx: SlashContext) -> SlashResult:
    """Select or switch to a saved session and hot-reload its conversation history."""
    from .session_manager import Session, list_sessions

    if not args:
        summaries = list_sessions(ctx.cwd)
        if not summaries:
            text = "No sessions found."
            return SlashResult(
                handled=True,
                message=text,
                spans=(Span(text, "help.description"),),
            )
        return SlashResult(handled=True, choose_session=True)

    target = args[0].strip()
    session = Session.resolve(ctx.cwd, target)
    if session is None:
        return SlashResult(handled=True, message=f"Session not found: {target}")
    notice = f"Resumed session {session.session_id}"
    return SlashResult(
        handled=True,
        resume_session_id=session.session_id,
        message=notice,
        spans=(Span(notice, "help.description"),),
    )


def _parse_interval_seconds(raw: str) -> int:
    """Parse a duration token like ``60s``, ``5m``, ``2h``, or integer seconds."""
    units = {"s": 1, "m": 60, "h": 3600}
    if raw[-1:] in units:
        return int(raw[:-1]) * units[raw[-1]]
    return int(raw)


def _cmd_loop_add(args: list[str], ctx: SlashContext) -> SlashResult:
    """Create a recurring cron job from ``/loop add`` arguments."""
    from .tools.context import ToolContext
    from .tools.cron import create_job

    if not args:
        return SlashResult(
            handled=True,
            message="Usage: /loop add <slash-or-prompt> --every <60s|5m|2h> --label <label>",
        )

    slash_parts: list[str] = []
    every_seconds: int | None = None
    label = ""
    index = 0
    while index < len(args):
        if args[index] == "--every" and index + 1 < len(args):
            try:
                every_seconds = _parse_interval_seconds(args[index + 1])
            except ValueError, IndexError:
                return SlashResult(
                    handled=True,
                    message="--every needs whole seconds, or a form like 60s / 5m / 2h",
                )
            index += 2
        elif args[index] == "--label" and index + 1 < len(args):
            label = args[index + 1]
            index += 2
        else:
            slash_parts.append(args[index])
            index += 1

    slash = " ".join(slash_parts)
    if not slash:
        return SlashResult(
            handled=True,
            message="Usage: /loop add <slash-or-prompt> --every <60s|5m|2h>",
        )
    if every_seconds is None:
        return SlashResult(
            handled=True,
            message="Missing --every. Usage: /loop add <slash-or-prompt> --every <60s|5m|2h>",
        )
    tool_ctx = ToolContext(cwd=ctx.cwd, state=ctx.state)
    msg = create_job({"slash": slash, "every_seconds": every_seconds, "label": label}, tool_ctx)
    return SlashResult(handled=True, message=msg)


def _cmd_loop_list(_args: list[str], ctx: SlashContext) -> SlashResult:
    """List active cron jobs."""
    from .tools.context import ToolContext
    from .tools.cron import list_job_lines

    msg = list_job_lines(ToolContext(cwd=ctx.cwd, state=ctx.state))
    return SlashResult(handled=True, message=msg)


def _cmd_loop_cancel(args: list[str], ctx: SlashContext) -> SlashResult:
    """Cancel a cron job by ID."""
    from .tools.context import ToolContext
    from .tools.cron import cancel_job

    if not args:
        return SlashResult(handled=True, message="Usage: /loop cancel <id>")
    msg = cancel_job({"id": args[0]}, ToolContext(cwd=ctx.cwd, state=ctx.state))
    return SlashResult(handled=True, message=msg)


def _cmd_loop(args: list[str], ctx: SlashContext) -> SlashResult:
    """Dispatch ``/loop`` subcommands (``add``, ``list``, ``cancel``)."""
    if not args:
        return SlashResult(
            handled=True,
            message=(
                "Usage: /loop add <slash-or-prompt> --every <60s|5m|2h> --label <label>\n"
                "      /loop list\n"
                "      /loop cancel <id>"
            ),
        )
    subcommand, rest = args[0], args[1:]
    if subcommand == "add":
        return _cmd_loop_add(rest, ctx)
    if subcommand == "list":
        return _cmd_loop_list(rest, ctx)
    if subcommand == "cancel":
        return _cmd_loop_cancel(rest, ctx)
    return SlashResult(handled=True, message=f"Unknown /loop subcommand: {subcommand}")


def _cmd_todo(_args: list[str], ctx: SlashContext) -> SlashResult:
    """Format the current session todo list."""
    from .tools.todo import format_todo_list

    items = ctx.state.get_todos() if ctx.state else []
    return SlashResult(handled=True, message=format_todo_list(items))


def _cmd_undo(args: list[str], ctx: SlashContext) -> SlashResult:
    """Restore the most recent pre-edit backup for a relative file path."""
    from .file_history import restore
    from .filesystem import resolve_in_cwd

    if not args:
        return SlashResult(
            handled=True,
            message="Usage: /undo <path>  (restore the newest backup of a relative path)",
        )
    try:
        target = resolve_in_cwd(ctx.cwd, args[0])
        rel = target.relative_to(ctx.cwd.resolve())
    except (ValueError, OSError) as exc:
        return SlashResult(handled=True, message=f"error: {exc}")

    backup_path = restore(ctx.cwd, rel)
    if backup_path is None:
        return SlashResult(handled=True, message=f"no backup found for {rel}")
    return SlashResult(handled=True, message=f"restored {rel} from backup {backup_path.name}")


def _cmd_agents(_args: list[str], ctx: SlashContext) -> SlashResult:
    """List built-in and custom subagent types available in this project."""
    from .subagent_defs import format_subagent_catalog

    return SlashResult(handled=True, message=format_subagent_catalog(ctx.cwd))


def _cmd_exit(_args: list[str], _ctx: SlashContext) -> SlashResult:
    """Signal the REPL to exit."""
    return SlashResult(handled=True, should_exit=True)


def default_slash_registry() -> SlashRegistry:
    """Create and return a SlashRegistry populated with all built-in commands."""
    registry = SlashRegistry()
    registry.register("help", "show all available slash commands", _cmd_help)
    registry.register("model", "show the current model/provider", _cmd_model)
    registry.register(
        "models",
        "list configured providers or switch: /models <provider>[/<model>]",
        _cmd_models,
    )
    registry.register("context", "show session, model and context usage", _cmd_context)
    registry.register(
        "permissions",
        "show the permission mode (default/plan/fullAccess)",
        _cmd_permissions,
    )
    registry.register("sessions", "list all session records under the current path", _cmd_sessions)
    registry.register("resume", "select or switch to a previous session", _cmd_resume)
    registry.register("loop", "manage cron jobs: add/list/cancel", _cmd_loop)
    registry.register("todo", "show the current todo list", _cmd_todo)
    registry.register("undo", "restore the newest backup of a file", _cmd_undo)
    registry.register("agents", "list available subagent types", _cmd_agents)
    registry.register("exit", "quit current session", _cmd_exit)
    return registry
