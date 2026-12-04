# AGENTS.md

Guidance for coding agents working in this repository.

## Overview

`agent-code` is a Claude-Code-style AI coding agent CLI written in **Python 3.14**. It drives an Anthropic-compatible streaming API (DeepSeek by default) through a tool-use loop with a four-mode permission system, append-only JSONL sessions, cross-session memory, lifecycle hooks, cron jobs, and a Textual REPL.

- **File naming distinction**: `AGENT.md` (singular) in a target working directory is loaded at runtime by `agent_code/memory.py::load_agent_md` into `<project-rules>` in the LLM system prompt (capped at 50 KiB). `AGENTS.md` (plural) and `CLAUDE.md` are developer instructions for working on this repository.

## Commands

All tasks run through `uv` and `just`. **`just check` is the gate** and must pass before finishing a change.

```sh
just check                                  # Gate: lint -> types -> test
just lint                                   # uv run ruff check agent_code tests
just types                                  # pyright + ty
just types-pyright [path]                   # Focused pyright check
just types-ty [path]                        # Focused ty check
just test [args]                            # e.g. just test tests/test_hooks.py -k name -q
just fix                                    # ruff check --fix + ruff format
just fmt-check                              # Check formatting drift (not part of `just check`)
just build                                  # uv build (sdist + wheel)

uv run agent-code --provider mock "hi"      # One-shot with MockProvider (no API key needed)
uv run agent-code "hi"                      # One-shot with default provider (anthropic/DeepSeek)
uv run agent-code                           # Interactive Textual REPL
uv run agent-code -c                        # Resume latest session in cwd
```

- **Windows fallback for the gate**: `just check` requires an `sh` shell and fails with `just could not find the shell 'sh'`. On Windows, run the gate's steps individually and require all of them to pass: `uv run ruff check agent_code tests`, `uv run pyright`, `uv run ty check`, `uv run pytest`.
- **Auth & endpoint resolution** (`agent_code/model.py`): reads the `env` block of `~/.claude/settings.json` first, then process env vars (`ANTHROPIC_AUTH_TOKEN` or `ANTHROPIC_API_KEY`; `ANTHROPIC_BASE_URL` defaults to `https://api.deepseek.com/anthropic`; CLI default model is `deepseek-flash`).
- **Python 3.14 pin**: pinned in `.python-version`, `pyproject.toml` (`requires-python` and `[tool.ty.environment].python-version`), and `pyrightconfig.json` (`pythonVersion`). Update all three together. Python 3.14 syntax (including PEP 758 unparenthesized `except A, B:`) is used throughout.

## Architecture & Non-Obvious Contracts

Data flow: `cli.py` → `run_agent()` (`agent.py`) → `tool_execution.py` → `ModelProvider` (`model.py`) → `tools/` / `hooks.py` / `session.py`.

- **Agent loop** (`agent.py`):
  - Streams `ModelStreamEvent`s (`text_delta`, `thinking_delta`, `completed`), appends the assistant message, and either finishes or dispatches tool calls.
  - **Auto-continuations**: up to 2 retries (`_MAX_CONTINUATIONS = 2`) when `stop_reason == "max_tokens"`, when the response is empty (no text and no tool calls), or when a `Stop` hook exits non-zero with stdout/stderr output.
  - **Tool batching & ordering**: `tool_result` blocks must match `tool_use` order. `partition_tool_calls()` groups consecutive `is_read_only=True` tools into parallel batches (`ThreadPoolExecutor`, 4 workers) and runs write/unknown tools serially.
  - **Plan boundary**: in `plan` mode, if `exit_plan_mode` appears in a tool batch, `execute_plan_boundary_calls()` executes only `exit_plan_mode` and marks sibling calls in that turn as `"skipped"`. If a turn in `plan` mode finishes with prose instead of `exit_plan_mode`, `run_agent()` prompts for plan approval (`approve_plan()` switches mode back to `default` on approval).
- **Context compaction** (`context.py`, `compaction.py`):
  - `ContextBudget` combines authoritative API `TokenUsage` with `len(text) // 4` estimates. Window size resolves via `--context-window` > `CONTEXT_WINDOW_TOKENS` env > provider default (131,072 for `anthropic`/`deepseek`, 8,192 for `mock`).
  - When `estimated_tokens + 4096 >= 0.80 * window_tokens`, `compact_to_budget()` deterministically replaces the middle of the in-memory message list with a `<compacted-history>` XML user message down to 55% of the window. It pins the first 2 messages and only cuts at boundaries where no `tool_use` is awaiting a `tool_result`. The session JSONL file remains append-only.
- **Wire & Output pipeline** (`wire.py`, `output.py`):
  - `agent.py` and `tool_execution.py` never print directly; they emit `WireEvent`s to `Wire`. A `Wire` with `sink = None` drops events. `PromptEcho`, `TurnStarted`, and `TurnEnded` are emitted by the frontend (`cli.py` or `ui/app.py`), not `run_agent()`.
  - `OutputChunk` holds raw text, `format` (`"plain" | "rich" | "markdown"`), optional `StyleAndText` (`tuple[str, str]`) fragments, and `full_width: bool`. Normalize chunks via `chunk_fragments()` and convert to Rich `Text` via `chunk_to_text()`. `pad_full_width()` pads prompt blocks at render time—transcript sidecars store `full_width: True` intent, never padded whitespace.
  - **Palette layering**: `theme.py` is a leaf module (no toolkit imports) holding `Palette`/`PALETTE`, `TOKENS`, and `THEME`. `output.py` and `slash.py` import only that, so the one-shot console path never pulls in Textual; `ui/theme.py` re-exports it and builds the Textual `Theme`. Never import `ui.theme` from a non-`ui/` module.
  - Markdown code highlighting uses `SYNTAX_THEME` (a `PygmentsSyntaxTheme` over `_AgentSyntaxStyle`), which remaps every Monokai color through `_PYGMENTS_COLOR_MAP` onto the palette. `tests/test_output_render.py` fails if a Pygments upgrade introduces an unmapped color.
- **Tools & Permissions** (`tools/`, `permissions.py`, `tool_execution.py`, `runtime.py`):
  - Domain modules (`read`, `search`, `edit`, `shell`, `memory`, `todo`, `plan`, `question`, `web`, `cron`) each expose `tools() -> list[Tool]`; `tools/registry.py::default_tools()` aggregates them.
  - **Adding a tool**: register it in `tools/registry.py`, set `is_read_only=True` on `Tool` if safe to parallelize, and add its name to the permission sets in `permissions.py` (`_READONLY_TOOLS`, `_PLAN_ALLOWED_WRITES`, `_LOW_RISK_WRITES`, or `_ASK_TOOLS`). Unlisted tools default to `"ask"` (and `"deny"` in `plan` mode).
  - **Permission modes** (`PERMISSION_MODES`): `default` → `plan` → `fullAccess` (cycled with `shift+tab` in the REPL or `/permissions <mode>`). `fullAccess` auto-allows everything except `ask_user_question`. Dangerous `bash` patterns (`_DANGEROUS_PATTERNS` in `permissions.py`) are denied in `default` mode. `command_safety.py` classifies `bash` commands as read-only (e.g. `git status`, `git diff`, `ls`, `grep`): those skip approval in `default` and `plan`; background jobs, redirections, command substitution, env-assignment prefixes, and anything unclassifiable still ask (and are denied in `plan`).
  - **Execution order** (`execute_one_tool_call`): `decide_permission()` → `PreToolUse` hooks → `exit_plan_mode` approval → `_edit_preflight()` → user confirmation (`state.asker` in REPL, Typer prompt in one-shot) → `tools.run()` → `PostToolUse` hooks (skipped if `result.is_error`).
- **Textual UI** (`ui/`):
  - `AgentApp` (`ui/app.py`, entry point `run_interactive_shell`) mounts `BlockLog`, `LivePanel`, `QuestionLine`, `OptionList`, `PromptInput`, and `StatusBar`, styled by `ui/styles/default.tcss` and `ui/theme.py`.
  - Subpackages under `ui/`:
    - `ui/transcript/`: `TranscriptSink` (`sink.py`) folds wire event batches (`events.py`) into `TranscriptItem`s (`OutputChunk | ThinkingItem | ToolCallItem`) and updates `LiveArea` (`live.py`), which buffers the active streaming Markdown paragraph for in-place `BlockLog.update_streaming_text()` (`block_log.py`) updates while closed paragraphs commit as static `TextBlock`s (`blocks.py`). `BlockLog` groups consecutive `ThinkingItem` and `ToolCallItem` records between prose chunks into a collapsed-by-default `StepBlock` (`✻ N thinking, M tools`) containing nested `ThinkingBlock` and `ToolCallBlock` collapsibles (`ctrl+o` toggles the latest fold).
    - `ui/input/`: `PromptInput` (`prompt.py`), oversized paste caching (`paste.py`), frontend-agnostic completion sources (`completer.py`), and the Textual autocomplete menu controller (`completion_menu.py`).
    - `ui/modals/`: interactive confirmation/choice prompt modal controller (`approval.py`) and session resume picker / hot-reload logic (`session_picker.py`).
    - `ui/chrome/`: startup banner (`banner.py`), bottom status bar & Git status probe (`status.py`), display panels (`panels.py`), and terminal cell width helpers (`textfit.py`).
  - **Streaming coalescing**: `update_streaming_text()` receives the cumulative paragraph, so `BlockLog` may skip re-renders — above `STREAM_COALESCE_MIN_CHARS` it only re-lays-out every `STREAM_COALESCE_GROWTH_CHARS` characters. Coalescing is lossless because the finalizing commit always renders the complete text; keep that invariant if you touch `append_chunk`/`_drop_streaming_text`.
- **Persistence, Memory, Hooks & Cron**:
  - **Sessions** (`session.py`): `.agent/sessions/<sanitized_cwd>/<id>.jsonl` stores message history plus `{"kind": "session_preferences", "permission_mode": ..., "model": ...}` records. `<id>.transcript.jsonl` stores serialized `TranscriptItem`s for UI replay (`-c` / `--resume`). Replay (`_replay_initial_items`) is draw-only and must not call `on_transcript`.
  - **File backups** (`file_history.py`): `file_write` and `file_edit` save pre-edit content to `.agent/history/<rel_path>/<timestamp>Z`; `/undo <path>` restores the latest backup.
  - **Memory** (`memory.py`): `.agent/memory/<type>/<slug>.md` (`MEMORY_TYPES = ("user", "feedback", "project", "reference")`) indexed by `.agent/memory/MEMORY.md` (capped at 200 lines / 25 KiB and injected into the system prompt as `<project-memory>`), alongside `load_agent_md()` for `AGENT.md`.
  - **Hooks** (`hooks.py`): `<cwd>/hooks.json` configures `PreToolUse`, `PostToolUse`, and `Stop` commands receiving UTF-8 JSON on stdin.
  - **Cron** (`scheduler.py`, `tools/cron.py`): `.agent/cron.json` persists jobs managed via `/loop` or `cron_*` tools; due prompts are drained only while the REPL worker loop is idle.

## Safety & Style Invariants

- **Path & edit safety** (`fs_safety.py`): all tool paths must resolve inside `cwd` via `resolve_in_cwd()`. Reads enforce text-only checks (`TEXT_SUFFIXES` or no NUL byte in first 1 KiB), encoding fallback `("utf-8", "gb18030", "cp936")`, and a 256 KiB cap (`MAX_READ_BYTES`). Editing or overwriting an existing file requires a prior read in `ctx.read_state` (`ensure_read_before_edit`) with no mtime increase (`check_mtime_conflict`).
- **Truncation limits**: tool outputs truncate at 8,000 chars (`DEFAULT_MAX_CHARS`), synchronous bash output at 12,000 chars (`_BASH_OUTPUT_MAX_CHARS`). Tool arguments are truncated only for display (`_format_args_preview` at 80 chars/value, `_format_args_full` at 8,000 chars), never for tool execution.
- **Subprocess isolation**: `shell_runner.py` passes `MINIMAL_ENV` (`PATH`, `HOME`, `USER`, `SHELL`). Background jobs write to `.bg/bg-<id>.out|.err`. Keep `.agent/`, `.bg/`, and `hooks.json` untracked.
- **Code & typing**: start every file with `from __future__ import annotations`, use `pathlib.Path`, and output via Rich `Console` (never `print()`). Both `pyright` and `ty` must pass with zero diagnostics—narrow types with `isinstance` / `cast` rather than `# type: ignore`. Fragment tuples are `output.StyleAndText` (`tuple[str, str]`).
- **Testing**: `tests/test_*.py` mirrors `agent_code/`. Use `tmp_path`, `MockProvider` (or small custom `ModelProvider` fakes), and an explicit `Wire` sink. For Textual UI tests (`tests/test_tui.py`), test pure state machines directly and drive `AgentApp` headlessly via `asyncio.run(app.run_test(...))`.
