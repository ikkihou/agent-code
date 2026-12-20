# AGENTS.md

`agent-code` is a Claude-Code-style coding agent CLI in Python 3.14. `AGENT.md` (singular) is runtime project rules injected into the model prompt; `AGENTS.md` (this file) and `CLAUDE.md` are developer instructions.

## Gate

`just check` (ruff -> pyright + ty -> pytest) must pass before claiming a change is done. On Windows, run the commands directly: `uv run ruff check agent_code tests`, `uv run pyright`, `uv run ty check`, `uv run pytest`.

## Contracts live in tests

Do not add architecture prose or design docs. The executable source of truth:

- `tests/test_repo_contracts.py` — Python toolchain (no `# type: ignore`, English source text, version pins), tool/permission metadata, layering (interactive mode -> AgentSession -> Agent -> generic agent engine; `agent_code/agent` stays product-free; `llm` and `presentation` are leaves; coding-agent `core/` stays Textual-free and `modes/` holds print + interactive frontends), stable limits, gitignore, instruction-size budget, async runtime (no OS threads, `asyncio.run` confined to the CLI, `complete_stream` is an async iterator), canonical message constructors, tool-pipeline metadata dispatch, and the settings-only LLM config/auth chain.
- `tests/test_tools.py`, `tests/test_command_safety.py`, `tests/test_permission_flow.py`, `tests/test_web_tools.py`, `tests/test_scheduler.py`, `tests/test_hooks.py`, `tests/test_approval.py`, `tests/test_file_history.py` — tool registry, safety, permissions/approvals, scheduling, hooks, undo.
- `tests/test_subagents.py` — subagent definitions, delegation isolation, nested-tool permissions, progress/result reporting.
- `tests/test_agent_loop.py`, `tests/test_compaction.py`, `tests/test_context.py`, `tests/test_session.py` — loop, compaction, context budgets, replay.
- `tests/test_llm_registry.py`, `tests/test_llm_transform.py`, `tests/test_llm_validation.py`, `tests/test_llm_retry.py`, and the protocol adapter suites — canonical message format, transforms, validation, retry, adapters, provider config. HTTP is mocked with `httpx.MockTransport`; `tests/test_llm_live_gateway.py` runs only against a local magpie gateway and skips when absent.
- `tests/test_output_render.py`, `tests/test_tui.py`, `tests/test_ui_input.py`, `tests/test_fullscreen_interactive.py`, `tests/test_banner.py` — palette layering, rendering, UI state machines, input ergonomics.

When you change behavior, update code and its test. If a new rule matters to future agents, encode it in the contract test instead of writing it here.

## Judgment calls not worth automating

- Keep `AGENT.md` separate: only it is injected at runtime; never merge it into `AGENTS.md`/`CLAUDE.md`.
- Prefer pure functions, `tmp_path`, `MockProvider`, `httpx.MockTransport`, and an explicit `Wire`; tests never touch the network or real user files (except the skipped-when-absent live gateway suite).
- Commit messages are Conventional Commits.
- This file is deliberately small; `test_agent_instructions_stay_minimal` enforces the budget.
