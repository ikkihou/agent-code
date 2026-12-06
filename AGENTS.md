# AGENTS.md

`agent-code` is a Claude-Code-style coding agent CLI in Python 3.14. `AGENT.md` (singular) is runtime project rules injected into the model prompt; `AGENTS.md` (this file) and `CLAUDE.md` are developer instructions.

## Gate

`just check` (ruff -> pyright + ty -> pytest) must pass before claiming a change is done. On Windows, run the commands directly: `uv run ruff check agent_code tests`, `uv run pyright`, `uv run ty check`, `uv run pytest`.

## Contracts live in tests

Do not add architecture prose or design docs. The executable source of truth:

- `tests/test_repo_contracts.py` — version pins, tool/permission metadata, layering, limits, gitignore, instruction-size budget, and the async runtime (no OS threads in the package, `asyncio.run` confined to the CLI, `complete_stream` is an async iterator).
- `tests/test_tools.py`, `tests/test_command_safety.py`, `tests/test_permission_flow.py` — registry, schemas, permission matrix.
- `tests/test_agent_loop.py`, `tests/test_compaction.py`, `tests/test_session.py` — loop, compaction, replay.
- `tests/test_output_render.py`, `tests/test_tui.py` — palette layering, rendering, UI state machines.

When you change behavior, update code and its test. If a new rule matters to future agents, encode it in the contract test instead of writing it here.

## Judgment calls not worth automating

- Keep `AGENT.md` separate: only it is injected at runtime; never merge it into `AGENTS.md`/`CLAUDE.md`.
- Prefer pure functions, `tmp_path`, `MockProvider`, and an explicit `Wire`; tests never touch the network or real user files.
- Commit messages are Conventional Commits.
- This file is deliberately small; `test_agent_instructions_stay_minimal` enforces the budget.
