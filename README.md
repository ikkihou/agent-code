# agent-code

A Claude-Code-style coding agent CLI built in Python 3.14, running fully on asyncio. It pairs a large language model with a sandboxed tool belt so it can read, search, and edit your project, run shell commands, and manage its own schedule — all from your terminal, behind a Textual TUI.

## Features

- **Interactive TUI** — a [Textual](https://textual.textualize.io/) fullscreen interface with streamed model replies, syntax-highlighted output (Rich/Pygments), approval modals, and a lightweight line mode fallback.
- **Tool belt** — the model can call registered tools: file reading/writing/editing (`read_file`, `file_write`, `file_edit`), code search (`grep`, `glob`, `list_files`), shell execution (`bash`), web access (`web_fetch`, `web_search` via httpx), memory (`memory_write` / `memory_recall`), todos, plan mode, clarifying questions, and cron jobs (`cron_create` / `cron_list` / `cron_cancel`).
- **Permission system** — configurable permission modes (`default`, `plan`, `fullAccess`) with an approval flow for potentially unsafe actions; shell commands pass a safety check before execution.
- **Sessions** — conversations are persisted per project directory and can be listed and resumed (`/sessions`, `/resume`), with context compaction for long sessions.
- **Project rules & memory** — an `AGENT.md` in the working directory is injected into the system prompt as project rules; cross-session memory lives under `.agent/memory/`.
- **Slash commands** — `/help`, `/model`, `/context`, `/permissions`, `/sessions`, `/resume`, `/loop`, `/todo`, `/undo`, `/exit`.
- **Scheduled loops** — persistent cron-style jobs (`.agent/cron.json`) driven by an asyncio scheduler, validated at load time.

## Architecture

The codebase is **fully async**: there are no OS threads in the package. Subprocesses use `asyncio.create_subprocess_exec` with process-group kill for abort/timeout, HTTP goes through `httpx.AsyncClient`, the model stream is an async generator over the Anthropic SDK (`AsyncAnthropic`), and agent turns run directly on the Textual event loop. These rules are enforced by an executable contract test (`tests/test_repo_contracts.py`) rather than prose docs — if you break the architecture, the test suite fails.

Key modules (`agent_code/`):

| Module | Role |
| --- | --- |
| `agent.py` | The agent loop: prompt assembly, streaming, tool-call batches |
| `model.py` | `ModelProvider` abstraction + Anthropic provider (streaming, abort, retries) |
| `runtime.py` | Runtime state: prompt asking, approvals, abort signals |
| `tool_execution.py`, `tools/` | Tool registry, schemas, and all tool handlers |
| `permissions.py`, `approval.py`, `command_safety.py` | Permission modes and the approval flow |
| `session.py`, `compaction.py`, `context.py` | Session persistence and context management |
| `scheduler.py`, `tools/cron.py` | Cron-style recurring jobs |
| `shell_runner.py`, `fs_safety.py` | Cancellable subprocesses and filesystem guardrails |
| `ui/` | Textual app, rendering, modals |
| `slash.py` | Slash-command registry |

## Installation

Requires **Python ≥ 3.14** and [uv](https://docs.astral.sh/uv/).

```sh
git clone <repo-url>
cd agent-code
uv sync
```

## Usage

```sh
# from source
uv run agent-code

# or install into your environment
uv tool install .
agent-code
```

You need an Anthropic API key (e.g. in your environment or a `.env` file):

```sh
export ANTHROPIC_API_KEY=sk-...
```

Inside the TUI, type a request in natural language, or use `/help` to list slash commands. Approvals appear as modals when the agent wants to run shell commands or edit files, depending on the permission mode (`/permissions`).

## Development

Developer entry points live in the `justfile`:

```sh
just check        # the one gate: ruff -> pyright + ty -> pytest
just lint         # ruff check
just fmt          # ruff format
just test         # pytest
```

Conventions:

- **Conventional Commits** for commit messages.
- **Contracts live in tests**: architecture rules (no threads, `asyncio.run` confined to the CLI, async-iterator model streams), the tool registry/permission matrix, and instruction-size budgets are enforced in `tests/`. When you change behavior, update the code *and* its test.
- Tests are hermetic: they use `tmp_path`, `MockProvider`, and `MockTransport` — no network or real user files.
- `AGENT.md` (singular) is the runtime rules file injected into the prompt; `AGENTS.md` / `CLAUDE.md` are developer instructions and are never merged into the prompt.

## License

See the repository for licensing details.
