# agent-code

A Claude-Code-style coding agent CLI built in Python 3.14, running fully on asyncio. It pairs a large language model with a sandboxed tool belt so it can read, search, and edit your project, run shell commands, and manage its own schedule — all from your terminal, behind a Textual TUI.

## Features

- **Interactive TUI** — a [Textual](https://textual.textualize.io/) fullscreen interface with streamed model replies, syntax-highlighted output (Rich/Pygments), approval modals, plus a console one-shot mode for single prompts.
- **Multi-provider LLM layer** — one canonical message format with adapters for Anthropic Messages, OpenAI Chat Completions, OpenAI Responses, and Google Gemini (generateContent), plus a settings-driven provider registry.
- **Tool belt** — the model can call registered tools: file reading/writing/editing (`read_file`, `list_files`, `file_write`, `file_edit`), code search (`grep`, `glob`), shell execution (`bash`), web access (`web_fetch`, `web_search` via httpx), memory (`memory_write` / `memory_recall`), todos, plan mode (`enter_plan_mode` / `exit_plan_mode`), clarifying questions, and cron jobs (`cron_create` / `cron_list` / `cron_cancel`).
- **Permission system** — configurable permission modes (`default`, `plan`, `fullAccess`) with an approval flow for potentially unsafe actions; shell commands pass a safety check before execution.
- **Sessions** — conversations are persisted per project directory and can be listed and resumed (`/sessions`, `/resume`), with context budgeting and compaction for long sessions.
- **Project rules & memory** — an `AGENT.md` in the working directory is injected into the system prompt as project rules; cross-session memory lives under `.agent/memory/`.
- **Slash commands** — `/help`, `/model`, `/models`, `/context`, `/permissions`, `/sessions`, `/resume`, `/loop`, `/todo`, `/undo`, `/exit`.
- **Scheduled loops** — persistent cron-style jobs (`.agent/cron.json`) driven by an asyncio scheduler, validated at load time.

## Architecture

The codebase is **fully async**: there are no OS threads in the package. Subprocesses use `asyncio.create_subprocess_exec` with process-group kill for abort/timeout, HTTP goes through `httpx.AsyncClient`, model streams are async iterators consumed with `async for`, and the TUI runs on the asyncio event loop.

Layering is one-way: **UI (`AgentApp`) → `AgentSession` → `Agent` → `core` loop**. `AgentSession` is a headless orchestrator that emits events to the frontend; `Agent` composes product policy (settings, permissions, memory, sessions, compaction) over the stateless `core` loop; `agent_code/llm` is a leaf package that never imports the agent or UI. These rules are enforced by executable contract tests in `tests/test_repo_contracts.py` rather than prose docs — if you break the architecture, the test suite fails.

Key modules (`agent_code/`):

| Module | Role |
| --- | --- |
| `core/` | Stateless agent loop, events, queues, tool execution pipeline |
| `agent.py` | Stateful `Agent` state machine: prompt assembly, streaming, tool-call policy |
| `agent_session.py` | Headless session controller: turns, slash routing, cron polling, session switching |
| `llm/` | Canonical message types, transforms, validation, config/registry, protocol adapters, `MockProvider` |
| `wire.py`, `runtime.py` | Event wire types; runtime state (prompts, approvals, abort signals) |
| `tool_execution.py`, `tools/` | Tool registry, schemas, policies, and all tool handlers |
| `permissions.py`, `approval.py`, `command_safety.py` | Permission modes and the approval flow |
| `session.py`, `compaction.py`, `context.py`, `memory.py` | Session persistence, compaction, token budgets, `AGENT.md`/memory loading |
| `scheduler.py`, `hooks.py`, `file_history.py` | Cron jobs, event hooks, edit backups for `/undo` |
| `shell_runner.py`, `fs_safety.py` | Cancellable subprocesses and filesystem guardrails |
| `output.py`, `theme.py`, `slash.py` | Headless output chunks, palette roles, slash commands |
| `ui/` | Textual app split into `chrome/`, `input/`, `modals/`, `styles/`, `transcript/` |
| `cli.py` | Typer entrypoint (one-shot and interactive modes) |

## Installation

Requires **Python ≥ 3.14** and [uv](https://docs.astral.sh/uv/).

```sh
git clone <repo-url>
cd agent-code
uv sync
```

## Configuration

Providers and credentials live in `~/.config/agent-code/settings.json`. That file is the single source of truth: providers not declared there do not exist. Auth resolves plaintext `api_key` first, then `api_key_env` from the file's `env` block, then the process environment.

```json
{
  "env": {"ANTHROPIC_AUTH_TOKEN": "sk-..."},
  "default_provider": "my-provider",
  "providers": {
    "my-provider": {
      "protocol": "openai-completions",
      "base_url": "https://api.example.com/v1",
      "api_key_env": "ANTHROPIC_AUTH_TOKEN",
      "models": ["model-a", "model-b"],
      "default_model": "model-a",
      "context_window": 128000
    }
  }
}
```

Supported protocols: `anthropic-messages`, `openai-completions`, `openai-responses`, `google-genai` (plus `mock` for tests).

## Usage

```sh
# from source
uv run agent-code

# one-shot mode
uv run agent-code "explain this repo"

# or install into your environment
uv tool install .
agent-code
```

Pass `--provider`, `--model`, `--permission-mode`, `--resume`, or `--continue` to override session/settings defaults. Inside the TUI, type a request in natural language, or use `/help` to list slash commands. Use `/models` to list configured providers or switch with `/models <provider>[/<model>]`. Approvals appear as modals when the agent wants to run shell commands or edit files, depending on the permission mode (`/permissions`).

## Development

Developer entry points live in the `justfile`:

```sh
just check        # the one gate: ruff -> pyright + ty -> pytest
just lint         # ruff check
just types        # pyright + ty
just test         # pytest
just fix          # ruff autofix + format
just fmt-check    # report formatting drift
```

Conventions:

- **Conventional Commits** for commit messages.
- **Contracts live in tests**: architecture rules (no threads, `asyncio.run` confined to the CLI, async-iterator model streams, package layering), the tool registry/permission matrix, LLM config/auth, and instruction-size budgets are enforced in `tests/`. When you change behavior, update the code *and* its test.
- Tests are hermetic: they use `tmp_path`, `MockProvider`, and `httpx.MockTransport` — no network or real user files. `tests/test_llm_live_gateway.py` is skipped unless a local magpie gateway is reachable.
- `AGENT.md` (singular) is the runtime rules file injected into the prompt; `AGENTS.md` / `CLAUDE.md` are developer instructions and are never merged into the prompt.

## License

See the repository for licensing details.
