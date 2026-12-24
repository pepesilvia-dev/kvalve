# Project: KValve, a Pre-Flight Data Compiler (MCP Server)

## Core Objective
Build a local, deterministic pre-flight data compiler packaged as a 2-tool MCP server (`inspect_dataset` and `batch_compile`). It sits upstream of LLM APIs to strip raw data noise on local CPU cores, keep raw datasets out of outer agent context windows, and orchestrate KV-cache-warmed parallel worker fan-outs.

## Environment & Stack
- **OS/Runtime:** Windows 11 WSL2 (Ubuntu), managed with `uv` (Python 3.12+).
- **Core Libraries:** FastMCP / `mcp` SDK, `tiktoken` (token counting), `polars` / `beautifulsoup4` (fast structural parsing & HTML stripping), `asyncio` + `httpx` (or LiteLLM) for async API fan-out.
- **Directory Rules:** Keep project files inside Linux native filesystem (e.g. `~/projects/kvalve`), never `/mnt/c/`, to preserve `uv` hardlink speeds.

## Architecture & Tool Specifications

### Tool 1: `inspect_dataset(path: str)`
- **Purpose:** Constant-size metadata peeking (~300 tokens max) so outer agents never call `read_file` on large datasets.
- **Logic:**
  1. Stat file/directory size and detect format (`.json`, `.jsonl`, `.csv`, `.eml`, `.pdf`, `.txt`, or directory).
  2. Strip noise on sample/small files and count exact tokens via `tiktoken`.
  3. **If total cleaned tokens < 3,000:** Return the full cleaned text directly.
  4. **If total cleaned tokens >= 3,000:** Return a fixed ~300-token summary (format, record count, schema/headers, 2 truncated sample records, estimated token count) and recommend `batch_compile`.

### Tool 2: `batch_compile(path: str, prompts: list[str], output_schema: dict | None = None, output_path: str | None = None)`
- **Purpose:** Deterministic CPU cleaning, token-budget bin-packing, and KV-cached parallel API execution.
- **Execution Modes (Auto-Routed):**
  - **MapReduce Mode** (`len(prompts) == 1` and cleaned data splits into `N >= 3` token buckets): Lock the canonical rubric/instructions at the top of the prompt (Prefix) and fan out cleaned data slices at the bottom (Suffixes).
  - **Broadcast Mode** (cleaned data fits in 1 context window and `len(prompts) >= 3`): Lock the canonical cleaned data blob at the top (Prefix) and fan out distinct analytical prompts at the bottom (Suffixes).
- **Mandatory Warm-Up Barrier:**
  1. Serialize the shared prefix deterministically (canonical JSON key sorting) so byte hashes never drift.
  2. Fire **Request #1 alone** (`await`) to populate the provider's server-side KV cache.
  3. Immediately fan out **Requests `2..N` concurrently** (`asyncio.gather` with semaphore rate-limit control) while the KV cache is hot.
  4. Merge/deduplicate JSON outputs locally and return a single distilled payload.
- **Dual Execution (chosen per call from the environment):**
  - **API-Key / Router Mode** (`WORKER_API_KEY` or `WORKER_BASE_URL` is set; a bare `WORKER_BASE_URL` authenticates with bearer token `sk-local`): run the warm-up barrier above with `httpx`. Inject provider cache markers on the shared prefix: `cache_control: {"type": "ephemeral"}` for Anthropic, `prompt_cache_key` (derived from the prefix SHA-256) for OpenAI-compatible endpoints. Retry 429/5xx/transport errors with exponential backoff. `WORKER_MODEL` picks the model (defaults to `claude-opus-5-5` on Anthropic; required elsewhere).
  - **Provider selection:** `WORKER_PROVIDER=auto|anthropic|openai|claude-cli|codex-cli` (default `auto`). `auto` picks API mode when `WORKER_API_KEY` or `WORKER_BASE_URL` is set, else `claude-cli` if the `claude` binary is found, else `codex-cli` if `codex` is found (`CODEX_CLI_PATH`, then `PATH`). `anthropic`/`openai` force the API format; `claude-cli`/`codex-cli` force that CLI even when API variables are set. A CLI path variable that is set but wrong is an error, never skipped.
  - **Subscription Mode, `claude-cli`** (neither variable set and `claude` found): run the same warm-up barrier through headless Claude Code workers, on the CLI's own login, and return the same merged payload. One `claude -p` process per request: the canonical prefix is written once per wave to a temporary owner-only (0600) file and passed as `--system-prompt-file`, each suffix arrives on stdin, and the temporary directory is removed in a `finally:` when the wave ends. Workers are isolated with `--tools "" --strict-mcp-config --no-session-persistence --setting-sources "" --disable-slash-commands --permission-mode dontAsk --output-format json`, run with `KVALVE_DISABLED=1`, and use the temporary directory as their working directory. The binary is located from `CLAUDE_CLI_PATH`, then `PATH`, then the newest `~/.vscode-server/extensions/anthropic.claude-code-*/resources/native-binary/claude`. `WORKER_MODEL` defaults to `haiku`; concurrency defaults to 4 (`WORKER_CONCURRENCY` overrides it in either mode). The outer agent never reads chunks or spawns subagents for a wave, and no wave files are written. Never add a third MCP tool for this.
  - **Subscription Mode, `codex-cli`**: the same barrier through one `codex exec --json --ephemeral --skip-git-repo-check --ignore-user-config --sandbox read-only -` process per request, with `features.shell_tool`, `features.view_image` and `web_search` disabled via `-c`, `KVALVE_DISABLED=1`, in a private temporary working directory removed in a `finally:`. `codex exec` cannot replace its instructions per run, so stdin carries the prefix first, byte for byte, then the suffix. Usage comes from the `turn.completed` event (`cached_input_tokens` is a subset of `input_tokens`); there is no cost estimate. `WORKER_MODEL` defaults to the CLI's own model. When `N >= 4`, append a 2-line factual telemetry footer after the JSON: measured token and cache-read counts, then the run shape, duration and list-price cost estimate.
- **Output to disk (`output_path`):** When set, the merged JSON payload is written to that file instead of being returned: atomically, with exactly 0600 permissions, parent directories created as needed, `~` expanded. The path is validated (not a directory, not the dataset itself, parent creatable and writable) before any worker runs. The call then returns only a compact confirmation (`output_path`, `record_count`, `records_at` (the JSONPath of the merged records), `sample` (the first 2 records, values clipped, shape kept), plus `failed`/`unparsed` counts when nonzero) followed by the 2-line telemetry footer, in either execution mode and at any chunk count.
- **Module layout:** `dispatcher.py` holds the prefix hasher, the provider request adapters (HTTP, `claude-cli` and `codex-cli`), the `claude` and `codex` binary locators and the warm-up/fan-out dispatcher, with no imports from the rest of the package. `batch.py` holds routing, prompt assembly, JSON merging and telemetry. `install.py` holds the `kvalve install {claude,codex} | --all` CLI (dispatched from `server.main` only when the first argument is `install`; bare `kvalve` stays the stdio MCP server).
- **Installer:** merges, never replaces: `mcpServers.kvalve` in `~/.claude.json` and a `PreToolUse` `Read|Bash` hook in `~/.claude/settings.json` (both under `$CLAUDE_CONFIG_DIR` when set); `[mcp_servers.kvalve]` plus `[features] hooks = true` (never the deprecated `codex_hooks`) in `~/.codex/config.toml` and a `PreToolUse` `Bash` hook in `~/.codex/hooks.json` (`$CODEX_HOME` when set). Commands are the bare `kvalve` / `kvalve-hook` when installed on `PATH` outside the running interpreter's own environment (`uvx` prepends its throwaway env), else `uvx kvalve` / `uvx --from kvalve kvalve-hook`. User-set `env` values win over the automatic `WORKER_PROVIDER = "codex-cli"` default; an already-matching Codex hook is left byte-identical so its `/hooks` trust survives. Reruns change nothing.

## Coding & Build Guardrails
- Always use `uv add` and `uv run` for dependency and script execution.
- Keep parallel worker calls strictly single-turn with zero tool definitions attached (no sub-agent loops).
- Never log raw sensitive input payloads to disk; log only SHA-256 prefix hashes, token counts, and cache hit telemetry. (The subscription-mode prefix file is a transient data artifact, not a log: it is written owner-only (0600) in a private temporary directory and deleted when the wave ends.)
- Build and verify incrementally: Step 1 (Project skeleton + `inspect_dataset`), Step 2 (Local cleaner + `tiktoken` bin-packer), Step 3 (`batch_compile` warm-up barrier + async fan-out), Step 4 (Tests & MCP registration).
- Keep the prefix-hasher and async fan-out dispatcher isolated in their own module so they can optionally be ported to Rust + Tokio in v2.