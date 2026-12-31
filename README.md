# KValve

[![PyPI version](https://img.shields.io/pypi/v/kvalve.svg)](https://pypi.org/project/kvalve/) [![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://pypi.org/project/kvalve/) [![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

Coding agents that open a raw dataset burn their context window on markup, nulls and boilerplate, then pay to send the same bytes again on every follow-up call. KValve is a two-tool MCP server that cleans and profiles data on your local CPU, gives the agent a ~300-token summary instead of the file, and runs the heavy work as parallel single-turn workers behind one KV-cache warm-up request, so the shared prompt prefix is cached before the fan-out starts.

- **`inspect_dataset(path)`**: a bounded peek at any file or directory: the full cleaned text when it is small, a fixed-size summary when it is not.
- **`batch_compile(path, prompts, output_schema=None, output_path=None)`**: clean, pack into token-budgeted slices, fan out to workers, and merge their JSON replies into one payload.

## Quick start

Requires [uv](https://docs.astral.sh/uv/). uv fetches Python 3.12+ itself if needed. One command registers the server and the read guard:

```bash
uvx kvalve install claude    # Claude Code
uvx kvalve install codex     # Codex CLI
uvx kvalve install --all     # every agent it finds
```

- **`claude`** adds `mcpServers.kvalve` to `~/.claude.json` and merges a `PreToolUse` (`Read|Bash`) `kvalve-hook` entry into `~/.claude/settings.json`. Restart Claude Code to load them.
- **`codex`** adds `[mcp_servers.kvalve]` and `[features] hooks = true` to `~/.codex/config.toml` and writes the `Bash` hook to `~/.codex/hooks.json`. When no `claude` binary is on `PATH`, it also sets `WORKER_PROVIDER = "codex-cli"` so the workers run on your Codex login. Codex runs a new hook only after you trust it: start `codex`, run `/hooks` once and approve `kvalve-hook`. If you use the Codex VS Code extension, do this step in a terminal with `codex --no-daemon`.

The installer merges into your existing files. Other servers, hooks, settings, TOML comments and any `env` values you set are kept, and a second run changes nothing. A file that does not parse is reported and left untouched. If you have run `uv tool install kvalve`, it writes the faster direct `kvalve` and `kvalve-hook` commands; otherwise it writes `uvx` commands, so nothing has to be installed first. `--worker-provider <name>` sets `WORKER_PROVIDER` explicitly, and `auto` removes it. `CLAUDE_CONFIG_DIR` and `CODEX_HOME` are honoured.

#### Manual setup

To configure Claude Code by hand, or for a single project:

**1. Register the server.** Add this to `.mcp.json` in your project:

```json
{
  "mcpServers": {
    "kvalve": {
      "type": "stdio",
      "command": "uvx",
      "args": ["kvalve"]
    }
  }
}
```

Or from the command line: `claude mcp add kvalve -- uvx kvalve`.

**2. Add the read guard (optional, recommended).** Add this to `.claude/settings.json` in your project, or to `~/.claude/settings.json` to cover every project. It stops the agent from reading large data files straight into context and points it at the two tools instead (see [Read guard](#read-guard-hook)):

```json
{
  "hooks": {
    "PreToolUse": [
      {
        "matcher": "Read|Bash",
        "hooks": [
          {
            "type": "command",
            "command": "uvx --from kvalve kvalve-hook",
            "timeout": 30
          }
        ]
      }
    ]
  }
}
```

Keep the server name `kvalve`: the hook's denial message tells the agent to call `mcp__kvalve__inspect_dataset` and `mcp__kvalve__batch_compile`.

For Codex, the manual equivalent is the TOML and `hooks.json` in [Codex CLI](#codex-cli).

That's it. With no API variables set, workers run as headless `claude -p` processes on your existing Claude Code login (or `codex exec` processes on your Codex login). No API key is needed.

> **Latest code from GitHub:** to run the `master` branch instead of the PyPI release, use `uvx --from git+https://github.com/pepesilvia-dev/kvalve kvalve` for the server (`"args": ["--from", "git+https://github.com/pepesilvia-dev/kvalve", "kvalve"]`) and `uvx --from git+https://github.com/pepesilvia-dev/kvalve kvalve-hook` for the hook.

> **Fastest hook:** the hook runs on every `Read` and `Bash` call. To skip uvx's startup work, install once with `uv tool install kvalve` (or `uv tool install git+https://github.com/pepesilvia-dev/kvalve`) and run `kvalve install claude` (or `codex`) again: it switches both entries to the direct `kvalve` and `kvalve-hook` commands. By hand, use `"command": "kvalve"` (no `args`) for the server and `"command": "kvalve-hook"` for the hook.

### How it works in practice

> **You:** Classify every email in `enron_300.json` and flag the ones that need follow-up. Save the results to `classified.json`.

1. **`kvalve-hook` denies the raw read.** The agent's `Read` of the 312 KB file is blocked before it runs, and the denial points it at the two tools.
2. **`inspect_dataset` returns a 268-token summary.** Format, record count, schema, two truncated samples and a token estimate, instead of 95,784 raw tokens.
3. **`batch_compile` writes one merged file.** The cleaned emails are packed into 25 slices, run as parallel workers behind one cache warm-up request, and merged into a single `0600` JSON file. The agent gets back only the path, the record count and two sample records.

The raw emails never enter the agent's context. The [head-to-head benchmark](#benchmark) measures what that saves.

### From a local clone

```bash
git clone https://github.com/pepesilvia-dev/kvalve
cd kvalve
uv sync
uv run pytest -q
```

Then point the configs at the clone. MCP clients do not expand `~` in `args`, so use an absolute path:

```json
{
  "mcpServers": {
    "kvalve": {
      "type": "stdio",
      "command": "uv",
      "args": ["run", "--directory", "/absolute/path/to/kvalve", "kvalve"]
    }
  }
}
```

The hook is a single standard-library script, so the system `python3` runs it with no environment at all:

```json
"command": "python3 /absolute/path/to/kvalve/src/kvalve/hook.py"
```

Opening Claude Code inside the clone itself needs no setup: the checked-in [.mcp.json](.mcp.json) and [.claude/settings.json](.claude/settings.json) register the server and the hook.

### Choosing the workers

Workers are chosen from the server's environment on every call. Add an `env` object to the server block:

| Workers | `env` |
|---|---|
| Claude Code subscription (default) | none, or `{"WORKER_MODEL": "sonnet"}` to change the model from `haiku` |
| Anthropic API | `{"WORKER_API_KEY": "${ANTHROPIC_API_KEY}", "WORKER_MODEL": "claude-haiku-5-5"}` |
| OpenAI API | `{"WORKER_API_KEY": "${OPENAI_API_KEY}", "WORKER_MODEL": "<model id>"}` |
| OpenRouter | `{"WORKER_BASE_URL": "https://openrouter.ai/api/v1", "WORKER_API_KEY": "${OPENROUTER_API_KEY}", "WORKER_MODEL": "<model id from openrouter.ai/models>"}` |
| LiteLLM proxy | `{"WORKER_BASE_URL": "http://localhost:4000/v1", "WORKER_MODEL": "<model_name from your LiteLLM config>"}` (add `WORKER_API_KEY` if the proxy has a master key) |
| Codex CLI subscription | `{"WORKER_PROVIDER": "codex-cli"}` |

Claude Code expands `${VAR}` in `.mcp.json`, so API keys stay in your shell environment instead of the file. **Cursor** reads the same `mcpServers` block from `~/.cursor/mcp.json` (all projects) or `.cursor/mcp.json` (one project). Put keys in the user-level file, which lives outside any repository.

### Codex CLI

The `codex-cli` adapter runs each worker as a headless `codex exec` process on your Codex login (`codex login`). It has been run end to end on the 300-email Enron benchmark: 25 of 25 slices merged after a 93.5 s worker wave, with 51,584 cached input tokens and 300 / 300 unique records (see [Benchmark](#codex-cli-workers)). `codex exec` cannot replace its own instructions per run, so prefix caching relies on OpenAI's automatic caching of the shared start of the prompt, and the telemetry footer has no cost estimate. Without `WORKER_PROVIDER`, Codex is picked automatically only when no `claude` binary is found.

`uvx kvalve install codex` writes all of the following. To set it up by hand, register the server and turn on hooks in `~/.codex/config.toml`:

```toml
[mcp_servers.kvalve]
command = "uvx"
args = ["kvalve"]
env = { WORKER_PROVIDER = "codex-cli" }

[features]
hooks = true
```

Use `hooks = true`. The older `codex_hooks` flag is deprecated. Then add the read guard to `~/.codex/hooks.json`:

```json
{
  "hooks": {
    "PreToolUse": [
      {
        "matcher": "Bash",
        "hooks": [
          {
            "type": "command",
            "command": "uvx --from kvalve kvalve-hook",
            "timeout": 30
          }
        ]
      }
    ]
  }
}
```

**Trust the hook once.** Codex does not run a new or changed hook until you approve it. Start `codex`, run `/hooks` and trust the `kvalve-hook` entry. If you use the Codex VS Code extension, run `codex --no-daemon` in a terminal for this step. Codex calls the hook with `tool_name` `Bash`; the hook also accepts Codex's `shell` and `local_shell` tool names and their argv-list commands.

Codex workers start with `--ignore-user-config`, so they never load this server (or any other MCP server) themselves.

## Benchmark

### Head-to-head: vanilla Claude Code vs. KValve

The same task on the same 300 Enron emails, with `claude-opus-5-5` as the main agent, run once without KValve and once with it (subscription workers, `haiku`).

| | Vanilla Claude Code | With KValve | Change |
|---|---:|---:|---|
| Tool-result text pulled into main context | 217,548 chars | 4,437 chars | **49× smaller** |
| Peak main-agent context | 142,732 tokens | 42,675 tokens | **3.3× smaller** |
| Main-agent API turns | 21 | 7 | **3.0× fewer** |
| Main-agent cache-read tokens | 1,661,534 | 254,405 | **6.5× fewer** |
| Main-agent output tokens | 20,521 | 4,119 | **5.0× fewer** |
| Wall-clock duration | 204.8 s | 118.3 s | **1.7× faster**, including 79.1 s across 25 `haiku` workers |
| Unique records returned | 300 / 300 | 300 / 300 | 94.0% agreement on flagged items |
| Email body text processed | 40 bodies truncated at 1,500 chars, dropping 38% of body text | 100% of the cleaned corpus (85,018 tokens) | |

Worker usage for the KValve run: 179,870 input and 67,129 output tokens, a $0.08 list-price equivalent.

### Codex CLI workers

The same 300 Enron emails and classification task through `batch_compile` with `WORKER_PROVIDER=codex-cli`, on the Codex CLI's default model and a Codex subscription login. The figures are from the run's own telemetry.

| | Codex CLI workers |
|---|---:|
| Slices merged | 25 of 25 |
| Worker wave duration (warm-up + fan-out) | 93.5 s |
| Cleaned data | 85,018 tokens |
| Worker input tokens | 299,523 |
| Cached input tokens | 51,584 (14.7% of input) |
| Worker output tokens | 11,640 |
| Unique records returned | 300 / 300 (one per `email_id`) |

Codex caching is automatic, keyed on the shared start of each prompt. The MapReduce rubric prefix here is 529 tokens, so most of each worker's input is its own data slice, which cannot be cached.

### Compression across datasets

Three datasets, measured with KValve's own cleaner and packer (tiktoken `o200k_base` counts; timings on one WSL2 machine). "Reply" is what the agent receives from `inspect_dataset` instead of the raw file.

| Dataset | Size | Raw tokens | Cleaned tokens | Slices | `inspect_dataset` reply | Local clean + pack | Agent run (subscription, `haiku`) |
|---|---:|---:|---:|---:|---:|---:|---|
| 300 emails (Enron corpus, JSON) | 312 KB | 95,784 | 85,018 (−11%) | 25 | 268 tokens (357× smaller) | 0.04 s | `batch_compile`: 25 of 25 slices merged (also 25 of 25 on Codex CLI workers) |
| 150 GitHub issues (messy JSON) | 372 KB | 108,467 | 101,852 (−6%) | 12 | 280 tokens (387× smaller) | 0.04 s | `batch_compile`: 12 of 12 slices merged |
| Production incident log | 348 KB | 125,604 | 125,597 (0%) | 7 | 252 tokens (498× smaller) | 0.12 s | `inspect_dataset` → local Python script: 3,200 / 3,200 lines accounted for in 94.0 s |

Each `batch_compile` run reports its own measured token, cache-read, duration and cost figures in a telemetry footer (see below).

## `inspect_dataset(path)`

Takes a file or a directory. Supported formats: `.json`, `.jsonl`/`.ndjson`, `.csv`, `.tsv`, `.eml`, `.html`, `.pdf`, `.txt`/`.md`/`.log`, plus files without a known extension, whose format is sniffed from their content.

- **Cleaned data under 3,000 tokens:** returns `{"mode": "full", ..., "content": "<cleaned text>"}` with an exact token count.
- **Everything else:** returns a summary capped at 300 tokens. It holds the format, record count, schema, two truncated sample records and a token estimate, and points to `batch_compile`. The `*_exact` flags show which numbers were extrapolated from a sample.

Files up to 2 MiB are cleaned in full. Larger files are profiled from a head sample, except that CSV row counts stay exact through a lazy polars scan. All thresholds live in [src/kvalve/config.py](src/kvalve/config.py).

Token counts use tiktoken's `o200k_base` encoding by default; set `KVALVE_ENCODING` to override it. For non-OpenAI models these counts are approximate. The encoding file is downloaded on first use and cached.

## `batch_compile(path, prompts, output_schema=None, output_path=None)`

Cleans and packs the whole dataset, then routes the call:

- **MapReduce** (one prompt): the prompt becomes a canonical JSON rubric. This rubric is the shared prefix, and each data slice is a suffix. JSON replies are merged into one `result`: objects merge key by key, lists are concatenated without duplicates, and conflicting scalars become a list of their distinct values.
- **Broadcast** (two or more prompts): the whole cleaned dataset sits behind a canonical header as the shared prefix, and each prompt is a suffix. Answers come back per prompt in `results`. The cleaned data must be under 100,000 tokens.

Both modes are designed for 3 or more slices or prompts. Smaller shapes still run, with a note in `notes`.

### Packing

Every record is cleaned, with no sampling, and the records are binned in order into slices. Each slice has an exact token count and `spans` locating its content (`row 12`, `$.orders[3]`, `line 40`, `p.7`, `¶3`).

- **Record boundaries:** rows (JSON array elements, JSON Lines, CSV/TSV rows) are never split. A row bigger than a slice gets its own slice, flagged `oversized`. A JSON object with no record array splits only between top-level keys. Documents (`.txt`, `.html`, `.pdf`, `.eml`) stay whole when they fit. Otherwise they are cut at page, then paragraph, then line boundaries, and token boundaries only as a last resort. Email headers are repeated on every fragment.
- **Self-contained slices:** CSV headers and JSON wrapper objects are repeated in every slice. In a directory, each section is labelled `### relative/path`.
- **Budgets:** auto-tuned from the median cleaned tokens per record. Dense short records (median ≤ 160) get 4,000 tokens and up to 100 records per slice. Medium records get 8,000 tokens, and long narrative documents (median > 4,000) get room for two typical records, up to 18,000 tokens. Both of these tiers allow up to 25 records per slice.
- **Deterministic:** the same input always produces byte-identical slices, so the shared prefix hashes the same on every run.

### Execution

| Variable | Effect |
|---|---|
| `WORKER_PROVIDER` | `auto` (default), `anthropic`, `openai`, `claude-cli` or `codex-cli`. `auto` picks API mode when `WORKER_API_KEY` or `WORKER_BASE_URL` is set; otherwise `claude-cli` if the `claude` binary is found, else `codex-cli` if `codex` is on `PATH`. `anthropic`/`openai` force that API format and need a key or base URL. `claude-cli`/`codex-cli` force that CLI even when API variables are set. |
| `WORKER_API_KEY` | Turns on **API mode**. A key starting `sk-ant-` selects Anthropic (`https://api.anthropic.com`); any other key selects OpenAI (`https://api.openai.com/v1`). |
| `WORKER_BASE_URL` | Turns on **API mode** against this endpoint. A host containing `anthropic` uses the Messages API; anything else is treated as OpenAI-compatible. Without `WORKER_API_KEY`, it authenticates with `sk-local`. |
| `WORKER_MODEL` | Worker model. Defaults to `claude-opus-5-5` on Anthropic, `haiku` for `claude-cli` and the CLI's own default for `codex-cli`. Required for OpenAI-compatible endpoints. |
| `WORKER_CONCURRENCY` | Requests 2..N in flight at once. Defaults to 8 in API mode and 4 in subscription mode. |
| `CLAUDE_CLI_PATH` | The `claude` binary to run. When unset, the server looks on `PATH`, then takes the newest `~/.vscode-server/extensions/anthropic.claude-code-*/resources/native-binary/claude`. |
| `CODEX_CLI_PATH` | The `codex` binary to run. When unset, the server looks on `PATH`. |

A path variable that is set but does not point to an executable is reported as an error. It is never skipped in favour of the other CLI.

Every mode runs the same barrier: request 1 alone to warm the KV cache, then requests 2..N concurrently, merged into one payload.

<details>
<summary><b>How each mode runs</b> (API, <code>claude-cli</code>, <code>codex-cli</code>)</summary>

- **API mode:** the prefix is serialized canonically and hashed with SHA-256. Request 1 runs alone to warm the KV cache; requests 2..N then run concurrently, with exponential backoff on 429, 5xx and transport errors. The prefix carries `cache_control` on Anthropic and a `prompt_cache_key` derived from its hash on OpenAI-compatible endpoints. If request 1 fails, the batch is aborted. Failures in requests 2..N are listed under `failed`. On `api.anthropic.com`, supported models also send server-side refusal fallbacks (`fallbacks: "default"`). Workers get one turn and no tools.
- **Subscription mode, `claude-cli`** (the default when neither `WORKER_API_KEY` nor `WORKER_BASE_URL` is set and `claude` is found): the same warm-up barrier and fan-out, run through headless Claude Code on the CLI's own login. Each request is one `claude -p` process with no tools, no MCP servers, no settings and no saved session. The prefix is written once per wave to an owner-only temporary file and passed as the system prompt (`--system-prompt-file`); the suffix goes in on stdin; the temporary directory is deleted when the wave ends. The call returns the same merged payload as API mode, with `"execution":"subscription"` and `"provider":"claude-cli"`. From 4 chunks on, a 2-line telemetry footer follows the JSON after a blank line: measured input, cache-read and output tokens, then the run shape, duration and the CLI's list-price cost estimate. The CLI retries API errors itself, so a failed worker is not retried again; it is listed under `failed`. If request 1 fails, the batch is aborted.
- **Subscription mode, `codex-cli`**: the same barrier and payload (`"provider":"codex-cli"`), one `codex exec --json -` process per request. Each worker runs with `--ephemeral --skip-git-repo-check --ignore-user-config --sandbox read-only`, with the shell, image and web-search tools switched off, in a private temporary directory that is deleted when the wave ends. The shared prefix leads the stdin prompt, byte for byte, followed by the suffix. The footer reports Codex's measured input, cached and output tokens, and no cost estimate.

</details>

Logs on stderr contain only hashes, token counts and cache telemetry. Providers only cache prefixes above a minimum length (model-dependent, 512 to 4,096 tokens), so a short MapReduce rubric is usually not cached. Broadcast prefixes, which hold the whole dataset, are. In subscription mode each worker also carries Claude Code's own request overhead on top of the prefix, and `telemetry` counts only the worker's main request.

### Writing results to disk (`output_path`)

For outputs too large to hand back to the agent, pass `output_path`. The full JSON payload, the same object the call would otherwise return, is written to that file, and the call returns only a confirmation:

```text
{"output_path":"/abs/path/result.json","record_count":412,"records_at":"$.result.cancelled","sample":[{...},{...}]}

telemetry: ...
claude-cli (haiku): 1 warm-up + 11 calls at concurrency 4 in 38.2s; 12 of 12 succeeded; ...
```

The file is written atomically with `0600` permissions, and the path is checked before any worker runs.

<details>
<summary><b>File, records, failures and validation details</b></summary>

- **The file:** written atomically (temporary file, then rename) with exactly `0600` permissions, whatever the umask, replacing any existing file. Missing parent directories are created, and `~` is expanded. The confirmation gives the resolved absolute path.
- **Records:** `records_at` says where the merged records sit in the file. In Broadcast mode they are the per-prompt `results`. In MapReduce mode they are `result` itself when it is a list. When `result` is an object, they are its longest list field (the first in key order on a tie), or the object itself as one record when it has no list fields. `record_count` counts them, and `sample` holds the first 2. Sample strings are clipped to 200 characters, lists to 3 items and objects to 20 keys, so the sample keeps the record's shape at a bounded size. The file itself is never clipped.
- **Failures:** `failed` and `unparsed` give counts when they are nonzero; the details are in the file.
- **Telemetry:** the 2-line footer is always appended, in every execution mode and at any chunk count.
- **Checked up front:** the path is validated before any worker runs. A directory, the dataset file itself, or a parent directory that can't be created or written is refused at no cost.

</details>

## Read guard hook

[src/kvalve/hook.py](src/kvalve/hook.py) is a `PreToolUse` hook for Claude Code (on `Read` and `Bash`) and Codex (on `Bash`, configured in `~/.codex/hooks.json`). It uses only the standard library, and is installed as the `kvalve-hook` command. `kvalve install` sets it up for either agent.

It denies calls that would dump a large data file into the agent's context. The denial tells the agent not to retry through `python`, `jq`, `head`, `tail`, `awk` or `sed`, and to call `mcp__kvalve__inspect_dataset` immediately, then `batch_compile` or a local script, depending on the task. A file counts as large data when it is over 25,600 bytes and has one of these extensions: `.json`, `.jsonl`, `.csv`, `.tsv`, `.xml`, `.html`, `.mbox`, `.eml`, `.log`, `.txt`.

- **Denied:** a `Read` with no `limit` or a `limit` above 200 lines, and `cat`/`head`/`tail`/`jq`/`less`/`more` on such a file in a shell command, whether the file is an argument or comes in through `<`. Shell commands arrive as tool `Bash` (Claude Code and Codex) or Codex's `shell`/`local_shell`, as a string or an argv list such as `["bash", "-lc", "cat data.json"]`; a `workdir` in the tool input is honoured.
- **Allowed:** a `Read` with a `limit` of 200 lines or fewer (with `offset` to start anywhere, such as the end of a log), Bash commands whose stdout goes to a file (`head -n 1000 big.csv > sample.csv`), code and config files, small files, directories and missing paths (so the tool reports its own error). Files under a `tool-results/` directory inside Claude Code's own `~/.claude/projects/` (or `$CLAUDE_CONFIG_DIR/projects/`) are also allowed: that is where Claude Code spills oversized tool output for the agent to read back.
- `head`/`tail` get no line-count exemption, because a single line of minified JSON can be megabytes.
- **Fails open:** input it cannot parse, an internal error or a timeout allows the call.
- Subscription-mode workers run with `KVALVE_DISABLED=1` and without your settings, so the hook never applies to them.
- **Turning it off:** start Claude Code with `KVALVE_DISABLED=1` set (for example `KVALVE_DISABLED=1 claude`) and the hook allows every call. Only the exact value `1` counts. The hook reads the variable from Claude Code's environment, so it lasts for the whole session. Setting it in a Bash command the agent runs has no effect.

## Development

```bash
uv sync
uv run pytest            # no network beyond tiktoken's one-time encoding download: the HTTP layer and both CLIs are mocked
uv run kvalve            # MCP server over stdio
```

CI runs the suite on Python 3.12 and 3.13. Design notes and invariants live in [CLAUDE.md](CLAUDE.md).

## License

[Apache License 2.0](LICENSE).

<!-- mcp-name: io.github.pepesilvia-dev/kvalve -->
