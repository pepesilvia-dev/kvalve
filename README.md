# ai-compiler

A local pre-flight data compiler, packaged as an MCP server. It cleans and profiles datasets on local CPU so that outer agents never pull raw data into their context window. See [CLAUDE.md](CLAUDE.md) for the architecture.

It exposes two tools: `inspect_dataset` (a bounded peek at any file or directory) and `batch_compile` (clean, pack, fan out to parallel single-turn workers behind a KV-cache warm-up request, and merge the JSON replies).

## Install

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12+.

```bash
git clone <this repository> ai-compiler
cd ai-compiler
uv sync
uv run pytest -q
```

In the blocks below, replace `/absolute/path/to/ai-compiler` with the directory you cloned into. MCP clients do not expand `~` in `args`.

### (a) Claude Code subscription

Workers run as headless `claude -p` processes on your Claude Code login: no API key. Put this in `.mcp.json` in your project, or register it with `claude mcp add ai-compiler -- uv run --directory /absolute/path/to/ai-compiler ai-compiler`.

```json
{
  "mcpServers": {
    "ai-compiler": {
      "type": "stdio",
      "command": "uv",
      "args": ["run", "--directory", "/absolute/path/to/ai-compiler", "ai-compiler"],
      "env": { "WORKER_MODEL": "haiku" }
    }
  }
}
```

### (b) Codex CLI subscription

Workers run as headless `codex exec` processes on your Codex login (`codex login`): no API key. Without `WORKER_PROVIDER`, Codex is picked automatically only when no `claude` binary is found; the block below forces it.

```json
{
  "mcpServers": {
    "ai-compiler": {
      "type": "stdio",
      "command": "uv",
      "args": ["run", "--directory", "/absolute/path/to/ai-compiler", "ai-compiler"],
      "env": { "WORKER_PROVIDER": "codex-cli" }
    }
  }
}
```

When Codex is also the outer agent, register the server in `~/.codex/config.toml` instead:

```toml
[mcp_servers.ai-compiler]
command = "uv"
args = ["run", "--directory", "/absolute/path/to/ai-compiler", "ai-compiler"]
env = { WORKER_PROVIDER = "codex-cli" }
```

Codex workers start with `--ignore-user-config`, so they never load this server (or any other MCP server) themselves.

### (c) API key: Anthropic, OpenAI, OpenRouter, LiteLLM, Cursor

Workers call the API directly over HTTP. Claude Code expands `${VAR}` in `.mcp.json`, so the key stays in your shell environment instead of the file:

```json
{
  "mcpServers": {
    "ai-compiler": {
      "type": "stdio",
      "command": "uv",
      "args": ["run", "--directory", "/absolute/path/to/ai-compiler", "ai-compiler"],
      "env": {
        "WORKER_API_KEY": "${ANTHROPIC_API_KEY}",
        "WORKER_MODEL": "claude-haiku-5-5"
      }
    }
  }
}
```

For other endpoints, swap the `env` object:

| Endpoint | `env` |
|---|---|
| OpenAI | `{"WORKER_API_KEY": "${OPENAI_API_KEY}", "WORKER_MODEL": "<model id>"}` |
| OpenRouter | `{"WORKER_BASE_URL": "https://openrouter.ai/api/v1", "WORKER_API_KEY": "${OPENROUTER_API_KEY}", "WORKER_MODEL": "<model id from openrouter.ai/models>"}` |
| LiteLLM proxy | `{"WORKER_BASE_URL": "http://localhost:4000/v1", "WORKER_MODEL": "<model_name from your LiteLLM config>"}` (add `WORKER_API_KEY` if the proxy has a master key) |

**Cursor** reads the same `mcpServers` block from `~/.cursor/mcp.json` (all projects) or `.cursor/mcp.json` (one project). Put the key in the user-level file, which lives outside any repository, rather than in a project file you might commit.

## Benchmark

Three benchmark datasets, measured with this repository's own cleaner and packer (tiktoken `o200k_base` counts; timings on one WSL2 machine). "Reply" is what the outer agent receives from `inspect_dataset` instead of the raw file.

| Dataset | Size | Raw tokens | Cleaned tokens | Slices | `inspect_dataset` reply | Local clean + pack | `batch_compile` (subscription, `haiku`) |
|---|---:|---:|---:|---:|---:|---:|---|
| 300 emails (Enron corpus, JSON) | 312 KB | 95,784 | 85,018 (−11%) | 25 | 268 tokens (357× smaller) | 0.04 s | 25 of 25 slices merged |
| 150 GitHub issues (messy JSON) | 372 KB | 108,467 | 101,852 (−6%) | 12 | 280 tokens (387× smaller) | 0.04 s | 12 of 12 slices merged |
| Production incident log | 348 KB | 125,604 | 125,597 (0%) | 7 | 252 tokens (498× smaller) | 0.12 s | not run |

Each `batch_compile` run prints its own measured token, cache-read, duration and cost figures in the telemetry footer (see below).

## Status

- [x] Step 1: project skeleton + `inspect_dataset`
- [x] Step 2: local cleaner + `tiktoken` bin-packer
- [x] Step 3: `batch_compile` (warm-up barrier + async fan-out)
- [x] Step 4: harness integration (MCP registration + `PreToolUse` read guard)
- [x] Step 5: subscription mode runs through headless `claude` workers (unified `claude-cli` adapter)
- [x] Step 6: `codex-cli` subscription fallback and `WORKER_PROVIDER` auto-detection

## `inspect_dataset(path)`

Takes a file or a directory. Supported formats: `.json`, `.jsonl`/`.ndjson`, `.csv`, `.tsv`, `.eml`, `.html`, `.pdf`, `.txt`/`.md`/`.log`, plus files without a known extension, whose format is sniffed from their content.

- **Cleaned data under 3,000 tokens:** returns `{"mode": "full", ..., "content": "<cleaned text>"}` with an exact token count.
- **Everything else:** returns a summary capped at 300 tokens. It holds the format, record count, schema, two truncated sample records and a token estimate, and points to `batch_compile`. The `*_exact` flags show which numbers were extrapolated from a sample.

Files up to 2 MiB are cleaned in full. Larger files are profiled from a head sample, except that CSV row counts stay exact through a lazy polars scan. All thresholds live in [src/ai_compiler/config.py](src/ai_compiler/config.py).

Token counts use tiktoken's `o200k_base` encoding by default; set `AI_COMPILER_ENCODING` to override it. For non-OpenAI models these counts are approximate. The encoding file is downloaded on first use and cached.

## Packer (`ai_compiler.packer`, used by `batch_compile`)

`pack_dataset(path, slice_tokens=None, max_records_per_slice=None)` cleans every record, with no sampling, and bins the records in order into slices for parallel fan-out. Each slice has its rendered `text`, an exact `tokens` count, a `records` count, and `spans` locating its content (`row 12`, `$.orders[3]`, `line 40`, `p.7`, `¶3`).

- **Record boundaries:** rows (JSON array elements, JSON Lines, CSV/TSV rows) are never split. A row bigger than a slice gets its own slice, flagged `oversized`. A JSON object with no record array splits only between top-level keys. Documents (`.txt`, `.html`, `.pdf`, `.eml`) stay whole when they fit. Otherwise they are cut at page, then paragraph, then line boundaries, and token boundaries only as a last resort. Email headers are repeated on every fragment.
- **Self-contained slices:** CSV headers and JSON wrapper objects are repeated in every slice. In a directory, each section is labelled `### relative/path`.
- **Budgets:** both limits are auto-tuned from the median cleaned tokens per record. Dense short records (median ≤ 160) get 4,000 tokens and up to `DENSE_MAX_RECORDS_PER_SLICE = 100` records per slice. Medium records get 8,000 tokens (`DEFAULT_SLICE_TOKENS`), and long narrative documents (median > 4,000) get room for two typical records, up to 18,000 tokens. Both of these tiers allow up to `MAX_RECORDS_PER_SLICE = 25` records per slice. Passing `slice_tokens` or `max_records_per_slice` overrides either limit, and the other one keeps the value for the data's tier.
- **Deterministic:** the same input always produces byte-identical slices. Logs contain only counts and a SHA-256 prefix.

## `batch_compile(path, prompts, output_schema=None, output_path=None)`

Cleans and packs the whole dataset with the packer, then routes the call:

- **MapReduce** (one prompt): the prompt becomes a canonical JSON rubric. This rubric is the shared prefix, and each data slice is a suffix. JSON replies are merged into one `result`: objects merge key by key, lists are concatenated without duplicates, and conflicting scalars become a list of their distinct values.
- **Broadcast** (two or more prompts): the whole cleaned dataset sits behind a canonical header as the shared prefix, and each prompt is a suffix. Answers come back per prompt in `results`. The cleaned data must be under 100,000 tokens.

Both modes are designed for 3 or more slices or prompts. Smaller shapes still run, with a note in `notes`.

The execution mode is chosen from the environment on every call:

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

- **API mode:** the prefix is serialized canonically and hashed with SHA-256. Request 1 runs alone to warm the KV cache; requests 2..N then run concurrently, with exponential backoff on 429, 5xx and transport errors. The prefix carries `cache_control` on Anthropic and a `prompt_cache_key` derived from its hash on OpenAI-compatible endpoints. If request 1 fails, the batch is aborted. Failures in requests 2..N are listed under `failed`. On `api.anthropic.com`, supported models also send server-side refusal fallbacks (`fallbacks: "default"`). Workers get one turn and no tools.
- **Subscription mode, `claude-cli`** (the default when neither `WORKER_API_KEY` nor `WORKER_BASE_URL` is set and `claude` is found): the same warm-up barrier and fan-out, run through headless Claude Code on the CLI's own login. Each request is one `claude -p` process with no tools, no MCP servers, no settings and no saved session. The prefix is written once per wave to an owner-only temporary file and passed as the system prompt (`--system-prompt-file`); the suffix goes in on stdin; the temporary directory is deleted when the wave ends. The call returns the same merged payload as API mode, with `"execution":"subscription"` and `"provider":"claude-cli"`, so the outer agent has no chunks to read and no subagents to start. From 4 chunks on, a 2-line telemetry footer follows the JSON after a blank line: measured input, cache-read and output tokens, then the run shape, duration and the CLI's list-price cost estimate. The CLI retries API errors itself, so a failed worker is not retried again; it is listed under `failed`. If request 1 fails, the batch is aborted.
- **Subscription mode, `codex-cli`**: the same barrier and payload (`"provider":"codex-cli"`), one `codex exec --json -` process per request on the Codex CLI's own login. Each worker runs with `--ephemeral --skip-git-repo-check --ignore-user-config --sandbox read-only`, with the shell, image and web-search tools switched off, in a private temporary directory that is deleted when the wave ends. `codex exec` cannot replace its own instructions for one run, so the shared prefix leads the stdin prompt, byte for byte, followed by the suffix, so OpenAI's automatic prefix caching can serve that shared start of the prompt from cache for requests 2..N. The footer reports Codex's measured input, cached and output tokens, and no cost estimate, since the CLI reports none.

### Writing results to disk (`output_path`)

For outputs too large to hand back to the agent, pass `output_path`. The full JSON payload, the same object the call would otherwise return, is written to that file, and the call returns only a confirmation:

```text
{"output_path":"/abs/path/result.json","record_count":412,"records_at":"$.result.cancelled","sample":[{...},{...}]}

telemetry: ...
claude-cli (haiku): 1 warm-up + 11 calls at concurrency 4 in 38.2s; 12 of 12 succeeded; ...
```

- **The file:** written atomically (temporary file, then rename) with exactly `0600` permissions, whatever the umask, replacing any existing file. Missing parent directories are created, and `~` is expanded. The confirmation gives the resolved absolute path.
- **Records:** `records_at` says where the merged records sit in the file. In Broadcast mode they are the per-prompt `results`. In MapReduce mode they are `result` itself when it is a list. When `result` is an object, they are its longest list field (the first in key order on a tie), or the object itself as one record when it has no list fields. `record_count` counts them, and `sample` holds the first 2. Sample strings are clipped to 200 characters, lists to 3 items and objects to 20 keys, so the sample keeps the record's shape at a bounded size. The file itself is never clipped.
- **Failures:** `failed` and `unparsed` give counts when they are nonzero; the details are in the file.
- **Telemetry:** the 2-line footer is always appended, in both execution modes and at any chunk count.
- **Checked up front:** the path is validated before any worker runs. A directory, the dataset file itself, or a parent directory that can't be created or written is refused at no cost.

Logs on stderr contain only hashes, token counts and cache telemetry. Providers only cache prefixes above a minimum length (model-dependent, 512 to 4,096 tokens), so a short MapReduce rubric is usually not cached. Broadcast prefixes, which hold the whole dataset, are. In subscription mode each worker also carries Claude Code's own request overhead on top of the prefix, and `telemetry` counts only the worker's main request.

## Run

```bash
uv sync
uv run pytest            # tests (no network: the HTTP layer and both CLIs are mocked)
uv run ai-compiler       # MCP server over stdio
```

## Claude Code integration

Opening Claude Code in this repository picks up two checked-in files:

- [.mcp.json](.mcp.json) registers the server as `ai-compiler` (`uv run ai-compiler`), and [.claude/settings.json](.claude/settings.json) enables it.
- [.claude/settings.json](.claude/settings.json) also installs [hooks/pre_read_hook.py](hooks/pre_read_hook.py) as a `PreToolUse` hook on `Read` and `Bash`. It runs on the system `python3` and uses only the standard library.

The hook denies calls that would dump a large data file into the agent's context, and the denial tells the agent to use `inspect_dataset` or `batch_compile` instead. A file counts as large data when it is over 25,600 bytes and has one of these extensions: `.json`, `.jsonl`, `.csv`, `.tsv`, `.xml`, `.html`, `.mbox`, `.eml`, `.log`, `.txt`.

- **Denied:** a `Read` with no `limit` or a `limit` above 200 lines, and `cat`/`head`/`tail`/`jq`/`less`/`more` on such a file in `Bash`, whether the file is an argument or comes in through `<`.
- **Allowed:** a `Read` with a `limit` of 200 lines or fewer (with `offset` to start anywhere, such as the end of a log), Bash commands whose stdout goes to a file (`head -n 1000 big.csv > sample.csv`), code and config files, small files, directories and missing paths (so the tool reports its own error). Files under a `tool-results/` directory inside Claude Code's own `~/.claude/projects/` (or `$CLAUDE_CONFIG_DIR/projects/`) are also allowed: that is where Claude Code spills oversized tool output for the agent to read back.
- `head`/`tail` get no line-count exemption, because a single line of minified JSON can be megabytes.
- If the hook gets input it cannot parse, it allows the call.
- Subscription-mode workers run with `AI_COMPILER_DISABLED=1` and without this project's settings, so the hook never applies to them.
- **Turning it off:** start Claude Code with `AI_COMPILER_DISABLED=1` set (for example `AI_COMPILER_DISABLED=1 claude`) and the hook allows every call. Only the exact value `1` counts. The hook reads the variable from Claude Code's environment, so it lasts for the whole session. Setting it in a Bash command the agent runs has no effect.

To use the server from another project, register it with an absolute directory:

```bash
claude mcp add ai-compiler -- uv run --directory ~/projects/ai-compiler ai-compiler
```
