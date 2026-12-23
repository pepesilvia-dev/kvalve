# ai-compiler

A local pre-flight data compiler, packaged as an MCP server. It cleans and profiles datasets on local CPU so that outer agents never pull raw data into their context window. See [CLAUDE.md](CLAUDE.md) for the architecture.

## Status

- [x] Step 1: project skeleton + `inspect_dataset`
- [x] Step 2: local cleaner + `tiktoken` bin-packer
- [x] Step 3: `batch_compile` (warm-up barrier + async fan-out)
- [x] Step 4: harness integration (MCP registration + `PreToolUse` read guard)
- [x] Step 5: subscription mode runs through headless `claude` workers (unified `claude-cli` adapter)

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
| `WORKER_API_KEY` | Turns on **API mode**. A key starting `sk-ant-` selects Anthropic (`https://api.anthropic.com`); any other key selects OpenAI (`https://api.openai.com/v1`). |
| `WORKER_BASE_URL` | Turns on **API mode** against this endpoint. A host containing `anthropic` uses the Messages API; anything else is treated as OpenAI-compatible. Without `WORKER_API_KEY`, it authenticates with `sk-local`. |
| `WORKER_MODEL` | Worker model. Defaults to `claude-opus-5-5` on Anthropic and to `haiku` in subscription mode. Required for OpenAI-compatible endpoints. |
| `WORKER_PROVIDER` | Optional `anthropic` or `openai`, to override auto-detection. |
| `WORKER_CONCURRENCY` | Requests 2..N in flight at once. Defaults to 8 in API mode and 4 in subscription mode. |
| `CLAUDE_CLI_PATH` | Subscription mode only: the `claude` binary to run. When unset, the server looks on `PATH`, then takes the newest `~/.vscode-server/extensions/anthropic.claude-code-*/resources/native-binary/claude`. |

- **API mode:** the prefix is serialized canonically and hashed with SHA-256. Request 1 runs alone to warm the KV cache; requests 2..N then run concurrently, with exponential backoff on 429, 5xx and transport errors. The prefix carries `cache_control` on Anthropic and a `prompt_cache_key` derived from its hash on OpenAI-compatible endpoints. If request 1 fails, the batch is aborted. Failures in requests 2..N are listed under `failed`. On `api.anthropic.com`, supported models also send server-side refusal fallbacks (`fallbacks: "default"`). Workers get one turn and no tools.
- **Subscription mode** (neither `WORKER_API_KEY` nor `WORKER_BASE_URL` set): the same warm-up barrier and fan-out, run through headless Claude Code on the CLI's own login. Each request is one `claude -p` process with no tools, no MCP servers, no settings and no saved session. The prefix is written once per wave to an owner-only temporary file and passed as the system prompt (`--system-prompt-file`); the suffix goes in on stdin; the temporary directory is deleted when the wave ends. The call returns the same merged payload as API mode, with `"execution":"subscription"` and `"provider":"claude-cli"`, so the outer agent has no chunks to read and no subagents to start. From 4 chunks on, a 2-line telemetry footer follows the JSON after a blank line: measured input, cache-read and output tokens, then the run shape, duration and the CLI's list-price cost estimate. The CLI retries API errors itself, so a failed worker is not retried again; it is listed under `failed`. If request 1 fails, the batch is aborted.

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
uv run pytest            # tests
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
