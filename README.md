# ai-compiler

A local pre-flight data compiler, packaged as an MCP server. It cleans and profiles datasets on local CPU so that outer agents never pull raw data into their context window. See [CLAUDE.md](CLAUDE.md) for the architecture.

## Status

- [x] Step 1: project skeleton + `inspect_dataset`
- [x] Step 2: local cleaner + `tiktoken` bin-packer
- [x] Step 3: `batch_compile` (warm-up barrier + async fan-out)
- [x] Step 4: harness integration (MCP registration + `PreToolUse` read guard)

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

## `batch_compile(path, prompts, output_schema=None)`

Cleans and packs the whole dataset with the packer, then routes the call:

- **MapReduce** (one prompt): the prompt becomes a canonical JSON rubric. This rubric is the shared prefix, and each data slice is a suffix. JSON replies are merged into one `result`: objects merge key by key, lists are concatenated without duplicates, and conflicting scalars become a list of their distinct values.
- **Broadcast** (two or more prompts): the whole cleaned dataset sits behind a canonical header as the shared prefix, and each prompt is a suffix. Answers come back per prompt in `results`. The cleaned data must be under 100,000 tokens in API mode, or 20,000 in subscription mode.

Both modes are designed for 3 or more slices or prompts. Smaller shapes still run, with a note in `notes`.

The execution mode is chosen from the environment on every call:

| Variable | Effect |
|---|---|
| `WORKER_API_KEY` | Turns on **API mode**. A key starting `sk-ant-` selects Anthropic (`https://api.anthropic.com`); any other key selects OpenAI (`https://api.openai.com/v1`). |
| `WORKER_BASE_URL` | Turns on **API mode** against this endpoint. A host containing `anthropic` uses the Messages API; anything else is treated as OpenAI-compatible. Without `WORKER_API_KEY`, it authenticates with `sk-local`. |
| `WORKER_MODEL` | Worker model. Defaults to `claude-opus-5-5` on Anthropic. Required for OpenAI-compatible endpoints. |
| `WORKER_PROVIDER` | Optional `anthropic` or `openai`, to override auto-detection. |
| `WAVE_DIR` | Where subscription mode writes its waves. Default `.ai_compiler/waves`, relative to the server's working directory. |

- **API mode:** the prefix is serialized canonically and hashed with SHA-256. Request 1 runs alone to warm the KV cache; requests 2..N then run concurrently (8 at a time), with exponential backoff on 429, 5xx and transport errors. The prefix carries `cache_control` on Anthropic and a `prompt_cache_key` derived from its hash on OpenAI-compatible endpoints. If request 1 fails, the batch is aborted. Failures in requests 2..N are listed under `failed`. On `api.anthropic.com`, supported models also send server-side refusal fallbacks (`fallbacks: "default"`). Workers get one turn and no tools.
- **Subscription mode** (neither `WORKER_API_KEY` nor `WORKER_BASE_URL` set): no API calls are made. The server writes `chunk_1.txt..chunk_N.txt` and `manifest.json` to `WAVE_DIR/<batch_id>/`, owner-only. Each chunk is the byte-identical prefix followed by one suffix. The server returns chunk_1 inline, the exact paths of chunks 2..N, and `next` instructions. From 4 chunks on, it adds a 2-line telemetry footer. `batch_id` is a content hash, so rerunning the same inputs rewrites the same files.

Logs on stderr contain only hashes, token counts and cache telemetry. Providers only cache prefixes above a minimum length (model-dependent, 512 to 4,096 tokens), so a short MapReduce rubric is usually not cached. Broadcast prefixes, which hold the whole dataset, are.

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
- **Allowed:** a `Read` with a `limit` of 200 lines or fewer (with `offset` to start anywhere, such as the end of a log), Bash commands whose stdout goes to a file (`head -n 1000 big.csv > sample.csv`), code and config files, small files, directories and missing paths (so the tool reports its own error). Subscription-mode wave files (`chunk_N.txt` and `manifest.json` in a wave directory) are also allowed, because subagents are meant to read them.
- `head`/`tail` get no line-count exemption, because a single line of minified JSON can be megabytes.
- If the hook gets input it cannot parse, it allows the call.
- **Turning it off:** start Claude Code with `AI_COMPILER_DISABLED=1` set (for example `AI_COMPILER_DISABLED=1 claude`) and the hook allows every call. Only the exact value `1` counts. The hook reads the variable from Claude Code's environment, so it lasts for the whole session. Setting it in a Bash command the agent runs has no effect.

To use the server from another project, register it with an absolute directory:

```bash
claude mcp add ai-compiler -- uv run --directory ~/projects/ai-compiler ai-compiler
```
