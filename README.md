# ai-compiler

A local pre-flight data compiler, packaged as an MCP server. It cleans and profiles datasets on local CPU so that outer agents never pull raw data into their context window. See [CLAUDE.md](CLAUDE.md) for the architecture.

## Status

- [x] Step 1: project skeleton + `inspect_dataset`
- [x] Step 2: local cleaner + `tiktoken` bin-packer
- [ ] Step 3: `batch_compile` (warm-up barrier + async fan-out)
- [ ] Step 4: tests & MCP registration hardening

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

## Run

```bash
uv sync
uv run pytest            # tests
uv run ai-compiler       # MCP server over stdio
```

Register it with Claude Code:

```bash
claude mcp add ai-compiler -- uv run --directory ~/projects/ai-compiler ai-compiler
```
