# ai-compiler

A local pre-flight data compiler, packaged as an MCP server. It cleans and profiles datasets on local CPU so that outer agents never pull raw data into their context window. See [CLAUDE.md](CLAUDE.md) for the architecture.

## Status

- [x] Step 1: project skeleton + `inspect_dataset`
- [ ] Step 2: local cleaner + `tiktoken` bin-packer
- [ ] Step 3: `batch_compile` (warm-up barrier + async fan-out)
- [ ] Step 4: tests & MCP registration hardening

## `inspect_dataset(path)`

Takes a file or a directory. Supported formats: `.json`, `.jsonl`/`.ndjson`, `.csv`, `.tsv`, `.eml`, `.html`, `.pdf`, `.txt`/`.md`/`.log`, plus files without a known extension, whose format is sniffed from their content.

- **Cleaned data under 3,000 tokens:** returns `{"mode": "full", ..., "content": "<cleaned text>"}` with an exact token count.
- **Everything else:** returns a summary capped at 300 tokens. It holds the format, record count, schema, two truncated sample records and a token estimate, and points to `batch_compile`. The `*_exact` flags show which numbers were extrapolated from a sample.

Files up to 2 MiB are cleaned in full. Larger files are profiled from a head sample, except that CSV row counts stay exact through a lazy polars scan. All thresholds live in [src/ai_compiler/config.py](src/ai_compiler/config.py).

Token counts use tiktoken's `o200k_base` encoding by default; set `AI_COMPILER_ENCODING` to override it. For non-OpenAI models these counts are approximate. The encoding file is downloaded on first use and cached.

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
