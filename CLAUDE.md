# Project: AI Pre-Flight Data Compiler (MCP Server)

## Core Objective
Build a local, deterministic pre-flight data compiler packaged as a 2-tool MCP server (`inspect_dataset` and `batch_compile`). It sits upstream of LLM APIs to strip raw data noise on local CPU cores, keep raw datasets out of outer agent context windows, and orchestrate KV-cache-warmed parallel API fan-outs.

## Environment & Stack
- **OS/Runtime:** Windows 11 WSL2 (Ubuntu), managed with `uv` (Python 3.12+).
- **Core Libraries:** FastMCP / `mcp` SDK, `tiktoken` (token counting), `polars` / `beautifulsoup4` (fast structural parsing & HTML stripping), `asyncio` + `httpx` (or LiteLLM) for async API fan-out.
- **Directory Rules:** Keep project files inside Linux native filesystem (`~/projects/ai-compiler`), never `/mnt/c/`, to preserve `uv` hardlink speeds.

## Architecture & Tool Specifications

### Tool 1: `inspect_dataset(path: str)`
- **Purpose:** Constant-size metadata peeking (~300 tokens max) so outer agents never call `read_file` on large datasets.
- **Logic:**
  1. Stat file/directory size and detect format (`.json`, `.jsonl`, `.csv`, `.eml`, `.pdf`, `.txt`, or directory).
  2. Strip noise on sample/small files and count exact tokens via `tiktoken`.
  3. **If total cleaned tokens < 3,000:** Return the full cleaned text directly.
  4. **If total cleaned tokens >= 3,000:** Return a fixed ~300-token summary (format, record count, schema/headers, 2 truncated sample records, estimated token count) and recommend `batch_compile`.

### Tool 2: `batch_compile(path: str, prompts: list[str], output_schema: dict | None = None)`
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
  - **API-Key / Router Mode** (`WORKER_API_KEY` or `WORKER_BASE_URL` is set; a bare `WORKER_BASE_URL` authenticates with bearer token `sk-local`): run the warm-up barrier above with `httpx`. Inject provider cache markers on the shared prefix: `cache_control: {"type": "ephemeral"}` for Anthropic, `prompt_cache_key` (derived from the prefix SHA-256) for OpenAI-compatible endpoints. Retry 429/5xx/transport errors with exponential backoff. `WORKER_MODEL` picks the model (defaults to `claude-opus-5-5` on Anthropic; required elsewhere). `WORKER_PROVIDER=anthropic|openai` overrides provider auto-detection.
  - **Subscription-Only Mode** (neither variable set): make no API calls. Write `chunk_1.txt..chunk_N.txt` (each = canonical prefix + one suffix) and `manifest.json` to `WAVE_DIR/<batch_id>/` (default `.ai_compiler/waves/`, `batch_id` is content-addressed). Return chunk_1's full contents inline (it starts with the canonical rubric, priming the outer harness's prefix cache) plus the exact paths of chunks 2..N. Never add a third MCP tool for this. When `N >= 4`, append a 2-line factual telemetry footer: token savings and estimated API-mode speed/cost gains.
- **Module layout:** `dispatcher.py` holds the prefix hasher, provider request adapters and the warm-up/fan-out dispatcher, with no imports from the rest of the package. `batch.py` holds routing, prompt assembly, wave files, JSON merging and telemetry.

## Coding & Build Guardrails
- Always use `uv add` and `uv run` for dependency and script execution.
- Keep parallel worker calls strictly single-turn with zero tool definitions attached (no sub-agent loops).
- Never log raw sensitive input payloads to disk; log only SHA-256 prefix hashes, token counts, and cache hit telemetry. (Subscription-mode wave files are deliberate data artifacts, not logs: they are written owner-only (0600) under a gitignored directory.)
- Build and verify incrementally: Step 1 (Project skeleton + `inspect_dataset`), Step 2 (Local cleaner + `tiktoken` bin-packer), Step 3 (`batch_compile` warm-up barrier + async fan-out), Step 4 (Tests & MCP registration).
- Keep the prefix-hasher and async fan-out dispatcher isolated in their own module so they can optionally be ported to Rust + Tokio in v2.