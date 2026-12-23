"""MCP server registration: exactly two tools, ``inspect_dataset`` and ``batch_compile``."""

import asyncio

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from ai_compiler import config
from ai_compiler.batch import BatchError, run_batch
from ai_compiler.inspector import inspect_dataset as _inspect_dataset
from ai_compiler.inspector import render
from ai_compiler.profilers import DatasetError

mcp = MCPServer(
    name="ai-compiler",
    instructions=(
        "Pre-flight data compiler. Call inspect_dataset before touching any dataset file or "
        "directory instead of reading it directly; follow its 'next' field for large data."
    ),
)


INSPECT_DESCRIPTION = (
    "Peek at a dataset without loading it into context. Accepts a file (.json, .jsonl, .csv, .tsv, "
    ".eml, .html, .pdf, .txt/.md/.log, or content-sniffed) or a directory of them. Strips noise "
    "(markup, nulls, blank cells, invisible characters) and counts tokens. If the cleaned data is "
    f"under {config.FULL_TEXT_TOKEN_THRESHOLD} tokens, returns it in full (mode 'full', field "
    "'content'). Otherwise returns a bounded summary (mode 'summary': format, record count, schema, "
    "two truncated samples, token estimate); process those with batch_compile."
)


@mcp.tool(structured_output=False, description=INSPECT_DESCRIPTION)
async def inspect_dataset(path: str) -> str:
    # Parsing and tokenizing are CPU/disk bound; keep the event loop responsive.
    try:
        result = await asyncio.to_thread(_inspect_dataset, path)
    except DatasetError as e:
        # ToolError text reaches the model; any other exception is reported as an opaque crash.
        raise ToolError(str(e)) from e
    return render(result)


BATCH_DESCRIPTION = (
    "Run prompts over a whole dataset (file or directory) without loading it into context. Every "
    "record is cleaned and token-packed locally, then routed: one prompt -> MapReduce (the prompt "
    "is a fixed rubric applied to each data slice; JSON replies are merged into one 'result'); "
    "two or more prompts -> Broadcast (the whole cleaned dataset is the fixed prefix, one answer per "
    f"prompt in 'results'; needs the cleaned data under {config.SUBSCRIPTION_BROADCAST_MAX_TOKENS:,} "
    f"tokens, or {config.BROADCAST_MAX_TOKENS:,} with a worker API). output_schema (a JSON Schema) "
    "fixes the shape of every reply. With a worker API configured, returns the merged results. "
    "Otherwise writes chunk files, returns chunk_1 inline plus the paths of the other chunks, and "
    "'next' says how to process them."
)


@mcp.tool(structured_output=False, description=BATCH_DESCRIPTION)
async def batch_compile(path: str, prompts: list[str], output_schema: dict | None = None) -> str:
    try:
        return await run_batch(path, prompts, output_schema)
    except (DatasetError, BatchError) as e:
        raise ToolError(str(e)) from e


def run() -> None:
    mcp.run("stdio")
