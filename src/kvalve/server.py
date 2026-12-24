"""MCP server registration: exactly two tools, ``inspect_dataset`` and ``batch_compile``."""

import asyncio
import logging
import sys

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from kvalve import config
from kvalve.batch import BatchError, run_batch
from kvalve.inspector import inspect_dataset as _inspect_dataset
from kvalve.inspector import render
from kvalve.profilers import DatasetError

mcp = MCPServer(
    name="kvalve",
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
    f"prompt in 'results'; needs the cleaned data under {config.BROADCAST_MAX_TOKENS:,} tokens). "
    "output_schema (a JSON Schema) fixes the shape of every reply. When classifying or extracting "
    "per-record items, have each item carry a unique record identifier (id, filename, or a short "
    "source_quote) via the prompt or output_schema, so identical labels from different records are "
    "not deduplicated together during the merge. The workers run inside this "
    "call and it returns the finished, merged results: do not read the dataset or start "
    "subagents for it afterwards. Chunks that failed are listed under 'failed'. For large outputs, "
    "pass output_path: the full JSON goes to that file (owner-only, parent directories created) and "
    "the call returns only the path, the merged record count, the first 2 records and a telemetry "
    "footer."
)


@mcp.tool(structured_output=False, description=BATCH_DESCRIPTION)
async def batch_compile(
    path: str, prompts: list[str], output_schema: dict | None = None, output_path: str | None = None
) -> str:
    try:
        return await run_batch(path, prompts, output_schema, output_path)
    except (DatasetError, BatchError) as e:
        raise ToolError(str(e)) from e


def run() -> None:
    mcp.run("stdio")


def main() -> None:
    """Console entry point: ``kvalve`` serves both tools over stdio; ``kvalve install ...`` configures agents."""
    if sys.argv[1:2] == ["install"]:
        from kvalve.install import main as install_main  # imported lazily: the server never needs it

        sys.exit(install_main(sys.argv[2:]))
    # stdout carries the MCP stdio protocol; all logging goes to stderr.
    logging.basicConfig(level=logging.INFO, stream=sys.stderr, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    run()
