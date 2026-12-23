"""MCP server registration. Step 1 exposes ``inspect_dataset``; ``batch_compile`` lands in Step 3."""

import asyncio

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from ai_compiler import config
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


def run() -> None:
    mcp.run("stdio")
