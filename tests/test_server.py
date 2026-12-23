"""End-to-end through the MCP protocol with an in-process client (what an outer agent sees)."""

import json

from mcp import Client

from ai_compiler.server import mcp
from conftest import FIXTURES


async def test_inspect_dataset_is_registered():
    async with Client(mcp) as client:
        tools = {t.name: t for t in (await client.list_tools()).tools}
    assert set(tools) == {"inspect_dataset"}
    assert tools["inspect_dataset"].input_schema["required"] == ["path"]
    assert "batch_compile" in tools["inspect_dataset"].description


async def test_call_returns_compact_json_text():
    async with Client(mcp) as client:
        result = await client.call_tool("inspect_dataset", {"path": str(FIXTURES / "customers.csv")})
    assert not result.is_error
    (block,) = result.content
    assert "\n  " not in block.text  # compact, not pretty-printed
    payload = json.loads(block.text)
    assert payload["mode"] == "full" and payload["records"] == 4


async def test_dataset_errors_reach_the_model(tmp_path):
    async with Client(mcp) as client:
        result = await client.call_tool("inspect_dataset", {"path": str(tmp_path / "missing.json")})
    assert result.is_error
    assert "path not found" in result.content[0].text
