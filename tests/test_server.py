"""End-to-end through the MCP protocol with an in-process client (what an outer agent sees)."""

import json

from mcp import Client

from ai_compiler.server import mcp
from conftest import FIXTURES


async def test_inspect_dataset_is_registered():
    async with Client(mcp) as client:
        tools = {t.name: t for t in (await client.list_tools()).tools}
    assert set(tools) == {"inspect_dataset", "batch_compile"}  # the surface is exactly two tools
    assert tools["inspect_dataset"].input_schema["required"] == ["path"]
    assert "batch_compile" in tools["inspect_dataset"].description
    assert tools["batch_compile"].input_schema["required"] == ["path", "prompts"]
    assert "output_schema" in tools["batch_compile"].input_schema["properties"]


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


async def test_batch_compile_subscription_mode_end_to_end(monkeypatch, tmp_path):
    for name in ("WORKER_API_KEY", "WORKER_BASE_URL", "WORKER_MODEL", "WORKER_PROVIDER"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("WAVE_DIR", str(tmp_path))
    args = {"path": str(FIXTURES / "customers.csv"), "prompts": ["a", "b", "c"]}
    async with Client(mcp) as client:
        result = await client.call_tool("batch_compile", args)
    assert not result.is_error
    header = json.loads(result.content[0].text.split("\n\n", 1)[0])
    assert header["execution"] == "subscription" and header["mode"] == "broadcast"
    assert all(path.startswith(str(tmp_path)) for path in header["manifest"])


async def test_batch_compile_errors_reach_the_model():
    async with Client(mcp) as client:
        result = await client.call_tool("batch_compile", {"path": str(FIXTURES / "customers.csv"), "prompts": []})
    assert result.is_error
    assert "non-empty list" in result.content[0].text
