"""End-to-end through the MCP protocol with an in-process client (what an outer agent sees)."""

import json

from mcp import Client

from kvalve.server import mcp
from conftest import FIXTURES


async def test_inspect_dataset_is_registered():
    async with Client(mcp) as client:
        tools = {t.name: t for t in (await client.list_tools()).tools}
    assert set(tools) == {"inspect_dataset", "batch_compile"}  # the surface is exactly two tools
    assert tools["inspect_dataset"].input_schema["required"] == ["path"]
    assert "batch_compile" in tools["inspect_dataset"].description
    assert tools["batch_compile"].input_schema["required"] == ["path", "prompts"]
    assert {"output_schema", "output_path"} <= set(tools["batch_compile"].input_schema["properties"])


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


async def test_batch_compile_subscription_mode_end_to_end(monkeypatch, fake_claude):
    for name in ("WORKER_API_KEY", "WORKER_BASE_URL", "WORKER_MODEL", "WORKER_PROVIDER", "WORKER_CONCURRENCY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("CLAUDE_CLI_PATH", fake_claude.path)
    args = {"path": str(FIXTURES / "customers.csv"), "prompts": ["a", "b", "c"]}
    async with Client(mcp) as client:
        result = await client.call_tool("batch_compile", args)
    assert not result.is_error
    payload = json.loads(result.content[0].text)
    assert payload["execution"] == "subscription" and payload["mode"] == "broadcast"
    assert [r["output"] for r in payload["results"]] == [{"seen": [1]}, {"seen": [2]}, {"seen": [3]}]
    assert len(fake_claude.calls()) == 3


async def test_batch_compile_errors_reach_the_model(monkeypatch):
    # A worker must resolve before prompt validation runs; a fake key gives one on any machine
    # (no claude/codex CLI needed), and validation fails before any request is sent.
    for name in ("WORKER_BASE_URL", "WORKER_MODEL", "WORKER_PROVIDER", "WORKER_CONCURRENCY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("WORKER_API_KEY", "sk-ant-test")  # Anthropic format: has a default model
    async with Client(mcp) as client:
        result = await client.call_tool("batch_compile", {"path": str(FIXTURES / "customers.csv"), "prompts": []})
    assert result.is_error
    assert "non-empty list" in result.content[0].text


async def test_batch_compile_output_path_end_to_end(monkeypatch, fake_claude, tmp_path):
    for name in ("WORKER_API_KEY", "WORKER_BASE_URL", "WORKER_MODEL", "WORKER_PROVIDER", "WORKER_CONCURRENCY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("CLAUDE_CLI_PATH", fake_claude.path)
    target = tmp_path / "out" / "r.json"
    args = {"path": str(FIXTURES / "customers.csv"), "prompts": ["a", "b", "c"], "output_path": str(target)}
    async with Client(mcp) as client:
        result = await client.call_tool("batch_compile", args)
    assert not result.is_error
    confirmation = json.loads(result.content[0].text.split("\n\n")[0])
    assert confirmation["output_path"] == str(target) and confirmation["record_count"] == 3
    assert json.loads(target.read_text(encoding="utf-8"))["mode"] == "broadcast"


def test_console_scripts_resolve():
    import importlib
    import tomllib
    from pathlib import Path

    project = tomllib.loads((Path(__file__).resolve().parent.parent / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    scripts = project["scripts"]
    assert set(scripts) == {"kvalve", "kvalve-hook"}
    for target in scripts.values():
        module, func = target.split(":")
        assert callable(getattr(importlib.import_module(module), func))
    assert project["license"] == "Apache-2.0" and project["requires-python"] == ">=3.12"
