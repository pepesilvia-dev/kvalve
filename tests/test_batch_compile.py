"""batch_compile routing, both execution modes, merging, and telemetry, with a mocked HTTP layer
and a fake ``claude`` executable."""

import json
import os
import re
import stat
from pathlib import Path

import httpx
import pytest

from kvalve import config
from kvalve.batch import (
    BatchError,
    merge_json,
    merged_records,
    output_confirmation,
    parse_json_reply,
    plan_batch,
    run_batch,
)
from conftest import FIXTURES, POSIX_MODES, make_orders, set_home, write_csv

WORKER_ENV = (
    "WORKER_API_KEY",
    "WORKER_BASE_URL",
    "WORKER_MODEL",
    "WORKER_PROVIDER",
    "WORKER_CONCURRENCY",
    "CLAUDE_CLI_PATH",
    "CODEX_CLI_PATH",
)


@pytest.fixture
def big_csv(tmp_path: Path) -> Path:
    return write_csv(tmp_path / "orders.csv", make_orders(600))


@pytest.fixture
def subscription(monkeypatch, fake_claude):
    """Subscription mode with the fake claude executable as the worker."""
    for name in WORKER_ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("CLAUDE_CLI_PATH", fake_claude.path)
    return fake_claude


@pytest.fixture
def codex_subscription(monkeypatch, fake_codex):
    """Subscription mode through the fake codex executable."""
    for name in WORKER_ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("WORKER_PROVIDER", "codex-cli")
    monkeypatch.setenv("CODEX_CLI_PATH", fake_codex.path)
    return fake_codex


def installed(*clis: str):
    """A CLI locator that finds exactly these providers' binaries."""
    return lambda provider, env: f"/usr/bin/{provider}" if provider in clis else None


def anthropic_settings(**kw) -> config.WorkerSettings:
    return config.worker_settings({"WORKER_API_KEY": "sk-ant-test", **kw})


def reply(text: str, *, cache_read=0, cache_write=0, stop="end_turn") -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "content": [{"type": "text", "text": text}],
            "stop_reason": stop,
            "usage": {
                "input_tokens": 100,
                "cache_read_input_tokens": cache_read,
                "cache_creation_input_tokens": cache_write,
                "output_tokens": 10,
            },
        },
    )


def slice_index(request: httpx.Request) -> int:
    user = json.loads(request.content)["messages"][-1]["content"]
    return int(re.match(r'<(?:slice|question) index="(\d+)"', user).group(1))


# --- config: execution mode from the environment -----------------------------------------


def test_worker_settings_dual_mode_detection():
    claude = installed("claude-cli")
    sub = config.worker_settings({}, claude)
    assert (sub.execution, sub.provider, sub.model, sub.concurrency) == ("subscription", "claude-cli", "haiku", 4)
    assert sub.cli_path == "/usr/bin/claude-cli"
    assert config.worker_settings({"WORKER_API_KEY": "  "}, claude).execution == "subscription"
    tuned = config.worker_settings({"WORKER_MODEL": "sonnet", "WORKER_CONCURRENCY": "2"}, claude)
    assert (tuned.execution, tuned.model, tuned.concurrency) == ("subscription", "sonnet", 2)

    ant = config.worker_settings({"WORKER_API_KEY": "sk-ant-x"})
    assert (ant.execution, ant.provider, ant.base_url, ant.model, ant.concurrency) == (
        "api", "anthropic", "https://api.anthropic.com", "claude-opus-5-5", 8
    )
    for bad in ("0", "many", "-2"):
        with pytest.raises(ValueError, match="WORKER_CONCURRENCY"):
            config.worker_settings({"WORKER_CONCURRENCY": bad}, claude)

    router = config.worker_settings({"WORKER_BASE_URL": "http://localhost:4000/v1", "WORKER_MODEL": "m"})
    assert (router.provider, router.api_key, router.model) == ("openai", "sk-local", "m")

    oai = config.worker_settings({"WORKER_API_KEY": "sk-proj-x"})
    assert (oai.provider, oai.base_url, oai.model) == ("openai", "https://api.openai.com/v1", None)

    forced = config.worker_settings({"WORKER_BASE_URL": "http://proxy:8080", "WORKER_PROVIDER": "Anthropic"})
    assert (forced.provider, forced.api_key, forced.model) == ("anthropic", "sk-local", "claude-opus-5-5")
    with pytest.raises(ValueError, match="auto, anthropic, openai, claude-cli, codex-cli; got 'gemini'"):
        config.worker_settings({"WORKER_API_KEY": "k", "WORKER_PROVIDER": "gemini"})


def test_worker_provider_auto_detection_falls_back_from_api_to_claude_to_codex():
    both, codex, none = installed("claude-cli", "codex-cli"), installed("codex-cli"), installed()
    # API mode wins whenever a key or base URL is set, even with both CLIs installed.
    assert config.worker_settings({"WORKER_API_KEY": "sk-ant-x"}, both).provider == "anthropic"
    assert config.worker_settings({"WORKER_BASE_URL": "http://localhost:4000/v1"}, both).provider == "openai"
    # Otherwise claude first, then codex.
    assert config.worker_settings({}, both).provider == "claude-cli"
    cx = config.worker_settings({}, codex)
    assert (cx.execution, cx.provider, cx.model, cx.concurrency, cx.cli_path) == (
        "subscription", "codex-cli", None, 4, "/usr/bin/codex-cli"
    )
    assert config.worker_settings({"WORKER_MODEL": "gpt-5.5", "WORKER_CONCURRENCY": "2"}, codex).model == "gpt-5.5"
    assert config.worker_settings({"WORKER_PROVIDER": " AUTO "}, codex).provider == "codex-cli"
    with pytest.raises(ValueError, match="no worker is available: set WORKER_API_KEY"):
        config.worker_settings({}, none)


def test_worker_provider_can_be_forced():
    both = installed("claude-cli", "codex-cli")
    # A CLI provider wins over API credentials in the environment.
    forced = config.worker_settings({"WORKER_API_KEY": "sk-ant-x", "WORKER_PROVIDER": "codex-cli"}, both)
    assert (forced.execution, forced.provider, forced.api_key) == ("subscription", "codex-cli", None)
    assert config.worker_settings({"WORKER_PROVIDER": "claude-cli"}, both).model == "haiku"
    with pytest.raises(ValueError, match="WORKER_PROVIDER=codex-cli needs the codex CLI, but it was not found on PATH"):
        config.worker_settings({"WORKER_PROVIDER": "codex-cli"}, installed("claude-cli"))
    with pytest.raises(ValueError, match="WORKER_PROVIDER=anthropic needs WORKER_API_KEY or WORKER_BASE_URL"):
        config.worker_settings({"WORKER_PROVIDER": "anthropic"}, both)


def test_a_wrong_cli_path_variable_is_reported_not_skipped(tmp_path, fake_codex):
    # The real locators: a broken CLAUDE_CLI_PATH must not fall through to a working codex.
    env = {"CLAUDE_CLI_PATH": str(tmp_path / "nope"), "CODEX_CLI_PATH": fake_codex.path, "PATH": ""}
    with pytest.raises(ValueError, match="CLAUDE_CLI_PATH is set to .*nope', which is not an executable claude"):
        config.worker_settings(env)
    found = config.worker_settings({"CODEX_CLI_PATH": fake_codex.path, "PATH": "", "HOME": str(tmp_path)})
    assert (found.provider, found.cli_path) == ("codex-cli", fake_codex.path)


# --- routing -----------------------------------------------------------------------------


def test_one_prompt_routes_to_mapreduce_with_a_locked_rubric(big_csv):
    plan = plan_batch(big_csv, ["Find cancelled orders"], {"type": "object"})
    assert plan.mode == "mapreduce" and plan.chunks >= 3
    header = json.loads(plan.wave.prefix)
    assert header["task"] == "Find cancelled orders" and header["output_schema"] == {"type": "object"}
    assert list(header) == sorted(header)  # canonical key order
    assert all(s.startswith(f'<slice index="{k}" of="{plan.chunks}"') for k, s in enumerate(plan.wave.suffixes, 1))
    assert all("id,customer,email" in s for s in plan.wave.suffixes)  # CSV header repeated per slice
    assert not plan.notes


def test_three_prompts_route_to_broadcast_with_the_dataset_as_prefix():
    prompts = ["Who spent most?", "Any duplicates?", "Summarize"]
    plan = plan_batch(FIXTURES / "customers.csv", prompts)
    assert plan.mode == "broadcast" and plan.chunks == 3
    assert "<dataset>\n" in plan.wave.prefix and plan.wave.prefix.endswith("</dataset>")
    assert [s.split("\n")[1] for s in plan.wave.suffixes] == prompts


def test_plans_are_byte_deterministic(big_csv):
    a = plan_batch(big_csv, ["task"], {"b": 1, "a": 2})
    b = plan_batch(big_csv, ["task"], {"a": 2, "b": 1})
    assert a.wave.prefix == b.wave.prefix and a.wave.suffixes == b.wave.suffixes
    assert a.wave.batch_id == b.wave.batch_id


def test_small_shapes_still_run_with_a_note():
    plan = plan_batch(FIXTURES / "customers.csv", ["task"])
    assert plan.mode == "mapreduce" and plan.chunks == 1
    assert "pays off from 3" in plan.notes[-1]
    two = plan_batch(FIXTURES / "customers.csv", ["a", "b"])
    assert two.mode == "broadcast" and "pays off from 3" in two.notes[-1]


def test_broadcast_over_the_size_limit_is_refused(big_csv):
    with pytest.raises(BatchError, match="Merge the prompts into one prompt"):
        plan_batch(big_csv, ["a", "b", "c"], broadcast_max_tokens=1_000)


@pytest.mark.parametrize(
    ("prompts", "schema", "message"),
    [([], None, "non-empty list"), (["ok", "  "], None, "prompt 2 is empty"), (["ok"], "{}", "JSON Schema object")],
)
def test_invalid_arguments(prompts, schema, message):
    with pytest.raises(BatchError, match=message):
        plan_batch(FIXTURES / "customers.csv", prompts, schema)


# --- subscription mode ------------------------------------------------------------------


async def test_subscription_mode_runs_cli_workers_and_returns_the_merged_result(subscription, big_csv, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out = await run_batch(str(big_csv), ["Find cancelled orders"])
    body, footer = out.split("\n\n")
    payload = json.loads(body)
    n = payload["chunks"]
    assert n >= 4 and payload["succeeded"] == n and "failed" not in payload
    assert (payload["execution"], payload["mode"], payload["provider"], payload["model"]) == (
        "subscription", "mapreduce", "claude-cli", "haiku"
    )
    assert payload["result"] == {"seen": list(range(1, n + 1))}  # merged locally, in slice order

    plan = plan_batch(big_csv, ["Find cancelled orders"])
    calls = subscription.calls()
    assert calls[0]["index"] == 1 and sorted(c["index"] for c in calls) == list(range(1, n + 1))
    assert {c["prefix_sha256"] for c in calls} == {plan.wave.prefix_sha256}  # locked rubric, byte for byte
    assert all(c["argv"][c["argv"].index("--model") + 1] == "haiku" for c in calls)

    t = payload["telemetry"]
    assert t["cache_write_tokens"] == 5000 + 600 * (n - 1) and t["cache_read_tokens"] == 4400 * (n - 1)
    assert t["cost_usd"] == pytest.approx(0.001 * n)

    line1, line2 = footer.split("\n")
    assert line1.startswith("telemetry:") and f"{n} chunks × {t['prefix_tokens']:,}-token shared prefix" in line1
    assert f"{t['cache_read_tokens']:,} ({t['cache_hit_rate']:.0%}) of them read from cache" in line1
    assert line2.startswith(f"claude-cli (haiku): 1 warm-up + {n - 1} calls at concurrency 4 in ")
    assert f"{n} of {n} succeeded; list-price estimate $" in line2

    # No wave files: nothing is written under the working directory, and no data comes back.
    assert not (tmp_path / ".kvalve").exists()
    assert "Customer 0" not in out


async def test_subscription_model_and_concurrency_come_from_the_environment(subscription, big_csv, monkeypatch):
    monkeypatch.setenv("WORKER_MODEL", "sonnet")
    monkeypatch.setenv("WORKER_CONCURRENCY", "2")
    out = await run_batch(str(big_csv), ["task"])
    assert json.loads(out.split("\n\n")[0])["model"] == "sonnet"
    assert "claude-cli (sonnet): " in out and "at concurrency 2 in " in out
    assert {c["argv"][c["argv"].index("--model") + 1] for c in subscription.calls()} == {"sonnet"}


async def test_subscription_broadcast_and_no_footer_below_four_chunks(subscription):
    out = await run_batch(str(FIXTURES / "customers.csv"), ["a", "b", "c"])
    payload = json.loads(out)  # nothing after the JSON
    assert payload["mode"] == "broadcast" and payload["chunks"] == 3
    assert payload["results"] == [{"prompt": k, "output": {"seen": [k]}} for k in (1, 2, 3)]


async def test_subscription_failed_workers_are_reported(subscription, big_csv, monkeypatch):
    monkeypatch.setenv("FAKE_CLAUDE_FAIL", "3")
    out = await run_batch(str(big_csv), ["task"])
    payload = json.loads(out.split("\n\n")[0])
    n = payload["chunks"]
    assert payload["failed"] == [{"chunk": 3, "error": "claude exited with code 3: boom: not logged in"}]
    assert payload["succeeded"] == n - 1 and 3 not in payload["result"]["seen"]
    assert f"{n - 1} of {n} succeeded" in out


async def test_subscription_warm_up_failure_aborts_the_batch(subscription, big_csv, monkeypatch):
    monkeypatch.setenv("FAKE_CLAUDE_FAIL", "crash")
    with pytest.raises(BatchError, match="warm-up request failed, fan-out aborted: claude exited with code 3"):
        await run_batch(str(big_csv), ["task"])
    assert len(subscription.calls()) == 1


async def test_subscription_without_a_claude_binary_says_how_to_fix_it(subscription, big_csv, monkeypatch, tmp_path):
    monkeypatch.setenv("CLAUDE_CLI_PATH", str(tmp_path / "missing" / "claude"))
    with pytest.raises(BatchError, match="CLAUDE_CLI_PATH is set to .*, which is not an executable claude binary"):
        await run_batch(str(big_csv), ["task"])


async def test_subscription_accepts_an_injected_runner(subscription, big_csv):
    seen = []

    async def runner(argv, stdin, env, cwd):
        seen.append(stdin.decode().split("\n", 1)[0])
        return 0, json.dumps({"is_error": False, "result": "nope", "stop_reason": "refusal" if len(seen) == 2 else "end_turn"}).encode(), b""

    payload = json.loads((await run_batch(str(big_csv), ["task"], cli_runner=runner)).split("\n\n")[0])
    assert seen[0].startswith('<slice index="1"') and not subscription.calls()
    assert payload["result"] is None and len(payload["unparsed"]) == payload["chunks"] - 1
    assert [f["error"] for f in payload["failed"]] == ["the model declined this request (stop_reason: refusal)"]


async def test_codex_subscription_runs_codex_workers_and_returns_the_merged_result(codex_subscription, big_csv):
    out = await run_batch(str(big_csv), ["Collect the order ids you see."])
    body, footer = out.split("\n\n")
    payload = json.loads(body)
    n = payload["chunks"]
    assert (payload["execution"], payload["provider"], payload["model"]) == ("subscription", "codex-cli", None)
    assert payload["succeeded"] == n >= 4 and payload["result"] == {"seen": list(range(1, n + 1))}
    calls = codex_subscription.calls()
    assert calls[0]["index"] == 1 and len(calls) == n
    assert all("--model" not in c["argv"] for c in calls)  # the CLI's own default model
    line1, line2 = footer.splitlines()
    assert f"{(n - 1) * 4608:,} (" in line1
    assert line2.startswith(f"codex-cli (default model): 1 warm-up + {n - 1} calls at concurrency 4 in ")
    assert "list-price" not in line2  # codex reports no cost


async def test_codex_subscription_failures_are_reported(codex_subscription, big_csv, monkeypatch):
    monkeypatch.setenv("WORKER_MODEL", "gpt-5.5-mini")
    monkeypatch.setenv("FAKE_CODEX_FAIL", "2")
    payload = json.loads((await run_batch(str(big_csv), ["task"])).split("\n\n")[0])
    assert payload["model"] == "gpt-5.5-mini"
    assert payload["failed"] == [{"chunk": 2, "error": "codex exited with code 1: 401 Unauthorized: run codex login"}]
    monkeypatch.setenv("FAKE_CODEX_FAIL", "crash")
    with pytest.raises(BatchError, match="warm-up request failed, fan-out aborted: codex exited with code 1"):
        await run_batch(str(big_csv), ["task"])


async def test_codex_subscription_without_a_codex_binary_says_how_to_fix_it(codex_subscription, big_csv, monkeypatch, tmp_path):
    monkeypatch.setenv("CODEX_CLI_PATH", str(tmp_path / "missing" / "codex"))
    with pytest.raises(BatchError, match="CODEX_CLI_PATH is set to .*, which is not an executable codex binary"):
        await run_batch(str(big_csv), ["task"])


# --- API mode ---------------------------------------------------------------------------


async def test_api_mapreduce_warms_up_fans_out_and_merges(big_csv, caplog):
    caplog.set_level("INFO", logger="kvalve")
    order: list[int] = []
    systems: set[str] = set()

    def handler(request):
        body = json.loads(request.content)
        assert "tools" not in body and len(body["messages"]) == 1  # single turn, zero tools
        systems.add(canonical(body["system"]))
        i = slice_index(request)
        order.append(i)
        payload = {"cancelled": [{"id": 3}] if i < 3 else [{"id": i * 10}], "total_rows": 100}
        first = i == 1
        return reply(json.dumps(payload), cache_write=2_000 if first else 0, cache_read=0 if first else 2_000)

    out = json.loads(
        await run_batch(str(big_csv), ["List cancelled order ids"], settings=anthropic_settings(), transport=httpx.MockTransport(handler))
    )
    n = out["chunks"]
    assert order[0] == 1 and sorted(order) == list(range(1, n + 1))
    assert len(systems) == 1 and '"cache_control":{"type":"ephemeral"}' in systems.pop()
    assert out["execution"] == "api" and out["mode"] == "mapreduce" and out["succeeded"] == n
    # duplicates from slices 1 and 2 collapse; equal scalars collapse
    assert out["result"] == {"cancelled": [{"id": 3}] + [{"id": i * 10} for i in range(3, n + 1)], "total_rows": 100}
    t = out["telemetry"]
    assert t["cache_write_tokens"] == 2_000 and t["cache_read_tokens"] == 2_000 * (n - 1)
    assert t["input_tokens"] == 100 * n and t["cache_hit_rate"] > 0
    assert "Customer 0" not in caplog.text and "cancelled" not in caplog.text  # no payloads in logs


async def test_api_broadcast_keeps_answers_per_prompt():
    def handler(request):
        i = slice_index(request)
        return reply('{"answer": %d}' % i if i != 2 else "plain text answer")

    out = json.loads(
        await run_batch(
            str(FIXTURES / "customers.csv"), ["q1", "q2", "q3"], settings=anthropic_settings(), transport=httpx.MockTransport(handler)
        )
    )
    assert out["mode"] == "broadcast"
    assert out["results"] == [
        {"prompt": 1, "output": {"answer": 1}},
        {"prompt": 2, "output": "plain text answer"},
        {"prompt": 3, "output": {"answer": 3}},
    ]


async def test_api_router_mode_uses_bearer_sk_local_and_prompt_cache_key(big_csv):
    seen = []

    def handler(request):
        seen.append((str(request.url), request.headers["authorization"], json.loads(request.content)["prompt_cache_key"]))
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"n": 1}'}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 50, "completion_tokens": 3}},
        )

    settings = config.worker_settings({"WORKER_BASE_URL": "http://localhost:4000/v1", "WORKER_MODEL": "qwen"})
    out = json.loads(await run_batch(str(big_csv), ["count"], settings=settings, transport=httpx.MockTransport(handler)))
    assert out["provider"] == "openai" and out["model"] == "qwen" and out["result"] == {"n": 1}
    assert {s[0] for s in seen} == {"http://localhost:4000/v1/chat/completions"}
    assert {s[1] for s in seen} == {"Bearer sk-local"}
    assert len({s[2] for s in seen}) == 1


async def test_api_openai_compatible_requires_a_model(big_csv):
    settings = config.worker_settings({"WORKER_BASE_URL": "http://localhost:4000/v1"})
    with pytest.raises(BatchError, match="WORKER_MODEL must be set"):
        await run_batch(str(big_csv), ["count"], settings=settings)


async def test_api_failures_refusals_and_unparsed_replies_are_reported(big_csv, monkeypatch):
    monkeypatch.setattr(config, "WORKER_MAX_RETRIES", 0)

    def handler(request):
        i = slice_index(request)
        if i == 2:
            return httpx.Response(400, json={"error": {"message": "prompt too long"}})
        if i == 3:
            return reply("", stop="refusal")
        if i == 4:
            return reply("not json at all")
        return reply('```json\n{"ok": [%d]}\n```' % i)

    out = json.loads(await run_batch(str(big_csv), ["t"], settings=anthropic_settings(), transport=httpx.MockTransport(handler)))
    assert out["failed"] == [
        {"chunk": 2, "error": "HTTP 400: prompt too long"},
        {"chunk": 3, "error": "the model declined this request (stop_reason: refusal)"},
    ]
    assert out["unparsed"] == [{"chunk": 4, "text": "not json at all"}]
    assert out["result"] == {"ok": [1] + list(range(5, out["chunks"] + 1))}


async def test_api_warm_up_failure_aborts_the_batch(big_csv):
    calls = []

    def handler(request):
        calls.append(slice_index(request))
        return httpx.Response(401, json={"error": {"message": "invalid x-api-key"}})

    with pytest.raises(BatchError, match="warm-up request failed, fan-out aborted: HTTP 401"):
        await run_batch(str(big_csv), ["t"], settings=anthropic_settings(), transport=httpx.MockTransport(handler))
    assert calls == [1]


# --- output_path ------------------------------------------------------------------------


def mode_of(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


async def test_output_path_writes_the_payload_0600_and_returns_a_confirmation(subscription, big_csv, tmp_path):
    target = tmp_path / "out" / "nested" / "result.json"  # parents don't exist yet
    out = await run_batch(str(big_csv), ["Find cancelled orders"], output_path=str(target))

    body, footer = out.split("\n\n")
    confirmation = json.loads(body)
    payload = json.loads(target.read_text(encoding="utf-8"))
    n = payload["chunks"]
    assert mode_of(target) == 0o600 or not POSIX_MODES
    assert payload["mode"] == "mapreduce" and payload["result"] == {"seen": list(range(1, n + 1))}
    assert "telemetry" in payload  # the file holds the whole payload, as returned without output_path
    assert confirmation == {
        "output_path": str(target),
        "record_count": n,
        "records_at": "$.result.seen",
        "sample": [1, 2],
    }

    line1, line2 = footer.split("\n")
    assert line1.startswith("telemetry:") and line2.startswith(f"claude-cli (haiku): 1 warm-up + {n - 1} calls")
    assert f"{n} of {n} succeeded" in line2
    assert "Customer 0" not in out
    assert [p.name for p in target.parent.iterdir()] == ["result.json"]  # no temp file left behind


async def test_output_path_footer_comes_in_api_mode_and_below_four_chunks(tmp_path):
    def handler(request):
        i = slice_index(request)
        return reply(json.dumps([{"prompt": i, "row": "x" * 500, "tags": list(range(10))}]))

    target = tmp_path / "answers.json"
    out = await run_batch(
        str(FIXTURES / "customers.csv"),
        ["q1", "q2", "q3"],
        output_path=str(target),
        settings=anthropic_settings(),
        transport=httpx.MockTransport(handler),
    )
    body, footer = out.split("\n\n")
    confirmation = json.loads(body)
    assert confirmation["record_count"] == 3 and confirmation["records_at"] == "$.results"
    first = confirmation["sample"][0]["output"][0]
    assert len(confirmation["sample"]) == 2 and first["prompt"] == 1
    assert len(first["row"]) == 200 and first["row"].endswith("…")  # clipped, shape kept
    assert first["tags"] == [0, 1, 2, "…+7 more"]
    assert json.loads(target.read_text(encoding="utf-8"))["results"][0]["output"][0]["row"] == "x" * 500  # file is not clipped
    assert len(footer.split("\n")) == 2 and footer.split("\n")[1].startswith("anthropic (claude-opus-5-5): ")


async def test_output_path_replaces_an_existing_file_as_0600(subscription, tmp_path):
    target = tmp_path / "result.json"
    target.write_text("stale", encoding="utf-8", newline="\n")
    target.chmod(0o644)
    old_umask = os.umask(0o000)  # a permissive umask must not widen the mode
    try:
        await run_batch(str(FIXTURES / "customers.csv"), ["task"], output_path=str(target))
    finally:
        os.umask(old_umask)
    assert mode_of(target) == 0o600 or not POSIX_MODES
    assert json.loads(target.read_text(encoding="utf-8"))["result"] == {"seen": [1]}


async def test_output_path_reports_failures_by_count(subscription, big_csv, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_CLAUDE_FAIL", "3")
    target = tmp_path / "r.json"
    confirmation = json.loads((await run_batch(str(big_csv), ["task"], output_path=str(target))).split("\n\n")[0])
    assert confirmation["failed"] == 1 and "unparsed" not in confirmation
    assert json.loads(target.read_text(encoding="utf-8"))["failed"][0]["chunk"] == 3


async def test_output_path_expands_the_home_directory(subscription, tmp_path, monkeypatch):
    set_home(monkeypatch, tmp_path)
    out = await run_batch(str(FIXTURES / "customers.csv"), ["task"], output_path="~/runs/r.json")
    assert json.loads(out.split("\n\n")[0])["output_path"] == str(tmp_path / "runs" / "r.json")
    assert (tmp_path / "runs" / "r.json").is_file()


@pytest.mark.parametrize(
    ("make_target", "message"),
    [
        (lambda tmp, data: str(tmp), "output_path is a directory"),
        (lambda tmp, data: str(data), "output_path is the dataset itself"),
        (lambda tmp, data: "  ", "non-empty file path"),
        (lambda tmp, data: str(tmp / "a-file" / "r.json"), "cannot create the directory for output_path"),
    ],
)
async def test_bad_output_paths_are_refused_before_any_worker_runs(subscription, big_csv, tmp_path, make_target, message):
    (tmp_path / "a-file").write_text("not a directory", encoding="utf-8", newline="\n")
    before = big_csv.read_bytes()
    with pytest.raises(BatchError, match=message):
        await run_batch(str(big_csv), ["task"], output_path=make_target(tmp_path, big_csv))
    assert subscription.calls() == [] and big_csv.read_bytes() == before


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        ({"mode": "mapreduce", "result": [{"id": 1}, {"id": 2}, {"id": 3}]}, ("$.result", 3)),
        ({"mode": "mapreduce", "result": {"a": [1], "b": [1, 2], "n": 5}}, ("$.result.b", 2)),
        ({"mode": "mapreduce", "result": {"x": [1, 2], "y": [3, 4]}}, ("$.result.x", 2)),  # tie: key order
        ({"mode": "mapreduce", "result": {"odd key": [1]}}, ('$.result["odd key"]', 1)),
        ({"mode": "mapreduce", "result": {"total": 7}}, ("$.result", 1)),
        ({"mode": "mapreduce", "result": None}, ("$.result", 0)),
        ({"mode": "broadcast", "results": [{"prompt": 1, "output": "a"}]}, ("$.results", 1)),
    ],
)
def test_merged_records(payload, expected):
    at, records = merged_records(payload)
    assert (at, len(records)) == expected


def test_output_confirmation_bounds_wide_records(tmp_path):
    wide = {f"k{i}": i for i in range(30)}
    confirmation = output_confirmation(tmp_path / "r.json", {"mode": "mapreduce", "result": [wide] * 5, "unparsed": [{}]})
    first = confirmation["sample"][0]
    assert len(first) == 21 and first["…"] == "+10 more keys"
    assert confirmation["record_count"] == 5 and confirmation["unparsed"] == 1


# --- merging ----------------------------------------------------------------------------


def test_merge_json():
    assert merge_json([{"a": [1, 2], "n": 5}, {"a": [2, 3], "n": 5, "b": "x"}]) == {"a": [1, 2, 3], "n": 5, "b": "x"}
    assert merge_json([{"n": 1}, {"n": 2}, {"n": 1}]) == {"n": [1, 2]}
    assert merge_json([[{"id": 1}], [{"id": 1}, {"id": 2}]]) == [{"id": 1}, {"id": 2}]
    assert merge_json([{"k": {"x": [1]}}, {"k": {"x": [1], "y": 2}}]) == {"k": {"x": [1], "y": 2}}
    assert merge_json([]) is None


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('{"a": 1}', (True, {"a": 1})),
        ('```json\n[1, 2]\n```', (True, [1, 2])),
        ('Here you go: {"a": 1} done', (True, {"a": 1})),
        ("no json", (False, None)),
    ],
)
def test_parse_json_reply(text, expected):
    assert parse_json_reply(text) == expected


def canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))
