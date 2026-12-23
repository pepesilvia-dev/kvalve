"""batch_compile routing, both execution modes, merging, and telemetry, with a mocked HTTP layer."""

import json
import re
import stat
from pathlib import Path

import httpx
import pytest

from ai_compiler import config
from ai_compiler.batch import (
    BatchError,
    chunk_text,
    merge_json,
    parse_json_reply,
    plan_batch,
    run_batch,
)
from conftest import FIXTURES, make_orders, write_csv

SUBSCRIPTION_ENV = ("WORKER_API_KEY", "WORKER_BASE_URL", "WORKER_MODEL", "WORKER_PROVIDER", "WAVE_DIR")


@pytest.fixture
def big_csv(tmp_path: Path) -> Path:
    return write_csv(tmp_path / "orders.csv", make_orders(600))


@pytest.fixture
def subscription(monkeypatch, tmp_path):
    for name in SUBSCRIPTION_ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("WAVE_DIR", str(tmp_path / "waves"))
    return tmp_path / "waves"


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
    sub = config.worker_settings({})
    assert sub.execution == "subscription" and sub.wave_dir == ".ai_compiler/waves"
    assert config.worker_settings({"WORKER_API_KEY": "  "}).execution == "subscription"

    ant = config.worker_settings({"WORKER_API_KEY": "sk-ant-x"})
    assert (ant.execution, ant.provider, ant.base_url, ant.model) == (
        "api", "anthropic", "https://api.anthropic.com", "claude-opus-5-5"
    )

    router = config.worker_settings({"WORKER_BASE_URL": "http://localhost:4000/v1", "WORKER_MODEL": "m"})
    assert (router.provider, router.api_key, router.model) == ("openai", "sk-local", "m")

    oai = config.worker_settings({"WORKER_API_KEY": "sk-proj-x"})
    assert (oai.provider, oai.base_url, oai.model) == ("openai", "https://api.openai.com/v1", None)

    forced = config.worker_settings({"WORKER_BASE_URL": "http://proxy:8080", "WORKER_PROVIDER": "Anthropic"})
    assert (forced.provider, forced.api_key, forced.model) == ("anthropic", "sk-local", "claude-opus-5-5")
    with pytest.raises(ValueError):
        config.worker_settings({"WORKER_API_KEY": "k", "WORKER_PROVIDER": "gemini"})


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


async def test_subscription_mode_writes_the_wave_and_returns_chunk_1(subscription, big_csv):
    out = await run_batch(str(big_csv), ["Find cancelled orders"])
    header = json.loads(out.split("\n\n", 1)[0])
    n = header["chunks"]
    assert header["execution"] == "subscription" and header["mode"] == "mapreduce" and n >= 4

    batch_dir = subscription / header["batch_id"]
    chunk_paths = [batch_dir / f"chunk_{k}.txt" for k in range(1, n + 1)]
    assert header["manifest"] == [str(p) for p in chunk_paths[1:]]  # exact paths of chunks 2..N
    assert all(p.exists() for p in chunk_paths)
    assert not list(batch_dir.glob(".*.tmp"))

    plan = plan_batch(big_csv, ["Find cancelled orders"])
    assert plan.wave.batch_id == header["batch_id"]
    for k, p in enumerate(chunk_paths, 1):
        text = p.read_text(encoding="utf-8")
        assert text == chunk_text(plan.wave, k)
        assert text.startswith(plan.wave.prefix + "\n\n")  # locked canonical rubric, byte for byte
        assert stat.S_IMODE(p.stat().st_mode) == 0o600
    assert stat.S_IMODE(batch_dir.stat().st_mode) == 0o700

    chunk_1 = chunk_paths[0].read_text(encoding="utf-8")
    assert f"=== chunk_1 ({chunk_paths[0]}) ===\n{chunk_1}=== end chunk_1 ===" in out
    for p in chunk_paths[1:]:
        assert p.read_text(encoding="utf-8").split("</slice>")[0][-200:] not in out  # other data stays out

    manifest = json.loads((batch_dir / "manifest.json").read_text())
    assert manifest["prefix_sha256"] == plan.wave.prefix_sha256
    assert [c["path"] for c in manifest["chunks"]] == [str(p) for p in chunk_paths]

    footer = out.split("=== end chunk_1 ===", 1)[1].strip().split("\n")
    assert len(footer) == 2
    assert footer[0].startswith("telemetry:") and f"{n} chunks" in footer[0]
    assert footer[1].startswith("API mode est.") and f"instead of {n}" in footer[1]


async def test_subscription_rerun_is_idempotent(subscription, big_csv):
    first = await run_batch(str(big_csv), ["task"])
    second = await run_batch(str(big_csv), ["task"])
    assert first == second
    assert len(list(subscription.iterdir())) == 1


async def test_no_footer_below_four_chunks(subscription):
    out = await run_batch(str(FIXTURES / "customers.csv"), ["a", "b", "c"])
    assert json.loads(out.split("\n\n", 1)[0])["chunks"] == 3
    assert out.endswith("=== end chunk_1 ===")


def test_footer_reports_a_cache_discount_for_a_large_prefix(subscription, monkeypatch):
    from ai_compiler.batch import telemetry_footer

    plan = plan_batch(FIXTURES / "customers.csv", ["a", "b", "c", "d"])
    line1, line2 = telemetry_footer(plan, 10_000, [10, 10, 10, 10]).split("\n")
    assert "4 chunks × 10,000-token shared prefix = 40,040 input tokens, 30,000 (75%)" in line1
    # 1.25 * 10000 + 0.1 * 30000 + 40 = 15540 of 40040 -> 61% saved
    assert line2.endswith("cut input cost ~61%.")
    assert "under the" in telemetry_footer(plan, 100, [10] * 4).split("\n")[1]


async def test_subscription_broadcast_limit_is_tighter(subscription, big_csv, monkeypatch):
    monkeypatch.setattr(config, "SUBSCRIPTION_BROADCAST_MAX_TOKENS", 2_000)
    with pytest.raises(BatchError, match="2,000-token limit"):
        await run_batch(str(big_csv), ["a", "b", "c"])


# --- API mode ---------------------------------------------------------------------------


async def test_api_mapreduce_warms_up_fans_out_and_merges(big_csv, caplog):
    caplog.set_level("INFO", logger="ai_compiler")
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
