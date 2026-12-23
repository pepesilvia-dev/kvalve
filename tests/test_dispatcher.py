"""Prefix hashing, provider adapters, retries, and the warm-up barrier, against a mocked HTTP layer
and a fake ``claude`` executable."""

import asyncio
import json
import os
import sys

import httpx
import pytest

from kvalve.dispatcher import (
    ClaudeCli,
    CodexCli,
    Endpoint,
    RetryPolicy,
    WarmupError,
    Wave,
    call_worker,
    canonical_json,
    find_claude_cli,
    find_codex_cli,
    parse_codex_events,
    run_wave,
    sha256_hex,
)
from conftest import POSIX_MODES

ANTHROPIC = Endpoint("anthropic", "https://api.anthropic.com", "claude-opus-5-5", "sk-ant-test")
OPENAI = Endpoint("openai", "http://localhost:4000/v1", "local-model", "sk-local")
NO_WAIT = RetryPolicy(max_retries=3, base_seconds=0, max_seconds=0)


def anthropic_reply(text: str, *, cache_read=0, cache_write=0, stop="end_turn") -> dict:
    return {
        "type": "message",
        "content": [{"type": "thinking", "thinking": ""}, {"type": "text", "text": text}],
        "stop_reason": stop,
        "usage": {
            "input_tokens": 10,
            "cache_read_input_tokens": cache_read,
            "cache_creation_input_tokens": cache_write,
            "output_tokens": 5,
        },
    }


def suffix_index(request: httpx.Request) -> int:
    body = json.loads(request.content)
    text = body["messages"][-1]["content"]
    return int(text.removeprefix("item "))


def wave_of(n: int, prefix: str = "PREFIX") -> Wave:
    return Wave(prefix, tuple(f"item {i}" for i in range(1, n + 1)))


async def no_sleep(_: float) -> None:
    return None


# --- prefix hashing --------------------------------------------------------------------


def test_canonical_json_is_key_order_independent():
    a = canonical_json({"b": 1, "a": {"y": [1, 2], "x": "é"}})
    b = canonical_json({"a": {"x": "é", "y": [1, 2]}, "b": 1})
    assert a == b == '{"a":{"x":"é","y":[1,2]},"b":1}'
    assert sha256_hex(a) == sha256_hex(b)


def test_batch_id_is_a_content_address():
    assert wave_of(3).batch_id == wave_of(3).batch_id
    assert wave_of(3).batch_id != wave_of(4).batch_id
    assert wave_of(3).batch_id != wave_of(3, prefix="OTHER").batch_id
    with pytest.raises(ValueError):
        Wave("p", ())


# --- provider adapters -----------------------------------------------------------------


def test_anthropic_request_marks_the_prefix_for_caching_and_has_no_tools():
    wave = wave_of(2)
    body = ANTHROPIC.body(wave, 2)
    assert body["system"] == [{"type": "text", "text": "PREFIX", "cache_control": {"type": "ephemeral"}}]
    assert body["messages"] == [{"role": "user", "content": "item 2"}]
    assert "tools" not in body and "tool_choice" not in body
    assert body["max_tokens"] == 16_000
    assert ANTHROPIC.url == "https://api.anthropic.com/v1/messages"
    assert ANTHROPIC.headers()["x-api-key"] == "sk-ant-test"


def test_anthropic_fallbacks_only_on_first_party_supported_models():
    assert ANTHROPIC.body(wave_of(1), 1)["fallbacks"] == "default"
    assert ANTHROPIC.headers()["anthropic-beta"] == "server-side-fallback-2026-07-01"
    proxy = Endpoint("anthropic", "http://localhost:8080/v1", "claude-opus-5-5", "k")
    assert proxy.url == "http://localhost:8080/v1/messages"
    assert "fallbacks" not in proxy.body(wave_of(1), 1) and "anthropic-beta" not in proxy.headers()
    old = Endpoint("anthropic", "https://api.anthropic.com", "claude-haiku-4-5", "k")
    assert "fallbacks" not in old.body(wave_of(1), 1)


def test_openai_request_carries_a_prompt_cache_key_from_the_prefix_hash():
    wave = wave_of(3)
    bodies = [OPENAI.body(wave, i) for i in (1, 2, 3)]
    assert {b["prompt_cache_key"] for b in bodies} == {f"aic-{wave.prefix_sha256[:32]}"}
    assert bodies[0]["messages"][0] == {"role": "system", "content": "PREFIX"}
    assert all("tools" not in b for b in bodies)
    assert OPENAI.url == "http://localhost:4000/v1/chat/completions"
    assert OPENAI.headers()["authorization"] == "Bearer sk-local"


async def test_openai_usage_is_split_into_cached_and_uncached():
    def handler(request):
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1500, "completion_tokens": 7, "prompt_tokens_details": {"cached_tokens": 1024}},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        r = await call_worker(client, OPENAI, wave_of(1), 1, NO_WAIT, no_sleep)
    assert (r.input_tokens, r.cache_read_tokens, r.output_tokens, r.stop_reason) == (476, 1024, 7, "stop")


# --- retries ---------------------------------------------------------------------------


async def test_retries_429_and_5xx_with_backoff_then_succeeds():
    statuses = iter([429, 529, 200])
    delays = []

    async def sleep(d):
        delays.append(d)

    def handler(request):
        status = next(statuses)
        if status == 200:
            return httpx.Response(200, json=anthropic_reply("ok"))
        return httpx.Response(status, headers={"retry-after": "2"} if status == 429 else {}, json={"error": {"message": "busy"}})

    policy = RetryPolicy(max_retries=4, base_seconds=1.0, max_seconds=30.0)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        r = await call_worker(client, ANTHROPIC, wave_of(1), 1, policy, sleep)
    assert r.text == "ok" and r.attempts == 3
    assert delays[0] == 2.0  # Retry-After honoured
    assert 1.0 <= delays[1] <= 2.0  # base * 2**1, with jitter in [50%, 100%]


async def test_transport_errors_are_retried():
    calls = 0

    def handler(request):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise httpx.ConnectError("refused", request=request)
        return httpx.Response(200, json=anthropic_reply("ok"))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        r = await call_worker(client, ANTHROPIC, wave_of(1), 1, NO_WAIT, no_sleep)
    assert r.attempts == 2


def test_backoff_is_exponential_and_capped():
    policy = RetryPolicy(max_retries=10, base_seconds=1.0, max_seconds=8.0)
    for attempt, ceiling in [(0, 1), (1, 2), (2, 4), (3, 8), (6, 8)]:
        assert ceiling / 2 <= policy.delay(attempt) <= ceiling
    assert policy.delay(0, retry_after=100) == 8.0


# --- the wave --------------------------------------------------------------------------


async def test_warm_up_barrier_then_bounded_concurrent_fan_out():
    events: list[tuple[str, int]] = []
    in_flight = peak = 0

    async def handler(request):
        nonlocal in_flight, peak
        i = suffix_index(request)
        events.append(("start", i))
        in_flight += 1
        peak = max(peak, in_flight)
        await asyncio.sleep(0.03 if i == 1 else 0.01)
        in_flight -= 1
        events.append(("end", i))
        return httpx.Response(200, json=anthropic_reply(f'{{"i":{i}}}', cache_write=900 if i == 1 else 0, cache_read=0 if i == 1 else 900))

    result = await run_wave(
        ANTHROPIC, wave_of(9), concurrency=3, retry=NO_WAIT, timeout=5, transport=httpx.MockTransport(handler)
    )
    # Request 1 starts and finishes before anything else starts.
    assert events[:2] == [("start", 1), ("end", 1)]
    assert peak == 3
    assert [r.index for r in result.results] == list(range(1, 10))
    assert result.cache_write_tokens == 900 and result.cache_read_tokens == 8 * 900
    assert result.cache_hit_rate == round(7200 / (90 + 900 + 7200), 4)


async def test_every_request_shares_the_byte_identical_prefix():
    prefixes = set()

    def handler(request):
        prefixes.add(json.loads(request.content)["system"][0]["text"])
        return httpx.Response(200, json=anthropic_reply("{}"))

    await run_wave(ANTHROPIC, wave_of(5, prefix="P" * 50), concurrency=2, retry=NO_WAIT, timeout=5, transport=httpx.MockTransport(handler))
    assert prefixes == {"P" * 50}


async def test_failed_warm_up_aborts_before_the_fan_out():
    seen = []

    def handler(request):
        seen.append(suffix_index(request))
        return httpx.Response(401, json={"error": {"message": "invalid x-api-key"}})

    with pytest.raises(WarmupError, match="HTTP 401: invalid x-api-key"):
        await run_wave(ANTHROPIC, wave_of(5), concurrency=4, retry=NO_WAIT, timeout=5, transport=httpx.MockTransport(handler))
    assert seen == [1]  # 401 is not retried, and nothing else was sent


async def test_fan_out_failures_are_reported_per_request():
    def handler(request):
        i = suffix_index(request)
        if i == 3:
            return httpx.Response(400, json={"error": {"message": "bad request"}})
        if i == 4:
            return httpx.Response(503)
        return httpx.Response(200, json=anthropic_reply("{}"))

    result = await run_wave(
        ANTHROPIC, wave_of(5), concurrency=4, retry=NO_WAIT, timeout=5, transport=httpx.MockTransport(handler), sleep=no_sleep
    )
    assert [r.index for r in result.results] == [1, 2, 5]
    assert result.errors[3] == "HTTP 400: bad request"
    assert result.errors[4].startswith("HTTP 503")


async def test_logs_never_contain_prompt_or_reply_text(caplog):
    caplog.set_level("DEBUG", logger="kvalve")

    def handler(request):
        return httpx.Response(200, json=anthropic_reply("SECRET-REPLY"))

    wave = Wave("SECRET-PREFIX", ("SECRET-SUFFIX-1", "SECRET-SUFFIX-2"))
    await run_wave(ANTHROPIC, wave, concurrency=2, retry=NO_WAIT, timeout=5, transport=httpx.MockTransport(handler))
    assert "SECRET" not in caplog.text
    assert wave.prefix_sha256[:12] in caplog.text


# --- claude-cli adapter ----------------------------------------------------------------


def executable(path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\n", encoding="utf-8", newline="\n")
    path.chmod(0o755)
    return str(path)


# On Windows shutil.which only matches a PATHEXT suffix, and returns it as PATHEXT spells it
# (claude.CMD), so a fake found through PATH needs one, and paths compare case-insensitively.
PATH_EXT = ".cmd" if sys.platform == "win32" else ""


def same_path(found: str | None, expected: str) -> bool:
    return found is not None and os.path.normcase(found) == os.path.normcase(expected)


def test_find_claude_cli_prefers_env_then_path_then_newest_vscode_extension(tmp_path):
    home = tmp_path / "home"
    ext = home / ".vscode-server" / "extensions"
    old = executable(ext / "anthropic.claude-code-2.1.340-linux-x64" / "resources" / "native-binary" / "claude")
    new = executable(ext / "anthropic.claude-code-2.1.1000-linux-x64" / "resources" / "native-binary" / "claude")
    on_path = executable(tmp_path / "bin" / f"claude{PATH_EXT}")
    explicit = executable(tmp_path / "custom" / "claude-dev")
    base = {"HOME": str(home), "PATH": ""}

    assert find_claude_cli(base) == new  # 2.1.1000 > 2.1.340: compared as versions, not as text
    assert old != new
    assert same_path(find_claude_cli(base | {"PATH": str(tmp_path / "bin")}), on_path)
    assert find_claude_cli(base | {"PATH": str(tmp_path / "bin"), "CLAUDE_CLI_PATH": explicit}) == explicit
    # A wrong CLAUDE_CLI_PATH is not silently replaced by another binary.
    assert find_claude_cli(base | {"PATH": str(tmp_path / "bin"), "CLAUDE_CLI_PATH": str(tmp_path / "nope")}) is None
    assert find_claude_cli({"HOME": str(tmp_path / "empty"), "PATH": ""}) is None


def test_cli_argv_isolates_the_worker(tmp_path):
    prefix_file = str(tmp_path / "prefix.txt")
    cli = ClaudeCli("/opt/claude", model="sonnet")
    argv = cli.argv(prefix_file)
    assert argv[:2] == ["/opt/claude", "-p"]
    assert argv[2:4] == ["--system-prompt-file", prefix_file]
    joined = " ".join(a or '""' for a in argv[4:])
    assert joined == (
        '--tools "" --strict-mcp-config --no-session-persistence '
        '--setting-sources "" --disable-slash-commands --permission-mode dontAsk --model sonnet --output-format json'
    )
    env = cli.env({"PATH": "/bin"})
    assert env == {"PATH": "/bin", "KVALVE_DISABLED": "1"}


async def test_cli_wave_runs_real_processes_behind_the_barrier_and_cleans_up(fake_claude):
    wave = wave_of(6, prefix="RUBRIC é\n" * 40)
    result = await run_wave(ClaudeCli(fake_claude.path), wave, concurrency=3, timeout=30)

    calls = fake_claude.calls()
    assert calls[0]["index"] == 1 and sorted(c["index"] for c in calls) == [1, 2, 3, 4, 5, 6]
    assert {c["prefix_sha256"] for c in calls} == {wave.prefix_sha256}  # byte-identical system prompt
    if POSIX_MODES:
        assert {c["prefix_mode"] for c in calls} == {0o600}
    assert {c["disabled"] for c in calls} == {"1"}
    (prefix_file,) = {c["prefix_file"] for c in calls}  # written once for the whole wave
    workdir = os.path.dirname(prefix_file)
    assert {os.path.realpath(c["cwd"]) for c in calls} == {os.path.realpath(workdir)}
    assert not os.path.exists(workdir)  # removed after the wave

    assert [r.index for r in result.results] == [1, 2, 3, 4, 5, 6] and not result.errors
    assert [json.loads(r.text) for r in result.results] == [{"seen": [i]} for i in range(1, 7)]
    assert (result.cache_write_tokens, result.cache_read_tokens) == (5000 + 5 * 600, 5 * 4400)
    assert (result.input_tokens, result.output_tokens) == (12, 24)
    assert result.cost_usd == pytest.approx(0.006)


async def test_cli_barrier_and_concurrency_limit_with_an_injected_runner():
    events: list[tuple[str, int]] = []
    in_flight = peak = 0

    async def runner(argv, stdin, env, cwd):
        nonlocal in_flight, peak
        i = int(stdin.decode().removeprefix("item "))
        with open(argv[argv.index("--system-prompt-file") + 1], encoding="utf-8") as f:
            assert f.read() == "PREFIX"
        events.append(("start", i))
        in_flight += 1
        peak = max(peak, in_flight)
        await asyncio.sleep(0.03 if i == 1 else 0.01)
        in_flight -= 1
        events.append(("end", i))
        return 0, json.dumps({"is_error": False, "result": "{}", "usage": {"input_tokens": 1}}).encode(), b""

    result = await run_wave(ClaudeCli("claude"), wave_of(9), concurrency=4, timeout=5, runner=runner)
    assert events[:2] == [("start", 1), ("end", 1)]
    assert peak == 4 and len(result.results) == 9 and result.cost_usd is None


async def test_cli_warm_up_failure_aborts_and_still_cleans_up(fake_claude, monkeypatch):
    monkeypatch.setenv("FAKE_CLAUDE_FAIL", "crash")
    with pytest.raises(WarmupError, match="claude exited with code 3: boom: not logged in"):
        await run_wave(ClaudeCli(fake_claude.path), wave_of(4), concurrency=2, timeout=30)
    (call,) = fake_claude.calls()  # nothing was fanned out
    assert not os.path.exists(os.path.dirname(call["prefix_file"]))


async def test_cli_errors_timeouts_and_missing_binaries_are_reported_per_request():
    async def runner(argv, stdin, env, cwd):
        i = int(stdin.decode().removeprefix("item "))
        if i == 2:
            return 0, json.dumps({"is_error": True, "result": "Credit balance is too low", "api_error_status": 402}).encode(), b""
        if i == 3:
            await asyncio.sleep(5)
        if i == 4:
            raise FileNotFoundError("claude")
        if i == 5:
            return 0, b"not json", b""
        return 0, json.dumps({"is_error": False, "result": "ok"}).encode(), b""

    result = await run_wave(ClaudeCli("claude"), wave_of(6), concurrency=5, timeout=0.2, runner=runner)
    assert [r.index for r in result.results] == [1, 6]
    assert result.errors == {
        2: "Credit balance is too low",
        3: "claude timed out after 0.2s",
        4: "could not start claude: FileNotFoundError",
        5: "claude exited with code 0: no JSON result on stdout",
    }


async def test_cli_logs_never_contain_prompt_or_reply_text(caplog, fake_claude):
    caplog.set_level("DEBUG", logger="kvalve")
    wave = Wave("SECRET-PREFIX", ("item 1 SECRET-A", "item 2 SECRET-B"))
    await run_wave(ClaudeCli(fake_claude.path), wave, concurrency=2, timeout=30)
    assert "SECRET" not in caplog.text
    assert "provider=claude-cli" in caplog.text and wave.prefix_sha256[:12] in caplog.text


# --- codex-cli adapter ------------------------------------------------------------------


def test_find_codex_cli_prefers_env_then_path(tmp_path):
    (tmp_path / "bin").mkdir()
    on_path = tmp_path / "bin" / f"codex{PATH_EXT}"
    explicit = tmp_path / "my-codex"
    for path in (on_path, explicit):
        path.write_text("#!/bin/sh\n", encoding="utf-8", newline="\n")
        path.chmod(0o755)
    assert same_path(find_codex_cli({"PATH": str(tmp_path / "bin")}), str(on_path))
    assert find_codex_cli({"PATH": str(tmp_path / "bin"), "CODEX_CLI_PATH": str(explicit)}) == str(explicit)
    # A wrong CODEX_CLI_PATH is not silently replaced by the codex on PATH.
    assert find_codex_cli({"PATH": str(tmp_path / "bin"), "CODEX_CLI_PATH": str(tmp_path / "nope")}) is None
    assert find_codex_cli({"PATH": str(tmp_path / "empty")}) is None


def test_codex_argv_isolates_the_worker():
    assert CodexCli("/opt/codex").argv() == [
        "/opt/codex", "exec", "--json", "--ephemeral", "--skip-git-repo-check", "--ignore-user-config",
        "--sandbox", "read-only",
        "-c", "features.shell_tool=false", "-c", "features.view_image=false", "-c", 'web_search="disabled"',
        "-",
    ]  # fmt: skip
    argv = CodexCli("/opt/codex", model="gpt-5.5-mini").argv()
    assert argv[-3:] == ["--model", "gpt-5.5-mini", "-"]
    assert CodexCli("/opt/codex").env({"PATH": "/bin"}) == {"PATH": "/bin", "KVALVE_DISABLED": "1"}
    wave = wave_of(2, prefix="RUBRIC")
    assert CodexCli.prompt(wave, 2) == "RUBRIC\n\nitem 2"  # prefix first, so every request shares it


def test_parse_codex_events():
    ok = b"\n".join(
        json.dumps(e).encode()
        for e in [
            {"type": "thread.started", "thread_id": "t"},
            {"type": "item.completed", "item": {"type": "error", "message": "warning", "severity": "warning"}},
            {"type": "item.completed", "item": {"type": "agent_message", "text": "draft"}},
            {"type": "item.completed", "item": {"type": "agent_message", "text": "final"}},
            {"type": "turn.completed", "usage": {"input_tokens": 9, "cached_input_tokens": 4, "output_tokens": 2}},
        ]
    )
    assert parse_codex_events(b"banner line\n" + ok) == (
        "final", {"input_tokens": 9, "cached_input_tokens": 4, "output_tokens": 2}, None
    )
    failed = b'{"type":"error","message":"Reconnecting"}\n{"type":"turn.failed","error":{"message":"quota"}}\n'
    assert parse_codex_events(failed) == (None, None, "quota")
    assert parse_codex_events(b"") == (None, None, None)


async def test_codex_wave_runs_real_processes_behind_the_barrier_and_cleans_up(fake_codex):
    wave = wave_of(6, prefix="RUBRIC é\n" * 40)
    result = await run_wave(CodexCli(fake_codex.path), wave, concurrency=3, timeout=30)

    calls = fake_codex.calls()
    assert calls[0]["index"] == 1 and sorted(c["index"] for c in calls) == [1, 2, 3, 4, 5, 6]
    expected = {i: sha256_hex(CodexCli.prompt(wave, i)) for i in range(1, 7)}
    assert {c["index"]: c["stdin_sha256"] for c in calls} == expected  # prefix + suffix, byte for byte
    assert {c["disabled"] for c in calls} == {"1"}
    assert all(c["argv"][:2] == ["exec", "--json"] and "--ignore-user-config" in c["argv"] for c in calls)
    (workdir,) = {os.path.realpath(c["cwd"]) for c in calls}  # one private directory per wave
    assert os.path.basename(workdir).startswith("kvalve-wave-")
    assert not os.path.exists(workdir)  # removed after the wave

    assert [r.index for r in result.results] == [1, 2, 3, 4, 5, 6] and not result.errors
    assert [json.loads(r.text) for r in result.results] == [{"seen": [i]} for i in range(1, 7)]
    # input_tokens includes the cached ones: split them.
    assert (result.cache_read_tokens, result.input_tokens) == (5 * 4608, 5000 + 5 * (5000 - 4608))
    assert (result.output_tokens, result.cost_usd) == (42, None)


async def test_codex_warm_up_failure_aborts_the_wave(fake_codex, monkeypatch):
    monkeypatch.setenv("FAKE_CODEX_FAIL", "crash")
    with pytest.raises(WarmupError, match="codex exited with code 1: 401 Unauthorized: run codex login"):
        await run_wave(CodexCli(fake_codex.path), wave_of(4), concurrency=2, timeout=30)
    assert len(fake_codex.calls()) == 1  # nothing was fanned out


async def test_codex_errors_and_timeouts_are_reported_per_request():
    completed = json.dumps({"type": "turn.completed", "usage": {"input_tokens": 1}})
    answer = json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": "ok"}})

    async def runner(argv, stdin, env, cwd):
        i = int(stdin.decode().rsplit("item ", 1)[1])
        if i == 2:
            return 1, b'{"type":"turn.failed","error":{"message":"usage limit reached"}}\n', b""
        if i == 3:
            await asyncio.sleep(5)
        if i == 4:
            raise FileNotFoundError("codex")
        if i == 5:
            return 2, b"", b"error: unexpected argument '--ephemeral'\n"
        return 0, f"{answer}\n{completed}\n".encode(), b""

    result = await run_wave(CodexCli("codex"), wave_of(6), concurrency=5, timeout=0.2, runner=runner)
    assert [r.index for r in result.results] == [1, 6] and result.results[0].text == "ok"
    assert result.errors == {
        2: "codex exited with code 1: usage limit reached",
        3: "codex timed out after 0.2s",
        4: "could not start codex: FileNotFoundError",
        5: "codex exited with code 2: error: unexpected argument '--ephemeral'",
    }


async def test_codex_logs_never_contain_prompt_or_reply_text(caplog, fake_codex):
    caplog.set_level("DEBUG", logger="kvalve")
    wave = Wave("SECRET-PREFIX", ("item 1 SECRET-A", "SECRET-B item 2"))
    await run_wave(CodexCli(fake_codex.path), wave, concurrency=2, timeout=30)
    assert "SECRET" not in caplog.text
    assert "provider=codex-cli" in caplog.text and wave.prefix_sha256[:12] in caplog.text
