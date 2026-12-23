"""Prefix hasher and KV-cache-warmed async fan-out dispatcher.

Deliberately self-contained (stdlib + httpx, no imports from the rest of the package) so it can
be ported to Rust + Tokio without touching routing, cleaning, or packing.

A ``Wave`` is one shared prefix plus N suffixes. ``run_wave`` sends request 1 alone and waits for
it (the warm-up barrier, which writes the prefix into the provider's KV cache), then sends
requests 2..N concurrently under a semaphore while that cache is hot.

Three transports share that barrier:

- ``Endpoint``: HTTP, against the Anthropic Messages API or an OpenAI-compatible endpoint.
- ``ClaudeCli``: one headless ``claude -p`` process per request, on the CLI's own login. The
  prefix is the system prompt (``--system-prompt-file``) and the suffix arrives on stdin.
- ``CodexCli``: one headless ``codex exec`` process per request, on the CLI's own login. The
  prompt arrives on stdin, prefix first, so every request starts with the same bytes.

Every request is single-turn, with no tool definitions: a system prefix and one user message.
Logs carry only hashes, token counts, and cache telemetry, never prompt or response text.
"""

import asyncio
import glob
import hashlib
import json
import logging
import os
import random
import re
import shutil
import tempfile
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any
from urllib.parse import urlsplit

import httpx

logger = logging.getLogger(__name__)

# --- prefix hashing ------------------------------------------------------------------


def canonical_json(value: Any) -> str:
    """Byte-stable JSON: sorted keys, no whitespace, UTF-8 kept as is."""
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Wave:
    """One shared prefix and the suffixes fanned out under it (request k uses ``suffixes[k-1]``)."""

    prefix: str
    suffixes: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.suffixes:
            raise ValueError("a wave needs at least one suffix")

    @cached_property
    def prefix_sha256(self) -> str:
        return sha256_hex(self.prefix)

    @cached_property
    def suffix_sha256(self) -> tuple[str, ...]:
        return tuple(sha256_hex(s) for s in self.suffixes)

    @cached_property
    def batch_id(self) -> str:
        """Content address of the whole wave: same prefix and suffixes, same id."""
        return sha256_hex(canonical_json([self.prefix_sha256, *self.suffix_sha256]))[:16]


# --- provider adapters ---------------------------------------------------------------

ANTHROPIC_VERSION = "2023-06-01"
# Server-side refusal fallback: on a policy decline the API re-runs the request on a fallback
# model inside the same call. Sent only to api.anthropic.com, for the models that accept it.
ANTHROPIC_FALLBACK_BETA = "server-side-fallback-2026-07-01"
ANTHROPIC_FALLBACK_MODELS = frozenset(
    {"claude-fable-5-2", "claude-fable-5-1", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5"}
)


@dataclass(frozen=True)
class Endpoint:
    provider: str  # "anthropic" or "openai" (any OpenAI-compatible chat completions endpoint)
    base_url: str
    model: str
    api_key: str
    max_output_tokens: int = 16_000

    def __post_init__(self) -> None:
        if self.provider not in ("anthropic", "openai"):
            raise ValueError(f"unknown provider: {self.provider!r}")

    @property
    def url(self) -> str:
        base = self.base_url.rstrip("/")
        if self.provider == "openai":
            return f"{base}/chat/completions"
        return f"{base}/messages" if base.endswith("/v1") else f"{base}/v1/messages"

    @property
    def uses_fallbacks(self) -> bool:
        return (
            self.provider == "anthropic"
            and urlsplit(self.base_url).hostname == "api.anthropic.com"
            and self.model in ANTHROPIC_FALLBACK_MODELS
        )

    def headers(self) -> dict[str, str]:
        if self.provider == "openai":
            return {"authorization": f"Bearer {self.api_key}", "content-type": "application/json"}
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": ANTHROPIC_VERSION,
            "content-type": "application/json",
        }
        if self.uses_fallbacks:
            headers["anthropic-beta"] = ANTHROPIC_FALLBACK_BETA
        return headers

    def body(self, wave: Wave, index: int) -> dict[str, Any]:
        """Request ``index`` (1-based): the shared prefix carries the provider's cache marker."""
        suffix = wave.suffixes[index - 1]
        if self.provider == "openai":
            return {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": wave.prefix},
                    {"role": "user", "content": suffix},
                ],
                # Routes every request of the wave to the same cache shard.
                "prompt_cache_key": f"aic-{wave.prefix_sha256[:32]}",
            }
        body: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_output_tokens,
            "system": [{"type": "text", "text": wave.prefix, "cache_control": {"type": "ephemeral"}}],
            "messages": [{"role": "user", "content": suffix}],
        }
        if self.uses_fallbacks:
            body["fallbacks"] = "default"
        return body


@dataclass
class WorkerResult:
    index: int  # 1-based position in the wave
    text: str
    stop_reason: str | None
    input_tokens: int  # uncached input tokens
    cache_read_tokens: int
    cache_write_tokens: int
    output_tokens: int
    attempts: int
    seconds: float
    cost_usd: float | None = None  # only the claude-cli transport reports one


class WorkerError(Exception):
    def __init__(self, index: int, message: str, *, status: int | None = None, attempts: int = 1) -> None:
        super().__init__(f"request {index}: {message}")
        self.index = index
        self.status = status
        self.attempts = attempts


class WarmupError(WorkerError):
    """Request 1 failed, so the wave was aborted before the fan-out."""


def parse_response(provider: str, data: Any) -> tuple[str, str | None, int, int, int, int]:
    """``(text, stop_reason, input, cache_read, cache_write, output)`` from a provider response."""
    if provider == "openai":
        choice = data["choices"][0]
        usage = data.get("usage") or {}
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        prompt = usage.get("prompt_tokens") or 0
        text = (choice.get("message") or {}).get("content") or ""
        return text, choice.get("finish_reason"), prompt - cached, cached, 0, usage.get("completion_tokens") or 0
    usage = data.get("usage") or {}
    text = "".join(b.get("text", "") for b in data["content"] if b.get("type") == "text")
    return (
        text,
        data.get("stop_reason"),
        usage.get("input_tokens") or 0,
        usage.get("cache_read_input_tokens") or 0,
        usage.get("cache_creation_input_tokens") or 0,
        usage.get("output_tokens") or 0,
    )


# --- retries -------------------------------------------------------------------------

RETRY_STATUSES = frozenset({408, 409, 425, 429})  # plus every 5xx (529 = Anthropic overloaded)


def is_retryable(status: int) -> bool:
    return status in RETRY_STATUSES or status >= 500


@dataclass(frozen=True)
class RetryPolicy:
    max_retries: int = 4
    base_seconds: float = 1.0
    max_seconds: float = 30.0

    def delay(self, attempt: int, retry_after: float | None = None) -> float:
        """Backoff before retry number ``attempt + 1``: exponential with jitter, or Retry-After."""
        if retry_after is not None:
            return min(self.max_seconds, max(0.0, retry_after))
        ceiling = min(self.max_seconds, self.base_seconds * 2**attempt)
        return ceiling * (0.5 + random.random() / 2)


def _retry_after(response: httpx.Response) -> float | None:
    try:
        return float(response.headers["retry-after"])
    except (KeyError, ValueError):
        return None


def _error_message(response: httpx.Response) -> str:
    try:
        message = response.json()["error"]["message"]
    except Exception:
        message = response.reason_phrase
    message = str(message)
    return message if len(message) <= 300 else message[:299] + "…"


Sleep = Callable[[float], Awaitable[None]]


async def call_worker(
    client: httpx.AsyncClient,
    endpoint: Endpoint,
    wave: Wave,
    index: int,
    retry: RetryPolicy,
    sleep: Sleep = asyncio.sleep,
) -> WorkerResult:
    """One single-turn request, retried on 429 / 5xx / transport errors."""
    content = canonical_json(endpoint.body(wave, index)).encode("utf-8")
    headers = endpoint.headers()
    started = time.monotonic()
    for attempt in range(retry.max_retries + 1):
        retry_after = None
        try:
            response = await client.post(endpoint.url, content=content, headers=headers)
        except httpx.TransportError as e:  # connection, read, and timeout errors
            error = WorkerError(index, type(e).__name__, attempts=attempt + 1)
        else:
            if response.is_success:
                try:
                    text, stop, inp, cread, cwrite, out = parse_response(endpoint.provider, response.json())
                except (ValueError, KeyError, IndexError, TypeError, AttributeError):
                    raise WorkerError(
                        index, "malformed response body", status=response.status_code, attempts=attempt + 1
                    ) from None
                result = WorkerResult(index, text, stop, inp, cread, cwrite, out, attempt + 1, time.monotonic() - started)
                _log_result(wave, result)
                return result
            error = WorkerError(
                index,
                f"HTTP {response.status_code}: {_error_message(response)}",
                status=response.status_code,
                attempts=attempt + 1,
            )
            logger.warning("worker idx=%d status=%d attempt=%d", index, response.status_code, attempt + 1)
            if not is_retryable(response.status_code):
                raise error
            retry_after = _retry_after(response)
        if attempt == retry.max_retries:
            raise error
        await sleep(retry.delay(attempt, retry_after))
    raise AssertionError("unreachable")


def _log_result(wave: Wave, r: WorkerResult) -> None:
    logger.info(
        "worker idx=%d suffix_sha256=%s stop=%s attempts=%d in=%d cache_read=%d cache_write=%d out=%d secs=%.2f",
        r.index,
        wave.suffix_sha256[r.index - 1][:12],
        r.stop_reason,
        r.attempts,
        r.input_tokens,
        r.cache_read_tokens,
        r.cache_write_tokens,
        r.output_tokens,
        r.seconds,
    )


# --- claude-cli adapter --------------------------------------------------------------

CLI_PATH_ENV = "CLAUDE_CLI_PATH"
# The VS Code extension ships the CLI here without putting it on PATH.
_VSCODE_CLI_GLOB = os.path.join(
    ".vscode-server", "extensions", "anthropic.claude-code-*", "resources", "native-binary", "claude"
)
_VSCODE_VERSION = re.compile(r"anthropic\.claude-code-(\d+(?:\.\d+)*)")


CODEX_PATH_ENV = "CODEX_CLI_PATH"


def _is_executable(path: str) -> bool:
    return os.path.isfile(path) and os.access(path, os.X_OK)


def _extension_version(path: str) -> tuple[int, ...]:
    match = _VSCODE_VERSION.search(path)
    return tuple(int(part) for part in match.group(1).split(".")) if match else ()


def find_claude_cli(env: dict[str, str] | None = None) -> str | None:
    """Locate the ``claude`` binary: CLAUDE_CLI_PATH, then PATH, then the newest VS Code extension.

    CLAUDE_CLI_PATH, when set, is the only candidate: a wrong value is reported, not papered over.
    """
    env = os.environ if env is None else env
    explicit = (env.get(CLI_PATH_ENV) or "").strip()
    if explicit:
        path = os.path.expanduser(explicit)
        return path if _is_executable(path) else None
    on_path = shutil.which("claude", path=env.get("PATH"))
    if on_path:
        return on_path
    home = env.get("HOME") or os.path.expanduser("~")
    bundled = [p for p in glob.glob(os.path.join(home, _VSCODE_CLI_GLOB)) if _is_executable(p)]
    return max(bundled, key=_extension_version, default=None)


def find_codex_cli(env: dict[str, str] | None = None) -> str | None:
    """Locate the ``codex`` binary: CODEX_CLI_PATH (the only candidate when set), then PATH."""
    env = os.environ if env is None else env
    explicit = (env.get(CODEX_PATH_ENV) or "").strip()
    if explicit:
        path = os.path.expanduser(explicit)
        return path if _is_executable(path) else None
    return shutil.which("codex", path=env.get("PATH"))


def _worker_env(base: dict[str, str] | None) -> dict[str, str]:
    env = dict(os.environ if base is None else base)
    env["KVALVE_DISABLED"] = "1"  # the worker must never run this project's read guard
    return env


@dataclass(frozen=True)
class ClaudeCli:
    """Headless Claude Code as a worker transport: no tools, no MCP servers, no settings, no session."""

    path: str
    model: str = "haiku"

    provider = "claude-cli"

    def argv(self, prefix_file: str) -> list[str]:
        return [
            self.path,
            "-p",
            "--system-prompt-file", prefix_file,
            "--tools", "",
            "--strict-mcp-config",
            "--no-session-persistence",
            "--setting-sources", "",
            "--disable-slash-commands",
            "--permission-mode", "dontAsk",
            "--model", self.model,
            "--output-format", "json",
        ]  # fmt: skip

    def env(self, base: dict[str, str] | None = None) -> dict[str, str]:
        return _worker_env(base)


@dataclass(frozen=True)
class CodexCli:
    """Headless Codex as a worker transport: read-only sandbox, no user config, no saved session.

    ``--ignore-user-config`` keeps the user's MCP servers and profiles out of the worker (auth still
    comes from CODEX_HOME). The shell, image and web-search tools are switched off. ``codex exec``
    has no option to replace its own instructions for one run, so the prefix leads the stdin prompt.
    """

    path: str
    model: str | None = None  # None: the CLI's own default model

    provider = "codex-cli"

    def argv(self) -> list[str]:
        argv = [
            self.path,
            "exec",
            "--json",
            "--ephemeral",
            "--skip-git-repo-check",
            "--ignore-user-config",
            "--sandbox", "read-only",
            "-c", "features.shell_tool=false",
            "-c", "features.view_image=false",
            "-c", 'web_search="disabled"',
        ]  # fmt: skip
        if self.model:
            argv += ["--model", self.model]
        return [*argv, "-"]  # "-": the prompt is read from stdin

    @staticmethod
    def prompt(wave: Wave, index: int) -> str:
        return f"{wave.prefix}\n\n{wave.suffixes[index - 1]}"

    def env(self, base: dict[str, str] | None = None) -> dict[str, str]:
        return _worker_env(base)


# ``(argv, stdin, env, cwd) -> (exit code, stdout, stderr)``
CliRunner = Callable[[list[str], bytes, dict[str, str], str], Awaitable[tuple[int, bytes, bytes]]]


async def run_cli_process(argv: list[str], stdin: bytes, env: dict[str, str], cwd: str) -> tuple[int, bytes, bytes]:
    """Run one process to completion; it is killed if the caller is cancelled or times out."""
    process = await asyncio.create_subprocess_exec(
        *argv,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=env,
        cwd=cwd,
    )
    try:
        stdout, stderr = await process.communicate(stdin)
    except BaseException:
        if process.returncode is None:
            try:
                process.kill()
            except ProcessLookupError:
                pass
            await process.wait()
        raise
    return process.returncode or 0, stdout, stderr


def parse_cli_output(stdout: bytes) -> dict[str, Any]:
    """The result object of ``claude -p --output-format json``. Raises ``ValueError`` if absent."""
    data = json.loads(stdout.decode("utf-8"))
    if isinstance(data, list):  # verbose output is the event list; the result event comes last
        data = next((e for e in reversed(data) if isinstance(e, dict) and e.get("type") == "result"), None)
    if not isinstance(data, dict) or not isinstance(data.get("result", ""), str):
        raise ValueError("no result object")
    return data


def _clip(message: str, limit: int = 300) -> str:
    message = " ".join(message.split())
    return message if len(message) <= limit else message[: limit - 1] + "…"


async def _run_worker_process(
    name: str,
    argv: list[str],
    stdin: str,
    env: dict[str, str],
    cwd: str,
    index: int,
    timeout: float,
    runner: CliRunner,
) -> tuple[int, bytes, bytes]:
    try:
        return await asyncio.wait_for(runner(argv, stdin.encode("utf-8"), env, cwd), timeout)
    except TimeoutError:
        logger.warning("worker idx=%d cli timeout", index)
        raise WorkerError(index, f"{name} timed out after {timeout:g}s") from None
    except OSError as e:
        raise WorkerError(index, f"could not start {name}: {type(e).__name__}") from None


async def call_cli(
    cli: ClaudeCli,
    wave: Wave,
    index: int,
    prefix_file: str,
    cwd: str,
    timeout: float,
    runner: CliRunner,
) -> WorkerResult:
    """One single-turn ``claude -p`` call. Not retried here: the CLI retries API errors itself."""
    started = time.monotonic()
    code, stdout, stderr = await _run_worker_process(
        "claude", cli.argv(prefix_file), wave.suffixes[index - 1], cli.env(), cwd, index, timeout, runner
    )
    try:
        data = parse_cli_output(stdout)
    except ValueError:  # includes JSON and Unicode decode errors
        logger.warning("worker idx=%d cli exit=%d without a result", index, code)
        detail = _clip(stderr.decode("utf-8", "replace")) or "no JSON result on stdout"
        raise WorkerError(index, f"claude exited with code {code}: {detail}") from None
    if data.get("is_error"):
        status = data.get("api_error_status")
        logger.warning("worker idx=%d cli error status=%s", index, status)
        raise WorkerError(
            index,
            _clip(data.get("result") or str(data.get("subtype") or "claude reported an error")),
            status=status if isinstance(status, int) else None,
        )
    usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
    cost = data.get("total_cost_usd")
    result = WorkerResult(
        index,
        data.get("result") or "",
        data.get("stop_reason"),
        usage.get("input_tokens") or 0,
        usage.get("cache_read_input_tokens") or 0,
        usage.get("cache_creation_input_tokens") or 0,
        usage.get("output_tokens") or 0,
        1,
        time.monotonic() - started,
        float(cost) if isinstance(cost, (int, float)) else None,
    )
    _log_result(wave, result)
    return result


def parse_codex_events(stdout: bytes) -> tuple[str | None, dict[str, Any] | None, str | None]:
    """``(final agent message, turn usage, error message)`` from ``codex exec --json`` output.

    The stream is JSON Lines. A run succeeded when it has a ``turn.completed`` event; otherwise
    the error comes from ``turn.failed`` or the last ``error`` event. Non-JSON lines are skipped.
    """
    text = usage = error = None
    for line in stdout.decode("utf-8", "replace").splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, dict):
            continue
        kind = event.get("type")
        item = event.get("item")
        if kind == "item.completed" and isinstance(item, dict) and item.get("type") == "agent_message":
            text = item.get("text") if isinstance(item.get("text"), str) else text
        elif kind == "turn.completed":
            usage = event.get("usage") if isinstance(event.get("usage"), dict) else {}
        elif kind == "turn.failed" and isinstance(event.get("error"), dict):
            error = str(event["error"].get("message") or "turn failed")
        elif kind == "error":
            error = str(event.get("message") or "error")
    return text, usage, error


async def call_codex(
    cli: CodexCli,
    wave: Wave,
    index: int,
    cwd: str,
    timeout: float,
    runner: CliRunner,
) -> WorkerResult:
    """One single-turn ``codex exec`` call. Not retried here: the CLI retries API errors itself."""
    started = time.monotonic()
    code, stdout, stderr = await _run_worker_process(
        "codex", cli.argv(), cli.prompt(wave, index), cli.env(), cwd, index, timeout, runner
    )
    text, usage, error = parse_codex_events(stdout)
    if usage is None or code != 0:
        logger.warning("worker idx=%d codex exit=%d without a completed turn", index, code)
        detail = _clip(error or stderr.decode("utf-8", "replace")) or "no turn.completed event on stdout"
        raise WorkerError(index, f"codex exited with code {code}: {detail}")
    count = lambda key: usage.get(key) if isinstance(usage.get(key), int) else 0  # noqa: E731
    cached = count("cached_input_tokens")
    result = WorkerResult(
        index,
        text or "",
        None,  # codex exec reports no stop reason
        max(0, count("input_tokens") - cached),  # input_tokens includes the cached ones
        cached,
        count("cache_write_input_tokens"),
        count("output_tokens"),
        1,
        time.monotonic() - started,
    )
    _log_result(wave, result)
    return result


def _write_prefix_file(directory: str, prefix: str) -> str:
    """Write the prefix owner-only (0600), byte for byte, and return its path."""
    path = os.path.join(directory, "prefix.txt")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
        f.write(prefix)
    return path


# --- the wave ------------------------------------------------------------------------


@dataclass
class WaveResult:
    results: list[WorkerResult]  # successes, in wave order
    errors: dict[int, str] = field(default_factory=dict)  # failed request index -> message
    seconds: float = 0.0

    @property
    def input_tokens(self) -> int:
        return sum(r.input_tokens for r in self.results)

    @property
    def cache_read_tokens(self) -> int:
        return sum(r.cache_read_tokens for r in self.results)

    @property
    def cache_write_tokens(self) -> int:
        return sum(r.cache_write_tokens for r in self.results)

    @property
    def output_tokens(self) -> int:
        return sum(r.output_tokens for r in self.results)

    @property
    def cost_usd(self) -> float | None:
        costs = [r.cost_usd for r in self.results if r.cost_usd is not None]
        return sum(costs) if costs else None

    @property
    def cache_hit_rate(self) -> float:
        total = self.input_tokens + self.cache_read_tokens + self.cache_write_tokens
        return round(self.cache_read_tokens / total, 4) if total else 0.0


async def run_wave(
    endpoint: Endpoint | ClaudeCli | CodexCli,
    wave: Wave,
    *,
    concurrency: int,
    timeout: float,
    retry: RetryPolicy | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    sleep: Sleep = asyncio.sleep,
    runner: CliRunner | None = None,
) -> WaveResult:
    """Warm-up barrier, then concurrent fan-out. Raises ``WarmupError`` if request 1 fails.

    ``retry``, ``transport`` and ``sleep`` apply to an HTTP ``Endpoint``; ``runner`` replaces the
    process launcher of a ``ClaudeCli`` or ``CodexCli``.
    """
    if concurrency < 1:
        raise ValueError("concurrency must be at least 1")
    n = len(wave.suffixes)
    logger.info(
        "wave batch=%s provider=%s model=%s prefix_sha256=%s requests=%d concurrency=%d",
        wave.batch_id,
        endpoint.provider,
        endpoint.model,
        wave.prefix_sha256[:12],
        n,
        concurrency,
    )
    started = time.monotonic()
    if isinstance(endpoint, (ClaudeCli, CodexCli)):
        # Workers run inside a private directory so the CLI finds no project instructions or
        # settings there. For claude, the prefix is written there once and every worker reads it.
        workdir = tempfile.mkdtemp(prefix="kvalve-wave-")  # 0700
        try:
            run = runner or run_cli_process
            if isinstance(endpoint, ClaudeCli):
                prefix_file = _write_prefix_file(workdir, wave.prefix)
                call = lambda i: call_cli(endpoint, wave, i, prefix_file, workdir, timeout, run)  # noqa: E731
            else:
                call = lambda i: call_codex(endpoint, wave, i, workdir, timeout, run)  # noqa: E731
            first, rest = await _barrier(wave, call, concurrency)
        finally:
            shutil.rmtree(workdir, ignore_errors=True)
    else:
        retry = retry or RetryPolicy()
        limits = httpx.Limits(max_connections=concurrency + 1, max_keepalive_connections=concurrency + 1)
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(timeout, connect=min(timeout, 15.0)), limits=limits, transport=transport
        ) as client:
            first, rest = await _barrier(
                wave, lambda i: call_worker(client, endpoint, wave, i, retry, sleep), concurrency
            )

    result = WaveResult(results=[first], seconds=time.monotonic() - started)
    for outcome in rest:
        if isinstance(outcome, WorkerError):
            result.errors[outcome.index] = str(outcome).removeprefix(f"request {outcome.index}: ")
        elif isinstance(outcome, BaseException):
            raise outcome
        else:
            result.results.append(outcome)
    logger.info(
        "wave batch=%s done ok=%d failed=%d in=%d cache_read=%d cache_write=%d out=%d hit_rate=%.3f secs=%.2f",
        wave.batch_id,
        len(result.results),
        len(result.errors),
        result.input_tokens,
        result.cache_read_tokens,
        result.cache_write_tokens,
        result.output_tokens,
        result.cache_hit_rate,
        result.seconds,
    )
    return result


async def _barrier(
    wave: Wave, call: Callable[[int], Awaitable[WorkerResult]], concurrency: int
) -> tuple[WorkerResult, list[WorkerResult | BaseException]]:
    """Request 1 alone, then requests 2..N under a semaphore. Returns ``(first, outcomes of 2..N)``."""
    # 1. Warm-up barrier: request 1 alone, awaited, so the prefix is in the KV cache.
    try:
        first = await call(1)
    except WorkerError as e:
        logger.error("wave batch=%s warm-up failed status=%s; fan-out aborted", wave.batch_id, e.status)
        raise WarmupError(1, str(e).removeprefix("request 1: "), status=e.status, attempts=e.attempts) from e

    # 2. Fan out 2..N while the cache is hot.
    semaphore = asyncio.Semaphore(concurrency)

    async def guarded(index: int) -> WorkerResult:
        async with semaphore:
            return await call(index)

    rest = await asyncio.gather(*(guarded(i) for i in range(2, len(wave.suffixes) + 1)), return_exceptions=True)
    return first, rest
