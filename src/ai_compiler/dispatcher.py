"""Prefix hasher and KV-cache-warmed async fan-out dispatcher.

Deliberately self-contained (stdlib + httpx, no imports from the rest of the package) so it can
be ported to Rust + Tokio without touching routing, cleaning, or packing.

A ``Wave`` is one shared prefix plus N suffixes. ``run_wave`` sends request 1 alone and waits for
it (the warm-up barrier, which writes the prefix into the provider's KV cache), then sends
requests 2..N concurrently under a semaphore while that cache is hot.

Every request is single-turn, with no tool definitions: a system prefix and one user message.
Logs carry only hashes, token counts, and cache telemetry, never prompt or response text.
"""

import asyncio
import hashlib
import json
import logging
import random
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
    def cache_hit_rate(self) -> float:
        total = self.input_tokens + self.cache_read_tokens + self.cache_write_tokens
        return round(self.cache_read_tokens / total, 4) if total else 0.0


async def run_wave(
    endpoint: Endpoint,
    wave: Wave,
    *,
    concurrency: int,
    retry: RetryPolicy,
    timeout: float,
    transport: httpx.AsyncBaseTransport | None = None,
    sleep: Sleep = asyncio.sleep,
) -> WaveResult:
    """Warm-up barrier, then concurrent fan-out. Raises ``WarmupError`` if request 1 fails."""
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
    limits = httpx.Limits(max_connections=concurrency + 1, max_keepalive_connections=concurrency + 1)
    async with httpx.AsyncClient(
        timeout=httpx.Timeout(timeout, connect=min(timeout, 15.0)), limits=limits, transport=transport
    ) as client:
        # 1. Warm-up barrier: request 1 alone, awaited, so the prefix is in the KV cache.
        try:
            first = await call_worker(client, endpoint, wave, 1, retry, sleep)
        except WorkerError as e:
            logger.error("wave batch=%s warm-up failed status=%s; fan-out aborted", wave.batch_id, e.status)
            raise WarmupError(1, str(e).removeprefix("request 1: "), status=e.status, attempts=e.attempts) from e

        # 2. Fan out 2..N while the cache is hot.
        semaphore = asyncio.Semaphore(concurrency)

        async def guarded(index: int) -> WorkerResult:
            async with semaphore:
                return await call_worker(client, endpoint, wave, index, retry, sleep)

        rest = await asyncio.gather(*(guarded(i) for i in range(2, n + 1)), return_exceptions=True)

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
