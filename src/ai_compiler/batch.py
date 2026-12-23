"""``batch_compile``: route, assemble the canonical prefix and suffixes, then execute.

Routing (``plan_batch``):

- **MapReduce** (one prompt): the prompt becomes a canonical rubric, the locked prefix. Every
  packed data slice is a suffix. Worker replies are JSON and get merged into one result.
- **Broadcast** (several prompts): the whole cleaned dataset, behind a canonical header, is the
  locked prefix. Every prompt is a suffix. Replies are kept per prompt.

The designed thresholds are N >= 3 slices and M >= 3 prompts. Below them the same modes still run
and say in ``notes`` that the fan-out has little to gain.

Execution (``run_batch``), chosen from the environment at call time (``config.worker_settings``):

- **API mode**: ``dispatcher.run_wave`` (warm-up barrier, then the concurrent fan-out).
- **Subscription mode**: no API calls. The wave is written to ``WAVE_DIR/<batch_id>/`` as
  ``chunk_k.txt`` (prefix + suffix k) and ``manifest.json``, and chunk_1 is returned inline.
"""

import asyncio
import json
import logging
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from ai_compiler import config
from ai_compiler.cleaners import dumps_compact
from ai_compiler.dispatcher import (
    Endpoint,
    RetryPolicy,
    WarmupError,
    Wave,
    WaveResult,
    canonical_json,
    run_wave,
    sha256_hex,
)
from ai_compiler.formats import list_dataset_files
from ai_compiler.packer import Dataset, PackResult, Slice, pack, split_dataset
from ai_compiler.tokens import count_tokens, count_tokens_batch

logger = logging.getLogger(__name__)

PROTOCOL = "ai-compiler/1"
# Joins the prefix to a suffix in subscription-mode chunk files.
CHUNK_JOIN = "\n\n"

_WORKER = "Single-turn data worker. You have no tools and get no follow-up turn: answer in this one reply."
_JSON_ONLY = "Reply with JSON only: no prose before or after it, no code fences."
_MAPREDUCE_RULES = (
    "The user message holds one slice of a larger dataset, inside <slice>. Other slices go to other "
    "workers and all replies are merged afterwards.",
    "Apply task to this slice only. Report only what this slice contains; never guess about other slices.",
    "If nothing in the slice is relevant, return an empty result of the same shape.",
)
_BROADCAST_RULES = (
    "The cleaned dataset is below, inside <dataset>. The user message holds one question, inside <question>.",
    "Answer that question from the dataset only.",
)


class BatchError(ValueError):
    """A request ``batch_compile`` can't run; the message is meant for the calling agent."""


@dataclass
class Plan:
    mode: str  # "mapreduce" or "broadcast"
    wave: Wave
    format: str
    record_count: int
    data_tokens: int  # cleaned tokens of the data as packed
    raw_bytes: int
    labels: list[str]  # one per suffix: the slice's spans, or the prompt number
    notes: list[str] = field(default_factory=list)

    @property
    def chunks(self) -> int:
        return len(self.wave.suffixes)


# --- planning ------------------------------------------------------------------------


def plan_batch(
    path: str | Path,
    prompts: list[str],
    output_schema: dict | None = None,
    *,
    broadcast_max_tokens: int = config.BROADCAST_MAX_TOKENS,
) -> Plan:
    """Clean, pack and route ``path``; build the canonical prefix and the suffixes. CPU only."""
    _validate(prompts, output_schema)
    dataset = split_dataset(path)
    if dataset.record_count == 0:
        raise BatchError("no records after cleaning; nothing to compile")
    raw_bytes = _raw_bytes(Path(dataset.path))
    if len(prompts) == 1:
        return _mapreduce(dataset, pack(dataset), prompts[0], output_schema, raw_bytes)
    whole = pack(dataset, slice_tokens=broadcast_max_tokens, max_records_per_slice=dataset.record_count)
    if len(whole.slices) != 1 or whole.slices[0].oversized:
        raise BatchError(
            f"{len(prompts)} prompts need the whole cleaned dataset in one prefix (Broadcast), but it "
            f"is {whole.total_tokens:,} tokens, over the {broadcast_max_tokens:,}-token limit. Merge the "
            "prompts into one prompt (MapReduce runs it over every slice) or narrow the dataset."
        )
    return _broadcast(dataset, whole, prompts, output_schema, raw_bytes)


def _validate(prompts: Any, output_schema: Any) -> None:
    if not isinstance(prompts, list) or not prompts:
        raise BatchError("prompts must be a non-empty list of strings")
    for i, p in enumerate(prompts, 1):
        if not isinstance(p, str) or not p.strip():
            raise BatchError(f"prompt {i} is empty")
    if output_schema is not None and not isinstance(output_schema, dict):
        raise BatchError("output_schema must be a JSON Schema object")


def _raw_bytes(target: Path) -> int:
    if target.is_dir():
        return sum(p.stat().st_size for p, _ in list_dataset_files(target)[0])
    return target.stat().st_size


def _header(mode: str, rules: tuple[str, ...], output_schema: dict | None, **extra: Any) -> dict[str, Any]:
    header: dict[str, Any] = {"protocol": PROTOCOL, "mode": mode, "worker": _WORKER, "rules": list(rules)}
    if output_schema is not None:
        header["output_schema"] = output_schema
    return header | extra


def _mapreduce(dataset: Dataset, packed: PackResult, prompt: str, schema: dict | None, raw_bytes: int) -> Plan:
    reply = (
        f"{_JSON_ONLY} It must validate against output_schema."
        if schema is not None
        else f"{_JSON_ONLY} Use one JSON object whose list fields can be concatenated across slices."
    )
    # Data-independent apart from the format, so reruns over new data reuse the same prefix.
    header = _header("mapreduce", (*_MAPREDUCE_RULES, reply), schema, task=prompt, dataset={"format": dataset.format})
    n = len(packed.slices)
    labels = [_span_label(s) for s in packed.slices]
    suffixes = tuple(
        f'<slice index="{s.index + 1}" of="{n}" spans="{label}">\n{s.text}\n</slice>'
        for s, label in zip(packed.slices, labels, strict=True)
    )
    notes = list(packed.notes)
    if n < config.MAPREDUCE_MIN_SLICES:
        notes.append(
            f"data packs into {n} slice(s); MapReduce fan-out pays off from {config.MAPREDUCE_MIN_SLICES}"
        )
    return Plan(
        mode="mapreduce",
        wave=Wave(canonical_json(header), suffixes),
        format=dataset.format,
        record_count=packed.record_count,
        data_tokens=packed.total_tokens,
        raw_bytes=raw_bytes,
        labels=labels,
        notes=notes,
    )


def _broadcast(dataset: Dataset, whole: PackResult, prompts: list[str], schema: dict | None, raw_bytes: int) -> Plan:
    blob = whole.slices[0]
    if schema is not None:
        reply = f"{_JSON_ONLY} It must validate against output_schema."
    else:
        reply = "Reply concisely. Use JSON only when the answer is structured."
    meta = {"format": dataset.format, "records": whole.record_count, "tokens": blob.tokens}
    header = _header("broadcast", (*_BROADCAST_RULES, reply), schema, dataset=meta)
    prefix = f"{canonical_json(header)}\n\n<dataset>\n{blob.text}\n</dataset>"
    m = len(prompts)
    suffixes = tuple(f'<question index="{k}" of="{m}">\n{p}\n</question>' for k, p in enumerate(prompts, 1))
    notes = list(whole.notes)
    if m < config.BROADCAST_MIN_PROMPTS:
        notes.append(f"{m} prompts; Broadcast fan-out pays off from {config.BROADCAST_MIN_PROMPTS}")
    return Plan(
        mode="broadcast",
        wave=Wave(prefix, suffixes),
        format=dataset.format,
        record_count=whole.record_count,
        data_tokens=blob.tokens,
        raw_bytes=raw_bytes,
        labels=[f"prompt {k}" for k in range(1, m + 1)],
        notes=notes,
    )


def _span_label(s: Slice, limit: int = 160) -> str:
    parts = [f"{sp.source} {sp.first}" + (f"..{sp.last}" if sp.last != sp.first else "") for sp in s.spans]
    label = "; ".join(parts).replace('"', "'")
    return label if len(label) <= limit else label[: limit - 1] + "…"


# --- execution -----------------------------------------------------------------------


async def run_batch(
    path: str,
    prompts: list[str],
    output_schema: dict | None = None,
    *,
    settings: config.WorkerSettings | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> str:
    """Run ``batch_compile`` end to end and return the exact text handed to the agent."""
    if settings is None:
        try:
            settings = config.worker_settings()
        except ValueError as e:
            raise BatchError(str(e)) from None
    api = settings.execution == "api"
    if api and settings.model is None:
        raise BatchError("WORKER_MODEL must be set for an OpenAI-compatible worker endpoint")
    cap = config.BROADCAST_MAX_TOKENS if api else config.SUBSCRIPTION_BROADCAST_MAX_TOKENS
    # Cleaning, packing and hashing are CPU bound; keep the event loop responsive.
    plan = await asyncio.to_thread(plan_batch, path, prompts, output_schema, broadcast_max_tokens=cap)
    prefix_tokens = count_tokens(plan.wave.prefix)
    logger.info(
        "batch plan batch=%s mode=%s execution=%s format=%s records=%d chunks=%d prefix_sha256=%s "
        "prefix_tokens=%d data_tokens=%d",
        plan.wave.batch_id,
        plan.mode,
        settings.execution,
        plan.format,
        plan.record_count,
        plan.chunks,
        plan.wave.prefix_sha256[:12],
        prefix_tokens,
        plan.data_tokens,
    )
    if not api:
        return await asyncio.to_thread(write_wave, plan, settings.wave_dir, prefix_tokens)
    return await _run_api(plan, settings, prefix_tokens, transport)


# API mode


async def _run_api(
    plan: Plan,
    settings: config.WorkerSettings,
    prefix_tokens: int,
    transport: httpx.AsyncBaseTransport | None,
) -> str:
    endpoint = Endpoint(
        provider=settings.provider,
        base_url=settings.base_url,
        model=settings.model,
        api_key=settings.api_key,
        max_output_tokens=config.WORKER_MAX_OUTPUT_TOKENS,
    )
    retry = RetryPolicy(
        max_retries=config.WORKER_MAX_RETRIES,
        base_seconds=config.WORKER_BACKOFF_BASE_SECONDS,
        max_seconds=config.WORKER_BACKOFF_MAX_SECONDS,
    )
    try:
        wave = await run_wave(
            endpoint,
            plan.wave,
            concurrency=config.WORKER_CONCURRENCY,
            retry=retry,
            timeout=config.WORKER_TIMEOUT_SECONDS,
            transport=transport,
        )
    except WarmupError as e:
        raise BatchError(f"warm-up request failed, fan-out aborted: {str(e).removeprefix('request 1: ')}") from None
    return dumps_compact(_api_payload(plan, endpoint, wave, prefix_tokens))


def _api_payload(plan: Plan, endpoint: Endpoint, wave: WaveResult, prefix_tokens: int) -> dict[str, Any]:
    failed = [{"chunk": i, "error": msg} for i, msg in sorted(wave.errors.items())]
    notes = list(plan.notes)
    parsed: list[tuple[int, Any]] = []
    unparsed: list[dict[str, Any]] = []
    for r in wave.results:
        if r.stop_reason == "refusal":
            failed.append({"chunk": r.index, "error": "the model declined this request (stop_reason: refusal)"})
            continue
        if r.stop_reason in ("max_tokens", "length"):
            notes.append(f"chunk {r.index}: reply cut off at the output token limit")
        ok, value = parse_json_reply(r.text)
        if ok:
            parsed.append((r.index, value))
        else:
            unparsed.append({"chunk": r.index, "text": r.text})
    failed.sort(key=lambda f: f["chunk"])

    payload: dict[str, Any] = {
        "execution": "api",
        "mode": plan.mode,
        "batch_id": plan.wave.batch_id,
        "provider": endpoint.provider,
        "model": endpoint.model,
        "chunks": plan.chunks,
        "succeeded": len(parsed) + len(unparsed),
    }
    if plan.mode == "mapreduce":
        payload["result"] = merge_json([v for _, v in parsed]) if parsed else None
        if unparsed:
            payload["unparsed"] = unparsed
    else:
        texts = {u["chunk"]: u["text"] for u in unparsed}
        answers = dict(parsed) | texts
        payload["results"] = [{"prompt": k, "output": answers[k]} for k in sorted(answers)]
    if failed:
        payload["failed"] = failed
    if notes:
        payload["notes"] = notes
    payload["telemetry"] = {
        "prefix_sha256": plan.wave.prefix_sha256[:16],
        "prefix_tokens": prefix_tokens,
        "data_tokens": plan.data_tokens,
        "input_tokens": wave.input_tokens,
        "cache_read_tokens": wave.cache_read_tokens,
        "cache_write_tokens": wave.cache_write_tokens,
        "output_tokens": wave.output_tokens,
        "cache_hit_rate": wave.cache_hit_rate,
        "seconds": round(wave.seconds, 2),
    }
    return payload


_FENCE = re.compile(r"^```[a-zA-Z0-9_-]*\s*\n(.*)\n```\s*$", re.DOTALL)


def parse_json_reply(text: str) -> tuple[bool, Any]:
    """Parse a worker reply as JSON, tolerating a code fence or prose around one JSON value."""
    body = text.strip()
    if fenced := _FENCE.match(body):
        body = fenced.group(1).strip()
    try:
        return True, json.loads(body)
    except json.JSONDecodeError:
        pass
    starts = [i for i in (body.find("{"), body.find("[")) if i >= 0]
    if starts:
        try:
            value, _ = json.JSONDecoder().raw_decode(body, min(starts))
            return True, value
        except json.JSONDecodeError:
            pass
    return False, None


def merge_json(values: list[Any]) -> Any:
    """Merge per-slice replies into one value, deterministically and in slice order.

    Objects merge key by key (recursively); lists concatenate with exact duplicates dropped;
    equal values collapse to one; differing scalars become a list of their distinct values.
    """
    if not values:
        return None
    if all(isinstance(v, dict) for v in values):
        keys: dict[str, None] = {}
        for v in values:
            keys.update(dict.fromkeys(v))
        return {k: merge_json([v[k] for v in values if k in v]) for k in keys}
    if all(isinstance(v, list) for v in values):
        return _dedupe(item for v in values for item in v)
    distinct = _dedupe(values)
    return distinct[0] if len(distinct) == 1 else distinct


def _dedupe(items) -> list[Any]:
    seen: set[str] = set()
    out = []
    for item in items:
        key = canonical_json(item)
        if key not in seen:
            seen.add(key)
            out.append(item)
    return out


# Subscription mode


def chunk_text(wave: Wave, index: int) -> str:
    """The bytes of ``chunk_<index>.txt``: the locked prefix, then suffix ``index`` (1-based)."""
    return f"{wave.prefix}{CHUNK_JOIN}{wave.suffixes[index - 1]}\n"


def write_wave(plan: Plan, wave_dir: str, prefix_tokens: int) -> str:
    """Write the chunk files and manifest; return chunk_1 inline plus the paths of chunks 2..N."""
    root = Path(wave_dir).expanduser()
    if not root.is_absolute():
        root = Path.cwd() / root
    batch_dir = root / plan.wave.batch_id
    batch_dir.mkdir(parents=True, exist_ok=True, mode=0o700)

    wave = plan.wave
    texts = [chunk_text(wave, k) for k in range(1, plan.chunks + 1)]
    paths = [batch_dir / f"chunk_{k}.txt" for k in range(1, plan.chunks + 1)]
    for p, text in zip(paths, texts, strict=True):
        _write_private(p, text)
    suffix_tokens = count_tokens_batch(list(wave.suffixes))
    manifest = {
        "protocol": PROTOCOL,
        "batch_id": wave.batch_id,
        "mode": plan.mode,
        "format": plan.format,
        "prefix_sha256": wave.prefix_sha256,
        "prefix_tokens": prefix_tokens,
        "chunks": [
            {"index": k, "path": str(p), "sha256": sha256_hex(t), "suffix_tokens": n, "label": label}
            for k, (p, t, n, label) in enumerate(zip(paths, texts, suffix_tokens, plan.labels, strict=True), 1)
        ],
    }
    _write_private(batch_dir / "manifest.json", json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    logger.info("wave written batch=%s chunks=%d", wave.batch_id, plan.chunks)

    header: dict[str, Any] = {
        "execution": "subscription",
        "mode": plan.mode,
        "batch_id": wave.batch_id,
        "chunks": plan.chunks,
        "prefix_sha256": wave.prefix_sha256[:16],
        "prefix_tokens": prefix_tokens,
        "manifest_file": str(batch_dir / "manifest.json"),
        "manifest": [str(p) for p in paths[1:]],
    }
    if plan.notes:
        header["notes"] = plan.notes
    header["next"] = _next_steps(plan)
    out = (
        f"{dumps_compact(header)}\n\n"
        f"=== chunk_1 ({paths[0]}) ===\n{texts[0]}=== end chunk_1 ==="
    )
    if plan.chunks >= config.TELEMETRY_MIN_CHUNKS:
        out += "\n\n" + telemetry_footer(plan, prefix_tokens, suffix_tokens)
    return out


def _next_steps(plan: Plan) -> str:
    if plan.chunks == 1:
        return "Answer chunk_1 below, following its rubric. There are no further chunks."
    merge = (
        "Merge the JSON replies: objects key by key, lists concatenated with duplicates dropped."
        if plan.mode == "mapreduce"
        else "Keep the replies per question."
    )
    return (
        "Answer chunk_1 below, following its rubric. Then give each manifest path to its own "
        "single-turn sub-task (for example parallel subagents) that reads only that file and "
        "answers it the same way. Every chunk file opens with the same prefix, byte for byte. "
        + merge
    )


def telemetry_footer(plan: Plan, prefix_tokens: int, suffix_tokens: list[int]) -> str:
    """Two factual lines: where the tokens go, and what API mode would change."""
    n, p = plan.chunks, prefix_tokens
    suffixes = sum(suffix_tokens)
    total = n * p + suffixes
    repeated = (n - 1) * p
    rounds = 1 + math.ceil((n - 1) / config.WORKER_CONCURRENCY)
    line1 = (
        f"telemetry: {plan.raw_bytes:,} raw bytes cleaned to {plan.data_tokens:,} tokens; {n} chunks × "
        f"{p:,}-token shared prefix = {total:,} input tokens, {repeated:,} ({repeated / total:.0%}) of them "
        "the repeated prefix."
    )
    api = (
        f"API mode est. (set WORKER_API_KEY or WORKER_BASE_URL): 1 warm-up + {n - 1} calls at "
        f"concurrency {config.WORKER_CONCURRENCY} = {rounds} sequential rounds instead of {n}"
    )
    if p < config.CACHE_MIN_PREFIX_TOKENS:
        line2 = (
            f"{api}; the {p:,}-token prefix is under the ~{config.CACHE_MIN_PREFIX_TOKENS:,}-token minimum "
            "most providers cache, so no cache discount."
        )
    else:
        cached = config.CACHE_WRITE_PRICE * p + config.CACHE_READ_PRICE * repeated + suffixes
        line2 = (
            f"{api}; prefix cache reads (~{config.CACHE_READ_PRICE:g}× input price, one "
            f"{config.CACHE_WRITE_PRICE:g}× write) cut input cost ~{1 - cached / total:.0%}."
        )
    return f"{line1}\n{line2}"


def _write_private(path: Path, text: str) -> None:
    """Write ``text`` owner-only (0600), replacing ``path`` atomically."""
    tmp = path.with_name(f".{path.name}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
        f.write(text)
    os.replace(tmp, path)
