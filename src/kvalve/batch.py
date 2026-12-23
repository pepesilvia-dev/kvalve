"""``batch_compile``: route, assemble the canonical prefix and suffixes, then execute.

Routing (``plan_batch``):

- **MapReduce** (one prompt): the prompt becomes a canonical rubric, the locked prefix. Every
  packed data slice is a suffix. Worker replies are JSON and get merged into one result.
- **Broadcast** (several prompts): the whole cleaned dataset, behind a canonical header, is the
  locked prefix. Every prompt is a suffix. Replies are kept per prompt.

The designed thresholds are N >= 3 slices and M >= 3 prompts. Below them the same modes still run
and say in ``notes`` that the fan-out has little to gain.

Execution (``run_batch``), chosen from the environment at call time (``config.worker_settings``).
Both modes run ``dispatcher.run_wave`` (warm-up barrier, then the concurrent fan-out) and return
the merged payload:

- **API mode**: HTTP requests to the configured worker endpoint.
- **Subscription mode**: headless ``claude -p`` (or ``codex exec``) workers on the CLI's own login. From
  ``TELEMETRY_MIN_CHUNKS`` chunks on, a 2-line telemetry footer follows the payload.

With ``output_path``, the payload goes to that file instead (owner-only, 0600, written atomically)
and the call returns a compact confirmation (path, merged record count, the first 2 records) plus
the telemetry footer, in either mode and at any chunk count.
"""

import asyncio
import contextlib
import hashlib
import json
import logging
import os
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from kvalve import config
from kvalve.cleaners import dumps_compact
from kvalve.dispatcher import (
    ClaudeCli,
    CliRunner,
    CodexCli,
    Endpoint,
    RetryPolicy,
    WarmupError,
    Wave,
    WaveResult,
    canonical_json,
    run_wave,
)
from kvalve.formats import list_dataset_files
from kvalve.packer import Dataset, PackResult, Slice, pack, split_dataset
from kvalve.tokens import count_tokens

logger = logging.getLogger(__name__)

PROTOCOL = "kvalve/1"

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

# Bounds on the sample records an output_path confirmation carries (shape kept, values clipped).
_SAMPLE_RECORDS = 2
_PREVIEW_CHARS = 200
_PREVIEW_LIST_ITEMS = 3
_PREVIEW_KEYS = 20
_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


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
    output_path: str | None = None,
    *,
    settings: config.WorkerSettings | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    cli_runner: CliRunner | None = None,
) -> str:
    """Run ``batch_compile`` end to end and return the exact text handed to the agent.

    With ``output_path``, the merged payload is written there and only a confirmation is returned.
    """
    if settings is None:
        try:
            settings = config.worker_settings()
        except ValueError as e:
            raise BatchError(str(e)) from None
    endpoint = _endpoint(settings)
    # Cleaning, packing and hashing are CPU bound; keep the event loop responsive.
    plan = await asyncio.to_thread(plan_batch, path, prompts, output_schema)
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
    # Checked before the wave, so a bad path costs no worker calls.
    target = None if output_path is None else prepare_output(output_path, path)
    retry = RetryPolicy(
        max_retries=config.WORKER_MAX_RETRIES,
        base_seconds=config.WORKER_BACKOFF_BASE_SECONDS,
        max_seconds=config.WORKER_BACKOFF_MAX_SECONDS,
    )
    try:
        wave = await run_wave(
            endpoint,
            plan.wave,
            concurrency=settings.concurrency,
            retry=retry,
            timeout=config.WORKER_TIMEOUT_SECONDS,
            transport=transport,
            runner=cli_runner,
        )
    except WarmupError as e:
        raise BatchError(f"warm-up request failed, fan-out aborted: {str(e).removeprefix('request 1: ')}") from None
    payload = _payload(plan, settings, endpoint, wave, prefix_tokens)
    footer = telemetry_footer(plan, settings, wave, prefix_tokens)
    if target is None:
        out = dumps_compact(payload)
        if settings.execution == "subscription" and plan.chunks >= config.TELEMETRY_MIN_CHUNKS:
            out += "\n\n" + footer
        return out
    text = dumps_compact(payload) + "\n"
    try:
        await asyncio.to_thread(write_output, target, text)
    except OSError as e:
        raise BatchError(f"the workers finished, but output_path could not be written: {e}") from None
    logger.info(
        "batch output batch=%s bytes=%d sha256=%s",
        plan.wave.batch_id,
        len(text.encode()),
        hashlib.sha256(text.encode()).hexdigest()[:12],
    )
    return dumps_compact(output_confirmation(target, payload)) + "\n\n" + footer


def _endpoint(settings: config.WorkerSettings) -> Endpoint | ClaudeCli | CodexCli:
    if settings.execution == "subscription":
        cli = settings.cli_path or config.locate_cli(settings.provider)
        if cli is None:
            raise BatchError(
                f"{config.missing_cli_message(settings.provider)} Or set WORKER_API_KEY or "
                "WORKER_BASE_URL to use a worker API instead."
            )
        if settings.provider == config.CODEX_PROVIDER:
            return CodexCli(path=cli, model=settings.model)
        return ClaudeCli(path=cli, model=settings.model)
    if settings.model is None:
        raise BatchError("WORKER_MODEL must be set for an OpenAI-compatible worker endpoint")
    return Endpoint(
        provider=settings.provider,
        base_url=settings.base_url,
        model=settings.model,
        api_key=settings.api_key,
        max_output_tokens=config.WORKER_MAX_OUTPUT_TOKENS,
    )


def _payload(
    plan: Plan,
    settings: config.WorkerSettings,
    endpoint: Endpoint | ClaudeCli | CodexCli,
    wave: WaveResult,
    prefix_tokens: int,
) -> dict[str, Any]:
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
        "execution": settings.execution,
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
    if wave.cost_usd is not None:
        payload["telemetry"]["cost_usd"] = round(wave.cost_usd, 6)
    return payload


# --- output_path ---------------------------------------------------------------------


def prepare_output(output_path: str, dataset_path: str) -> Path:
    """Resolve ``output_path``, refuse unusable targets, and create its parent directories."""
    if not isinstance(output_path, str) or not output_path.strip():
        raise BatchError("output_path must be a non-empty file path")
    target = Path(output_path).expanduser().resolve()
    if target.is_dir():
        raise BatchError(f"output_path is a directory: {target}. Give a file path, such as {target / 'result.json'}")
    if target == Path(dataset_path).expanduser().resolve():
        raise BatchError("output_path is the dataset itself; choose another file so the input is not overwritten")
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        raise BatchError(f"cannot create the directory for output_path ({target.parent}): {e.strerror or e}") from None
    if not os.access(target.parent, os.W_OK | os.X_OK):
        raise BatchError(f"cannot write to the directory for output_path: {target.parent}")
    return target


def write_output(target: Path, text: str) -> None:
    """Write ``text`` to ``target`` owner-only (0600) and atomically: a reader never sees half a file."""
    fd, tmp = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            if os.name == "posix":  # Windows has no POSIX mode bits (and no os.fchmod before 3.13)
                os.fchmod(f.fileno(), 0o600)  # exact, whatever the umask
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, target)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp)
        raise


def merged_records(payload: dict[str, Any]) -> tuple[str, list[Any]]:
    """Where the merged records sit in ``payload`` (a JSONPath) and what they are.

    Broadcast: the per-prompt ``results``. MapReduce: a list ``result`` itself; for an object
    ``result``, its longest list field (the first in key order on a tie), or else the object
    as one record.
    """
    if payload["mode"] == "broadcast":
        return "$.results", payload["results"]
    result = payload.get("result")
    if result is None:
        return "$.result", []
    if isinstance(result, list):
        return "$.result", result
    if isinstance(result, dict):
        lists = [(k, v) for k, v in result.items() if isinstance(v, list)]
        if lists:
            key, items = max(lists, key=lambda kv: len(kv[1]))
            step = f".{key}" if _IDENTIFIER.match(key) else f"[{json.dumps(key, ensure_ascii=False)}]"
            return f"$.result{step}", items
    return "$.result", [result]


def output_confirmation(target: Path, payload: dict[str, Any]) -> dict[str, Any]:
    """The compact reply for an ``output_path`` call; the full payload stays on disk."""
    at, records = merged_records(payload)
    out: dict[str, Any] = {
        "output_path": str(target),
        "record_count": len(records),
        "records_at": at,
        "sample": [_preview(r) for r in records[:_SAMPLE_RECORDS]],
    }
    # Failures must not disappear behind the file; their details are in it.
    for key in ("failed", "unparsed"):
        if payload.get(key):
            out[key] = len(payload[key])
    return out


def _preview(value: Any) -> Any:
    """``value`` with its shape kept and its size bounded: long strings, lists and objects clipped."""
    if isinstance(value, str):
        return value if len(value) <= _PREVIEW_CHARS else value[: _PREVIEW_CHARS - 1] + "…"
    if isinstance(value, list):
        out = [_preview(v) for v in value[:_PREVIEW_LIST_ITEMS]]
        if len(value) > _PREVIEW_LIST_ITEMS:
            out.append(f"…+{len(value) - _PREVIEW_LIST_ITEMS} more")
        return out
    if isinstance(value, dict):
        items = list(value.items())
        clipped = {k: _preview(v) for k, v in items[:_PREVIEW_KEYS]}
        if len(items) > _PREVIEW_KEYS:
            clipped["…"] = f"+{len(items) - _PREVIEW_KEYS} more keys"
        return clipped
    return value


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


def telemetry_footer(plan: Plan, settings: config.WorkerSettings, wave: WaveResult, prefix_tokens: int) -> str:
    """Two factual lines: where the tokens went, and how the wave ran (subscription mode, output_path)."""
    n = plan.chunks
    total = wave.input_tokens + wave.cache_read_tokens + wave.cache_write_tokens
    line1 = (
        f"telemetry: {plan.raw_bytes:,} raw bytes cleaned to {plan.data_tokens:,} tokens; {n} chunks × "
        f"{prefix_tokens:,}-token shared prefix; workers took {total:,} input tokens, "
        f"{wave.cache_read_tokens:,} ({wave.cache_hit_rate:.0%}) of them read from cache, and returned "
        f"{wave.output_tokens:,} output tokens."
    )
    cost = "" if wave.cost_usd is None else f"; list-price estimate ${wave.cost_usd:.4f}"
    line2 = (
        f"{settings.provider} ({settings.model or 'default model'}): 1 warm-up + {n - 1} calls at concurrency "
        f"{settings.concurrency} in {wave.seconds:.1f}s; {len(wave.results)} of {n} succeeded{cost}."
    )
    return f"{line1}\n{line2}"
