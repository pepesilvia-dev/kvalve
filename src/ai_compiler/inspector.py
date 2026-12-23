"""``inspect_dataset``: constant-size metadata peek so outer agents never read raw datasets.

Small datasets (cleaned, exactly counted, under FULL_TEXT_TOKEN_THRESHOLD tokens) come back
in full. Everything else comes back as a summary whose serialized JSON is guaranteed to fit
SUMMARY_TOKEN_BUDGET tokens, with a pointer to ``batch_compile``.
"""

import hashlib
import logging
from pathlib import Path
from typing import Any

from ai_compiler import config
from ai_compiler.cleaners import dumps_compact
from ai_compiler.formats import detect_format
from ai_compiler.profilers import DatasetError, Profile, profile_path
from ai_compiler.tokens import count_tokens

logger = logging.getLogger(__name__)

RECOMMENDATION = (
    f"Too large to inline (limit {config.FULL_TEXT_TOKEN_THRESHOLD} tokens); don't read it directly. "
    "Exact math or filters on structured columns (count, sum, average, field == value): write a "
    "local Python script from this schema. Reading or judging free text (classify, extract, tone, "
    "risk): batch_compile(path, prompts); don't approximate that with keyword or regex scripts."
)

# Progressively tighter truncation, tried in order until the summary fits the budget:
# (chars per sample field value, fields per sample record, chars per text sample, schema entries)
_SHRINK_LEVELS = (
    (80, 12, 400, 40),
    (48, 8, 240, 24),
    (32, 6, 140, 14),
    (20, 4, 80, 8),
    (12, 3, 40, 4),
)
_KEY_CHARS = 40
_NOTE_CHARS = 100


def inspect_dataset(path: str) -> dict[str, Any]:
    """Profile ``path`` (file or directory) and return the full cleaned text or a bounded summary."""
    target = Path(path).expanduser()
    if not target.exists():
        raise DatasetError(f"path not found: {path}")
    fmt = detect_format(target)
    if fmt is None:
        raise DatasetError(f"unsupported binary file: {target.name}")

    profile = profile_path(target, fmt)
    inline = (
        profile.tokens_exact
        and profile.text is not None
        and profile.token_count < config.FULL_TEXT_TOKEN_THRESHOLD
    )
    result = _full_payload(profile) if inline else _summary_payload(profile)

    # Telemetry only: never the payload itself.
    fingerprint = profile.text if profile.text is not None else dumps_compact(profile.samples)
    logger.info(
        "inspect_dataset format=%s mode=%s tokens=%d exact=%s sha256=%s",
        profile.format,
        result["mode"],
        profile.token_count,
        profile.tokens_exact,
        hashlib.sha256(fingerprint.encode()).hexdigest()[:12],
    )
    return result


def render(result: dict[str, Any]) -> str:
    """The exact string handed to the agent (the summary budget is measured on this)."""
    return dumps_compact(result)


def _full_payload(profile: Profile) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "mode": "full",
        "format": profile.format,
        "records": profile.record_count,
        "tokens": profile.token_count,
    }
    if profile.notes:
        payload["notes"] = profile.notes
    payload["content"] = profile.text
    return payload


def _summary_payload(profile: Profile) -> dict[str, Any]:
    head: dict[str, Any] = {"mode": "summary", "format": profile.format, "size_bytes": profile.size_bytes}
    if profile.record_count is not None:
        head["records"] = profile.record_count
        head["records_exact"] = profile.records_exact
    head["tokens"] = profile.token_count
    head["tokens_exact"] = profile.tokens_exact
    tail: dict[str, Any] = {}
    if profile.notes:
        tail["notes"] = [_clip(n, _NOTE_CHARS) for n in profile.notes[:2]]
    tail["next"] = RECOMMENDATION

    candidate = head | tail
    for value_chars, max_fields, text_chars, schema_entries in _SHRINK_LEVELS:
        candidate = dict(head)
        if profile.schema:
            candidate["schema"] = _shrink_schema(profile.schema, schema_entries)
        if profile.samples:
            candidate["samples"] = [
                _shrink_sample(s, value_chars, max_fields, text_chars) for s in profile.samples[:2]
            ]
        candidate |= tail
        if _fits(candidate):
            return candidate
    # Pathological shapes (e.g. hundreds of very long column names): drop samples, then schema.
    candidate.pop("samples", None)
    if not _fits(candidate):
        candidate.pop("schema", None)
    return candidate


def _fits(payload: dict[str, Any]) -> bool:
    return count_tokens(render(payload)) <= config.SUMMARY_TOKEN_BUDGET


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _shrink_value(value: Any, limit: int) -> Any:
    if isinstance(value, str):
        return _clip(value, limit)
    if isinstance(value, (dict, list)):
        return _clip(dumps_compact(value), limit)
    return value


def _shrink_schema(schema: Any, entries: int) -> Any:
    if isinstance(schema, dict):
        items = list(schema.items())
        out = {_clip(str(k), _KEY_CHARS): _shrink_schema(v, entries) for k, v in items[:entries]}
        if len(items) > entries:
            out["…"] = f"+{len(items) - entries} more"
        return out
    if isinstance(schema, list):
        out_list = [_shrink_schema(v, entries) for v in schema[:entries]]
        if len(schema) > entries:
            out_list.append(f"+{len(schema) - entries} more")
        return out_list
    return _shrink_value(schema, _KEY_CHARS * 2)


def _shrink_sample(sample: Any, value_chars: int, max_fields: int, text_chars: int) -> Any:
    if isinstance(sample, dict):
        items = list(sample.items())
        out = {_clip(str(k), _KEY_CHARS): _shrink_value(v, value_chars) for k, v in items[:max_fields]}
        if len(items) > max_fields:
            out["…"] = f"+{len(items) - max_fields} fields"
        return out
    if isinstance(sample, str):
        return _clip(sample, text_chars)
    return _shrink_value(sample, text_chars)
