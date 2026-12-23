"""Per-format dataset profilers.

Each profiler reads either the whole file (when it is at most FULL_SCAN_MAX_BYTES)
or a bounded head sample, cleans what it read, and reports record count, schema,
sample records, and token count. Sampled profiles extrapolate and say so via the
``*_exact`` flags.

Contract: ``Profile.text`` is set if and only if ``tokens_exact`` is true.
"""

import json
import os
import re
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import polars as pl
from pypdf import PdfReader

from ai_compiler import config
from ai_compiler.cleaners import (
    clean_frame,
    dumps_compact,
    html_to_text,
    is_empty,
    normalize_text,
    parse_email,
    prune_json,
)
from ai_compiler.formats import detect_format
from ai_compiler.tokens import count_tokens


class DatasetError(ValueError):
    """The path can't be profiled: missing, unsupported, or malformed."""


@dataclass
class Profile:
    format: str
    size_bytes: int
    token_count: int
    tokens_exact: bool
    record_count: int | None
    records_exact: bool
    schema: Any = None
    samples: list[Any] = field(default_factory=list)
    text: str | None = None
    notes: list[str] = field(default_factory=list)


def profile_path(path: Path, fmt: str) -> Profile:
    if fmt == "directory":
        return _profile_directory(path)
    return profile_file(path, fmt)


def profile_file(path: Path, fmt: str) -> Profile:
    handler = _HANDLERS.get(fmt)
    if handler is None:
        raise DatasetError(f"unsupported format: {fmt}")
    try:
        return handler(path, path.stat().st_size)
    except OSError as e:
        raise DatasetError(f"cannot read {path.name}: {e.strerror or e}") from None


# --- helpers -----------------------------------------------------------------------


def _decode(data: bytes) -> str:
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1252", errors="replace")


def _read_head(path: Path, limit: int) -> bytes:
    with path.open("rb") as f:
        return f.read(limit)


def _head_lines(path: Path) -> bytes:
    """Head sample cut back to the last complete line."""
    head = _read_head(path, config.SAMPLE_BYTES)
    cut = head.rfind(b"\n") + 1
    return head[:cut] if cut else head


def _scale(value: int, total: int, sampled: int) -> int:
    return round(value * total / sampled) if sampled else value


# --- JSON / JSON Lines -------------------------------------------------------------

_JSON_TYPES = ((bool, "bool"), (int, "int"), (float, "float"), (str, "str"), (list, "array"), (dict, "object"))


def _json_type(value: Any) -> str:
    for py_type, name in _JSON_TYPES:  # bool before int: bool is an int subclass
        if isinstance(value, py_type):
            return name
    return "null"


def _json_schema(records: list[Any]) -> dict[str, str]:
    """Field -> type(s). A trailing ``?`` marks fields absent (or null) in some records."""
    sample = records[: config.SAMPLE_RECORDS]
    if not sample:
        return {}
    if not all(isinstance(r, dict) for r in sample):
        return {"<item>": "|".join(sorted({_json_type(r) for r in sample}))}
    types: dict[str, set[str]] = {}
    present: Counter[str] = Counter()
    for record in sample:
        for key, value in record.items():
            types.setdefault(key, set()).add(_json_type(value))
            present[key] += 1
    return {k: "|".join(sorted(t)) + ("?" if present[k] < len(sample) else "") for k, t in types.items()}


def _find_records(data: Any) -> tuple[list[Any], str | None]:
    """Locate the record list: a top-level array, or the largest array of objects under a top-level key."""
    if isinstance(data, list):
        return data, None
    if isinstance(data, dict):
        candidates = [
            (k, v)
            for k, v in data.items()
            if isinstance(v, list) and v and all(isinstance(x, dict) for x in v[:50])
        ]
        if candidates:
            key, records = max(candidates, key=lambda kv: len(kv[1]))
            return records, key
    return ([] if is_empty(data) else [data]), None


def _records_text(records: list[Any]) -> str:
    return "\n".join(dumps_compact(r) for r in records)


def _profile_json(path: Path, size: int) -> Profile:
    if size > config.FULL_SCAN_MAX_BYTES:
        return _profile_large_json(path, size)
    try:
        data = json.loads(_decode(path.read_bytes()))
    except json.JSONDecodeError as e:
        if e.msg == "Extra data":  # several top-level values: it's really JSON Lines
            profile = _profile_jsonl(path, size)
            profile.notes.append("multiple top-level values; parsed as JSON Lines")
            return profile
        raise DatasetError(f"invalid JSON: {e.msg} (line {e.lineno}, column {e.colno})") from None
    cleaned = prune_json(data)
    records, key = _find_records(cleaned)
    text = _records_text(cleaned) if isinstance(cleaned, list) else ("" if is_empty(cleaned) else dumps_compact(cleaned))
    return Profile(
        format="json",
        size_bytes=size,
        token_count=count_tokens(text),
        tokens_exact=True,
        record_count=len(records),
        records_exact=True,
        schema=_json_schema(records),
        samples=records[:2],
        text=text,
        notes=[f"records under top-level key '{key}'"] if key else [],
    )


def _profile_large_json(path: Path, size: int) -> Profile:
    head = _read_head(path, config.SAMPLE_BYTES).decode("utf-8", errors="ignore").lstrip("﻿ \t\r\n")
    if head.startswith("["):
        records, consumed = _stream_array_head(head)
        if records:
            consumed_bytes = len(head[:consumed].encode())
            cleaned = [c for c in (prune_json(r) for r in records) if not is_empty(c)]
            return Profile(
                format="json",
                size_bytes=size,
                token_count=_scale(count_tokens(_records_text(cleaned)), size, consumed_bytes),
                tokens_exact=False,
                record_count=_scale(len(records), size, consumed_bytes),
                records_exact=False,
                schema=_json_schema(cleaned),
                samples=cleaned[:2],
                notes=[f"estimated from first {len(records)} records"],
            )
    if head.startswith("{") and size <= config.JSON_OBJECT_MAX_BYTES:
        try:
            data = json.loads(_decode(path.read_bytes()))
        except json.JSONDecodeError as e:
            raise DatasetError(f"invalid JSON: {e.msg} (line {e.lineno}, column {e.colno})") from None
        records, key = _find_records(data)
        sample = [c for c in (prune_json(r) for r in records[: config.SAMPLE_RECORDS]) if not is_empty(c)]
        notes = [f"records under top-level key '{key}'"] if key else []
        return Profile(
            format="json",
            size_bytes=size,
            token_count=_scale(count_tokens(_records_text(sample)), len(records), len(sample)),
            tokens_exact=False,
            record_count=len(records),
            records_exact=True,
            schema=_json_schema(sample),
            samples=sample[:2],
            notes=notes + [f"tokens estimated from first {len(sample)} records"],
        )
    return Profile(
        format="json",
        size_bytes=size,
        token_count=size // 4,
        tokens_exact=False,
        record_count=None,
        records_exact=False,
        notes=["too large to sample structurally; tokens ~ bytes/4"],
    )


def _stream_array_head(text: str) -> tuple[list[Any], int]:
    """Decode complete elements from the head of a (possibly truncated) JSON array."""
    decoder = json.JSONDecoder()
    records: list[Any] = []
    idx, end, n = 1, 1, len(text)
    while len(records) < config.SAMPLE_RECORDS:
        while idx < n and text[idx] in " \t\r\n,":
            idx += 1
        if idx >= n or text[idx] == "]":
            break
        try:
            value, idx = decoder.raw_decode(text, idx)
        except json.JSONDecodeError:
            break  # truncated element at the end of the sample
        if idx >= n:
            break  # touched the buffer edge: the element may itself be truncated (e.g. a number)
        records.append(value)
        end = idx
    return records, end


def _profile_jsonl(path: Path, size: int) -> Profile:
    exact = size <= config.FULL_SCAN_MAX_BYTES
    data = path.read_bytes() if exact else _head_lines(path)
    records: list[Any] = []
    invalid = 0
    for line in _decode(data).split("\n"):
        if not line.strip():
            continue
        try:
            cleaned = prune_json(json.loads(line))
        except json.JSONDecodeError:
            invalid += 1
            continue
        if not is_empty(cleaned):
            records.append(cleaned)
    text = _records_text(records)
    tokens = count_tokens(text)
    notes = [f"{invalid} invalid line(s) skipped"] if invalid else []
    if not exact:
        notes.append(f"estimated from first {len(records)} lines")
    return Profile(
        format="jsonl",
        size_bytes=size,
        token_count=tokens if exact else _scale(tokens, size, len(data)),
        tokens_exact=exact,
        record_count=len(records) if exact else _scale(len(records), size, len(data)),
        records_exact=exact,
        schema=_json_schema(records),
        samples=records[:2],
        text=text if exact else None,
        notes=notes,
    )


# --- CSV / TSV ---------------------------------------------------------------------

_DTYPE_NAMES = {"String": "str", "Int64": "int", "Float64": "float", "Boolean": "bool"}


def _profile_delimited(path: Path, size: int, separator: str) -> Profile:
    fmt = "tsv" if separator == "\t" else "csv"
    exact = size <= config.FULL_SCAN_MAX_BYTES
    opts: dict[str, Any] = {
        "separator": separator,
        "encoding": "utf8-lossy",
        "truncate_ragged_lines": True,
        "raise_if_empty": False,
    }
    try:
        # Text read is lossless (every cell kept as a string); the typed read is only for the schema.
        raw = pl.read_csv(path, infer_schema=False, n_rows=None if exact else config.SAMPLE_RECORDS, **opts)
        typed = pl.read_csv(
            path, n_rows=config.SAMPLE_RECORDS, infer_schema_length=config.SAMPLE_RECORDS, ignore_errors=True, **opts
        )
        total_rows = raw.height if exact else pl.scan_csv(path, infer_schema=False, **opts).select(pl.len()).collect().item()
    except pl.exceptions.PolarsError as e:
        raise DatasetError(f"unreadable {fmt}: {str(e).splitlines()[0]}") from None

    df = clean_frame(raw, drop_empty_columns=exact)
    notes = []
    dropped = [c for c in raw.columns if c not in df.columns]
    if dropped:
        notes.append(f"dropped {len(dropped)} empty column(s): {', '.join(dropped)}")
    schema = {
        c: _DTYPE_NAMES.get(str(typed.schema[c]), str(typed.schema[c]).lower()) + ("?" if df[c].null_count() else "")
        for c in df.columns
    }
    text = df.write_csv().rstrip("\n") if df.width else ""
    tokens = count_tokens(text)
    if not exact:
        notes.append(f"tokens estimated from first {df.height} rows")
    return Profile(
        format=fmt,
        size_bytes=size,
        token_count=tokens if exact else _scale(tokens, total_rows, df.height),
        tokens_exact=exact,
        record_count=df.height if exact else total_rows,
        records_exact=True,
        schema=schema,
        samples=[{k: v for k, v in row.items() if v is not None} for row in df.head(2).to_dicts()],
        text=text if exact else None,
        notes=notes,
    )


# --- email / HTML / text / PDF -----------------------------------------------------


def _profile_eml(path: Path, size: int) -> Profile:
    email = parse_email(path.read_bytes())
    text = email.to_text()
    schema: dict[str, Any] = {"headers": list(email.headers), "body": email.body_source}
    if email.attachments:
        schema["attachments"] = [a["filename"] for a in email.attachments]
    return Profile(
        format="eml",
        size_bytes=size,
        token_count=count_tokens(text),
        tokens_exact=True,
        record_count=1,
        records_exact=True,
        schema=schema,
        samples=[text] if text else [],
        text=text,
    )


_TITLE = re.compile(r"<title[^>]*>(.*?)</title>", re.IGNORECASE | re.DOTALL)


def _profile_html(path: Path, size: int) -> Profile:
    exact = size <= config.FULL_SCAN_MAX_BYTES
    data = path.read_bytes() if exact else _read_head(path, config.SAMPLE_BYTES)
    raw = _decode(data) if exact else data.decode("utf-8", errors="ignore")
    text = html_to_text(raw)
    tokens = count_tokens(text)
    title = _TITLE.search(raw)
    return Profile(
        format="html",
        size_bytes=size,
        token_count=tokens if exact else _scale(tokens, size, len(data)),
        tokens_exact=exact,
        record_count=1,
        records_exact=True,
        schema={"title": normalize_text(title.group(1), collapse_indent=True)} if title else None,
        samples=[text] if text else [],
        text=text if exact else None,
        notes=[] if exact else ["tokens estimated from the first part of the document"],
    )


def _profile_txt(path: Path, size: int) -> Profile:
    exact = size <= config.FULL_SCAN_MAX_BYTES
    data = path.read_bytes() if exact else _head_lines(path)
    text = normalize_text(_decode(data))
    tokens = count_tokens(text)
    lines = sum(1 for line in text.split("\n") if line.strip())
    return Profile(
        format="txt",
        size_bytes=size,
        token_count=tokens if exact else _scale(tokens, size, len(data)),
        tokens_exact=exact,
        record_count=lines if exact else _scale(lines, size, len(data)),
        records_exact=exact,
        samples=[p for p in text.split("\n\n") if p.strip()][:2],
        text=text if exact else None,
        notes=[] if exact else ["line and token counts estimated from the head of the file"],
    )


def _profile_pdf(path: Path, size: int) -> Profile:
    try:
        reader = PdfReader(path)
        if reader.is_encrypted and not reader.decrypt(""):
            raise DatasetError("PDF is password-protected")
        page_count = len(reader.pages)
        read = min(page_count, config.PDF_SAMPLE_PAGES)
        pages = [normalize_text(reader.pages[i].extract_text() or "") for i in range(read)]
        title = (reader.metadata or {}).get("/Title")
    except DatasetError:
        raise
    except Exception as e:  # pypdf raises a wide variety of errors on malformed files
        raise DatasetError(f"unreadable PDF: {e}") from None
    pages = [p for p in pages if p]
    text = "\n\n".join(pages)
    tokens = count_tokens(text)
    exact = read == page_count
    notes = [] if text else ["no extractable text layer (scanned PDF? needs OCR)"]
    if not exact:
        notes.append(f"tokens estimated from first {read} pages")
    schema: dict[str, Any] = {"pages": page_count}
    if title:
        schema["title"] = str(title)
    return Profile(
        format="pdf",
        size_bytes=size,
        token_count=tokens if exact else _scale(tokens, page_count, read),
        tokens_exact=exact,
        record_count=page_count,
        records_exact=True,
        schema=schema,
        samples=pages[:2],
        text=text if exact else None,
        notes=notes,
    )


# --- directories -------------------------------------------------------------------


def _list_dataset_files(root: Path) -> tuple[list[tuple[Path, str]], int]:
    """Supported files under ``root`` in deterministic order, skipping hidden entries."""
    files: list[tuple[Path, str]] = []
    skipped = 0
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
        for name in sorted(filenames):
            if name.startswith("."):
                continue
            file_path = Path(dirpath) / name
            try:
                fmt = detect_format(file_path)
            except OSError:
                fmt = None
            if fmt is None:
                skipped += 1
            else:
                files.append((file_path, fmt))
    return files, skipped


def _profile_directory(root: Path) -> Profile:
    files, skipped = _list_dataset_files(root)
    if not files:
        raise DatasetError("directory contains no supported dataset files")

    profiled: list[tuple[Path, Profile]] = []
    failed = 0
    tokens = 0
    for file_path, fmt in files:
        if len(profiled) + failed >= config.DIR_MAX_PROFILED_FILES:
            break
        if tokens >= config.FULL_TEXT_TOKEN_THRESHOLD and len(profiled) >= config.DIR_MIN_PROFILED_FILES:
            break  # already too big to inline; extrapolate the rest instead of cleaning it
        try:
            profile = profile_file(file_path, fmt)
        except DatasetError:
            failed += 1
            continue
        profiled.append((file_path, profile))
        tokens += profile.token_count
    remaining = files[len(profiled) + failed :]
    records = sum(p.record_count or 0 for _, p in profiled)
    if remaining:
        tokens, records = _extrapolate_directory(profiled, remaining, tokens, records)

    exact = not remaining and not failed and all(p.tokens_exact and p.records_exact for _, p in profiled)
    text = None
    if exact:
        text = "\n\n".join(f"### {fp.relative_to(root)}\n{p.text}" for fp, p in profiled)
        tokens = count_tokens(text)

    schema: dict[str, Any] = {"files": len(files), "by_format": dict(Counter(fmt for _, fmt in files))}
    if skipped:
        schema["unsupported_files"] = skipped
    samples = []
    for fp, p in profiled[:2]:
        first = p.samples[0] if p.samples else ""
        samples.append(f"{fp.relative_to(root)}: {first if isinstance(first, str) else dumps_compact(first)}")
    return Profile(
        format="directory",
        size_bytes=sum(fp.stat().st_size for fp, _ in files),
        token_count=tokens,
        tokens_exact=exact,
        record_count=records,
        records_exact=exact,
        schema=schema,
        samples=samples,
        text=text,
        notes=[f"{failed} file(s) could not be parsed"] if failed else [],
    )


def _extrapolate_directory(
    profiled: list[tuple[Path, Profile]], remaining: list[tuple[Path, str]], tokens: int, records: int
) -> tuple[int, int]:
    """Estimate unprofiled files from per-format tokens/byte and records/file seen so far."""
    stats: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0, 0])  # tokens, bytes, records, files
    for _, p in profiled:
        s = stats[p.format]
        s[0] += p.token_count
        s[1] += p.size_bytes
        s[2] += p.record_count or 0
        s[3] += 1
    total_bytes = sum(s[1] for s in stats.values())
    overall_ratio = tokens / total_bytes if total_bytes else 0.25
    overall_records = records / len(profiled) if profiled else 1
    for file_path, fmt in remaining:
        s = stats.get(fmt)
        ratio = s[0] / s[1] if s and s[1] else overall_ratio
        per_file = s[2] / s[3] if s else overall_records
        tokens += round(file_path.stat().st_size * ratio)
        records += round(per_file)
    return tokens, records


_HANDLERS: dict[str, Callable[[Path, int], Profile]] = {
    "json": _profile_json,
    "jsonl": _profile_jsonl,
    "csv": lambda p, s: _profile_delimited(p, s, ","),
    "tsv": lambda p, s: _profile_delimited(p, s, "\t"),
    "eml": _profile_eml,
    "html": _profile_html,
    "txt": _profile_txt,
    "pdf": _profile_pdf,
}
