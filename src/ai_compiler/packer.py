"""Deterministic record splitter and tiktoken bin-packer for ``batch_compile``.

Two stages:

1. ``split_dataset(path)`` reads and cleans *every* record (no sampling) with the same cleaners
   ``inspect_dataset`` uses, and exact-counts each one with tiktoken.
2. ``pack(dataset, slice_tokens=None, max_records_per_slice=None)`` bins the records, in source
   order, into slices that respect a token budget and a records-per-slice cap. Both are
   auto-tuned from record density unless overridden.

Record boundaries are never broken:

- Rows (JSON array elements, JSON Lines, CSV/TSV rows) are atomic. A row bigger than a whole
  slice gets a slice of its own, flagged ``oversized``.
- A top-level JSON object with no record array is one record. If it can't fit a slice, it is
  split between top-level keys, never inside a value.
- Documents (.txt/.md/.log, .html, .pdf, .eml) stay whole when they fit a slice. A document
  bigger than a slice starts a fresh slice and continues across as few slices as possible, cut
  at page, then paragraph, then line boundaries. Only text with no line break left to cut at
  is cut at token boundaries. Email headers are repeated above every continuation.

Each slice repeats what its rows need to be read on their own: the CSV header, and the JSON
wrapper object around a record array (unless that wrapper is large). In a directory, every
section is labelled with the file's relative path.

Each slice's ``tokens`` is the exact tiktoken count of its ``text``. Every slice is within the
budget except a single row or JSON value that alone exceeds it. The same input and arguments
always produce byte-identical slices.
"""

import csv
import hashlib
import io
import json
import logging
import math
import statistics
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path

import polars as pl
from pypdf import PdfReader

from ai_compiler import config
from ai_compiler.cleaners import (
    clean_frame,
    decode_bytes,
    dumps_compact,
    find_records,
    html_to_text,
    is_empty,
    normalize_text,
    parse_email,
    prune_json,
)
from ai_compiler.formats import detect_format, list_dataset_files
from ai_compiler.profilers import DatasetError
from ai_compiler.tokens import count_tokens, count_tokens_batch, split_by_tokens

logger = logging.getLogger(__name__)

# Rows of one source are joined by a newline; sections from different sources by a blank line.
_RECORD_SEP = "\n"
_SECTION_SEP = "\n\n"
# Stands in for the record array inside a repeated JSON wrapper object.
_RECORDS_PLACEHOLDER = "<records below, one per line>"
# Room left when cutting oversized document text, for seams where token counts don't add up exactly.
_CUT_MARGIN = 8
_MAX_NOTES = 20


# --- data model ----------------------------------------------------------------------


@dataclass(frozen=True)
class Atom:
    """The smallest unit the packer places: a row, a JSON key, a page, or a paragraph."""

    text: str
    tokens: int
    locator: str  # e.g. "row 12", "$[3]", "$.users", "p.4", "¶7", "p.4 ¶2 line 3"
    sep: str = ""  # joins this atom to the previous atom of the same record


@dataclass
class Record:
    """One record. Rows have a single atom; documents and JSON objects may have many."""

    locator: str
    atoms: list[Atom]
    tokens: int
    whole_text: str | None = None  # how the record renders whole, if not its atoms joined
    context: str | None = None  # repeated above each continuation fragment (email headers)
    narrative: bool = False  # oversized atoms may be cut at paragraph / line / token boundaries

    @property
    def text(self) -> str:
        return self.whole_text if self.whole_text is not None else _join_atoms(self.atoms)


@dataclass
class Source:
    """One file's records."""

    name: str  # path relative to the dataset root (the file name for a single file)
    format: str
    records: list[Record]
    preamble: str | None = None  # CSV header or JSON wrapper, repeated in every slice section
    preamble_required: bool = False  # rows can't be read without it (CSV header)


@dataclass
class Dataset:
    path: str
    format: str  # a file format, or "directory"
    sources: list[Source]
    notes: list[str] = field(default_factory=list)

    @property
    def record_count(self) -> int:
        return sum(len(s.records) for s in self.sources)


@dataclass(frozen=True)
class Span:
    """A contiguous run of one source inside a slice.

    For whole records, ``first``/``last`` are record locators (``row 1``..``row 25``). For a
    fragment of a split record (``partial``), they are locators inside it (``p.3``..``p.7``).
    """

    source: str
    first: str
    last: str
    partial: bool = False


@dataclass
class Slice:
    index: int
    text: str
    tokens: int  # exact tiktoken count of ``text``
    records: int  # records wholly or partly in this slice
    spans: list[Span]
    oversized: bool = False  # a single row/value exceeds the budget on its own


@dataclass
class PackResult:
    format: str
    slice_tokens: int
    max_records_per_slice: int
    density: str  # "dense", "medium", or "long": the data's tier, even when overrides are passed
    median_record_tokens: int
    record_count: int
    slices: list[Slice]
    notes: list[str] = field(default_factory=list)

    @property
    def total_tokens(self) -> int:
        return sum(s.tokens for s in self.slices)


# --- public API ----------------------------------------------------------------------


def pack_dataset(
    path: str | Path, slice_tokens: int | None = None, max_records_per_slice: int | None = None
) -> PackResult:
    """Split and pack ``path`` (a file or a directory) in one call."""
    return pack(split_dataset(path), slice_tokens=slice_tokens, max_records_per_slice=max_records_per_slice)


def split_dataset(path: str | Path) -> Dataset:
    """Read, clean, and token-count every record under ``path``."""
    target = Path(path).expanduser()
    if not target.exists():
        raise DatasetError(f"path not found: {path}")
    fmt = detect_format(target)
    if fmt is None:
        raise DatasetError(f"unsupported binary file: {target.name}")
    if fmt == "directory":
        return _split_directory(target)
    notes: list[str] = []
    source = _split_file(target, fmt, target.name, notes)
    if not source.records:
        notes.append("no records after cleaning")
    return Dataset(path=str(target), format=source.format, sources=[source], notes=notes)


def auto_slice_tokens(median_record_tokens: int) -> tuple[int, str]:
    """Slice budget and density label for a dataset whose median record has this many tokens."""
    if median_record_tokens <= config.DENSE_RECORD_TOKENS:
        return config.DENSE_SLICE_TOKENS, "dense"
    if median_record_tokens <= config.LONG_RECORD_TOKENS:
        return config.DEFAULT_SLICE_TOKENS, "medium"
    room = math.ceil(median_record_tokens * config.NARRATIVE_RECORDS_PER_SLICE / 1_000) * 1_000
    return min(config.NARRATIVE_SLICE_TOKENS, max(config.DEFAULT_SLICE_TOKENS, room)), "long"


def auto_max_records(density: str) -> int:
    """Records-per-slice cap for a density tier: dense short records share bigger slices."""
    return config.DENSE_MAX_RECORDS_PER_SLICE if density == "dense" else config.MAX_RECORDS_PER_SLICE


def pack(
    dataset: Dataset, slice_tokens: int | None = None, max_records_per_slice: int | None = None
) -> PackResult:
    """Bin ``dataset``'s records, in order, into token-budgeted slices."""
    _check_override("slice_tokens", slice_tokens, config.MIN_SLICE_TOKENS)
    _check_override("max_records_per_slice", max_records_per_slice, 1)

    sizes = [r.tokens for s in dataset.sources for r in s.records]
    median = statistics.median_low(sizes) if sizes else 0
    auto_budget, density = auto_slice_tokens(median)
    budget = slice_tokens if slice_tokens is not None else auto_budget
    cap = max_records_per_slice if max_records_per_slice is not None else auto_max_records(density)

    packer = _Packer(dataset, budget, cap)
    for si, source in enumerate(dataset.sources):
        for ri, record in enumerate(source.records):
            packer.add(si, ri, record)
    packer.close()

    result = PackResult(
        format=dataset.format,
        slice_tokens=budget,
        max_records_per_slice=cap,
        density=density,
        median_record_tokens=median,
        record_count=len(sizes),
        slices=packer.slices,
        notes=_cap_notes(dataset.notes + packer.notes),
    )
    # Telemetry only: never the payload itself.
    digest = hashlib.sha256()
    for s in result.slices:
        digest.update(hashlib.sha256(s.text.encode()).digest())
    logger.info(
        "pack format=%s records=%d slices=%d slice_tokens=%d density=%s tokens=%d oversized=%d sha256=%s",
        result.format,
        result.record_count,
        len(result.slices),
        budget,
        density,
        result.total_tokens,
        sum(s.oversized for s in result.slices),
        digest.hexdigest()[:12],
    )
    return result


def _check_override(name: str, value: int | None, minimum: int) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {value}")


def _cap_notes(notes: list[str]) -> list[str]:
    if len(notes) <= _MAX_NOTES:
        return notes
    return notes[: _MAX_NOTES - 1] + [f"... and {len(notes) - _MAX_NOTES + 1} more"]


# --- splitting -----------------------------------------------------------------------


def _split_directory(root: Path) -> Dataset:
    files, skipped = list_dataset_files(root)
    if not files:
        raise DatasetError("directory contains no supported dataset files")
    notes: list[str] = []
    if skipped:
        notes.append(f"skipped {skipped} unsupported file(s)")
    sources = []
    for file_path, fmt in files:
        name = file_path.relative_to(root).as_posix()
        try:
            source = _split_file(file_path, fmt, name, notes)
        except DatasetError as e:
            notes.append(f"{name}: skipped ({e})")
            continue
        if source.records:
            sources.append(source)
        else:
            notes.append(f"{name}: no records after cleaning")
    return Dataset(path=str(root), format="directory", sources=sources, notes=notes)


def _split_file(path: Path, fmt: str, name: str, notes: list[str]) -> Source:
    splitter = _SPLITTERS.get(fmt)
    if splitter is None:
        raise DatasetError(f"unsupported format: {fmt}")
    try:
        return splitter(path, name, notes)
    except OSError as e:
        raise DatasetError(f"cannot read {path.name}: {e.strerror or e}") from None


def _rows(fmt: str, name: str, items: list[tuple[str, str]], **source_kwargs) -> Source:
    """A source of atomic rows from ``(locator, text)`` pairs."""
    counts = count_tokens_batch([text for _, text in items])
    records = [Record(loc, [Atom(text, n, loc)], n) for (loc, text), n in zip(items, counts, strict=True)]
    return Source(name, fmt, records, **source_kwargs)


def _atoms(items: list[tuple[str, str]], sep: str) -> list[Atom]:
    counts = count_tokens_batch([text for _, text in items])
    return [Atom(text, n, loc, sep) for (loc, text), n in zip(items, counts, strict=True)]


def _document_record(atoms: list[Atom], *, locator: str = "document", context: str | None = None) -> Record:
    tokens = sum(a.tokens for a in atoms) + sum(_sep_tokens(a.sep) for a in atoms[1:])
    return Record(locator, atoms, tokens, context=context, narrative=True)


def _paragraphs(text: str, prefix: str = "") -> list[tuple[str, str]]:
    # normalize_text squeezes blank runs to one blank line, so "\n\n" is the paragraph boundary
    # and joining the paragraphs back with it reproduces the text exactly.
    return [(f"{prefix}¶{i}", p) for i, p in enumerate(text.split("\n\n"), 1)] if text else []


# JSON / JSON Lines


def _split_json(path: Path, name: str, notes: list[str]) -> Source:
    raw = decode_bytes(path.read_bytes())
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        if e.msg == "Extra data":  # several top-level values: it's really JSON Lines
            notes.append(f"{name}: multiple top-level values; split as JSON Lines")
            return _jsonl_source(raw, name, notes)
        raise DatasetError(f"invalid JSON: {e.msg} (line {e.lineno}, column {e.colno})") from None

    if not isinstance(data, (dict, list)):  # a bare scalar
        return _rows("json", name, [] if is_empty(data) else [("$", dumps_compact(prune_json(data)))])
    if isinstance(data, dict) and find_records(data)[1] is None:
        return Source(name, "json", _json_object_records(data))
    records, key = find_records(data)
    prefix = "$" if key is None else f"$.{key}"
    items = []
    for i, value in enumerate(records):  # locators keep the original index, before pruning
        cleaned = prune_json(value)
        if not is_empty(cleaned):
            items.append((f"{prefix}[{i}]", dumps_compact(cleaned)))
    preamble = None
    if key is not None:  # repeat the wrapper (minus the records) so each slice keeps its context
        envelope = {}
        for k, v in data.items():
            if k == key:
                envelope[k] = _RECORDS_PLACEHOLDER
            elif not is_empty(pruned := prune_json(v)):
                envelope[k] = pruned
        if len(envelope) > 1:
            preamble = dumps_compact(envelope)
    return _rows("json", name, items, preamble=preamble)


def _json_object_records(data: dict) -> list[Record]:
    """A top-level object with no record array: one record, divisible between top-level keys."""
    cleaned = prune_json(data)
    if is_empty(cleaned):
        return []
    whole = dumps_compact(cleaned)
    if len(cleaned) == 1:
        n = count_tokens(whole)
        return [Record("$", [Atom(whole, n, "$")], n)]
    atoms = _atoms([(f"$.{k}", dumps_compact({k: v})) for k, v in cleaned.items()], _RECORD_SEP)
    return [Record("$", atoms, count_tokens(whole), whole_text=whole)]


def _split_jsonl(path: Path, name: str, notes: list[str]) -> Source:
    return _jsonl_source(decode_bytes(path.read_bytes()), name, notes)


def _jsonl_source(text: str, name: str, notes: list[str]) -> Source:
    items = []
    invalid = 0
    for lineno, line in enumerate(text.split("\n"), 1):
        if not line.strip():
            continue
        try:
            cleaned = prune_json(json.loads(line))
        except json.JSONDecodeError:
            invalid += 1
            continue
        if not is_empty(cleaned):
            items.append((f"line {lineno}", dumps_compact(cleaned)))
    if invalid:
        notes.append(f"{name}: skipped {invalid} invalid JSON line(s)")
    return _rows("jsonl", name, items)


# CSV / TSV

_ROW_INDEX = "__ai_compiler_row__"


def _split_delimited(path: Path, name: str, notes: list[str], fmt: str) -> Source:
    separator = "\t" if fmt == "tsv" else ","
    try:
        raw = pl.read_csv(
            path,
            separator=separator,
            encoding="utf8-lossy",
            truncate_ragged_lines=True,
            raise_if_empty=False,
            infer_schema=False,  # every cell stays the exact source string
        )
    except pl.exceptions.PolarsError as e:
        raise DatasetError(f"unreadable {fmt}: {str(e).splitlines()[0]}") from None
    if raw.width == 0:
        return Source(name, fmt, [])
    # The row index keeps original row numbers for locators; it also means clean_frame's
    # all-null-row filter never fires, so blank rows are dropped below instead.
    df = clean_frame(raw.with_row_index(_ROW_INDEX))
    columns = [c for c in df.columns if c != _ROW_INDEX]
    dropped = [c for c in raw.columns if c not in df.columns]
    if dropped:
        notes.append(f"{name}: dropped {len(dropped)} empty column(s): {', '.join(dropped)}")
    if not columns:
        return Source(name, fmt, [])
    df = df.filter(~pl.all_horizontal(pl.col(columns).is_null()))

    buffer = io.StringIO()
    writer = csv.writer(buffer, delimiter=separator, lineterminator="\n")

    def to_line(values) -> str:
        buffer.seek(0)
        buffer.truncate()
        writer.writerow(values)
        return buffer.getvalue()[:-1]

    items = [(f"row {row[0] + 1}", to_line(row[1:])) for row in df.select(_ROW_INDEX, *columns).iter_rows()]
    return _rows(fmt, name, items, preamble=to_line(columns), preamble_required=True)


# Documents


def _split_txt(path: Path, name: str, notes: list[str]) -> Source:
    text = normalize_text(decode_bytes(path.read_bytes()))
    return Source(name, "txt", [_document_record(_atoms(_paragraphs(text), "\n\n"))] if text else [])


def _split_html(path: Path, name: str, notes: list[str]) -> Source:
    text = html_to_text(decode_bytes(path.read_bytes()))
    return Source(name, "html", [_document_record(_atoms(_paragraphs(text), "\n\n"))] if text else [])


def _split_eml(path: Path, name: str, notes: list[str]) -> Source:
    email = parse_email(path.read_bytes())
    header = email.header_text()
    items = ([("headers", header)] if header else []) + _paragraphs(email.body)
    if not items:
        return Source(name, "eml", [])
    record = _document_record(_atoms(items, "\n\n"), locator="message", context=header or None)
    return Source(name, "eml", [record])


def _split_pdf(path: Path, name: str, notes: list[str]) -> Source:
    try:
        reader = PdfReader(path)
        if reader.is_encrypted and not reader.decrypt(""):
            raise DatasetError("PDF is password-protected")
        pages = [normalize_text(page.extract_text() or "") for page in reader.pages]
    except DatasetError:
        raise
    except Exception as e:  # pypdf raises a wide variety of errors on malformed files
        raise DatasetError(f"unreadable PDF: {e}") from None
    items = [(f"p.{i}", text) for i, text in enumerate(pages, 1) if text]
    if not items:
        notes.append(f"{name}: no extractable text layer (scanned PDF? needs OCR)")
        return Source(name, "pdf", [])
    return Source(name, "pdf", [_document_record(_atoms(items, "\n\n"))])


_SPLITTERS: dict[str, Callable[[Path, str, list[str]], Source]] = {
    "json": _split_json,
    "jsonl": _split_jsonl,
    "csv": lambda p, n, notes: _split_delimited(p, n, notes, "csv"),
    "tsv": lambda p, n, notes: _split_delimited(p, n, notes, "tsv"),
    "eml": _split_eml,
    "html": _split_html,
    "txt": _split_txt,
    "pdf": _split_pdf,
}


# --- packing -------------------------------------------------------------------------


def _sep_tokens(sep: str) -> int:
    return 1 if sep else 0  # "\n" and "\n\n" are one token each in the supported encodings


def _join_atoms(atoms: list[Atom]) -> str:
    if not atoms:
        return ""
    return atoms[0].text + "".join(a.sep + a.text for a in atoms[1:])


def _refine(atoms: list[Atom], limit: int) -> list[Atom]:
    """Cut atoms over ``limit`` tokens at paragraph, then line, then token boundaries.

    Joining the result reproduces the original text exactly.
    """
    out: list[Atom] = []
    for atom in atoms:
        out.extend(_refine_atom(atom, limit))
    return out


def _refine_atom(atom: Atom, limit: int) -> list[Atom]:
    if atom.tokens <= limit:
        return [atom]
    for sep, label in (("\n\n", "¶"), ("\n", "line ")):
        parts = atom.text.split(sep)
        if len(parts) > 1:
            pieces = _atoms([(f"{atom.locator} {label}{i}", p) for i, p in enumerate(parts, 1)], sep)
            pieces[0] = replace(pieces[0], sep=atom.sep)
            return _refine(pieces, limit)
    chunks = split_by_tokens(atom.text, limit)
    pieces = _atoms([(f"{atom.locator} part {i}", c) for i, c in enumerate(chunks, 1)], "")
    pieces[0] = replace(pieces[0], sep=atom.sep)
    return pieces


@dataclass(frozen=True)
class _Placed:
    src: int  # source index
    rec: int  # record index within the source
    pos: int  # atom index within the record's (possibly refined) atom list
    count: int  # length of that list
    atom: Atom


class _Packer:
    """Order-preserving greedy packer.

    Placement uses additive token estimates. Every closed slice is rendered and counted exactly;
    a slice that the estimate let run over the budget is cut back at the largest atom prefix that
    fits, and the rest moves to the following slice.
    """

    def __init__(self, dataset: Dataset, budget: int, cap: int) -> None:
        self.dataset = dataset
        self.budget = budget
        self.cap = cap
        self.multi = dataset.format == "directory"
        self.notes: list[str] = []
        self.preambles = [self._preamble(s) for s in dataset.sources]
        heads = [self._head(si, continued=False) for si in range(len(dataset.sources))]
        self.head_tokens = [n + (1 if n else 0) for n in count_tokens_batch(heads)]
        self.contexts: dict[tuple[int, int], tuple[str, int]] = {}
        self.slices: list[Slice] = []
        self.items: list[_Placed] = []
        self.estimate = 0
        self.records = 0

    def _preamble(self, source: Source) -> str | None:
        if source.preamble is None:
            return None
        if source.preamble_required or count_tokens(source.preamble) <= self.budget // 8:
            return source.preamble
        self.notes.append(f"{source.name}: wrapper object too large to repeat in every slice; omitted")
        return None

    def _head(self, si: int, *, continued: bool) -> str:
        lines = []
        if self.multi:
            lines.append(f"### {self.dataset.sources[si].name}" + (" (continued)" if continued else ""))
        if self.preambles[si]:
            lines.append(self.preambles[si])
        return "\n".join(lines)

    # placement

    def add(self, si: int, ri: int, record: Record) -> None:
        fits_fresh = self.head_tokens[si] + record.tokens <= self.budget
        if fits_fresh or (len(record.atoms) == 1 and not record.narrative):
            self._add_whole(si, ri, record)
        else:
            self._add_split(si, ri, record)

    def _add_whole(self, si: int, ri: int, record: Record) -> None:
        n = len(record.atoms)
        placed = [_Placed(si, ri, pos, n, atom) for pos, atom in enumerate(record.atoms)]
        cost = self._lead_cost(si, ri, None) + record.tokens
        if self.items and (self.records >= self.cap or not self._has_room(cost, placed)):
            self.close()
            cost = self._lead_cost(si, ri, None) + record.tokens
        self.records += 1
        self.items.extend(placed)
        self.estimate += cost

    def _add_split(self, si: int, ri: int, record: Record) -> None:
        context_tokens = 0
        if record.context:
            n = count_tokens(record.context)
            if n <= self.budget // 4:
                self.contexts[(si, ri)] = (record.context, n)
                context_tokens = n + 1
        atoms = record.atoms
        if record.narrative:
            limit = self.budget - self.head_tokens[si] - context_tokens - _CUT_MARGIN
            atoms = _refine(atoms, max(limit, self.budget // 2))
        self.close()  # a record too big for one slice starts a fresh one
        n = len(atoms)
        for pos, atom in enumerate(atoms):
            placed = _Placed(si, ri, pos, n, atom)
            cost = self._lead_cost(si, ri, atom) + atom.tokens
            if self.items and not self._has_room(cost, [placed]):
                self.close()
                cost = self._lead_cost(si, ri, atom) + atom.tokens
            if not self.items:
                self.records += 1
                if pos > 0 and (si, ri) in self.contexts:
                    cost += self.contexts[(si, ri)][1] + 1
            self.items.append(placed)
            self.estimate += cost

    def _has_room(self, cost: int, placed: list[_Placed]) -> bool:
        """Whether ``placed`` (estimated at ``cost`` tokens) still fits the open slice.

        The additive estimate overcounts by up to about a token per seam (tokens merge across
        separators), so a near miss is settled by rendering and counting exactly.
        """
        overshoot = self.estimate + cost - self.budget
        if overshoot <= 0:
            return True
        if overshoot > len(self.items) + 2:
            return False
        exact = count_tokens(self._render(self.items + placed)[0])
        if exact > self.budget:
            return False
        self.estimate = exact - cost  # the caller adds ``cost`` back
        return True

    def _lead_cost(self, si: int, ri: int, atom: Atom | None) -> int:
        """Tokens for whatever precedes the next item: section header or separator."""
        if not self.items:
            return self.head_tokens[si]
        last = self.items[-1]
        if last.src != si:
            return 1 + self.head_tokens[si]
        if last.rec != ri:
            return 1
        return _sep_tokens(atom.sep) if atom is not None else 0

    # closing and rendering

    def close(self) -> None:
        items = self.items
        self.items, self.estimate, self.records = [], 0, 0
        while items:
            k = len(items)
            text, spans, records = self._render(items)
            tokens = count_tokens(text)
            if tokens > self.budget and k > 1:
                k, text, spans, records, tokens = self._largest_fitting_prefix(items)
            self.slices.append(
                Slice(
                    index=len(self.slices),
                    text=text,
                    tokens=tokens,
                    records=records,
                    spans=spans,
                    oversized=tokens > self.budget,
                )
            )
            items = items[k:]

    def _largest_fitting_prefix(self, items: list[_Placed]):
        best = None
        lo, hi = 1, len(items) - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            text, spans, records = self._render(items[:mid])
            tokens = count_tokens(text)
            if tokens <= self.budget or mid == 1:
                best = (mid, text, spans, records, tokens)
            if tokens <= self.budget:
                lo = mid + 1
            else:
                hi = mid - 1
        assert best is not None
        return best

    def _render(self, items: list[_Placed]) -> tuple[str, list[Span], int]:
        pieces: list[list[_Placed]] = []
        for item in items:
            if pieces and (pieces[-1][-1].src, pieces[-1][-1].rec) == (item.src, item.rec):
                pieces[-1].append(item)
            else:
                pieces.append([item])

        sections: list[str] = []
        spans: list[Span] = []
        i = 0
        while i < len(pieces):
            si = pieces[i][0].src
            j = i
            while j < len(pieces) and pieces[j][0].src == si:
                j += 1
            run = pieces[i:j]
            head = self._head(si, continued=run[0][0].pos > 0)
            bodies = [self._piece_text(p) for p in run]
            sections.append(_RECORD_SEP.join(([head] if head else []) + bodies))
            for piece in run:
                self._add_span(spans, piece)
            i = j
        return _SECTION_SEP.join(sections), spans, len(pieces)

    def _piece_text(self, piece: list[_Placed]) -> str:
        first = piece[0]
        record = self.dataset.sources[first.src].records[first.rec]
        if first.pos == 0 and piece[-1].pos == first.count - 1:
            return record.text
        body = _join_atoms([p.atom for p in piece])
        context = self.contexts.get((first.src, first.rec)) if first.pos > 0 else None
        return f"{context[0]}\n\n{body}" if context else body

    def _add_span(self, spans: list[Span], piece: list[_Placed]) -> None:
        first = piece[0]
        source = self.dataset.sources[first.src]
        record = source.records[first.rec]
        whole = first.pos == 0 and piece[-1].pos == first.count - 1
        if not whole:
            spans.append(Span(source.name, first.atom.locator, piece[-1].atom.locator, partial=True))
        elif spans and spans[-1].source == source.name and not spans[-1].partial:
            spans[-1] = replace(spans[-1], last=record.locator)
        else:
            spans.append(Span(source.name, record.locator, record.locator))
