"""Deterministic noise stripping. Pure functions over in-memory data, no I/O.

These are shared by ``inspect_dataset`` (on samples / small files) and, from
Step 2, by the ``batch_compile`` pre-packer, so output must be stable:
the same input always yields byte-identical cleaned text.
"""

import json
import re
from dataclasses import dataclass, field
from email import policy
from email.message import EmailMessage
from email.parser import BytesParser
from typing import Any

import polars as pl
import polars.selectors as cs
from bs4 import BeautifulSoup, Comment

# --- plain text ----------------------------------------------------------------


def decode_bytes(data: bytes) -> str:
    """UTF-8 (BOM stripped), falling back to cp1252 for legacy files."""
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1252", errors="replace")


# Zero-width / bidi / BOM characters and C0 controls other than \t and \n.
_INVISIBLE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f​-‏‪-‮⁠﻿­]")
_INLINE_SPACE = re.compile(r"[ \t  -   　]+")
_BLANK_RUNS = re.compile(r"\n{3,}")


def normalize_text(text: str, *, collapse_indent: bool = False) -> str:
    """Normalise newlines, drop invisible characters, trim trailing space, and squeeze blank runs.

    Leading indentation is kept unless ``collapse_indent`` is set (HTML-derived text has
    no meaningful indentation; logs and markdown may).
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace(" ", "\n").replace(" ", "\n\n")
    text = _INVISIBLE.sub("", text)
    lines = []
    for line in text.split("\n"):
        if collapse_indent:
            line = _INLINE_SPACE.sub(" ", line).strip()
        else:
            indent_len = len(line) - len(line.lstrip(" \t"))
            rest = _INLINE_SPACE.sub(" ", line[indent_len:]).rstrip()
            line = line[:indent_len] + rest if rest else ""  # whitespace-only lines are blank
        lines.append(line)
    return _BLANK_RUNS.sub("\n\n", "\n".join(lines)).strip("\n")


# --- HTML ----------------------------------------------------------------------

_DROP_TAGS = ["script", "style", "head", "noscript", "template", "svg", "iframe", "object", "embed", "img", "picture", "video", "audio", "canvas", "map", "form", "button", "input", "select", "textarea"]
# Line tags end a line; block tags also start one (so consecutive blocks get a blank line between them).
_LINE_TAGS = {"br", "tr", "li", "dt", "dd"}
_BLOCK_TAGS = ["p", "div", "br", "hr", "tr", "li", "dt", "dd", "h1", "h2", "h3", "h4", "h5", "h6", "table", "thead", "tbody", "ul", "ol", "dl", "section", "article", "header", "footer", "nav", "aside", "main", "blockquote", "pre", "address", "figure", "figcaption", "center"]
_HTML_WHITESPACE = re.compile(r"\s+")
_HIDDEN_STYLE = re.compile(r"display\s*:\s*none|visibility\s*:\s*hidden|mso-hide\s*:\s*all", re.IGNORECASE)
_LOOKS_LIKE_HTML = re.compile(r"<\s*(html|body|p|div|br|span|a|table|td|ul|li|h[1-6]|strong|em|b|i)\b[^>]*>", re.IGNORECASE)


def html_to_text(html: str) -> str:
    """Strip markup, scripts, styles, comments, media, and hidden elements; keep readable text."""
    soup = BeautifulSoup(html, "html.parser")
    for comment in soup.find_all(string=lambda s: isinstance(s, Comment)):
        comment.extract()
    for tag in soup.find_all(_DROP_TAGS):
        if not tag.decomposed:
            tag.decompose()
    for tag in soup.find_all(style=_HIDDEN_STYLE):
        if not tag.decomposed:
            tag.decompose()
    for tag in soup.find_all(attrs={"hidden": True}):
        if not tag.decomposed:
            tag.decompose()
    # Source whitespace is not layout (browsers collapse it); our inserted newlines below are.
    for node in soup.find_all(string=True):
        if node.find_parent("pre") is None:
            collapsed = _HTML_WHITESPACE.sub(" ", node)
            if collapsed != node:
                node.replace_with(collapsed)
    for tag in soup.find_all(["td", "th"]):
        tag.insert_after(" ")
    for tag in soup.find_all(_BLOCK_TAGS):
        tag.insert_after("\n")
        if tag.name not in _LINE_TAGS:
            tag.insert_before("\n")
    return normalize_text(soup.get_text(), collapse_indent=True)


def looks_like_html(text: str) -> bool:
    return "<" in text and _LOOKS_LIKE_HTML.search(text) is not None


# --- JSON ----------------------------------------------------------------------

def prune_json(value: Any) -> Any:
    """Drop null/empty values recursively, trim strings, and strip HTML embedded in strings.

    ``False`` and ``0`` are data and are kept.
    """
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            cleaned = prune_json(item)
            if not is_empty(cleaned):
                out[key] = cleaned
        return out
    if isinstance(value, list):
        return [c for c in (prune_json(v) for v in value) if not is_empty(c)]
    if isinstance(value, str):
        if looks_like_html(value):
            return html_to_text(value)
        return normalize_text(value, collapse_indent=True) if "\n" in value else _INLINE_SPACE.sub(" ", value).strip()
    return value


def is_empty(value: Any) -> bool:
    return value is None or (isinstance(value, (str, list, dict)) and not value)


def find_records(data: Any) -> tuple[list[Any], str | None]:
    """Locate the record list: a top-level array, or the largest array of objects under a top-level key.

    Returns ``(records, key)``; ``key`` is the top-level key the records sit under, if any. Anything
    else is a single record (or none, if empty).
    """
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


def dumps_compact(value: Any) -> str:
    """Compact, deterministic-for-equal-input JSON (key order preserved, no ASCII escaping)."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


# --- tabular -------------------------------------------------------------------


def clean_frame(df: pl.DataFrame, *, drop_empty_columns: bool = True) -> pl.DataFrame:
    """Trim string cells, turn blank cells into nulls, drop all-null rows and (optionally) all-null columns.

    Pass ``drop_empty_columns=False`` when ``df`` is only a sample: a column empty in the
    sample may hold data further down the file.
    """
    if df.width == 0:
        return df
    df = df.with_columns(cs.string().str.strip_chars())
    df = df.with_columns(pl.when(cs.string() == "").then(None).otherwise(cs.string()).name.keep())
    if drop_empty_columns and df.height:
        df = df.select([c for c in df.columns if df[c].null_count() < df.height])
    if df.width:
        df = df.filter(~pl.all_horizontal(pl.all().is_null()))
    return df


# --- email ---------------------------------------------------------------------

KEPT_EMAIL_HEADERS = ("From", "To", "Cc", "Date", "Subject")


@dataclass
class ParsedEmail:
    headers: dict[str, str]
    body: str
    body_source: str  # "plain", "html", or "none"
    attachments: list[dict[str, Any]] = field(default_factory=list)

    def header_text(self) -> str:
        """Kept headers plus an attachment listing, one per line (empty if there are none)."""
        lines = [f"{k}: {v}" for k, v in self.headers.items()]
        if self.attachments:
            listed = ", ".join(f"{a['filename']} ({a['content_type']}, {a['size_bytes']} B)" for a in self.attachments)
            lines.append(f"Attachments: {listed}")
        return "\n".join(lines)

    def to_text(self) -> str:
        return self.header_text() + ("\n\n" + self.body if self.body else "")


def parse_email(raw: bytes) -> ParsedEmail:
    """Parse an RFC 822 message: keep key headers, the best text body, and attachment metadata only."""
    msg = BytesParser(policy=policy.default).parsebytes(raw)
    assert isinstance(msg, EmailMessage)
    headers = {}
    for name in KEPT_EMAIL_HEADERS:
        value = msg.get(name)
        if value:
            headers[name] = _INLINE_SPACE.sub(" ", str(value)).strip()

    body, source = "", "none"
    part = msg.get_body(preferencelist=("plain", "html"))
    if part is not None:
        content = _part_text(part)
        if part.get_content_subtype() == "html":
            body, source = html_to_text(content), "html"
        else:
            body, source = normalize_text(content), "plain"

    attachments = []
    for att in msg.iter_attachments():
        payload = att.get_payload(decode=True) or b""
        attachments.append(
            {
                "filename": att.get_filename() or "(unnamed)",
                "content_type": att.get_content_type(),
                "size_bytes": len(payload),
            }
        )
    return ParsedEmail(headers=headers, body=body, body_source=source, attachments=attachments)


def _part_text(part: EmailMessage) -> str:
    try:
        content = part.get_content()
    except (LookupError, UnicodeDecodeError):  # unknown/mislabelled charset
        content = (part.get_payload(decode=True) or b"").decode("utf-8", errors="replace")
    return content if isinstance(content, str) else content.decode("utf-8", errors="replace")
