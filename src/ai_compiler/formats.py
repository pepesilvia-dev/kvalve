"""Dataset format detection: by extension first, then by sniffing the file head."""

import os
import re
from pathlib import Path

EXTENSION_FORMATS: dict[str, str] = {
    ".json": "json",
    ".jsonl": "jsonl",
    ".ndjson": "jsonl",
    ".csv": "csv",
    ".tsv": "tsv",
    ".eml": "eml",
    ".html": "html",
    ".htm": "html",
    ".pdf": "pdf",
    ".txt": "txt",
    ".md": "txt",
    ".log": "txt",
}

_SNIFF_BYTES = 4096
_EMAIL_HEADER = re.compile(
    rb"^(Return-Path|Received|From|To|Subject|Date|Message-ID|MIME-Version|Delivered-To):",
    re.IGNORECASE | re.MULTILINE,
)
_HTML_START = re.compile(rb"^\s*(<!doctype html|<html)", re.IGNORECASE)


def detect_format(path: Path) -> str | None:
    """Return a format name, ``"directory"``, or ``None`` for unsupported/binary files."""
    if path.is_dir():
        return "directory"
    fmt = EXTENSION_FORMATS.get(path.suffix.lower())
    if fmt is not None:
        return fmt
    return _sniff(path)


def list_dataset_files(root: Path) -> tuple[list[tuple[Path, str]], int]:
    """Supported files under ``root`` as ``(path, format)`` in deterministic order, skipping hidden
    entries. Also returns how many unsupported files were skipped."""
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


def _sniff(path: Path) -> str | None:
    with path.open("rb") as f:
        head = f.read(_SNIFF_BYTES)
    if not head:
        return "txt"
    if head.startswith(b"%PDF-"):
        return "pdf"
    if b"\x00" in head:  # NUL bytes: binary, not a text dataset
        return None
    stripped = head.lstrip(b"\xef\xbb\xbf \t\r\n")
    if stripped[:1] in (b"{", b"["):
        return "json"
    if _HTML_START.match(head):
        return "html"
    # An email starts with a header block; require two recognisable headers in the first lines.
    header_block = head.split(b"\n\n", 1)[0].split(b"\r\n\r\n", 1)[0]
    if len(_EMAIL_HEADER.findall(header_block)) >= 2:
        return "eml"
    return "txt"

