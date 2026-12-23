import pytest

from ai_compiler.formats import detect_format


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("a.json", "json"),
        ("a.JSONL", "jsonl"),
        ("a.ndjson", "jsonl"),
        ("a.csv", "csv"),
        ("a.tsv", "tsv"),
        ("a.eml", "eml"),
        ("a.htm", "html"),
        ("a.pdf", "pdf"),
        ("a.md", "txt"),
    ],
)
def test_detects_by_extension(tmp_path, name, expected):
    path = tmp_path / name
    path.write_bytes(b"irrelevant")
    assert detect_format(path) == expected


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        (b'\xef\xbb\xbf  [{"a": 1}]', "json"),
        (b"%PDF-1.7\n...", "pdf"),
        (b"<!DOCTYPE html><html><body>x</body></html>", "html"),
        (b"From: a@example.com\nTo: b@example.com\nSubject: hi\n\nbody", "eml"),
        (b"just some notes\nFrom: me", "txt"),
        (b"", "txt"),
        (b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR", None),
    ],
)
def test_sniffs_files_without_known_extension(tmp_path, content, expected):
    path = tmp_path / "export.dat"
    path.write_bytes(content)
    assert detect_format(path) == expected


def test_directory(tmp_path):
    assert detect_format(tmp_path) == "directory"
