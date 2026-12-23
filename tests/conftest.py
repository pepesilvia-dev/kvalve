import csv
import json
import shutil
from pathlib import Path

import pytest

from ai_compiler import config

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def fixture_copy(tmp_path: Path):
    """Copy named fixtures into an isolated directory and return that directory."""

    def _copy(*names: str) -> Path:
        for name in names:
            shutil.copy(FIXTURES / name, tmp_path / name)
        return tmp_path

    return _copy


@pytest.fixture
def small_scan_limits(monkeypatch: pytest.MonkeyPatch):
    """Force the sampling code paths without generating multi-megabyte files."""
    monkeypatch.setattr(config, "FULL_SCAN_MAX_BYTES", 16 * 1024)
    monkeypatch.setattr(config, "SAMPLE_BYTES", 8 * 1024)
    monkeypatch.setattr(config, "SAMPLE_RECORDS", 50)


def make_orders(n: int) -> list[dict]:
    return [
        {
            "id": i,
            "customer": f"Customer {i:05d}",
            "email": f"user{i}@example.com",
            "status": ("shipped", "pending", "cancelled")[i % 3],
            "total": round(10 + i * 1.37, 2),
            "coupon": None if i % 4 else f"CODE{i}",
            "notes": "Leave at the door, ring twice." if i % 5 == 0 else "",
        }
        for i in range(n)
    ]


def write_csv(path: Path, rows: list[dict]) -> Path:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return path


def write_json(path: Path, value) -> Path:
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")
    return path


def make_email(i: int, html_body: str) -> str:
    return (
        f"From: Store <news@example.com>\n"
        f"To: reader{i}@example.org\n"
        f"Subject: Weekly digest #{i}\n"
        f"Date: Mon, 30 Nov 2026 08:00:00 +0000\n"
        f"MIME-Version: 1.0\n"
        f'Content-Type: text/html; charset="utf-8"\n\n'
        f"<html><head><style>p{{color:red}}</style></head><body>{html_body}</body></html>\n"
    )


def make_pdf(pages: list[str]) -> bytes:
    """Build a minimal valid PDF with one line of Helvetica text per page."""
    n = len(pages)
    kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(n))
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {n} >>".encode(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for i, text in enumerate(pages):
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {5 + 2 * i} 0 R >>".encode()
        )
        stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
        objects.append(b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream")
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)
