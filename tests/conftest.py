import csv
import json
import shutil
import sys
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


FAKE_CLAUDE = r"""#!{python}
# Stand-in for `claude -p`: records how it was called, then answers like --output-format json.
import hashlib, json, os, re, stat, sys

argv = sys.argv[1:]
prefix_file = argv[argv.index("--system-prompt-file") + 1]
prefix = open(prefix_file, encoding="utf-8", newline="").read()
suffix = sys.stdin.read()
index = int(re.match(r'<(?:slice|question) index="(\d+)"|item (\d+)', suffix).group(1, 2)[0] or suffix.split()[1])
record = {{
    "argv": argv,
    "index": index,
    "prefix_sha256": hashlib.sha256(prefix.encode()).hexdigest(),
    "prefix_mode": stat.S_IMODE(os.stat(prefix_file).st_mode),
    "prefix_file": prefix_file,
    "cwd": os.getcwd(),
    "disabled": os.environ.get("AI_COMPILER_DISABLED"),
}}
here = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(here, "calls.jsonl"), "a") as f:
    f.write(json.dumps(record) + "\n")
fail = os.environ.get("FAKE_CLAUDE_FAIL", "")
if fail == "crash" or fail == str(index):
    sys.stderr.write("boom: not logged in\n")
    sys.exit(3)
first = index == 1
print(json.dumps({{
    "type": "result",
    "is_error": False,
    "result": json.dumps({{"seen": [index]}}),
    "stop_reason": "end_turn",
    "total_cost_usd": 0.001,
    "usage": {{
        "input_tokens": 2,
        "cache_creation_input_tokens": 5000 if first else 600,
        "cache_read_input_tokens": 0 if first else 4400,
        "output_tokens": 4,
    }},
}}))
"""


@pytest.fixture
def fake_claude(tmp_path: Path):
    """An executable that behaves like ``claude -p --output-format json``; ``.calls()`` lists its runs."""
    directory = tmp_path / "fake-cli"
    directory.mkdir()
    script = directory / "claude"
    script.write_text(FAKE_CLAUDE.format(python=sys.executable), encoding="utf-8")
    script.chmod(0o755)

    class Fake:
        path = str(script)

        @staticmethod
        def calls() -> list[dict]:
            log = directory / "calls.jsonl"
            return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []

    return Fake


FAKE_CODEX = r"""#!{python}
# Stand-in for `codex exec --json -`: records how it was called, then streams JSONL events.
import hashlib, json, os, re, sys

argv = sys.argv[1:]
prompt = sys.stdin.read()
m = re.search(r'<(?:slice|question) index="(\d+)"', prompt) or re.search(r"item (\d+)", prompt)
index = int(m.group(1))
record = {{
    "argv": argv,
    "index": index,
    "stdin_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
    "cwd": os.getcwd(),
    "disabled": os.environ.get("AI_COMPILER_DISABLED"),
}}
here = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(here, "calls.jsonl"), "a") as f:
    f.write(json.dumps(record) + "\n")

def emit(event):
    print(json.dumps(event), flush=True)

emit({{"type": "thread.started", "thread_id": "t-1"}})
emit({{"type": "turn.started"}})
fail = os.environ.get("FAKE_CODEX_FAIL", "")
if fail == "crash" or fail == str(index):
    emit({{"type": "error", "message": "Reconnecting... 1/5"}})
    emit({{"type": "turn.failed", "error": {{"message": "401 Unauthorized: run codex login"}}}})
    sys.exit(1)
emit({{"type": "item.completed", "item": {{"id": "item_0", "type": "reasoning", "text": "thinking"}}}})
emit({{"type": "item.completed", "item": {{"id": "item_1", "type": "agent_message", "text": json.dumps({{"seen": [index]}})}}}})
first = index == 1
emit({{"type": "turn.completed", "usage": {{
    "input_tokens": 5000,
    "cached_input_tokens": 0 if first else 4608,
    "output_tokens": 7,
    "reasoning_output_tokens": 3,
}}}})
"""


@pytest.fixture
def fake_codex(tmp_path: Path):
    """An executable that behaves like ``codex exec --json -``; ``.calls()`` lists its runs."""
    directory = tmp_path / "fake-codex"
    directory.mkdir()
    script = directory / "codex"
    script.write_text(FAKE_CODEX.format(python=sys.executable), encoding="utf-8")
    script.chmod(0o755)

    class Fake:
        path = str(script)

        @staticmethod
        def calls() -> list[dict]:
            log = directory / "calls.jsonl"
            return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []

    return Fake
