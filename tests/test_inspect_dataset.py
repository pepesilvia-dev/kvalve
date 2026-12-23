import json

import pytest

from kvalve import config
from kvalve.inspector import inspect_dataset, render
from kvalve.packer import pack_dataset
from kvalve.profilers import DatasetError
from kvalve.tokens import count_tokens
from conftest import FIXTURES, make_email, make_orders, make_pdf, set_home, write_csv, write_json


def assert_full(result: dict) -> None:
    assert result["mode"] == "full"
    assert result["tokens"] == count_tokens(result["content"]), "full-mode token count must be exact"
    assert result["tokens"] < config.FULL_TEXT_TOKEN_THRESHOLD


def assert_summary(result: dict) -> None:
    assert result["mode"] == "summary"
    assert "content" not in result
    assert "batch_compile" in result["next"]
    assert count_tokens(render(result)) <= config.SUMMARY_TOKEN_BUDGET


# --- sample fixtures (small: returned in full) ----------------------------------------


class TestSmallFixtures:
    def test_json_with_wrapped_records(self):
        result = inspect_dataset(str(FIXTURES / "orders.json"))
        assert_full(result)
        assert result["format"] == "json"
        assert result["records"] == 3
        assert result["notes"] == ["records under top-level key 'orders'"]
        data = json.loads(result["content"])
        assert data["meta"] == {"exported_at": "2026-11-30T09:15:00Z", "source": "shop-backend"}
        first, second, third = data["orders"]
        assert first == {
            "id": 1001,
            "customer": "Ada Lovelace",
            "status": "shipped",
            "total": 120.5,
            "gift": False,
            "notes": "Leave at the front door.",
            "shipping": {"carrier": "UPS"},
        }
        assert second["total"] == 0 and second["gift"] is True and "shipping" not in second
        assert third["customer"] == "Alan Turing" and third["tags"] == ["refund"]

    def test_json_cleaning_saves_tokens(self):
        raw = (FIXTURES / "orders.json").read_text(encoding="utf-8")
        assert inspect_dataset(str(FIXTURES / "orders.json"))["tokens"] < count_tokens(raw) * 0.6

    def test_csv(self):
        result = inspect_dataset(str(FIXTURES / "customers.csv"))
        assert_full(result)
        assert result["format"] == "csv"
        assert result["records"] == 4  # the all-blank row is dropped
        assert result["notes"] == ["dropped 1 empty column(s): legacy_code"]
        assert result["content"].splitlines() == [
            "customer_id,name,email,plan,monthly_spend",
            "1,Ada Lovelace,ada@example.com,pro,49.00",
            "2,Grace Hopper,grace@example.com,team,199.50",
            "3,Alan Turing,,free,0",
            '4,"Hopper, Grace (billing)",billing@example.com,team,',
        ]

    def test_html_email(self):
        result = inspect_dataset(str(FIXTURES / "newsletter.eml"))
        assert_full(result)
        assert result["format"] == "eml"
        assert result["records"] == 1
        assert result["content"] == (
            "From: Example Store <news@example.com>\n"
            "To: reader@example.org\n"
            "Date: Mon, 30 Nov 2026 08:00:00 +0000\n"
            "Subject: Your November order summary — 3 items\n"
            "Attachments: invoice-1042.csv (text/csv, 42 B)\n"
            "\n"
            "Hi Reader,\n"
            "\n"
            "Thanks for shopping with us. Here is your November order summary:\n"
            "\n"
            "Item Qty Price\n"
            "Mechanical keyboard 1 $89.00\n"
            "USB-C cable 2 $12.00\n"
            "\n"
            "Your order ships in 2–3 business days.\n"
            "\n"
            "Track your order"
        )
        raw_tokens = count_tokens((FIXTURES / "newsletter.eml").read_text(encoding="utf-8"))
        assert result["tokens"] < raw_tokens * 0.25  # headers, CSS, scripts, base64 all stripped

    def test_directory_of_fixtures_is_concatenated(self, fixture_copy):
        root = fixture_copy("orders.json", "customers.csv", "newsletter.eml", "receipt_alternative.eml")
        result = inspect_dataset(str(root))
        assert_full(result)
        assert result["format"] == "directory"
        assert result["records"] == 3 + 4 + 1 + 1
        headers = [line for line in result["content"].splitlines() if line.startswith("### ")]
        assert headers == ["### customers.csv", "### newsletter.eml", "### orders.json", "### receipt_alternative.eml"]

    def test_output_is_deterministic(self):
        path = str(FIXTURES / "newsletter.eml")
        assert render(inspect_dataset(path)) == render(inspect_dataset(path))

    def test_tilde_expansion(self, monkeypatch, fixture_copy):
        root = fixture_copy("customers.csv")
        set_home(monkeypatch, root)
        assert inspect_dataset("~/customers.csv")["records"] == 4


# --- large datasets (summary mode) ----------------------------------------------------


class TestSummaries:
    def test_large_csv_exact_counts(self, tmp_path):
        path = write_csv(tmp_path / "orders.csv", make_orders(3_000))
        result = inspect_dataset(str(path))
        assert_summary(result)
        assert result["format"] == "csv"
        assert result["records"] == 3_000 and result["records_exact"] is True
        assert result["tokens_exact"] is True and result["tokens"] > config.FULL_TEXT_TOKEN_THRESHOLD
        assert list(result["schema"])[:5] == ["id", "customer", "email", "status", "total"]
        assert result["schema"]["id"] == "int"
        assert result["schema"]["coupon"] == "str?"  # nullable
        assert len(result["samples"]) == 2
        assert result["samples"][0]["customer"] == "Customer 00000"

    def test_large_json_array(self, tmp_path):
        path = write_json(tmp_path / "orders.json", make_orders(2_000))
        result = inspect_dataset(str(path))
        assert_summary(result)
        assert result["records"] == 2_000
        assert result["schema"]["status"] == "str"
        assert result["schema"]["notes"] == "str?"  # empty strings pruned -> optional
        assert "coupon" not in result["samples"][1]  # nulls pruned from samples

    def test_huge_csv_is_sampled(self, tmp_path, small_scan_limits):
        path = write_csv(tmp_path / "orders.csv", make_orders(2_000))
        result = inspect_dataset(str(path))
        assert_summary(result)
        assert result["records"] == 2_000 and result["records_exact"] is True  # counted via a lazy scan
        assert result["tokens_exact"] is False
        assert result["tokens"] == pytest.approx(_exact_tokens_csv(path), rel=0.1)

    def test_huge_json_array_is_streamed_from_head(self, tmp_path, small_scan_limits):
        path = write_json(tmp_path / "orders.json", make_orders(2_000))
        result = inspect_dataset(str(path))
        assert_summary(result)
        assert result["records_exact"] is False and result["tokens_exact"] is False
        assert result["records"] == pytest.approx(2_000, rel=0.15)

    def test_huge_jsonl_is_sampled(self, tmp_path, small_scan_limits):
        path = tmp_path / "events.jsonl"
        path.write_text("\n".join(json.dumps(r) for r in make_orders(2_000)) + "\n", encoding="utf-8", newline="\n")
        result = inspect_dataset(str(path))
        assert_summary(result)
        assert result["format"] == "jsonl"
        assert result["records"] == pytest.approx(2_000, rel=0.15)

    def test_wide_csv_still_fits_budget(self, tmp_path):
        columns = [f"extremely_long_descriptive_column_name_number_{i:03d}" for i in range(300)]
        rows = [",".join(columns)] + [",".join(f"value-{r}-{c}-lorem-ipsum" for c in range(300)) for r in range(20)]
        path = tmp_path / "wide.csv"
        path.write_text("\n".join(rows), encoding="utf-8", newline="\n")
        result = inspect_dataset(str(path))
        assert_summary(result)
        assert result["schema"]["…"].startswith("+")  # truncation is marked, not silent

    def test_long_email_is_summarised(self, tmp_path):
        body = "".join(f"<p>Paragraph {i}: " + "quarterly results were discussed at length. " * 8 + "</p>" for i in range(80))
        path = tmp_path / "long.eml"
        path.write_text(make_email(1, body), encoding="utf-8", newline="\n")
        result = inspect_dataset(str(path))
        assert_summary(result)
        assert result["schema"]["body"] == "html"
        assert result["samples"][0].startswith("From: Store <news@example.com>")
        assert "<p>" not in result["samples"][0]

    def test_nested_files_are_labelled_with_forward_slashes(self, tmp_path):
        # Same labels as batch_compile's packer on every OS (not sub\\b.json on Windows).
        (tmp_path / "sub").mkdir()
        write_json(tmp_path / "sub" / "b.json", make_orders(2))
        small = inspect_dataset(str(tmp_path))
        assert [line for line in small["content"].splitlines() if line.startswith("### ")] == ["### sub/b.json"]
        assert "### sub/b.json\n" in pack_dataset(tmp_path).slices[0].text

        mail = tmp_path / "mail" / "inbox"
        mail.mkdir(parents=True)
        for i in range(40):
            (mail / f"msg{i:03d}.eml").write_text(make_email(i, "<p>" + "Status update. " * 15 + "</p>"), encoding="utf-8", newline="\n")
        big = inspect_dataset(str(tmp_path / "mail"))
        assert_summary(big)
        assert big["samples"][0].startswith("inbox/msg000.eml: From:")

    def test_directory_of_many_emails(self, tmp_path):
        for i in range(40):
            (tmp_path / f"msg{i:03d}.eml").write_text(make_email(i, "<p>" + "Status update for the team. " * 15 + "</p>"), encoding="utf-8", newline="\n")
        (tmp_path / ".DS_Store").write_bytes(b"\x00\x01")
        (tmp_path / "logo.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00")
        result = inspect_dataset(str(tmp_path))
        assert_summary(result)
        assert result["schema"] == {"files": 40, "by_format": {"eml": 40}, "unsupported_files": 1}
        assert result["records"] == 40
        assert result["samples"][0].startswith("msg000.eml: From:")
        # Early stop: only DIR_MIN_PROFILED_FILES.. files were cleaned, the rest extrapolated.
        assert result["tokens_exact"] is False
        per_email = inspect_dataset(str(tmp_path / "msg000.eml"))["tokens"]
        assert result["tokens"] == pytest.approx(per_email * 40, rel=0.1)


def _exact_tokens_csv(path) -> int:
    import polars as pl

    return count_tokens(pl.read_csv(path, infer_schema=False).write_csv().rstrip("\n"))


# --- other formats ----------------------------------------------------------------------


class TestOtherFormats:
    def test_pdf(self, tmp_path):
        path = tmp_path / "report.pdf"
        path.write_bytes(make_pdf(["Quarterly revenue grew 12 percent", "Headcount was flat"]))
        result = inspect_dataset(str(path))
        assert_full(result)
        assert result["format"] == "pdf"
        assert result["records"] == 2
        assert "Quarterly revenue grew 12 percent" in result["content"]
        assert "Headcount was flat" in result["content"]

    def test_pdf_page_sampling(self, tmp_path, monkeypatch):
        monkeypatch.setattr(config, "PDF_SAMPLE_PAGES", 2)
        path = tmp_path / "long.pdf"
        path.write_bytes(make_pdf([f"Page {i} text " + "word " * 40 for i in range(10)]))
        result = inspect_dataset(str(path))
        assert result["mode"] == "summary"
        assert result["records"] == 10 and result["tokens_exact"] is False

    def test_html_file(self, tmp_path):
        path = tmp_path / "page.html"
        path.write_text("<html><head><title> Docs </title></head><body><nav>Menu</nav><p>Body text</p></body></html>", encoding="utf-8", newline="\n")
        result = inspect_dataset(str(path))
        assert_full(result)
        assert result["content"] == "Menu\n\nBody text"

    def test_text_file(self, tmp_path):
        path = tmp_path / "notes.txt"
        path.write_text("line one   \r\n\r\n\r\n\r\n  indented​ line\n", encoding="utf-8", newline="\n")
        result = inspect_dataset(str(path))
        assert_full(result)
        assert result["content"] == "line one\n\n  indented line"
        assert result["records"] == 2

    def test_json_file_that_is_really_jsonl(self, tmp_path):
        path = tmp_path / "events.json"
        path.write_text('{"a": 1}\n{"a": 2, "b": null}\n', encoding="utf-8", newline="\n")
        result = inspect_dataset(str(path))
        assert result["format"] == "jsonl"
        assert result["content"] == '{"a":1}\n{"a":2}'
        assert "parsed as JSON Lines" in result["notes"][0]

    def test_jsonl_invalid_lines_are_reported(self, tmp_path):
        path = tmp_path / "events.jsonl"
        path.write_text('{"a": 1}\nnot json\n{"a": 2}\n', encoding="utf-8", newline="\n")
        result = inspect_dataset(str(path))
        assert result["records"] == 2
        assert result["notes"] == ["1 invalid line(s) skipped"]


# --- errors -----------------------------------------------------------------------------


class TestErrors:
    def test_missing_path(self, tmp_path):
        with pytest.raises(DatasetError, match="path not found"):
            inspect_dataset(str(tmp_path / "nope.csv"))

    def test_binary_file(self, tmp_path):
        path = tmp_path / "blob.bin"
        path.write_bytes(b"\x00\x01\x02\x03")
        with pytest.raises(DatasetError, match="unsupported binary file"):
            inspect_dataset(str(path))

    def test_malformed_json(self, tmp_path):
        path = tmp_path / "bad.json"
        path.write_text('{"a": [1, 2,', encoding="utf-8", newline="\n")
        with pytest.raises(DatasetError, match="invalid JSON"):
            inspect_dataset(str(path))

    def test_malformed_pdf(self, tmp_path):
        path = tmp_path / "bad.pdf"
        path.write_bytes(b"%PDF-1.4\ngarbage")
        with pytest.raises(DatasetError, match="unreadable PDF"):
            inspect_dataset(str(path))

    def test_empty_directory(self, tmp_path):
        with pytest.raises(DatasetError, match="no supported dataset files"):
            inspect_dataset(str(tmp_path))
