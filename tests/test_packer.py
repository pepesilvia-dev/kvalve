import csv
import io
import itertools
import json
import random
from pathlib import Path

import pytest

from kvalve import config
from kvalve.cleaners import normalize_text
from kvalve.packer import PackResult, auto_slice_tokens, pack, pack_dataset, split_dataset
from kvalve.profilers import DatasetError
from kvalve.tokens import count_tokens, count_tokens_batch, split_by_tokens
from conftest import FIXTURES, make_email, make_orders, make_pdf, write_csv, write_json


def assert_valid(result: PackResult) -> None:
    """Invariants every pack result must hold."""
    assert [s.index for s in result.slices] == list(range(len(result.slices)))
    for s in result.slices:
        assert s.tokens == count_tokens(s.text), "slice token counts must be exact"
        assert s.text and s.text == s.text.strip("\n")
        assert 1 <= s.records <= result.max_records_per_slice
        if s.oversized:
            assert s.tokens > result.slice_tokens
            assert s.records == 1, "only a lone record may exceed the budget"
        else:
            assert s.tokens <= result.slice_tokens


def body_lines(result: PackResult, header_lines: int = 0) -> list[str]:
    """All record lines of a single-source row dataset, in slice order, minus repeated headers."""
    lines = []
    for s in result.slices:
        lines.extend(s.text.split("\n")[header_lines:])
    return lines


def words(n: int, seed: int = 0) -> str:
    rng = random.Random(seed)
    vocab = ["ledger", "harbor", "quartz", "violet", "summit", "cobalt", "meadow", "lantern", "orbit", "falcon"]
    return " ".join(rng.choice(vocab) for _ in range(n))


def paragraphs(count: int, words_each: int, seed: int = 0) -> list[str]:
    return [f"Paragraph {i}. " + words(words_each, seed + i) + "." for i in range(count)]


# --- config & token helpers ------------------------------------------------------------


def test_config_defaults():
    assert config.DEFAULT_SLICE_TOKENS == 8_000
    assert config.MAX_RECORDS_PER_SLICE == 25
    assert config.DENSE_MAX_RECORDS_PER_SLICE == 100
    assert config.DENSE_SLICE_TOKENS == 4_000
    assert config.NARRATIVE_SLICE_TOKENS == 18_000


class TestTokenHelpers:
    def test_batch_matches_single(self):
        texts = ["", "hello world", "naïve café ☕", "<|endoftext|> is plain text here", "a\n\nb"]
        assert count_tokens_batch(texts) == [count_tokens(t) for t in texts]
        assert count_tokens_batch([]) == []

    @pytest.mark.parametrize("limit", [1, 7, 50])
    def test_split_by_tokens_round_trips_within_limit(self, limit):
        text = "Grüße aus Köln 🚀🚀 東京タワー " * 40 + words(300)
        chunks = split_by_tokens(text, limit)
        assert "".join(chunks) == text
        assert len(chunks) > 1
        assert all(count_tokens(c) <= limit for c in chunks[:-1] if len(c) > 1)
        assert all(count_tokens(c) <= max(limit, 2) for c in chunks)

    def test_split_by_tokens_short_text_is_one_chunk(self):
        assert split_by_tokens("short", 10) == ["short"]
        assert split_by_tokens("", 10) == []
        with pytest.raises(ValueError):
            split_by_tokens("x", 0)


# --- auto-tuning ---------------------------------------------------------------------


class TestAutoTune:
    @pytest.mark.parametrize(
        ("median", "expected"),
        [
            (0, (4_000, "dense")),
            (40, (4_000, "dense")),
            (160, (4_000, "dense")),
            (161, (8_000, "medium")),
            (1_200, (8_000, "medium")),
            (4_000, (8_000, "medium")),
            (4_001, (9_000, "long")),
            (6_000, (12_000, "long")),
            (9_000, (18_000, "long")),
            (250_000, (18_000, "long")),
        ],
    )
    def test_thresholds(self, median, expected):
        assert auto_slice_tokens(median) == expected

    def test_dense_tiny_rows_fill_to_the_dense_record_cap(self, tmp_path):
        result = pack_dataset(write_csv(tmp_path / "orders.csv", make_orders(300)))
        assert (result.density, result.slice_tokens, result.max_records_per_slice) == ("dense", 4_000, 100)
        assert result.median_record_tokens <= config.DENSE_RECORD_TOKENS
        assert_valid(result)
        # ~25-token rows hit the 100-record cap before the 4k budget.
        assert [s.records for s in result.slices] == [100, 100, 100]

    def test_dense_rows_fill_to_the_dense_token_budget(self, tmp_path):
        rows = [{"id": i, "comment": words(60, i)} for i in range(400)]
        result = pack_dataset(write_json(tmp_path / "comments.json", rows))
        assert (result.density, result.slice_tokens, result.max_records_per_slice) == ("dense", 4_000, 100)
        assert_valid(result)
        # ~75-token rows: the 4k budget binds first, well past the standard 25-record cap.
        assert all(25 < s.records < 100 for s in result.slices[:-1])
        assert all(s.tokens > 4_000 - 100 for s in result.slices[:-1])

    def test_medium_records(self, tmp_path):
        lines = [json.dumps({"id": i, "summary": words(300, i)}) for i in range(60)]
        (tmp_path / "events.jsonl").write_text("\n".join(lines), encoding="utf-8", newline="\n")
        result = pack_dataset(tmp_path / "events.jsonl")
        assert (result.density, result.slice_tokens, result.max_records_per_slice) == ("medium", 8_000, 25)
        assert_valid(result)
        assert len(result.slices) > 1
        assert all(s.tokens > 8_000 - 400 for s in result.slices[:-1]), "greedy packing fills each slice"

    def test_long_narrative_documents(self, tmp_path):
        for i in range(3):
            (tmp_path / f"report_{i}.txt").write_text("\n\n".join(paragraphs(400, 25, seed=i * 1000)), encoding="utf-8", newline="\n")
        result = pack_dataset(tmp_path)
        assert result.median_record_tokens > 9_000
        assert (result.density, result.slice_tokens, result.max_records_per_slice) == ("long", 18_000, 25)
        assert_valid(result)

    def test_empty_dataset(self, tmp_path):
        (tmp_path / "empty.jsonl").write_text("\n\n", encoding="utf-8", newline="\n")
        result = pack_dataset(tmp_path / "empty.jsonl")
        assert result.slices == [] and result.record_count == 0
        assert result.notes == ["no records after cleaning"]


# --- overrides -----------------------------------------------------------------------


class TestOverrides:
    def test_slice_tokens_override(self, tmp_path):
        path = write_json(tmp_path / "orders.json", make_orders(200))
        result = pack_dataset(path, slice_tokens=500)
        # The cap still follows the data's tier when only the budget is overridden.
        assert (result.density, result.slice_tokens, result.max_records_per_slice) == ("dense", 500, 100)
        assert_valid(result)
        assert max(s.records for s in result.slices) < 25

    def test_slice_tokens_override_keeps_standard_cap_for_medium_data(self, tmp_path):
        rows = [{"id": i, "summary": words(250, i)} for i in range(40)]
        result = pack_dataset(write_json(tmp_path / "x.json", rows), slice_tokens=100_000)
        assert (result.density, result.max_records_per_slice) == ("medium", 25)
        assert [s.records for s in result.slices] == [25, 15]

    def test_max_records_override(self, tmp_path):
        path = write_json(tmp_path / "orders.json", make_orders(200))
        result = pack_dataset(path, max_records_per_slice=7)
        assert (result.density, result.max_records_per_slice) == ("dense", 7)  # beats the dense default
        assert_valid(result)
        assert [s.records for s in result.slices] == [7] * 28 + [4]

    def test_both_overrides(self, tmp_path):
        path = write_json(tmp_path / "orders.json", make_orders(200))
        result = pack_dataset(path, slice_tokens=20_000, max_records_per_slice=200)
        assert len(result.slices) == 1 and result.slices[0].records == 200

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"slice_tokens": 0},
            {"slice_tokens": config.MIN_SLICE_TOKENS - 1},
            {"slice_tokens": 1000.0},
            {"slice_tokens": True},
            {"max_records_per_slice": 0},
            {"max_records_per_slice": -3},
            {"max_records_per_slice": "5"},
        ],
    )
    def test_invalid_overrides(self, kwargs):
        with pytest.raises(ValueError):
            pack_dataset(FIXTURES / "orders.json", **kwargs)


# --- JSON ------------------------------------------------------------------------------


class TestJson:
    def test_array_records_are_never_split(self, tmp_path):
        orders = make_orders(200)
        result = pack_dataset(write_json(tmp_path / "orders.json", orders), slice_tokens=600)
        assert_valid(result)
        assert len(result.slices) > 5
        parsed = [json.loads(line) for line in body_lines(result)]
        assert [r["id"] for r in parsed] == list(range(200)), "every record once, in order"
        assert parsed[3] == {"id": 3, "customer": "Customer 00003", "email": "user3@example.com",
                             "status": "shipped", "total": 14.11}
        spans = [sp for s in result.slices for sp in s.spans]
        assert spans[0].first == "$[0]" and spans[-1].last == "$[199]"
        assert not any(sp.partial for sp in spans)

    def test_wrapper_is_repeated_and_locators_keep_original_index(self, tmp_path):
        data = {"meta": {"source": "crm", "empty": None}, "orders": make_orders(60)}
        data["orders"][10] = {"id": None, "notes": "  "}  # cleans to nothing: dropped
        result = pack_dataset(write_json(tmp_path / "export.json", data))
        assert_valid(result)
        envelope = '{"meta":{"source":"crm"},"orders":"<records below, one per line>"}'
        assert all(s.text.split("\n")[0] == envelope for s in result.slices)
        ids = [json.loads(line)["id"] for line in body_lines(result, header_lines=1)]
        assert ids == [i for i in range(60) if i != 10]
        assert result.slices[0].spans[0].first == "$.orders[0]"
        assert result.slices[-1].spans[-1].last == "$.orders[59]"

    def test_large_wrapper_is_not_repeated(self, tmp_path):
        data = {"glossary": words(1_500), "items": [{"n": i} for i in range(30)]}
        result = pack_dataset(write_json(tmp_path / "x.json", data))
        assert result.notes == ["x.json: wrapper object too large to repeat in every slice; omitted"]
        assert all(line.startswith('{"n":') for line in body_lines(result))

    def test_small_top_level_object_stays_whole(self):
        result = pack_dataset(FIXTURES / "orders.json")  # has a records array; sanity check first
        assert result.record_count == 3

    def test_top_level_object_splits_between_keys_only(self, tmp_path):
        data = {f"user_{i:03d}": {"bio": words(60, i), "age": i} for i in range(80)}
        result = pack_dataset(write_json(tmp_path / "users.json", data), slice_tokens=1_000)
        assert_valid(result)
        assert len(result.slices) > 3
        entries = [json.loads(line) for line in body_lines(result)]
        assert all(len(e) == 1 for e in entries)
        merged = {k: v for e in entries for k, v in e.items()}
        assert merged == data
        assert result.slices[1].spans[0].partial and result.slices[1].spans[0].first.startswith("$.user_")

    def test_object_that_fits_renders_as_one_json_value(self, tmp_path):
        data = {"name": "widget", "dims": {"w": 3, "h": 4}, "tags": ["a", "b"], "blank": ""}
        result = pack_dataset(write_json(tmp_path / "widget.json", data))
        assert [s.text for s in result.slices] == ['{"name":"widget","dims":{"w":3,"h":4},"tags":["a","b"]}']

    def test_oversized_record_gets_its_own_slice(self, tmp_path):
        records = [{"id": 0}, {"id": 1, "blob": words(3_000)}, {"id": 2}]
        result = pack_dataset(write_json(tmp_path / "x.json", records), slice_tokens=1_000)
        assert_valid(result)
        assert [s.oversized for s in result.slices] == [False, True, False]
        assert json.loads(result.slices[1].text)["blob"] == words(3_000)

    def test_scalar_and_concatenated_values(self, tmp_path):
        (tmp_path / "scalar.json").write_text('"just a string"', encoding="utf-8", newline="\n")
        assert pack_dataset(tmp_path / "scalar.json").slices[0].text == '"just a string"'
        (tmp_path / "multi.json").write_text('{"a": 1}\n{"a": 2}\n', encoding="utf-8", newline="\n")
        result = pack_dataset(tmp_path / "multi.json")
        assert result.format == "jsonl"
        assert result.notes == ["multi.json: multiple top-level values; split as JSON Lines"]
        assert result.slices[0].text == '{"a":1}\n{"a":2}'

    def test_invalid_json_raises(self, tmp_path):
        (tmp_path / "bad.json").write_text('{"a": [1, 2', encoding="utf-8", newline="\n")
        with pytest.raises(DatasetError, match="invalid JSON"):
            pack_dataset(tmp_path / "bad.json")


class TestJsonl:
    def test_lines_and_invalid_lines(self, tmp_path):
        lines = [json.dumps({"i": i, "x": None}) for i in range(40)]
        lines[5] = "{not json"
        lines[9] = ""
        (tmp_path / "log.jsonl").write_text("\r\n".join(lines) + "\r\n", encoding="utf-8", newline="\n")
        result = pack_dataset(tmp_path / "log.jsonl")
        assert_valid(result)
        assert result.notes == ["log.jsonl: skipped 1 invalid JSON line(s)"]
        assert result.record_count == 38
        assert [json.loads(line)["i"] for line in body_lines(result)] == [i for i in range(40) if i not in (5, 9)]
        assert result.slices[0].spans[0].first == "line 1"
        assert result.slices[-1].spans[-1].last == "line 40"


# --- CSV / TSV -------------------------------------------------------------------------


class TestDelimited:
    def test_header_in_every_slice_and_rows_intact(self, tmp_path):
        rows = make_orders(120)
        rows[7]["notes"] = 'multi-line\n"quoted", note'
        rows[50] = {k: "" for k in rows[50]}  # blank row: dropped
        path = write_csv(tmp_path / "orders.csv", rows)
        result = pack_dataset(path, slice_tokens=400)
        assert_valid(result)
        assert len(result.slices) > 4
        parsed = []
        for s in result.slices:
            reader = csv.DictReader(io.StringIO(s.text))
            assert reader.fieldnames == list(rows[0]), "every slice starts with the header"
            parsed.extend(reader)
        assert [int(r["id"]) for r in parsed] == [i for i in range(120) if i != 50]
        assert next(r for r in parsed if r["id"] == "7")["notes"] == 'multi-line\n"quoted", note'
        assert result.record_count == 119
        assert result.slices[-1].spans[-1].last == "row 120"

    def test_fixture_drops_blank_column_and_row(self):
        result = pack_dataset(FIXTURES / "customers.csv")
        assert result.notes == ["customers.csv: dropped 1 empty column(s): legacy_code"]
        assert result.record_count == 4
        assert result.slices[0].text.split("\n")[0] == "customer_id,name,email,plan,monthly_spend"

    def test_tsv(self, tmp_path):
        (tmp_path / "t.tsv").write_text("a\tb\n1\tx y\n2\t\n", encoding="utf-8", newline="\n")
        result = pack_dataset(tmp_path / "t.tsv")
        assert result.format == "tsv"
        assert result.slices[0].text == "a\tb\n1\tx y\n2\t"


# --- email -----------------------------------------------------------------------------


class TestEmail:
    def test_small_email_is_one_record(self):
        result = pack_dataset(FIXTURES / "newsletter.eml")
        assert result.record_count == 1 and len(result.slices) == 1
        assert result.slices[0].text.startswith("From: Example Store <news@example.com>\nTo: reader@example.org")
        assert "<" not in result.slices[0].text.split("\n\n", 1)[1]

    def test_long_email_splits_at_paragraphs_and_repeats_headers(self, tmp_path):
        paras = paragraphs(120, 40)
        (tmp_path / "long.eml").write_text(make_email(1, "".join(f"<p>{p}</p>" for p in paras)), encoding="utf-8", newline="\n")
        result = pack_dataset(tmp_path / "long.eml", slice_tokens=1_500)
        assert_valid(result)
        assert len(result.slices) > 3
        header = "From: Store <news@example.com>\nTo: reader1@example.org\nDate: Mon, 30 Nov 2026 08:00:00 +0000\nSubject: Weekly digest #1"
        seen = []
        for s in result.slices:
            head, body = s.text.split("\n\n", 1)
            assert head == header, "headers lead every fragment"
            seen.extend(body.split("\n\n"))
            assert s.spans[0].partial and s.spans[0].source == "long.eml"
        assert seen == paras, "paragraphs intact, once each, in order"
        assert result.slices[0].spans[0].first == "headers"
        assert result.slices[1].spans[0].first.startswith("¶")


# --- PDF -------------------------------------------------------------------------------


class TestPdf:
    def test_splits_at_page_boundaries(self, tmp_path):
        pages = [f"Page {i} " + words(40, i) for i in range(1, 31)]
        (tmp_path / "doc.pdf").write_bytes(make_pdf(pages))
        result = pack_dataset(tmp_path / "doc.pdf", slice_tokens=400)
        assert_valid(result)
        assert len(result.slices) >= 4
        assert "\n\n".join(s.text for s in result.slices) == "\n\n".join(pages)
        for s in result.slices:
            assert all(chunk in pages for chunk in s.text.split("\n\n")), "no page is cut"
        assert result.slices[0].spans[0].first == "p.1"
        assert result.slices[-1].spans[0].last == "p.30"

    def test_small_pdf_is_one_slice(self, tmp_path):
        (tmp_path / "doc.pdf").write_bytes(make_pdf(["Hello", "World"]))
        result = pack_dataset(tmp_path / "doc.pdf")
        assert [s.text for s in result.slices] == ["Hello\n\nWorld"]
        assert result.slices[0].spans[0].first == "document"


# --- plain text ------------------------------------------------------------------------


class TestText:
    def test_paragraph_boundaries(self, tmp_path):
        paras = paragraphs(200, 30)
        raw = "\r\n\r\n\r\n".join(paras) + "\n\n\n"
        (tmp_path / "essay.txt").write_text(raw, encoding="utf-8", newline="\n")
        result = pack_dataset(tmp_path / "essay.txt", slice_tokens=1_000)
        assert_valid(result)
        assert "\n\n".join(s.text for s in result.slices) == normalize_text(raw)
        for s in result.slices:
            assert all(p in paras for p in s.text.split("\n\n"))

    def test_oversized_paragraph_splits_at_lines(self, tmp_path):
        lines = [f"{i:04d} INFO " + words(12, i) for i in range(400)]
        (tmp_path / "app.log").write_text("\n".join(lines), encoding="utf-8", newline="\n")
        result = pack_dataset(tmp_path / "app.log", slice_tokens=1_000)
        assert_valid(result)
        assert len(result.slices) > 3
        assert "\n".join(s.text for s in result.slices) == "\n".join(lines)
        assert result.slices[1].spans[0].first.startswith("¶1 line ")

    def test_line_without_breaks_splits_at_tokens(self, tmp_path):
        text = words(4_000)
        (tmp_path / "blob.txt").write_text(text, encoding="utf-8", newline="\n")
        result = pack_dataset(tmp_path / "blob.txt", slice_tokens=1_000)
        assert_valid(result)
        assert len(result.slices) >= 4
        assert "".join(s.text for s in result.slices) == text
        assert result.slices[0].spans[0].first == "¶1 part 1"

    def test_small_document_fits_one_slice(self, tmp_path):
        (tmp_path / "note.md").write_text("# Title\n\n\n\nBody   text.  \n", encoding="utf-8", newline="\n")
        result = pack_dataset(tmp_path / "note.md")
        assert [s.text for s in result.slices] == ["# Title\n\nBody text."]


class TestHtml:
    def test_html_document(self, tmp_path):
        (tmp_path / "page.html").write_text("<html><head><script>x()</script></head><body><h1>Hi</h1><p>There</p></body></html>", encoding="utf-8", newline="\n")
        assert [s.text for s in pack_dataset(tmp_path / "page.html").slices] == ["Hi\n\nThere"]


# --- directories -----------------------------------------------------------------------


class TestDirectory:
    def test_mixed_directory(self, tmp_path):
        root = tmp_path / "data"
        (root / "sub").mkdir(parents=True)
        (root / ".hidden").mkdir()
        write_csv(root / "a.csv", make_orders(30))
        write_json(root / "sub" / "b.json", make_orders(5))
        (root / "sub" / "c.txt").write_text("\n\n".join(paragraphs(3, 10)), encoding="utf-8", newline="\n")
        (root / "notes.md").write_text("   \n\n", encoding="utf-8", newline="\n")  # cleans to nothing
        (root / "broken.json").write_text("{oops", encoding="utf-8", newline="\n")
        (root / "image.bin").write_bytes(b"\x00\x01\x02")
        (root / ".hidden" / "secret.txt").write_text("nope", encoding="utf-8", newline="\n")
        result = pack_dataset(root)
        assert_valid(result)
        assert result.format == "directory"
        assert result.notes == [
            "skipped 1 unsupported file(s)",
            "broken.json: skipped (invalid JSON: Expecting property name enclosed in double quotes (line 1, column 2))",
            "notes.md: no records after cleaning",
        ]
        assert result.record_count == 30 + 5 + 1
        sources = [sp.source for s in result.slices for sp in s.spans]
        runs = [key for key, _ in itertools.groupby(sources)]
        assert runs == ["a.csv", "sub/b.json", "sub/c.txt"], "sources in sorted order, each contiguous"
        text = "\n\n".join(s.text for s in result.slices)
        assert "### a.csv\nid,customer," in text
        assert "### sub/b.json\n{" in text
        assert "secret" not in text and "nope" not in text
        assert all(s.text.startswith("### ") for s in result.slices)

    def test_split_document_is_labelled_continued(self, tmp_path):
        (tmp_path / "a.txt").write_text("Short note.", encoding="utf-8", newline="\n")
        (tmp_path / "b.txt").write_text("\n\n".join(paragraphs(100, 30)), encoding="utf-8", newline="\n")
        result = pack_dataset(tmp_path, slice_tokens=800)
        assert_valid(result)
        assert result.slices[0].text == "### a.txt\nShort note."  # big doc starts a fresh slice
        assert result.slices[1].text.startswith("### b.txt\nParagraph 0.")
        assert all(s.text.startswith("### b.txt (continued)\n") for s in result.slices[2:])

    def test_empty_directory_raises(self, tmp_path):
        with pytest.raises(DatasetError, match="no supported dataset files"):
            pack_dataset(tmp_path)


# --- errors & determinism ----------------------------------------------------------------


def test_missing_and_binary_paths(tmp_path):
    with pytest.raises(DatasetError, match="path not found"):
        pack_dataset(tmp_path / "nope.json")
    (tmp_path / "blob").write_bytes(b"\x00\xff\x00")
    with pytest.raises(DatasetError, match="unsupported binary"):
        pack_dataset(tmp_path / "blob")


def test_deterministic_output(tmp_path, fixture_copy):
    root = fixture_copy("orders.json", "customers.csv", "newsletter.eml", "receipt_alternative.eml")
    (root / "story.txt").write_text("\n\n".join(paragraphs(150, 30)), encoding="utf-8", newline="\n")
    first = pack_dataset(root, slice_tokens=900)
    second = pack(split_dataset(root), slice_tokens=900)
    assert [s.text for s in first.slices] == [s.text for s in second.slices]
    assert [s.spans for s in first.slices] == [s.spans for s in second.slices]


@pytest.mark.parametrize("seed", range(5))
def test_randomized_rows_respect_budget_and_cap(tmp_path, seed):
    rng = random.Random(seed)
    records = [{"id": i, "text": words(rng.choice([5, 20, 80, 300, 900]), seed * 1000 + i)} for i in range(150)]
    budget = rng.choice([600, 1_500, 4_000])
    cap = rng.choice([3, 10, 25])
    result = pack_dataset(write_json(tmp_path / "r.json", records), slice_tokens=budget, max_records_per_slice=cap)
    assert_valid(result)
    assert [json.loads(line)["id"] for line in body_lines(result)] == list(range(150))
    # Greedy: no slice could have absorbed the next slice's first record.
    for a, b in zip(result.slices, result.slices[1:]):
        first_line = b.text.split("\n")[0]
        assert a.records == cap or b.oversized or count_tokens(a.text + "\n" + first_line) > budget
