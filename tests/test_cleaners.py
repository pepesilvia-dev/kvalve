import polars as pl

from ai_compiler.cleaners import clean_frame, html_to_text, normalize_text, parse_email, prune_json
from conftest import FIXTURES


class TestNormalizeText:
    def test_newlines_invisibles_and_blank_runs(self):
        raw = "Hello​ world  \r\n\r\n\r\n\r\nSecond﻿ line\t\t \nthird"
        assert normalize_text(raw) == "Hello world\n\nSecond line\nthird"

    def test_keeps_indentation_by_default(self):
        assert normalize_text("def f():\n    return  1  ") == "def f():\n    return 1"

    def test_whitespace_only_lines_are_blank(self):
        assert normalize_text("   \n\n") == ""
        assert normalize_text("a\n  \t \n\n   \nb") == "a\n\nb"

    def test_collapse_indent(self):
        assert normalize_text("   a   b\n\t c", collapse_indent=True) == "a b\nc"


class TestHtmlToText:
    def test_drops_scripts_styles_comments_media_and_hidden(self):
        html = """
        <html><head><title>T</title><style>p{color:red}</style></head>
        <body>
          <!-- tracking comment -->
          <div style="display: none">hidden preheader</div>
          <span hidden>also hidden</span>
          <script>alert(1)</script>
          <img src="pixel.gif" width="1" height="1" alt="pixel">
          <p>Visible <b>bold</b> text</p>
        </body></html>
        """
        assert html_to_text(html) == "Visible bold text"

    def test_blocks_become_lines_and_table_cells_stay_on_one_row(self):
        html = "<h1>Title</h1><p>One</p><p>Two</p><table><tr><td>a</td><td>1</td></tr><tr><td>b</td><td>2</td></tr></table>"
        assert html_to_text(html) == "Title\n\nOne\n\nTwo\n\na 1\nb 2"

    def test_entities_and_nbsp(self):
        assert html_to_text("<p>Fish&nbsp;&amp;&nbsp;chips &ndash; &pound;5</p>") == "Fish & chips – £5"

    def test_pre_keeps_its_line_breaks(self):
        assert html_to_text("<pre>line 1\nline 2</pre>") == "line 1\nline 2"


class TestPruneJson:
    def test_drops_null_and_empty_but_keeps_false_and_zero(self):
        value = {"a": None, "b": "", "c": [], "d": {}, "e": False, "f": 0, "g": {"h": None}, "i": [None, "", 1]}
        assert prune_json(value) == {"e": False, "f": 0, "i": [1]}

    def test_trims_whitespace_and_strips_embedded_html(self):
        value = {"name": "  Ada   Lovelace ", "bio": "<p>Wrote the <em>first</em> program.</p>"}
        assert prune_json(value) == {"name": "Ada Lovelace", "bio": "Wrote the first program."}

    def test_text_with_angle_brackets_is_not_treated_as_html(self):
        assert prune_json({"expr": "a < b and c > d"}) == {"expr": "a < b and c > d"}


class TestCleanFrame:
    def test_trims_cells_drops_empty_rows_and_columns(self):
        df = pl.DataFrame({"a": [" x ", "", "y"], "b": ["", "", ""], "c": ["1", "", " "]})
        cleaned = clean_frame(df)
        assert cleaned.columns == ["a", "c"]
        assert cleaned.to_dicts() == [{"a": "x", "c": "1"}, {"a": "y", "c": None}]

    def test_sample_mode_keeps_empty_columns(self):
        df = pl.DataFrame({"a": ["x"], "b": [""]})
        assert clean_frame(df, drop_empty_columns=False).columns == ["a", "b"]


class TestParseEmail:
    def test_html_only_email(self):
        email = parse_email((FIXTURES / "newsletter.eml").read_bytes())
        assert email.body_source == "html"
        assert email.headers == {
            "From": "Example Store <news@example.com>",
            "To": "reader@example.org",
            "Date": "Mon, 30 Nov 2026 08:00:00 +0000",
            "Subject": "Your November order summary — 3 items",  # RFC 2047 encoded-word decoded
        }
        assert "Mechanical keyboard 1 $89.00" in email.body
        for noise in ("trackOpen", "font-family", "Don't miss out", "preheader", "logo", "open.gif", "utm_source"):
            assert noise not in email.body
        assert email.attachments == [{"filename": "invoice-1042.csv", "content_type": "text/csv", "size_bytes": 42}]

    def test_multipart_alternative_prefers_plain_text(self):
        email = parse_email((FIXTURES / "receipt_alternative.eml").read_bytes())
        assert email.body_source == "plain"
        assert email.body == "Receipt #1042\n\nTotal paid: $113.00\nCard ending 4242."
        assert email.attachments == []

    def test_unknown_charset_falls_back_to_utf8(self):
        raw = b"From: a@example.com\nSubject: x\nContent-Type: text/plain; charset=x-unknown\n\nhello \xc3\xa9\n"
        assert parse_email(raw).body == "hello é"
