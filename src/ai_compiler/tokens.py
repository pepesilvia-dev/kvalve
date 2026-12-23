"""Exact token counting via tiktoken."""

from functools import cache

import tiktoken

from ai_compiler.config import TOKEN_ENCODING


@cache
def _encoding() -> tiktoken.Encoding:
    return tiktoken.get_encoding(TOKEN_ENCODING)


def count_tokens(text: str) -> int:
    """Count tokens in ``text``. Special-token strings in data are counted as plain text."""
    if not text:
        return 0
    return len(_encoding().encode(text, disallowed_special=()))
