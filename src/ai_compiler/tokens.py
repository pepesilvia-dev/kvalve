"""Exact token counting via tiktoken."""

import codecs
from collections.abc import Sequence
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


def count_tokens_batch(texts: Sequence[str]) -> list[int]:
    """``[count_tokens(t) for t in texts]``, encoded on tiktoken's thread pool."""
    if not texts:
        return []
    return [len(ids) for ids in _encoding().encode_ordinary_batch(list(texts))]


def split_by_tokens(text: str, max_tokens: int) -> list[str]:
    """Cut ``text`` into consecutive chunks of at most ``max_tokens`` tokens each.

    ``"".join(chunks) == text`` always holds. Cuts land on token boundaries (never inside a
    UTF-8 character). Last resort for text with no line breaks to split on.
    """
    if max_tokens < 1:
        raise ValueError("max_tokens must be at least 1")
    if not text:
        return []
    return _split_window(text, max_tokens, max_tokens)


def _split_window(text: str, window: int, max_tokens: int) -> list[str]:
    enc = _encoding()
    ids = enc.encode_ordinary(text)
    if len(ids) <= max_tokens:
        return [text]
    decoder = codecs.getincrementaldecoder("utf-8")()
    out: list[str] = []
    for start in range(0, len(ids), window):
        end = start + window
        chunk = decoder.decode(enc.decode_bytes(ids[start:end]), final=end >= len(ids))
        if not chunk:
            continue
        # Re-tokenising a chunk on its own can differ from its slice of ids at the seams.
        if window > 1 and count_tokens(chunk) > max_tokens:
            out.extend(_split_window(chunk, max(1, window // 2), max_tokens))
        else:
            out.append(chunk)
    return out
