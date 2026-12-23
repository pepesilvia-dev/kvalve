"""Tunable thresholds for the pre-flight compiler.

Everything that decides "how much do we read" or "how much do we return" lives
here so the cost envelope of each tool is visible in one place.
"""

import os

# --- inspect_dataset routing -------------------------------------------------

# Cleaned datasets below this many tokens are returned inline in full.
FULL_TEXT_TOKEN_THRESHOLD = 3_000

# Hard ceiling for the summary payload (measured on the exact JSON string returned).
SUMMARY_TOKEN_BUDGET = 300

# --- read/sampling envelope --------------------------------------------------

# Files at or below this size are cleaned in full and token-counted exactly.
FULL_SCAN_MAX_BYTES = 2 * 1024 * 1024

# Larger line/stream-oriented files are profiled from this many head bytes.
SAMPLE_BYTES = 256 * 1024

# Rows/records pulled for schema inference and extrapolation on large files.
SAMPLE_RECORDS = 500

# A top-level JSON *object* can't be streamed from its head; parse it whole up to this size.
JSON_OBJECT_MAX_BYTES = 64 * 1024 * 1024

# PDFs: pages extracted before switching to extrapolation.
PDF_SAMPLE_PAGES = 20

# Directories: profile at most this many files, and stop early once the running
# token total is past the inline threshold and at least DIR_MIN_PROFILED_FILES were seen.
DIR_MAX_PROFILED_FILES = 50
DIR_MIN_PROFILED_FILES = 8

# --- batch_compile slicing (packer) ------------------------------------------

# Default token budget per slice, used for medium-length records.
DEFAULT_SLICE_TOKENS = 8_000

# At most this many records (rows, objects, messages, documents) share one slice: medium and
# long tiers use MAX_RECORDS_PER_SLICE; the dense tier uses DENSE_MAX_RECORDS_PER_SLICE so that
# short rows fill the DENSE_SLICE_TOKENS budget instead of fanning out into tiny slices.
MAX_RECORDS_PER_SLICE = 25
DENSE_MAX_RECORDS_PER_SLICE = 100

# Auto-tuning by record density (median cleaned tokens per record):
#   median <= DENSE_RECORD_TOKENS          -> DENSE_SLICE_TOKENS (dense short records),
#                                             up to DENSE_MAX_RECORDS_PER_SLICE records
#   median <= LONG_RECORD_TOKENS           -> DEFAULT_SLICE_TOKENS (medium records)
#   median >  LONG_RECORD_TOKENS           -> room for NARRATIVE_RECORDS_PER_SLICE typical records,
#                                             rounded up to 1k, capped at NARRATIVE_SLICE_TOKENS
DENSE_SLICE_TOKENS = 4_000
NARRATIVE_SLICE_TOKENS = 18_000
DENSE_RECORD_TOKENS = 160
LONG_RECORD_TOKENS = DEFAULT_SLICE_TOKENS // 2
NARRATIVE_RECORDS_PER_SLICE = 2

# Smallest slice_tokens override accepted (headers and labels need room).
MIN_SLICE_TOKENS = 256

# --- tokenizer ---------------------------------------------------------------

# tiktoken encoding used for counting. o200k_base is a reasonable proxy for modern
# LLM tokenizers; counts for non-OpenAI models are approximate.
TOKEN_ENCODING = os.environ.get("AI_COMPILER_ENCODING", "o200k_base")
