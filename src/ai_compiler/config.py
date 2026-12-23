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

# --- tokenizer ---------------------------------------------------------------

# tiktoken encoding used for counting. o200k_base is a reasonable proxy for modern
# LLM tokenizers; counts for non-OpenAI models are approximate.
TOKEN_ENCODING = os.environ.get("AI_COMPILER_ENCODING", "o200k_base")
