"""Tunable thresholds for the pre-flight compiler.

Everything that decides "how much do we read" or "how much do we return" lives
here so the cost envelope of each tool is visible in one place.
"""

import os
from collections.abc import Callable
from dataclasses import dataclass
from urllib.parse import urlsplit

from kvalve.dispatcher import CLI_PATH_ENV, CODEX_PATH_ENV, find_claude_cli, find_codex_cli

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

# --- batch_compile routing ---------------------------------------------------

# MapReduce (one prompt) is the designed path once the data packs into at least this many slices.
MAPREDUCE_MIN_SLICES = 3
# Broadcast (several prompts over one dataset) is the designed path from this many prompts.
BROADCAST_MIN_PROMPTS = 3
# Broadcast needs the whole cleaned dataset in one prefix, up to this many tokens.
BROADCAST_MAX_TOKENS = 100_000
# Subscription mode appends a telemetry footer from this many chunks.
TELEMETRY_MIN_CHUNKS = 4

# --- batch_compile workers ---------------------------------------------------

# Requests 2..N in flight at once (request 1 always runs alone first: the warm-up barrier).
# Subscription mode starts one CLI process per request, so it defaults lower.
# WORKER_CONCURRENCY in the environment overrides either default.
WORKER_CONCURRENCY = 8
CLI_CONCURRENCY = 4
# Retries per request for 429 / 5xx / transport errors, with exponential backoff.
WORKER_MAX_RETRIES = 4
WORKER_BACKOFF_BASE_SECONDS = 1.0
WORKER_BACKOFF_MAX_SECONDS = 30.0
WORKER_TIMEOUT_SECONDS = 600.0
# Anthropic requires max_tokens; non-streaming requests stay well under the HTTP timeout at this size.
WORKER_MAX_OUTPUT_TOKENS = 16_000

ANTHROPIC_DEFAULT_BASE_URL = "https://api.anthropic.com"
ANTHROPIC_DEFAULT_MODEL = "claude-opus-5-5"
OPENAI_DEFAULT_BASE_URL = "https://api.openai.com/v1"
# Bearer token sent when only WORKER_BASE_URL is set (local routers usually ignore it).
LOCAL_BEARER_TOKEN = "sk-local"
# Subscription mode: headless CLI workers on the CLI's own login.
CLI_PROVIDER = "claude-cli"
CLI_DEFAULT_MODEL = "haiku"
CODEX_PROVIDER = "codex-cli"
CODEX_DEFAULT_MODEL = None  # the codex CLI's own default

API_PROVIDERS = ("anthropic", "openai")
CLI_PROVIDERS = (CLI_PROVIDER, CODEX_PROVIDER)
PROVIDERS = ("auto", *API_PROVIDERS, *CLI_PROVIDERS)

# provider -> (binary name, path variable, locator)
_CLIS = {
    CLI_PROVIDER: ("claude", CLI_PATH_ENV, find_claude_cli),
    CODEX_PROVIDER: ("codex", CODEX_PATH_ENV, find_codex_cli),
}

# ``(cli provider, env) -> absolute path or None``; replaceable in tests.
CliLocator = Callable[[str, dict[str, str]], str | None]


def locate_cli(provider: str, env: dict[str, str] | None = None) -> str | None:
    env = os.environ if env is None else env
    return _CLIS[provider][2](env)


def missing_cli_message(provider: str, env: dict[str, str] | None = None) -> str:
    name, var, _ = _CLIS[provider]
    env = os.environ if env is None else env
    if (env.get(var) or "").strip():
        return f"{var} is set to {env[var].strip()!r}, which is not an executable {name} binary."
    where = "PATH or the VS Code extension" if provider == CLI_PROVIDER else "PATH"
    return f"WORKER_PROVIDER={provider} needs the {name} CLI, but it was not found on {where}. Set {var} to the binary."


@dataclass(frozen=True)
class WorkerSettings:
    """How ``batch_compile`` executes, resolved from the environment at call time."""

    execution: str  # "api" or "subscription"
    provider: str  # "anthropic"/"openai" (api) or "claude-cli"/"codex-cli" (subscription)
    concurrency: int
    model: str | None = None  # None: no default for the provider (openai) or the CLI's own (codex)
    base_url: str | None = None  # api mode only
    api_key: str | None = None  # api mode only
    cli_path: str | None = None  # subscription mode: the located binary (None: locate at call time)


def worker_settings(env: dict[str, str] | None = None, locate: CliLocator | None = None) -> WorkerSettings:
    """Read WORKER_API_KEY, WORKER_BASE_URL, WORKER_MODEL, WORKER_PROVIDER and WORKER_CONCURRENCY.

    WORKER_PROVIDER is ``auto`` (the default), ``anthropic``, ``openai``, ``claude-cli`` or
    ``codex-cli``. ``auto`` picks API mode whenever WORKER_API_KEY or WORKER_BASE_URL is set;
    otherwise subscription mode through the ``claude`` CLI if it is found, else the ``codex`` CLI.
    A CLI path variable (CLAUDE_CLI_PATH, CODEX_CLI_PATH) that is set but wrong is an error, never
    skipped over. Raises ``ValueError`` with the fix when no worker can run.
    """
    env = os.environ if env is None else env
    locate = locate or locate_cli
    get = lambda name: (env.get(name) or "").strip() or None  # noqa: E731 - blank means unset
    api_key, base_url, model = get("WORKER_API_KEY"), get("WORKER_BASE_URL"), get("WORKER_MODEL")
    concurrency = get("WORKER_CONCURRENCY")
    if concurrency is not None and not (concurrency.isdigit() and int(concurrency) >= 1):
        raise ValueError(f"WORKER_CONCURRENCY must be a whole number of at least 1, got {concurrency!r}")
    provider = (get("WORKER_PROVIDER") or "auto").lower()
    if provider not in PROVIDERS:
        raise ValueError(f"WORKER_PROVIDER must be one of {', '.join(PROVIDERS)}; got {provider!r}")

    if provider in CLI_PROVIDERS or (provider == "auto" and api_key is None and base_url is None):
        if provider == "auto":
            for candidate in CLI_PROVIDERS:
                if (path := locate(candidate, env)) is not None:
                    provider = candidate
                    break
                if get(_CLIS[candidate][1]) is not None:  # a wrong path variable is reported
                    raise ValueError(missing_cli_message(candidate, env))
            else:
                raise ValueError(
                    "no worker is available: set WORKER_API_KEY or WORKER_BASE_URL for API mode, or "
                    f"install and log in to the claude or codex CLI (or set {CLI_PATH_ENV} / "
                    f"{CODEX_PATH_ENV}) for subscription mode."
                )
        elif (path := locate(provider, env)) is None:
            raise ValueError(missing_cli_message(provider, env))
        default_model = CLI_DEFAULT_MODEL if provider == CLI_PROVIDER else CODEX_DEFAULT_MODEL
        return WorkerSettings(
            execution="subscription",
            provider=provider,
            concurrency=int(concurrency or CLI_CONCURRENCY),
            model=model or default_model,
            cli_path=path,
        )

    if api_key is None and base_url is None:
        raise ValueError(f"WORKER_PROVIDER={provider} needs WORKER_API_KEY or WORKER_BASE_URL")
    if provider == "auto":
        if base_url is not None:
            host = urlsplit(base_url).hostname or ""
            provider = "anthropic" if "anthropic" in host else "openai"
        else:
            provider = "anthropic" if api_key.startswith("sk-ant-") else "openai"
    if base_url is None:
        base_url = ANTHROPIC_DEFAULT_BASE_URL if provider == "anthropic" else OPENAI_DEFAULT_BASE_URL
    if model is None and provider == "anthropic":
        model = ANTHROPIC_DEFAULT_MODEL
    return WorkerSettings(
        execution="api",
        provider=provider,
        concurrency=int(concurrency or WORKER_CONCURRENCY),
        model=model,
        base_url=base_url,
        api_key=api_key or LOCAL_BEARER_TOKEN,
    )


# --- tokenizer ---------------------------------------------------------------

# tiktoken encoding used for counting. o200k_base is a reasonable proxy for modern
# LLM tokenizers; counts for non-OpenAI models are approximate.
TOKEN_ENCODING = os.environ.get("KVALVE_ENCODING") or os.environ.get("AI_COMPILER_ENCODING") or "o200k_base"
