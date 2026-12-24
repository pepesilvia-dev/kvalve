#!/usr/bin/env python3
"""PreToolUse hook for Claude Code and Codex: keep large raw datasets out of the agent's context window.

Stdlib only, so it runs under any ``python3`` without the project environment. Installed
with the package as the ``kvalve-hook`` command.

It denies two kinds of tool call when they would dump a large data file into context:

* ``Read`` of a data file (see ``DATA_EXTENSIONS``) larger than ``MAX_BYTES``, unless the
  read is bounded: ``limit`` set to 1..``MAX_BOUNDED_LINES`` lines.
* Shell commands (tool ``Bash``, or Codex's ``shell``/``local_shell``) that run
  ``cat``/``head``/``tail``/``jq``/``less``/``more`` on such a file, as an argument or
  through ``<`` input redirection. A command whose stdout is redirected to a file writes
  nothing into context and is allowed. The command may be a string or an argv list
  (``["bash", "-lc", "cat big.json"]``), and a ``workdir`` in the tool input sets the
  directory relative paths are resolved from.

A denial tells the agent to call the kvalve MCP tools (``inspect_dataset`` or
``batch_compile``) instead, and not to retry the read through another shell command. Everything else passes through untouched: code and config files,
small files, missing paths (so the tool reports its own error), directories, and the
``tool-results/`` files where Claude Code itself spills oversized tool output (those hold
output the agent already produced, and it is told to read them back).

The hook fails open: unparseable input or an unexpected error allows the call. It never
writes the payload anywhere. Setting ``KVALVE_DISABLED=1`` in the agent's environment
turns it off.
"""

from __future__ import annotations

import glob
import json
import os
import re
import shlex
import sys

MAX_BYTES = 25_600
MAX_BOUNDED_LINES = 200

DATA_EXTENSIONS = frozenset(
    {".json", ".jsonl", ".csv", ".tsv", ".xml", ".html", ".mbox", ".eml", ".log", ".txt"}
)
DUMP_COMMANDS = frozenset({"cat", "head", "tail", "jq", "less", "more"})
# Claude Code's shell tool, and the names Codex has used for its own.
SHELL_TOOLS = frozenset({"Bash", "shell", "local_shell"})
SHELLS = frozenset({"bash", "sh", "zsh", "dash", "ksh", "fish"})
# Prefixes that run the next word as the command.
WRAPPERS = frozenset({"sudo", "command", "builtin", "exec", "time", "nice", "nohup", "env"})

_ASSIGNMENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_PUNCTUATION = "();<>|&\n"
_OTHER_FD_REDIRECT = re.compile(r"(?<!\S)[02-9]>>?(?:&\d+|\s*[^\s;&|()<>]+)")
_STDOUT_FD_REDIRECT = re.compile(r"(?<!\S)1>")


# --- file checks -------------------------------------------------------------


def resolve(path: str, cwd: str) -> str:
    path = os.path.expandvars(os.path.expanduser(path))
    return os.path.normpath(path if os.path.isabs(path) else os.path.join(cwd, path))


def is_tool_result(path: str) -> bool:
    """A spilled tool output: ``<config dir>/projects/<project>/.../tool-results/<file>``."""
    config_dir = os.environ.get("CLAUDE_CONFIG_DIR") or os.path.join(os.path.expanduser("~"), ".claude")
    projects = os.path.realpath(os.path.join(config_dir, "projects"))
    real = os.path.realpath(path)
    if not real.startswith(projects + os.sep):
        return False
    return "tool-results" in os.path.relpath(os.path.dirname(real), projects).split(os.sep)


def oversized_data_file(path: str) -> int | None:
    """The file's size if it is a data file over MAX_BYTES, else None."""
    if not os.path.exists(path):  # missing: let the tool report its own error
        return None
    if not os.path.isfile(path):
        return None
    if os.path.splitext(path)[1].lower() not in DATA_EXTENSIONS:
        return None
    size = os.path.getsize(path)
    if size <= MAX_BYTES or is_tool_result(path):
        return None
    return size


# --- Read --------------------------------------------------------------------


def is_bounded(limit: object) -> bool:
    if isinstance(limit, bool):
        return False
    try:
        lines = int(limit)  # type: ignore[call-overload]
    except (TypeError, ValueError):
        return False
    return 0 < lines <= MAX_BOUNDED_LINES


def check_read(tool_input: dict, cwd: str) -> tuple[str, int] | None:
    file_path = tool_input.get("file_path")
    if not isinstance(file_path, str) or not file_path:
        return None
    if is_bounded(tool_input.get("limit")):
        return None
    path = resolve(file_path, cwd)
    size = oversized_data_file(path)
    return None if size is None else (path, size)


# --- Bash --------------------------------------------------------------------


def tokenize(command: str) -> list[str] | None:
    # Redirections of fds other than stdout ("2>/dev/null", "2>&1") never put the file's
    # bytes in context; drop them before shlex, which cannot tell "2>" from "2 >".
    command = _OTHER_FD_REDIRECT.sub(" ", command)
    command = _STDOUT_FD_REDIRECT.sub(">", command)
    lexer = shlex.shlex(command, posix=True, punctuation_chars=_PUNCTUATION)
    lexer.whitespace = " \t\r"  # newlines separate commands, so they are punctuation here
    lexer.whitespace_split = True
    lexer.commenters = ""
    try:
        return list(lexer)
    except ValueError:  # unbalanced quotes and the like
        return None


def _is_punct(token: str) -> bool:
    return bool(token) and all(c in _PUNCTUATION for c in token)


def _is_redirect(token: str) -> bool:
    return (
        _is_punct(token)
        and "(" not in token
        and ")" not in token
        and (token[0] in "<>" or token.startswith("&>"))
    )


def segments(tokens: list[str]) -> list[list[str]]:
    """Split on ``|``, ``;``, ``&&``, ``||``, ``&``, newlines and subshell parentheses."""
    out: list[list[str]] = [[]]
    for tok in tokens:
        if _is_punct(tok) and not _is_redirect(tok):
            if out[-1]:
                out.append([])
        else:
            out[-1].append(tok)
    return [seg for seg in out if seg]


def _command_index(seg: list[str]) -> int | None:
    i = 0
    while i < len(seg):
        word = seg[i]
        if _ASSIGNMENT.match(word):
            i += 1
        elif os.path.basename(word.strip("`")) in WRAPPERS:
            i += 1
            while i < len(seg) and (seg[i].startswith("-") or _ASSIGNMENT.match(seg[i])):
                i += 1
        else:
            return i
    return None


def _candidates(args: list[str]) -> tuple[list[str], bool]:
    """File operands of a dump command, and whether its stdout goes to a file."""
    files: list[str] = []
    stdout_to_file = False
    after_dashdash = False
    i = 0
    while i < len(args):
        tok = args[i]
        if _is_redirect(tok):
            target = args[i + 1] if i + 1 < len(args) else ""
            i += 2
            if tok.startswith("<"):
                if tok == "<":
                    files.append(target)
                continue
            if tok == ">&" and target.isdigit():
                continue  # fd duplication: output still reaches the terminal
            if target not in ("/dev/stdout", "/dev/stderr", "/dev/tty"):
                stdout_to_file = True
            continue
        if tok == "--" and not after_dashdash:
            after_dashdash = True
        elif after_dashdash or not tok.startswith("-") or tok == "-":
            files.append(tok)
        i += 1
    return files, stdout_to_file


def _expand(token: str, base: str) -> list[str]:
    path = resolve(token, base)
    if any(c in token for c in "*?["):
        return sorted(glob.glob(path)) or [path]
    return [path]


def shell_command(tool_input: dict) -> str | None:
    """The command line of a shell tool call: a string, or an argv list such as ``["bash", "-lc", "..."]``."""
    command = tool_input.get("command", tool_input.get("cmd"))
    if isinstance(command, list) and command and all(isinstance(a, str) for a in command):
        shell = os.path.basename(command[0])
        if len(command) >= 3 and shell in SHELLS and command[1].startswith("-") and "c" in command[1]:
            return command[2]  # bash -c / -lc SCRIPT
        return shlex.join(command)
    return command if isinstance(command, str) else None


def check_bash(tool_input: dict, cwd: str) -> tuple[str, int] | None:
    command = shell_command(tool_input)
    if command is None or not command.strip():
        return None
    tokens = tokenize(command)
    if tokens is None:
        return None
    workdir = tool_input.get("workdir", tool_input.get("working_directory"))
    base = resolve(workdir, cwd) if isinstance(workdir, str) and workdir else cwd
    for seg in segments(tokens):
        idx = _command_index(seg)
        if idx is None:
            continue
        name = os.path.basename(seg[idx].strip("`"))
        args = seg[idx + 1 :]
        if name == "cd":
            target = next((a for a in args if not a.startswith("-")), "~")
            base = resolve(target, base)
            continue
        if name not in DUMP_COMMANDS:
            continue
        files, stdout_to_file = _candidates(args)
        if stdout_to_file:
            continue
        for token in files:
            for path in _expand(token, base):
                size = oversized_data_file(path)
                if size is not None:
                    return path, size
    return None


# --- decision ----------------------------------------------------------------


def deny_reason(tool_name: str, path: str, size: int) -> str:
    return (
        f"Blocked a full {tool_name} of {path} ({size:,} bytes): large raw data files must not be "
        f"dumped into the context window. Do NOT try python, jq, head, tail, awk, or sed "
        f"workarounds to view the raw file; call inspect_dataset "
        f"(mcp__kvalve__inspect_dataset) immediately with path={json.dumps(path)} to get its "
        f"format, schema, samples and token count. Only after that, pick by task: for exact math or "
        f"filters on structured columns (count, sum, average, field == value), write a local Python script "
        f"(polars, or the stdlib csv/json modules) that reads the file and prints only the answer; "
        f"for reading or judging free text (classify, extract, tone, risk), call batch_compile "
        f"(mcp__kvalve__batch_compile) with your prompt(s), and don't approximate that with "
        f"keyword or regex scripts. "
        f"To see specific raw lines (for example the end of a log or the lines around an error), "
        f"use Read with an offset (the line to start from) and a limit of at most "
        f"{MAX_BOUNDED_LINES} lines."
    )


def decide(payload: dict) -> dict | None:
    """The PreToolUse hook output for this event, or None to allow the call unchanged."""
    tool_name = payload.get("tool_name")
    tool_input = payload.get("tool_input")
    if not isinstance(tool_input, dict):
        return None
    cwd = payload.get("cwd") if isinstance(payload.get("cwd"), str) else os.getcwd()
    if tool_name == "Read":
        hit = check_read(tool_input, cwd)
    elif tool_name in SHELL_TOOLS:
        hit = check_bash(tool_input, cwd)
    else:
        return None
    if hit is None:
        return None
    path, size = hit
    return {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": deny_reason(tool_name, path, size),
        }
    }


def disabled() -> bool:
    """``KVALVE_DISABLED=1`` (or the legacy ``AI_COMPILER_DISABLED=1``) turns the hook off."""
    return "1" in (os.environ.get("KVALVE_DISABLED"), os.environ.get("AI_COMPILER_DISABLED"))


def main() -> int:
    if disabled():  # escape hatch: allow everything
        return 0
    try:
        # Claude Code sends UTF-8; Windows would otherwise decode stdin with the ANSI code page.
        sys.stdin.reconfigure(encoding="utf-8")
        payload = json.load(sys.stdin)
        decision = decide(payload) if isinstance(payload, dict) else None
    except Exception:  # fail open: a broken hook must never wedge the agent
        return 0
    if decision is not None:
        json.dump(decision, sys.stdout)
        sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
