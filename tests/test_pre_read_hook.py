"""The PreToolUse hook that keeps large data files out of the outer agent's context."""

import importlib.util
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import set_home

ROOT = Path(__file__).resolve().parent.parent
HOOK = ROOT / "src" / "kvalve" / "hook.py"

_spec = importlib.util.spec_from_file_location("pre_read_hook", HOOK)
hook = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hook)

BIG = hook.MAX_BYTES + 1


def make(path: Path, size: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x" * size)
    return path


def read(path, cwd, **extra) -> dict | None:
    return hook.decide({"tool_name": "Read", "tool_input": {"file_path": str(path), **extra}, "cwd": str(cwd)})


def bash(command: str, cwd) -> dict | None:
    return hook.decide({"tool_name": "Bash", "tool_input": {"command": command}, "cwd": str(cwd)})


def assert_denied(decision: dict | None, path: Path | None = None) -> None:
    assert decision is not None
    out = decision["hookSpecificOutput"]
    assert out["hookEventName"] == "PreToolUse"
    assert out["permissionDecision"] == "deny"
    assert "inspect_dataset" in out["permissionDecisionReason"]
    assert "batch_compile" in out["permissionDecisionReason"]
    assert "offset" in out["permissionDecisionReason"] and "limit" in out["permissionDecisionReason"]
    assert "Do NOT try python, jq, head, tail, awk, or sed workarounds" in out["permissionDecisionReason"]
    assert "call inspect_dataset (mcp__kvalve__inspect_dataset) immediately" in out["permissionDecisionReason"]
    if path is not None:
        assert str(path) in out["permissionDecisionReason"]


# --- Read ---------------------------------------------------------------------


@pytest.mark.parametrize("ext", sorted(hook.DATA_EXTENSIONS))
def test_read_of_large_data_file_is_denied(tmp_path, ext):
    f = make(tmp_path / f"data{ext}", BIG)
    assert_denied(read(f, tmp_path), f)


def test_extension_match_is_case_insensitive(tmp_path):
    assert_denied(read(make(tmp_path / "DATA.JSON", BIG), tmp_path))


@pytest.mark.parametrize("ext", [".py", ".rs", ".ts", ".js", ".md", ".toml", ".yaml", ""])
def test_code_and_config_files_are_untouched(tmp_path, ext):
    f = make(tmp_path / f"big{ext}", BIG * 10)
    assert read(f, tmp_path) is None
    assert bash(f"cat {shlex.quote(str(f))}", tmp_path) is None


def test_threshold_is_strictly_over_25600_bytes(tmp_path):
    assert hook.MAX_BYTES == 25_600
    assert read(make(tmp_path / "edge.json", 25_600), tmp_path) is None
    assert_denied(read(make(tmp_path / "over.json", 25_601), tmp_path))


def test_missing_file_falls_through(tmp_path):
    assert read(tmp_path / "missing.json", tmp_path) is None
    assert bash(f"cat {shlex.quote(str(tmp_path / 'missing.json'))}", tmp_path) is None


def test_directory_falls_through(tmp_path):
    (tmp_path / "dir.json").mkdir()
    assert read(tmp_path / "dir.json", tmp_path) is None


@pytest.mark.parametrize("limit", [1, 50, 200, "200"])
def test_bounded_read_is_allowed(tmp_path, limit):
    assert read(make(tmp_path / "big.csv", BIG), tmp_path, limit=limit) is None


def test_bounded_read_with_offset_is_allowed(tmp_path):
    assert read(make(tmp_path / "app.log", BIG), tmp_path, offset=48_200, limit=200) is None


@pytest.mark.parametrize("extra", [{"limit": 201}, {"limit": 0}, {"limit": None}, {"offset": 100}, {"limit": True}])
def test_unbounded_read_is_denied(tmp_path, extra):
    assert_denied(read(make(tmp_path / "big.csv", BIG), tmp_path, **extra))


def test_relative_path_resolves_against_cwd(tmp_path):
    f = make(tmp_path / "sub" / "big.jsonl", BIG)
    assert_denied(read("sub/big.jsonl", tmp_path), f)
    assert read("sub/big.jsonl", tmp_path / "sub") is None  # resolves to sub/sub/big.jsonl: missing


def test_spilled_tool_results_stay_readable(tmp_path, monkeypatch):
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / ".claude"))
    session = tmp_path / ".claude" / "projects" / "-home-me-proj" / "0a1b-session"
    spilled = make(session / "tool-results" / "abc123.txt", BIG)
    assert read(spilled, tmp_path) is None
    assert bash(f"cat {shlex.quote(str(spilled))}", tmp_path) is None
    # Only the tool-results directory is exempt, and only under the Claude config directory.
    assert_denied(read(make(session / "notes.txt", BIG), tmp_path))
    assert_denied(read(make(tmp_path / "tool-results" / "abc123.txt", BIG), tmp_path))


def test_tool_results_default_to_the_home_claude_directory(tmp_path, monkeypatch):
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    set_home(monkeypatch, tmp_path)
    spilled = make(tmp_path / ".claude" / "projects" / "p" / "s" / "tool-results" / "out.txt", BIG)
    assert read(spilled, tmp_path) is None


def test_old_wave_chunk_files_are_no_longer_exempt(tmp_path):
    wave = tmp_path / ".kvalve" / "waves" / "abc123"
    make(wave / "manifest.json", 10)
    make(wave / "chunk_1.txt", BIG)
    assert_denied(read(make(wave / "chunk_2.txt", BIG), tmp_path))


# --- Bash ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "command",
    [
        "cat big.json",
        "head -n 50 big.json",
        "tail -f big.json",
        "jq '.items[]' big.json",
        "less big.json",
        "more big.json",
        "/usr/bin/cat big.json",
        "cat -n -- big.json",
        "jq . < big.json",
        "cat big.json | jq .",
        "ls && cat big.json",
        "echo start; head big.json",
        "echo start\ncat big.json",
        "LC_ALL=C sudo cat big.json",
        "echo $(cat big.json)",
        "cat *.json",
        "cat big.json 2>/dev/null",
        "cat big.json 2>&1 | head -n 5",
        "cat big.json 1>&2",
    ],
)
def test_bash_dump_of_large_data_file_is_denied(tmp_path, command):
    f = make(tmp_path / "big.json", BIG)
    assert_denied(bash(command, tmp_path), f)


def test_bash_follows_cd(tmp_path):
    f = make(tmp_path / "data" / "big.csv", BIG)
    assert_denied(bash("cd data && tail big.csv", tmp_path), f)


@pytest.mark.parametrize(
    "command",
    [
        "wc -l big.json",
        "ls -la big.json",
        "python3 -c 'print(1)'",
        "head -n 2000 big.json > sample.json",
        "cat big.json >> combined.json",
        "head -n 2 > out.txt",  # "2 >" is an argument, then a stdout redirect
        "grep -c error small.log",
        "cat small.log",
        "cat 'unterminated",
        "",
    ],
)
def test_bash_harmless_commands_are_allowed(tmp_path, command):
    make(tmp_path / "big.json", BIG)
    make(tmp_path / "small.log", 100)
    assert bash(command, tmp_path) is None


# --- Codex shell tools ------------------------------------------------------------


@pytest.mark.parametrize("tool", sorted(hook.SHELL_TOOLS))
def test_every_shell_tool_name_is_checked(tmp_path, tool):
    f = make(tmp_path / "big.json", BIG)
    decision = hook.decide({"tool_name": tool, "tool_input": {"command": "cat big.json"}, "cwd": str(tmp_path)})
    assert_denied(decision, f)
    assert f"Blocked a full {tool} of" in decision["hookSpecificOutput"]["permissionDecisionReason"]


@pytest.mark.parametrize(
    "argv",
    [
        ["bash", "-lc", "cat big.json"],
        ["/bin/bash", "-c", "cd sub/.. && head -n 5 big.json"],
        ["sh", "-c", "jq . < big.json"],
        ["cat", "big.json"],
        ["/usr/bin/tail", "-n", "20", "big.json"],
    ],
)
def test_argv_list_commands_are_checked(tmp_path, argv):
    (tmp_path / "sub").mkdir()
    f = make(tmp_path / "big.json", BIG)
    assert_denied(hook.decide({"tool_name": "shell", "tool_input": {"command": argv}, "cwd": str(tmp_path)}), f)


@pytest.mark.parametrize(
    "argv",
    [["bash", "-lc", "ls -la"], ["bash", "-lc", "cat big.json > copy.json"], ["python3", "big.json"], [], ["cat", 3]],
)
def test_harmless_or_malformed_argv_lists_pass(tmp_path, argv):
    make(tmp_path / "big.json", BIG)
    assert hook.decide({"tool_name": "shell", "tool_input": {"command": argv}, "cwd": str(tmp_path)}) is None


@pytest.mark.parametrize("key", ["workdir", "working_directory"])
def test_shell_workdir_sets_the_base_for_relative_paths(tmp_path, key):
    f = make(tmp_path / "data" / "big.json", BIG)
    tool_input = {"command": ["bash", "-lc", "cat big.json"], key: "data"}
    assert_denied(hook.decide({"tool_name": "local_shell", "tool_input": tool_input, "cwd": str(tmp_path)}), f)
    # Without the workdir the relative path names a missing file, which falls through.
    assert hook.decide({"tool_name": "local_shell", "tool_input": {"command": "cat big.json"}, "cwd": str(tmp_path)}) is None


def test_cmd_key_is_accepted_as_the_command(tmp_path):
    f = make(tmp_path / "big.json", BIG)
    assert_denied(hook.decide({"tool_name": "Bash", "tool_input": {"cmd": "head big.json"}, "cwd": str(tmp_path)}), f)


def test_codex_bash_event_is_denied_end_to_end(tmp_path):
    # The shape Codex sends to a "Bash" matcher: a string command and Codex's own fields.
    f = make(tmp_path / "data" / "enron.json", BIG)
    event = {
        "session_id": "s",
        "turn_id": "t",
        "hook_event_name": "PreToolUse",
        "tool_name": "Bash",
        "tool_input": {"command": "cat data/enron.json | head -n 5"},
        "cwd": str(tmp_path),
        "permission_mode": "default",
    }
    proc = run_hook(json.dumps(event))
    assert proc.returncode == 0
    assert_denied(json.loads(proc.stdout), f)


# --- other events and the process contract ---------------------------------------


def test_other_tools_and_malformed_input_pass(tmp_path):
    f = make(tmp_path / "big.json", BIG)
    assert hook.decide({"tool_name": "Write", "tool_input": {"file_path": str(f)}}) is None
    assert hook.decide({"tool_name": "Read", "tool_input": "nonsense"}) is None
    assert hook.decide({"tool_name": "Read", "tool_input": {}}) is None


DISABLE_VARS = ("KVALVE_DISABLED", "AI_COMPILER_DISABLED")


def run_hook(stdin: str, **env: str) -> subprocess.CompletedProcess:
    environ = {k: v for k, v in os.environ.items() if k not in DISABLE_VARS} | env
    return subprocess.run(
        [sys.executable, str(HOOK)], input=stdin, capture_output=True, text=True, encoding="utf-8", timeout=30, env=environ
    )


def test_process_emits_deny_json_and_exits_zero(tmp_path):
    f = make(tmp_path / "big.json", BIG)
    event = {
        "session_id": "s",
        "hook_event_name": "PreToolUse",
        "tool_name": "Read",
        "tool_input": {"file_path": str(f)},
        "cwd": str(tmp_path),
    }
    proc = run_hook(json.dumps(event))
    assert proc.returncode == 0
    assert_denied(json.loads(proc.stdout), f)


def test_process_allows_silently(tmp_path):
    event = {"tool_name": "Read", "tool_input": {"file_path": str(tmp_path / "x.json")}, "cwd": str(tmp_path)}
    proc = run_hook(json.dumps(event))
    assert proc.returncode == 0 and proc.stdout == ""


@pytest.mark.parametrize("var", DISABLE_VARS)  # AI_COMPILER_DISABLED: legacy alias, still honoured
@pytest.mark.parametrize(("value", "denied"), [("1", False), ("0", True), ("", True), ("true", True)])
def test_disable_variable_bypasses_the_hook(tmp_path, var, value, denied):
    f = make(tmp_path / "big.json", BIG)
    event = {"tool_name": "Read", "tool_input": {"file_path": str(f)}, "cwd": str(tmp_path)}
    proc = run_hook(json.dumps(event), **{var: value})
    assert proc.returncode == 0
    if denied:
        assert_denied(json.loads(proc.stdout), f)
    else:
        assert proc.stdout == ""


def test_process_reads_non_ascii_paths_as_utf8(tmp_path):
    # PYTHONIOENCODING=latin-1 stands in for Windows, where stdin defaults to the ANSI code page.
    f = make(tmp_path / "données" / "café.json", BIG)
    event = {"tool_name": "Read", "tool_input": {"file_path": str(f)}, "cwd": str(tmp_path)}
    proc = run_hook(json.dumps(event, ensure_ascii=False), PYTHONIOENCODING="latin-1")
    assert proc.returncode == 0
    assert_denied(json.loads(proc.stdout), f)


@pytest.mark.parametrize("stdin", ["", "not json", "[1, 2]"])
def test_process_fails_open(stdin):
    proc = run_hook(stdin)
    assert proc.returncode == 0 and proc.stdout == ""


def test_hook_is_stdlib_only():
    imports = {
        line.split()[1].split(".")[0]
        for line in HOOK.read_text(encoding="utf-8").splitlines()
        if line.startswith(("import ", "from "))
    }
    assert imports <= set(sys.stdlib_module_names) | {"__future__"}


# --- registration ---------------------------------------------------------------


def test_settings_register_hook_and_server():
    settings = json.loads((ROOT / ".claude" / "settings.json").read_text(encoding="utf-8"))
    (entry,) = settings["hooks"]["PreToolUse"]
    assert set(entry["matcher"].split("|")) == {"Read", "Bash"}
    (command,) = entry["hooks"]
    assert command["type"] == "command" and "src/kvalve/hook.py" in command["command"]
    assert "kvalve" in settings["enabledMcpjsonServers"]

    server = json.loads((ROOT / ".mcp.json").read_text(encoding="utf-8"))["mcpServers"]["kvalve"]
    assert [server["command"], *server["args"]] == ["uv", "run", "kvalve"]
