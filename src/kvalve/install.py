"""``kvalve install``: register the MCP server and the read-guard hook with Claude Code and Codex.

* ``kvalve install claude``: ``mcpServers.kvalve`` in ``~/.claude.json`` and a ``PreToolUse``
  (``Read|Bash``) ``kvalve-hook`` entry in ``~/.claude/settings.json``. Both live in
  ``$CLAUDE_CONFIG_DIR`` instead when it is set.
* ``kvalve install codex``: ``[mcp_servers.kvalve]`` and ``[features] hooks = true`` in
  ``~/.codex/config.toml``, and a ``PreToolUse`` (``Bash``) entry in ``~/.codex/hooks.json``
  (``$CODEX_HOME`` instead of ``~/.codex`` when set). Codex runs a hook only after the user
  trusts it with ``/hooks``, so the command ends with that reminder.
* ``kvalve install --all``: both, for each one that is detected.

Every file is merged, never replaced: other servers, hooks, settings and TOML comments stay as
they are, and a value the user set in the server's ``env`` is kept. Running it again changes
nothing. A file that does not parse is reported and left untouched, and each target is written
only after all of its files have been merged. Writes are atomic and keep the file's mode (new
files are created ``0600``); a symlinked config file is written through to its target.

The commands are written as ``kvalve`` and ``kvalve-hook`` when those are installed on ``PATH``
(``uv tool install kvalve``), else as ``uvx kvalve`` and ``uvx --from kvalve kvalve-hook``, so
no prior install is needed. ``uvx`` puts its own throwaway environment on ``PATH`` while it runs,
so a match inside the running interpreter's environment does not count as installed.
"""

from __future__ import annotations

import argparse
import contextlib
import glob
import json
import os
import shutil
import stat
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import tomlkit
from tomlkit.exceptions import TOMLKitError

SERVER_NAME = "kvalve"
HOOK_TIMEOUT = 30
CLAUDE_MATCHER = "Read|Bash"
CODEX_MATCHER = "Bash"
PROVIDERS = ("auto", "anthropic", "openai", "claude-cli", "codex-cli")
TARGETS = ("claude", "codex")


class InstallError(Exception):
    """A config file could not be merged; nothing was written for that target."""


def which(name: str) -> str | None:
    return shutil.which(name)


# --- commands ------------------------------------------------------------------


def _installed(name: str) -> bool:
    """``name`` is on PATH and outside this interpreter's own environment."""
    found = which(name)
    if not found:
        return False
    # Compare directories, not the executable: ~/.local/bin/kvalve from `uv tool install` is a
    # symlink into the tool's environment, which is sys.prefix when that copy is running.
    directory = os.path.normcase(os.path.realpath(os.path.dirname(os.path.abspath(found))))
    prefix = os.path.normcase(os.path.realpath(sys.prefix))
    return not (directory == prefix or directory.startswith(prefix + os.sep))


def server_command() -> tuple[str, list[str]]:
    return ("kvalve", []) if _installed("kvalve") else ("uvx", ["kvalve"])


def hook_command() -> str:
    return "kvalve-hook" if _installed("kvalve-hook") else "uvx --from kvalve kvalve-hook"


# --- locations -----------------------------------------------------------------


def claude_paths() -> tuple[Path, Path]:
    """``(.claude.json, settings.json)`` for the user scope."""
    config_dir = os.environ.get("CLAUDE_CONFIG_DIR")
    if config_dir:
        base = Path(config_dir).expanduser()
        return base / ".claude.json", base / "settings.json"
    home = Path.home()
    return home / ".claude.json", home / ".claude" / "settings.json"


def codex_home() -> Path:
    configured = os.environ.get("CODEX_HOME")
    return Path(configured).expanduser() if configured else Path.home() / ".codex"


def claude_detected() -> bool:
    config_json, settings = claude_paths()
    return bool(which("claude")) or config_json.exists() or settings.parent.is_dir()


def codex_detected() -> bool:
    return bool(which("codex")) or codex_home().is_dir()


def _bundled_codex() -> str | None:
    """The newest ``codex`` binary shipped inside the VS Code extension, if any."""
    home = Path.home()
    found: list[str] = []
    for root in (".vscode-server", ".vscode"):
        for name in ("codex", "codex.exe"):
            found += glob.glob(str(home / root / "extensions" / "openai.chatgpt-*" / "bin" / "*" / name))
    return max(found, key=os.path.getmtime) if found else None


def _display(path: Path) -> str:
    home = str(Path.home())
    text = str(path)
    return "~" + text[len(home) :] if text == home or text.startswith(home + os.sep) else text


# --- files ---------------------------------------------------------------------


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except (OSError, UnicodeDecodeError) as e:
        raise InstallError(f"cannot read {_display(path)}: {e}") from e


def _load_json(path: Path) -> dict[str, Any]:
    text = _read_text(path)
    if text is None or not text.strip():
        return {}
    try:
        value = json.loads(text)
    except json.JSONDecodeError as e:
        raise InstallError(f"{_display(path)} is not valid JSON ({e}); fix it and run this again") from e
    if not isinstance(value, dict):
        raise InstallError(f"{_display(path)} does not hold a JSON object; fix it and run this again")
    return value


def _dump_json(value: dict[str, Any]) -> str:
    return json.dumps(value, indent=2, ensure_ascii=False) + "\n"


def write_atomic(path: Path, text: str) -> None:
    """Replace ``path`` with ``text`` in one rename, keeping its mode (``0600`` when new)."""
    if path.is_symlink():  # a dotfiles-managed config: write the file it points to
        path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = stat.S_IMODE(path.stat().st_mode) if path.exists() else 0o600
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        os.chmod(tmp, mode)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp)
        raise


@dataclass
class Change:
    path: Path
    text: str | None  # None: the file already holds this configuration
    summary: str


@dataclass
class Plan:
    target: str
    changes: list[Change] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


# --- merging -------------------------------------------------------------------


def _is_kvalve_hook(entry: Any) -> bool:
    return isinstance(entry, dict) and isinstance(entry.get("command"), str) and "kvalve-hook" in entry["command"].split()


def merge_hook(settings: dict[str, Any], matcher: str, command: str, where: str) -> str | None:
    """Add a ``PreToolUse`` group running ``command`` for ``matcher``; None if already there.

    Older kvalve-hook entries (another command or matcher) are replaced, not duplicated. An
    entry that already matches keeps its other fields, so a Codex hook the user has trusted
    keeps its hash.
    """
    hooks = settings.setdefault("hooks", {})
    if not isinstance(hooks, dict):
        raise InstallError(f"{where}: 'hooks' is not an object; fix it and run this again")
    groups = hooks.setdefault("PreToolUse", [])
    if not isinstance(groups, list):
        raise InstallError(f"{where}: 'hooks.PreToolUse' is not a list; fix it and run this again")
    for group in groups:
        if isinstance(group, dict) and group.get("matcher") == matcher:
            entries = group.get("hooks")
            if isinstance(entries, list) and any(_is_kvalve_hook(h) and h["command"] == command for h in entries):
                return None
    kept: list[Any] = []
    replaced = False
    for group in groups:
        entries = group.get("hooks") if isinstance(group, dict) else None
        if isinstance(entries, list) and any(_is_kvalve_hook(h) for h in entries):
            replaced = True
            rest = [h for h in entries if not _is_kvalve_hook(h)]
            if not rest:
                continue
            group = {**group, "hooks": rest}
        kept.append(group)
    kept.append({"matcher": matcher, "hooks": [{"type": "command", "command": command, "timeout": HOOK_TIMEOUT}]})
    hooks["PreToolUse"] = kept
    return f"{'replaced the' if replaced else 'added a'} PreToolUse hook for {matcher} ({command})"


def _apply_provider(env: Any, provider: str | None, default: str | None = None) -> None:
    """Set (or, for ``auto``, remove) ``WORKER_PROVIDER`` in a dict or TOML table.

    ``provider`` is the user's explicit choice and always wins; ``default`` only fills a
    ``WORKER_PROVIDER`` that is not set yet.
    """
    if provider is None:
        if default is not None and "WORKER_PROVIDER" not in env:
            env["WORKER_PROVIDER"] = default
        return
    if provider == "auto":
        if "WORKER_PROVIDER" in env:
            del env["WORKER_PROVIDER"]
    elif env.get("WORKER_PROVIDER") != provider:
        env["WORKER_PROVIDER"] = provider


def merge_claude_server(cfg: dict[str, Any], command: str, args: list[str], provider: str | None) -> str | None:
    servers = cfg.setdefault("mcpServers", {})
    if not isinstance(servers, dict):
        raise InstallError("'mcpServers' in .claude.json is not an object; fix it and run this again")
    old = servers.get(SERVER_NAME)
    old = old if isinstance(old, dict) else {}
    entry = {**old, "type": "stdio", "command": command, "args": args}
    env = dict(old["env"]) if isinstance(old.get("env"), dict) else {}
    _apply_provider(env, provider)
    entry["env"] = env
    if entry == old:
        return None
    servers[SERVER_NAME] = entry
    return f"{'updated' if old else 'added'} mcpServers.{SERVER_NAME} ({' '.join([command, *args])})"


def _plain(value: Any) -> Any:
    return value.unwrap() if hasattr(value, "unwrap") else value


def merge_codex_config(
    text: str, command: str, args: list[str], provider: str | None, default: str | None = None
) -> tuple[str, list[str]]:
    """Merge the server and the hooks feature flag into config.toml text, keeping everything else."""
    try:
        doc = tomlkit.parse(text)
    except TOMLKitError as e:
        raise InstallError(f"config.toml is not valid TOML ({e}); fix it and run this again") from e
    done: list[str] = []

    servers = doc.get("mcp_servers")
    if servers is None:
        servers = tomlkit.table(is_super_table=True)
        doc["mcp_servers"] = servers
    if not isinstance(servers, dict):
        raise InstallError("config.toml: 'mcp_servers' is not a table; fix it and run this again")
    entry = servers.get(SERVER_NAME)
    is_new = entry is None
    if is_new:
        entry = tomlkit.table()
        servers[SERVER_NAME] = entry
    elif not isinstance(entry, dict):
        raise InstallError(f"config.toml: 'mcp_servers.{SERVER_NAME}' is not a table; fix it and run this again")
    before = json.dumps(_plain(entry), sort_keys=True, default=str)
    if _plain(entry.get("command")) != command:
        entry["command"] = command
    if _plain(entry.get("args")) != args:
        entry["args"] = args
    env = entry.get("env")
    had_provider = env is not None and "WORKER_PROVIDER" in env
    if env is None and (provider not in (None, "auto") or (provider is None and default is not None)):
        env = tomlkit.inline_table()
        entry["env"] = env
    if env is not None:
        _apply_provider(env, provider, default)
        if not env:
            del entry["env"]
    if json.dumps(_plain(entry), sort_keys=True, default=str) != before:
        done.append(f"{'added' if is_new else 'updated'} [mcp_servers.{SERVER_NAME}] ({' '.join([command, *args])})")
    if provider is None and default is not None and not had_provider:
        done.append(f'set WORKER_PROVIDER = "{default}" (no claude binary on PATH; --worker-provider auto undoes it)')

    features = doc.get("features")
    if features is None:
        features = tomlkit.table()
        doc["features"] = features
    if "codex_hooks" in features:  # deprecated spelling of the same flag
        del features["codex_hooks"]
        done.append("removed the deprecated [features] codex_hooks")
    if _plain(features.get("hooks")) is not True:
        features["hooks"] = True
        done.append("set [features] hooks = true")
    return tomlkit.dumps(doc), done


# --- targets -------------------------------------------------------------------


def plan_claude(provider: str | None) -> Plan:
    config_json, settings_json = claude_paths()
    plan = Plan("Claude Code")
    command, args = server_command()

    cfg = _load_json(config_json)
    summary = merge_claude_server(cfg, command, args, provider)
    plan.changes.append(Change(config_json, _dump_json(cfg) if summary else None, summary or "kvalve already registered"))

    settings = _load_json(settings_json)
    summary = merge_hook(settings, CLAUDE_MATCHER, hook_command(), _display(settings_json))
    plan.changes.append(Change(settings_json, _dump_json(settings) if summary else None, summary or "kvalve-hook already set"))

    plan.notes.append("Restart Claude Code (or run /mcp) to load the server and the hook.")
    return plan


def plan_codex(provider: str | None) -> Plan:
    home = codex_home()
    config_toml, hooks_json = home / "config.toml", home / "hooks.json"
    plan = Plan("Codex")
    command, args = server_command()

    # Auto routing picks claude-cli whenever it finds a claude binary; without one on PATH, pin
    # the workers to the Codex login this user evidently has (unless WORKER_PROVIDER is set).
    default = "codex-cli" if provider is None and not which("claude") else None
    original = _read_text(config_toml) or ""
    try:
        text, done = merge_codex_config(original, command, args, provider, default)
    except InstallError as e:
        raise InstallError(f"{_display(config_toml)}: {e}") from e
    plan.changes.append(
        Change(config_toml, text if text != original else None, "; ".join(done) or "kvalve and hooks already configured")
    )

    hooks = _load_json(hooks_json)
    summary = merge_hook(hooks, CODEX_MATCHER, hook_command(), _display(hooks_json))
    plan.changes.append(Change(hooks_json, _dump_json(hooks) if summary else None, summary or "kvalve-hook already set"))

    reminder = (
        "Codex runs a hook only after you trust it: start codex, run /hooks once and approve kvalve-hook. "
        "Using the Codex VS Code extension? Run `codex --no-daemon` in a terminal for this step."
    )
    if not which("codex") and (bundled := _bundled_codex()):
        reminder += f" The extension's binary is {_display(Path(bundled))}."
    plan.notes.append(reminder)
    return plan


PLANNERS = {"claude": plan_claude, "codex": plan_codex}


def apply(plan: Plan) -> None:
    for change in plan.changes:
        if change.text is not None:
            write_atomic(change.path, change.text)


def report(plan: Plan) -> str:
    lines = [plan.target]
    for change in plan.changes:
        verb = "" if change.text is not None else "unchanged: "
        lines.append(f"  {_display(change.path)}: {verb}{change.summary}")
    lines += [f"  {note}" for note in plan.notes]
    return "\n".join(lines)


# --- command line --------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kvalve install",
        description="Register the kvalve MCP server and its read-guard hook with Claude Code and/or Codex.",
    )
    parser.add_argument("targets", nargs="*", metavar="{claude,codex}", help="the agent(s) to configure")
    parser.add_argument("--all", action="store_true", help="configure every agent that is detected")
    parser.add_argument(
        "--worker-provider",
        choices=PROVIDERS,
        help="set WORKER_PROVIDER in the server's env ('auto' removes it). By default Claude Code's "
        "entry leaves it unset and Codex's sets codex-cli when no claude binary is on PATH.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    ns = parser.parse_args(argv)
    unknown = [t for t in ns.targets if t not in TARGETS]
    if unknown:
        parser.error(f"unknown target {unknown[0]!r} (choose from claude, codex)")
    if ns.all and ns.targets:
        parser.error("pass either --all or the targets, not both")
    if not ns.all and not ns.targets:
        parser.error("name a target (claude, codex) or pass --all")

    if ns.all:
        targets = [t for t, found in (("claude", claude_detected()), ("codex", codex_detected())) if found]
        if not targets:
            print("kvalve install: neither Claude Code nor Codex was found; nothing to do.", file=sys.stderr)
            return 1
    else:
        targets = list(dict.fromkeys(ns.targets))

    status = 0
    for target in targets:
        try:
            plan = PLANNERS[target](ns.worker_provider)
        except (InstallError, OSError) as e:
            print(f"kvalve install {target}: error: {e} (nothing was written for {target})", file=sys.stderr)
            status = 1
            continue
        try:
            apply(plan)
        except OSError as e:
            print(f"kvalve install {target}: error: could not write {e.filename or 'a config file'}: {e.strerror or e}", file=sys.stderr)
            status = 1
            continue
        print(report(plan))
    return status
