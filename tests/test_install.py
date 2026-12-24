"""``kvalve install``: register the server and the hook with Claude Code and Codex without clobbering."""

import json
import os
import stat
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from conftest import POSIX_MODES, set_home
from kvalve import install, server

UVX_SERVER = {"type": "stdio", "command": "uvx", "args": ["kvalve"], "env": {}}
UVX_HOOK = "uvx --from kvalve kvalve-hook"


@pytest.fixture
def home(tmp_path, monkeypatch):
    """An empty home, no agent config variables, and nothing on PATH unless a test adds it."""
    h = tmp_path / "home"
    h.mkdir()
    set_home(monkeypatch, h)
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    monkeypatch.delenv("CODEX_HOME", raising=False)
    return h


@pytest.fixture
def on_path(monkeypatch, tmp_path):
    """``on_path("claude", ...)``: make install.which find those names in a bin directory outside sys.prefix."""
    found: dict[str, str] = {}
    bin_dir = tmp_path / "bin"
    monkeypatch.setattr(install, "which", lambda name: found.get(name))

    def add(*names: str, directory: Path | None = None) -> None:
        for name in names:
            found[name] = str((directory or bin_dir) / name)

    return add


def run(*argv: str) -> int:
    return install.main(list(argv))


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def claude_files(home: Path) -> tuple[Path, Path]:
    return home / ".claude.json", home / ".claude" / "settings.json"


def kvalve_groups(settings: dict) -> list[dict]:
    return [g for g in settings["hooks"]["PreToolUse"] if any("kvalve-hook" in h.get("command", "") for h in g["hooks"])]


# --- commands ------------------------------------------------------------------


def test_uvx_commands_when_nothing_is_installed(home, on_path):
    assert install.server_command() == ("uvx", ["kvalve"])
    assert install.hook_command() == UVX_HOOK


def test_direct_binaries_when_installed_on_path(home, on_path):
    on_path("kvalve", "kvalve-hook")
    assert install.server_command() == ("kvalve", [])
    assert install.hook_command() == "kvalve-hook"


def test_the_running_environment_does_not_count_as_installed(home, on_path):
    # `uvx kvalve install` puts its throwaway environment's bin directory first on PATH, and
    # `uv run` puts the project's .venv there: neither is a lasting install.
    scripts = Path(sys.prefix) / ("Scripts" if os.name == "nt" else "bin")
    on_path("kvalve", "kvalve-hook", directory=scripts)
    assert install.server_command() == ("uvx", ["kvalve"])
    assert install.hook_command() == UVX_HOOK


def test_uv_tool_install_symlink_counts_as_installed(home, monkeypatch, tmp_path):
    # ~/.local/bin/kvalve links into the tool's environment, which is sys.prefix when it runs.
    if os.name == "nt":
        pytest.skip("uv tool install uses copies, not symlinks, on Windows")
    env_bin = Path(sys.prefix) / "bin" / "kvalve"
    link_dir = tmp_path / "local-bin"
    link_dir.mkdir()
    (link_dir / "kvalve").symlink_to(env_bin)
    monkeypatch.setattr(install, "which", lambda name: str(link_dir / name) if name == "kvalve" else None)
    assert install.server_command() == ("kvalve", [])


# --- Claude Code ---------------------------------------------------------------


def test_claude_install_creates_both_files(home, on_path, capsys):
    assert run("claude") == 0
    config_json, settings_json = claude_files(home)
    assert load_json(config_json) == {"mcpServers": {"kvalve": UVX_SERVER}}
    assert load_json(settings_json) == {
        "hooks": {
            "PreToolUse": [
                {"matcher": "Read|Bash", "hooks": [{"type": "command", "command": UVX_HOOK, "timeout": 30}]}
            ]
        }
    }
    out = capsys.readouterr().out
    assert "added mcpServers.kvalve (uvx kvalve)" in out
    assert "added a PreToolUse hook for Read|Bash" in out
    assert "Restart Claude Code" in out
    if POSIX_MODES:
        assert stat.S_IMODE(config_json.stat().st_mode) == 0o600
        assert stat.S_IMODE(settings_json.stat().st_mode) == 0o600


def test_claude_install_uses_installed_binaries(home, on_path):
    on_path("kvalve", "kvalve-hook")
    assert run("claude") == 0
    config_json, settings_json = claude_files(home)
    assert load_json(config_json)["mcpServers"]["kvalve"] == {"type": "stdio", "command": "kvalve", "args": [], "env": {}}
    assert kvalve_groups(load_json(settings_json))[0]["hooks"][0]["command"] == "kvalve-hook"


def test_claude_install_keeps_everything_else(home, on_path):
    config_json, settings_json = claude_files(home)
    config_json.write_text(
        json.dumps(
            {
                "numStartups": 12,
                "projects": {"/p": {"mcpServers": {"x": {}}}},
                "mcpServers": {
                    "other": {"type": "stdio", "command": "other-server"},
                    "kvalve": {"command": "old", "env": {"WORKER_MODEL": "sonnet"}, "timeout": 99},
                },
            }
        ),
        encoding="utf-8",
    )
    settings_json.parent.mkdir()
    settings_json.write_text(
        json.dumps(
            {
                "model": "opus",
                "permissions": {"allow": ["Bash(ls:*)"]},
                "hooks": {
                    "PreToolUse": [
                        {"matcher": "Edit", "hooks": [{"type": "command", "command": "lint"}]},
                        {
                            "matcher": "Read|Bash",
                            "hooks": [
                                {"type": "command", "command": "uvx --from git+https://example/kvalve kvalve-hook"},
                                {"type": "command", "command": "audit"},
                            ],
                        },
                        {"matcher": "Bash", "hooks": [{"type": "command", "command": "kvalve-hook", "timeout": 5}]},
                    ],
                    "Stop": [{"hooks": [{"type": "command", "command": "ding"}]}],
                },
            }
        ),
        encoding="utf-8",
    )
    if POSIX_MODES:
        config_json.chmod(0o640)

    assert run("claude") == 0

    cfg = load_json(config_json)
    assert cfg["numStartups"] == 12 and cfg["projects"] == {"/p": {"mcpServers": {"x": {}}}}
    assert cfg["mcpServers"]["other"] == {"type": "stdio", "command": "other-server"}
    # Old command replaced; the user's env and other fields kept.
    assert cfg["mcpServers"]["kvalve"] == {
        "type": "stdio",
        "command": "uvx",
        "args": ["kvalve"],
        "env": {"WORKER_MODEL": "sonnet"},
        "timeout": 99,
    }
    settings = load_json(settings_json)
    assert settings["model"] == "opus" and settings["permissions"] == {"allow": ["Bash(ls:*)"]}
    assert settings["hooks"]["Stop"] == [{"hooks": [{"type": "command", "command": "ding"}]}]
    assert settings["hooks"]["PreToolUse"] == [
        {"matcher": "Edit", "hooks": [{"type": "command", "command": "lint"}]},
        {"matcher": "Read|Bash", "hooks": [{"type": "command", "command": "audit"}]},  # its kvalve entry removed
        {"matcher": "Read|Bash", "hooks": [{"type": "command", "command": UVX_HOOK, "timeout": 30}]},
    ]
    if POSIX_MODES:
        assert stat.S_IMODE(config_json.stat().st_mode) == 0o640  # an existing file keeps its mode


def test_claude_install_is_idempotent(home, on_path, capsys):
    assert run("claude") == 0
    before = [p.read_bytes() for p in claude_files(home)]
    capsys.readouterr()
    assert run("claude") == 0
    assert [p.read_bytes() for p in claude_files(home)] == before
    out = capsys.readouterr().out
    assert "unchanged: kvalve already registered" in out and "unchanged: kvalve-hook already set" in out


def test_unchanged_files_are_not_rewritten(home, on_path):
    config_json, _ = claude_files(home)
    compact = '{"mcpServers":{"kvalve":{"type":"stdio","command":"uvx","args":["kvalve"],"env":{}}}}'
    config_json.write_text(compact, encoding="utf-8")
    assert run("claude") == 0
    assert config_json.read_text(encoding="utf-8") == compact  # not even reformatted


def test_worker_provider_flag_sets_and_auto_removes(home, on_path):
    config_json, _ = claude_files(home)
    assert run("claude", "--worker-provider", "codex-cli") == 0
    assert load_json(config_json)["mcpServers"]["kvalve"]["env"] == {"WORKER_PROVIDER": "codex-cli"}
    assert run("claude", "--worker-provider", "auto") == 0
    assert load_json(config_json)["mcpServers"]["kvalve"]["env"] == {}


def test_claude_config_dir_is_honoured(home, on_path, monkeypatch, tmp_path):
    custom = tmp_path / "custom-claude"
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(custom))
    assert run("claude") == 0
    assert load_json(custom / ".claude.json")["mcpServers"]["kvalve"] == UVX_SERVER
    assert kvalve_groups(load_json(custom / "settings.json"))
    assert not (home / ".claude.json").exists()


def test_invalid_json_is_reported_and_nothing_is_written(home, on_path, capsys):
    config_json, settings_json = claude_files(home)
    config_json.write_text("{not json", encoding="utf-8")
    assert run("claude") == 1
    assert config_json.read_text(encoding="utf-8") == "{not json"
    assert not settings_json.exists()  # the target is all or nothing
    err = capsys.readouterr().err
    assert "not valid JSON" in err and "nothing was written for claude" in err


@pytest.mark.parametrize(
    "settings",
    [[1, 2], {"hooks": []}, {"hooks": {"PreToolUse": {}}}],
)
def test_unexpected_settings_shapes_are_refused(home, on_path, settings):
    _, settings_json = claude_files(home)
    settings_json.parent.mkdir()
    settings_json.write_text(json.dumps(settings), encoding="utf-8")
    assert run("claude") == 1
    assert load_json(settings_json) == settings


@pytest.mark.skipif(os.name == "nt", reason="symlinks need privileges on Windows")
def test_symlinked_config_is_written_through(home, on_path, tmp_path):
    dotfiles = tmp_path / "dotfiles" / "settings.json"
    dotfiles.parent.mkdir()
    dotfiles.write_text('{"model": "opus"}', encoding="utf-8")
    _, settings_json = claude_files(home)
    settings_json.parent.mkdir()
    settings_json.symlink_to(dotfiles)
    assert run("claude") == 0
    assert settings_json.is_symlink()
    assert load_json(dotfiles)["model"] == "opus" and kvalve_groups(load_json(dotfiles))


# --- Codex ---------------------------------------------------------------------


def codex_files(home: Path) -> tuple[Path, Path]:
    return home / ".codex" / "config.toml", home / ".codex" / "hooks.json"


def test_codex_install_without_claude_pins_codex_workers(home, on_path, capsys):
    assert run("codex") == 0
    config_toml, hooks_json = codex_files(home)
    config = tomllib.loads(config_toml.read_text(encoding="utf-8"))
    assert config == {
        "mcp_servers": {"kvalve": {"command": "uvx", "args": ["kvalve"], "env": {"WORKER_PROVIDER": "codex-cli"}}},
        "features": {"hooks": True},
    }
    assert "codex_hooks" not in config_toml.read_text(encoding="utf-8")
    assert load_json(hooks_json) == {
        "hooks": {
            "PreToolUse": [{"matcher": "Bash", "hooks": [{"type": "command", "command": UVX_HOOK, "timeout": 30}]}]
        }
    }
    out = capsys.readouterr().out
    assert 'set WORKER_PROVIDER = "codex-cli"' in out
    assert "/hooks" in out and "codex --no-daemon" in out
    if POSIX_MODES:
        assert stat.S_IMODE(config_toml.stat().st_mode) == 0o600


def test_codex_install_with_claude_on_path_leaves_the_provider_unset(home, on_path, capsys):
    on_path("claude")
    assert run("codex") == 0
    config_toml, _ = codex_files(home)
    assert tomllib.loads(config_toml.read_text(encoding="utf-8"))["mcp_servers"]["kvalve"] == {
        "command": "uvx",
        "args": ["kvalve"],
    }
    assert "WORKER_PROVIDER" not in capsys.readouterr().out


def test_codex_worker_provider_flag(home, on_path):
    on_path("claude")
    config_toml, _ = codex_files(home)
    assert run("codex", "--worker-provider", "codex-cli") == 0
    assert tomllib.loads(config_toml.read_text(encoding="utf-8"))["mcp_servers"]["kvalve"]["env"] == {
        "WORKER_PROVIDER": "codex-cli"
    }
    assert run("codex", "--worker-provider", "auto") == 0
    assert "env" not in tomllib.loads(config_toml.read_text(encoding="utf-8"))["mcp_servers"]["kvalve"]


def test_codex_install_keeps_comments_tables_and_user_env(home, on_path):
    config_toml, _ = codex_files(home)
    config_toml.parent.mkdir()
    original = (
        "# my codex config\n"
        'model = "gpt-x"  # pinned\n'
        "\n"
        "[mcp_servers.other]\n"
        'command = "other"\n'
        "\n"
        "[mcp_servers.kvalve]\n"
        'command = "kvalve"\n'
        'env = { WORKER_PROVIDER = "anthropic", WORKER_MODEL = "claude-haiku-5-5" }\n'
        "\n"
        "[mcp_servers.kvalve.tools.batch_compile]\n"
        'approval_mode = "approve"\n'
        "\n"
        "[features]\n"
        "codex_hooks = true\n"
        "web_search = false\n"
        "\n"
        '[hooks.state."/x/hooks.json:pre_tool_use:0:0"]\n'
        'trusted_hash = "sha256:abc"\n'
    )
    config_toml.write_text(original, encoding="utf-8")

    assert run("codex") == 0  # claude is not on PATH, but the user's WORKER_PROVIDER wins

    text = config_toml.read_text(encoding="utf-8")
    assert text.startswith('# my codex config\nmodel = "gpt-x"  # pinned\n')
    config = tomllib.loads(text)
    assert config["model"] == "gpt-x"
    assert config["mcp_servers"]["other"] == {"command": "other"}
    assert config["mcp_servers"]["kvalve"] == {
        "command": "uvx",
        "args": ["kvalve"],
        "env": {"WORKER_PROVIDER": "anthropic", "WORKER_MODEL": "claude-haiku-5-5"},
        "tools": {"batch_compile": {"approval_mode": "approve"}},
    }
    assert config["features"] == {"web_search": False, "hooks": True}  # deprecated codex_hooks gone
    assert config["hooks"]["state"]["/x/hooks.json:pre_tool_use:0:0"] == {"trusted_hash": "sha256:abc"}


def test_codex_env_subtable_is_merged_in_place(home, on_path):
    config_toml, _ = codex_files(home)
    config_toml.parent.mkdir()
    config_toml.write_text(
        '[mcp_servers.kvalve]\ncommand = "uvx"\nargs = ["kvalve"]\n\n[mcp_servers.kvalve.env]\nWORKER_MODEL = "o4"\n',
        encoding="utf-8",
    )
    assert run("codex") == 0
    assert tomllib.loads(config_toml.read_text(encoding="utf-8"))["mcp_servers"]["kvalve"]["env"] == {
        "WORKER_MODEL": "o4",
        "WORKER_PROVIDER": "codex-cli",
    }


def test_dotted_features_key_is_updated(home, on_path):
    on_path("claude")
    config_toml, _ = codex_files(home)
    config_toml.parent.mkdir()
    config_toml.write_text("features.hooks = false\n", encoding="utf-8")
    assert run("codex") == 0
    assert tomllib.loads(config_toml.read_text(encoding="utf-8"))["features"] == {"hooks": True}


def test_codex_install_is_idempotent_and_keeps_a_trusted_hook(home, on_path, capsys):
    on_path("kvalve", "kvalve-hook")
    config_toml, hooks_json = codex_files(home)
    hooks_json.parent.mkdir()
    # A hook the user already trusted (its timeout differs from ours): rewriting it would
    # change its hash and make Codex ask for trust again.
    trusted = {"hooks": {"PreToolUse": [{"matcher": "Bash", "hooks": [{"type": "command", "command": "kvalve-hook", "timeout": 5}]}]}}
    hooks_json.write_text(json.dumps(trusted, indent=2), encoding="utf-8")
    before_hooks = hooks_json.read_bytes()
    assert run("codex") == 0
    assert hooks_json.read_bytes() == before_hooks
    before_config = config_toml.read_bytes()
    capsys.readouterr()
    assert run("codex") == 0
    assert config_toml.read_bytes() == before_config and hooks_json.read_bytes() == before_hooks
    out = capsys.readouterr().out
    assert "unchanged: kvalve and hooks already configured" in out and "unchanged: kvalve-hook already set" in out
    assert "/hooks" in out  # the trust reminder is always shown


def test_codex_hooks_json_keeps_other_hooks(home, on_path):
    _, hooks_json = codex_files(home)
    hooks_json.parent.mkdir()
    hooks_json.write_text(
        json.dumps({"hooks": {"SessionStart": [{"hooks": [{"type": "command", "command": "hello"}]}]}}), encoding="utf-8"
    )
    assert run("codex") == 0
    hooks = load_json(hooks_json)["hooks"]
    assert hooks["SessionStart"] == [{"hooks": [{"type": "command", "command": "hello"}]}]
    assert hooks["PreToolUse"][0]["matcher"] == "Bash"


def test_codex_home_is_honoured(home, on_path, monkeypatch, tmp_path):
    custom = tmp_path / "codex-home"
    monkeypatch.setenv("CODEX_HOME", str(custom))
    assert run("codex") == 0
    assert (custom / "config.toml").exists() and (custom / "hooks.json").exists()
    assert not (home / ".codex").exists()


def test_invalid_toml_is_reported_and_nothing_is_written(home, on_path, capsys):
    config_toml, hooks_json = codex_files(home)
    config_toml.parent.mkdir()
    config_toml.write_text("[mcp_servers\n", encoding="utf-8")
    assert run("codex") == 1
    assert config_toml.read_text(encoding="utf-8") == "[mcp_servers\n"
    assert not hooks_json.exists()
    assert "not valid TOML" in capsys.readouterr().err


def test_bundled_codex_binary_is_pointed_out(home, on_path, capsys):
    bundled = home / ".vscode-server" / "extensions" / "openai.chatgpt-1.2.3-linux-x64" / "bin" / "linux-x86_64" / "codex"
    bundled.parent.mkdir(parents=True)
    bundled.write_text("", encoding="utf-8")
    assert run("codex") == 0
    assert "~" + os.sep + str(bundled.relative_to(home)) in capsys.readouterr().out


# --- --all and argument handling -------------------------------------------------


def test_all_configures_every_detected_agent(home, on_path):
    on_path("claude", "codex")
    assert run("--all") == 0
    assert (home / ".claude.json").exists() and (home / ".codex" / "config.toml").exists()


def test_all_detects_agents_by_their_config_directories(home, on_path):
    (home / ".codex").mkdir()
    assert run("--all") == 0
    assert (home / ".codex" / "hooks.json").exists()
    assert not (home / ".claude.json").exists() and not (home / ".claude").exists()


def test_all_with_nothing_detected_fails(home, on_path, capsys):
    assert run("--all") == 1
    assert "neither Claude Code nor Codex was found" in capsys.readouterr().err
    assert list(home.iterdir()) == []


def test_all_keeps_going_after_one_target_fails(home, on_path):
    on_path("claude", "codex")
    (home / ".claude.json").write_text("{broken", encoding="utf-8")
    assert run("--all") == 1
    assert (home / ".codex" / "hooks.json").exists()


@pytest.mark.parametrize(
    "argv",
    [[], ["cursor"], ["--all", "claude"], ["claude", "--worker-provider", "gemini"]],
)
def test_bad_arguments_exit_with_usage(home, on_path, argv):
    with pytest.raises(SystemExit) as e:
        run(*argv)
    assert e.value.code == 2
    assert list(home.iterdir()) == []


def test_both_targets_in_one_call(home, on_path):
    assert run("claude", "codex", "claude") == 0
    assert (home / ".claude.json").exists() and (home / ".codex" / "config.toml").exists()


# --- entry point -----------------------------------------------------------------


def test_kvalve_install_dispatches_to_the_installer(home, on_path, monkeypatch):
    seen = []
    monkeypatch.setattr(install, "main", lambda argv: seen.append(argv) or 0)
    monkeypatch.setattr(server, "run", lambda: pytest.fail("the MCP server must not start"))
    monkeypatch.setattr(sys, "argv", ["kvalve", "install", "codex", "--worker-provider", "auto"])
    with pytest.raises(SystemExit) as e:
        server.main()
    assert e.value.code == 0 and seen == [["codex", "--worker-provider", "auto"]]


def test_bare_kvalve_still_serves_mcp(monkeypatch):
    started = []
    monkeypatch.setattr(server, "run", lambda: started.append(True))
    monkeypatch.setattr(sys, "argv", ["kvalve"])
    server.main()
    assert started == [True]


def test_install_runs_as_a_process(home, tmp_path):
    env = {k: v for k, v in os.environ.items() if k not in ("CLAUDE_CONFIG_DIR", "CODEX_HOME")}
    env |= {"HOME": str(home), "USERPROFILE": str(home), "PATH": str(tmp_path / "empty-bin")}
    proc = subprocess.run(
        [sys.executable, "-m", "kvalve", "install", "claude"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        env=env,
    )
    assert proc.returncode == 0, proc.stderr
    assert "added mcpServers.kvalve (uvx kvalve)" in proc.stdout
    assert load_json(home / ".claude.json")["mcpServers"]["kvalve"] == UVX_SERVER
