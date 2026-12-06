"""Tests for CLI install/uninstall behaviour.

Covers:
  * MCP registration omits ``${workspaceFolder}`` by default so VS Code can
    start Sidekick even when no folder is open (workspace discovery happens
    at runtime via MCP ``roots/list``), auto-repairs legacy ``${workspaceFolder}``
    entries, and honours explicit ``--workspace`` paths;
  * ``_check_vscode_autostart`` warns when ``chat.mcp.autostart`` is ``never``;
  * ``_file_uri_to_path`` converts Windows and POSIX MCP root URIs cleanly; and
  * the uninstaller detects when it is running from *inside* the uv tool
    environment (the Windows self-lock that previously left a corrupted tool
    dir behind and printed a misleading "already removed").
"""

from __future__ import annotations

import json
from pathlib import Path

from sidekick import cli
from sidekick.server import _file_uri_to_path


class TestRegisterMcpServer:
    def test_omits_workspace_folder_variable_by_default(self, tmp_path, monkeypatch):
        monkeypatch.setattr(cli, "_get_vscode_user_settings_path", lambda: tmp_path)
        cli._register_mcp_server()
        entry = json.loads((tmp_path / "mcp.json").read_text(encoding="utf-8"))
        server = entry["servers"]["sidekick"]
        assert server["type"] == "stdio"
        assert "env" not in server

    def test_sets_explicit_workspace_root_when_provided(self, tmp_path, monkeypatch):
        monkeypatch.setattr(cli, "_get_vscode_user_settings_path", lambda: tmp_path)
        ws = tmp_path / "my-repo"
        ws.mkdir()
        cli._register_mcp_server(workspace_root=str(ws))
        entry = json.loads((tmp_path / "mcp.json").read_text(encoding="utf-8"))
        server = entry["servers"]["sidekick"]
        assert server["env"]["SIDEKICK_WORKSPACE_ROOT"] == str(ws.resolve())

    def test_repairs_legacy_workspace_folder_variable(self, tmp_path, monkeypatch):
        monkeypatch.setattr(cli, "_get_vscode_user_settings_path", lambda: tmp_path)
        legacy = {
            "servers": {
                "sidekick": {
                    "type": "stdio",
                    "command": "powershell",
                    "args": ["-NoProfile", "-Command", "sidekick serve"],
                    "env": {"SIDEKICK_WORKSPACE_ROOT": "${workspaceFolder}"},
                }
            }
        }
        (tmp_path / "mcp.json").write_text(json.dumps(legacy), encoding="utf-8")
        cli._register_mcp_server()
        repaired = json.loads((tmp_path / "mcp.json").read_text(encoding="utf-8"))
        assert "env" not in repaired["servers"]["sidekick"]


class TestRegisterCopilotMcpServer:
    def test_registers_and_preserves_existing_servers(self, tmp_path, monkeypatch):
        monkeypatch.setattr(cli, "_get_copilot_config_dir", lambda: tmp_path)
        existing = {"mcpServers": {"other": {"type": "local", "command": "other"}}}
        (tmp_path / "mcp-config.json").write_text(json.dumps(existing), encoding="utf-8")

        cli._register_copilot_mcp_server()
        updated = json.loads((tmp_path / "mcp-config.json").read_text(encoding="utf-8"))
        assert "other" in updated["mcpServers"]
        sk = updated["mcpServers"]["sidekick"]
        assert sk["type"] == "local"
        assert sk["tools"] == ["*"]
        assert "env" not in sk

    def test_unregisters_only_sidekick(self, tmp_path, monkeypatch):
        monkeypatch.setattr(cli, "_get_copilot_config_dir", lambda: tmp_path)
        existing = {
            "mcpServers": {
                "other": {"type": "local", "command": "other"},
                "sidekick": {"type": "local", "command": "powershell"},
            }
        }
        (tmp_path / "mcp-config.json").write_text(json.dumps(existing), encoding="utf-8")

        cli._unregister_copilot_mcp_server()
        updated = json.loads((tmp_path / "mcp-config.json").read_text(encoding="utf-8"))
        assert "sidekick" not in updated["mcpServers"]
        assert "other" in updated["mcpServers"]


class TestEnsureVscodeAutostart:
    def test_creates_settings_when_missing(self, tmp_path, monkeypatch):
        monkeypatch.setattr(cli, "_get_vscode_user_settings_path", lambda: tmp_path)
        cli._ensure_vscode_autostart()
        data = json.loads((tmp_path / "settings.json").read_text(encoding="utf-8"))
        assert data["chat.mcp.autostart"] == "newAndOutdated"

    def test_updates_never_to_new_and_outdated_preserving_comments(self, tmp_path, monkeypatch):
        monkeypatch.setattr(cli, "_get_vscode_user_settings_path", lambda: tmp_path)
        original = '// user comment\n{\n  "chat.mcp.autostart": "never"\n}\n'
        (tmp_path / "settings.json").write_text(original, encoding="utf-8")
        cli._ensure_vscode_autostart()
        text = (tmp_path / "settings.json").read_text(encoding="utf-8")
        assert "// user comment" in text
        assert '"chat.mcp.autostart": "newAndOutdated"' in text

    def test_inserts_into_existing_settings_without_breaking_json(self, tmp_path, monkeypatch):
        monkeypatch.setattr(cli, "_get_vscode_user_settings_path", lambda: tmp_path)
        (tmp_path / "settings.json").write_text('{\n    "editor.fontSize": 14\n}\n', encoding="utf-8")
        cli._ensure_vscode_autostart()
        data = json.loads((tmp_path / "settings.json").read_text(encoding="utf-8"))
        assert data["editor.fontSize"] == 14
        assert data["chat.mcp.autostart"] == "newAndOutdated"

    def test_keeps_only_new_untouched(self, tmp_path, monkeypatch):
        monkeypatch.setattr(cli, "_get_vscode_user_settings_path", lambda: tmp_path)
        original = '{\n  "chat.mcp.autostart": "onlyNew"\n}\n'
        (tmp_path / "settings.json").write_text(original, encoding="utf-8")
        cli._ensure_vscode_autostart()
        assert (tmp_path / "settings.json").read_text(encoding="utf-8") == original


class TestFileUriToPath:
    def test_windows_encoded_drive_uri(self):
        assert _file_uri_to_path("file:///c%3A/dev/working-dir") == Path("c:/dev/working-dir")

    def test_posix_uri(self):
        assert _file_uri_to_path("file:///home/user/project") == Path("/home/user/project")

    def test_ignores_non_file_uri(self):
        assert _file_uri_to_path("https://github.com/Kenniola/sidekick-copilot") is None


class TestForceUtf8Output:
    def test_reconfigures_streams_to_utf8(self, monkeypatch):
        calls = []

        class _FakeStream:
            encoding = "cp1252"

            def reconfigure(self, **kwargs):
                calls.append(kwargs)

        monkeypatch.setattr(cli.sys, "stdout", _FakeStream())
        monkeypatch.setattr(cli.sys, "stderr", _FakeStream())
        cli._force_utf8_output()
        assert calls == [
            {"encoding": "utf-8", "errors": "replace"},
            {"encoding": "utf-8", "errors": "replace"},
        ]

    def test_survives_non_reconfigurable_stream(self, monkeypatch):
        class _Plain:
            pass  # no reconfigure() — e.g. a redirected buffer

        monkeypatch.setattr(cli.sys, "stdout", _Plain())
        monkeypatch.setattr(cli.sys, "stderr", _Plain())
        cli._force_utf8_output()  # must not raise


class TestRunningInsideUvTool:
    def test_true_when_executable_under_uv_tools(self, monkeypatch):
        monkeypatch.setattr(
            cli.sys,
            "executable",
            r"C:\Users\me\AppData\Roaming\uv\tools\sidekick-copilot\Scripts\python.exe",
        )
        assert cli._running_inside_uv_tool() is True

    def test_false_for_system_python(self, monkeypatch):
        monkeypatch.setattr(
            cli.sys, "executable", r"C:\Program Files\Python311\python.exe"
        )
        assert cli._running_inside_uv_tool() is False
