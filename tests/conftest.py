"""The plugin against a stand-in Splash (tests/fake_splash.py) on a free port, with its files in a temporary folder."""
import json
import os
import shlex
import socket
import stat
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MODELS = {"models": [
    {"id": "splash-a", "model": "org/A-GGUF:Q4", "label": "A", "aliases": ["a"], "vision": True},
    {"id": "splash-b", "model": "org/B-4bit", "label": "B", "args": ["--language-only"], "memory_gb": 12},
]}


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def fake_bin(tmp_path):
    exe = tmp_path / "splash"
    exe.write_text(f"#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(str(ROOT / 'tests' / 'fake_splash.py'))} \"$@\"\n")
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    return exe


@pytest.fixture
def plugin(tmp_path, monkeypatch, fake_bin):
    """splash_plugin.app set up for a test; yields the module. Stops whatever Splash the test left running."""
    from splash_plugin import app as plugin
    models = tmp_path / "models.json"
    models.write_text(json.dumps(MODELS))
    port = free_port()
    monkeypatch.setenv("SPLASH_PLUGIN_MODELS", str(models))
    monkeypatch.setenv("SPLASH_BIN", str(fake_bin))
    monkeypatch.setenv("SPLASH_API_KEY", "must-not-reach-splash")
    monkeypatch.setattr(plugin, "INTERNAL_PORT", port)
    monkeypatch.setattr(plugin, "SPLASH", f"http://127.0.0.1:{port}")
    monkeypatch.setattr(plugin, "LOG", tmp_path / "logs" / "splash.log")
    monkeypatch.setattr(plugin, "PIDFILE", tmp_path / "logs" / "splash.pid")
    monkeypatch.setattr(plugin, "NEEDS", tmp_path / "logs" / "memory.json")
    # plenty free, whatever the test machine has (GitHub's macOS runner had 3 GB: the check before a start refused)
    monkeypatch.setattr(plugin, "free_memory", lambda: 64 * 1024 ** 3)
    monkeypatch.setattr(plugin, "START_TIMEOUT_S", 20)
    monkeypatch.setattr(plugin, "SWITCH_TIMEOUT_S", 3)
    monkeypatch.setattr(plugin, "ASK_GATEWAY", False)
    monkeypatch.setattr(plugin, "SPLASH_SERVER", plugin.Splash())
    plugin.models_path_for_test = models
    yield plugin
    pid = plugin.SPLASH_SERVER.pid
    if pid:
        try:
            os.killpg(pid, 9)
        except (ProcessLookupError, PermissionError):
            pass
