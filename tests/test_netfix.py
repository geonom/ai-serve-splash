"""netfix (netfix/sitecustomize.py, ai-serve's sdk/netfix): run.sh puts it on PYTHONPATH, so every Python process of
this plugin connects with a short try per address and a dead route (an IPv6 address nothing gets through) can't hang a
download. Its logic is tested in ai-serve (tests/unit/test_netfix.py); here: that this plugin really uses it."""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_run_sh_puts_netfix_on_pythonpath():
    run = (ROOT / "run.sh").read_text(encoding="utf-8")
    assert 'export PYTHONPATH="$PWD/netfix${PYTHONPATH:+:$PYTHONPATH}"' in run
    assert run.index("export PYTHONPATH") < run.index("exec ")


def test_a_process_with_it_connects_through_netfix(tmp_path):
    env = {**os.environ, "PYTHONPATH": str(ROOT / "netfix"), "AI_SERVE_NETFIX_STATE": str(tmp_path / "s.json")}
    env.pop("AI_SERVE_NETFIX", None)
    out = subprocess.run([sys.executable, "-c", "import socket; print(socket.create_connection.__module__)"],
                         env=env, capture_output=True, text=True, timeout=30)
    assert out.stdout.strip() == "sitecustomize", out.stderr
