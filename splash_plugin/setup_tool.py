"""What setup.sh needs besides the shell (stdlib only, runs before and after the venv):

  python3 -m splash_plugin.setup_tool chip "<machdep.cpu.brand_string>"   -> exit 0 when Splash runs on it (M3 or newer)
  python3 -m splash_plugin.setup_tool models models.json <RAM GB>         -> writes the models Splash suggests for it
  python3 -m splash_plugin.setup_tool fetch models.json <id> <splash>     -> starts Splash for that model once, so it
                                                                             downloads now and not on the first request

Tests: tests/test_rules.py (chip, models), tests/test_app.py (fetch, with a stand-in Splash)."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Optional

from splash_plugin import rules


# Splash runs on this computer: never ask it through a proxy the Mac is set to (urllib reads the system's settings)
_LOCAL = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def chip_ok(brand: str) -> Optional[bool]:
    """'Apple M3 Pro' -> True, 'Apple M2' -> False; None when the text names no Apple M chip."""
    m = re.search(r"\bApple M(\d+)\b", brand or "")
    return None if not m else int(m.group(1)) >= 3


def write_models(path: Path, ram_gb: float) -> bool:
    """models.json for this Mac, only where none is (the owner's own list is never replaced). True = written."""
    if path.exists():
        return False
    entries = rules.suggest(ram_gb)
    path.write_text(json.dumps({"models": entries}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return True


def fetch(models_path: Path, model_id: str, exe: str, port: int, timeout_s: float = 6 * 3600,
          log_path: Optional[Path] = None) -> int:
    """Start `splash serve` for one listed model on the plugin's internal port, wait until it is ready (it downloads
    on its first start), stop it. 0 = ready once."""
    models = rules.parse_models(json.loads(models_path.read_text(encoding="utf-8")))
    m = rules.pick(models, model_id)
    if m is None:
        print(f"no model {model_id!r} in {models_path}", file=sys.stderr)
        return 2
    log_path = log_path or models_path.parent / "logs" / "splash.log"
    log_path.parent.mkdir(exist_ok=True)
    env = {k: v for k, v in os.environ.items() if k not in ("SPLASH_API_KEY", "SPLASH_PORT", "PORT")}
    with open(log_path, "a", encoding="utf-8") as log:
        proc = subprocess.Popen(rules.command(exe, m, port), stdin=subprocess.DEVNULL, stdout=log,
                                stderr=subprocess.STDOUT, env=env, start_new_session=True)
    print(f"Splash is fetching {m['model']} (its output: {log_path}) ...", flush=True)
    deadline, last_note = time.monotonic() + timeout_s, time.monotonic()
    try:
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                print(f"Splash stopped (code {proc.returncode}); see {log_path}", file=sys.stderr)
                return 1
            try:
                with _LOCAL.open(f"http://127.0.0.1:{port}/ready", timeout=5) as r:
                    if r.status == 200:
                        print(f"{m['id']}: downloaded and ready once.")
                        return 0
            except (urllib.error.URLError, OSError):
                pass
            if time.monotonic() - last_note > 60:
                print(f"  ... still loading ({int(time.monotonic() - deadline + timeout_s)} s)", flush=True)
                last_note = time.monotonic()
            time.sleep(2)
        print(f"Splash wasn't ready after {int(timeout_s)} s", file=sys.stderr)
        return 1
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(30)
            except subprocess.TimeoutExpired:
                proc.kill()


def main(argv) -> int:
    if len(argv) >= 2 and argv[0] == "chip":
        ok = chip_ok(argv[1])
        return 0 if ok else (3 if ok is None else 1)
    if len(argv) == 3 and argv[0] == "models":
        if write_models(Path(argv[1]), float(argv[2])):
            for e in rules.suggest(float(argv[2])):
                print(f"  {e['id']}: {e['model']} (download about {e['download_gb']} GB)")
        return 0
    if len(argv) == 4 and argv[0] == "fetch":
        port = int(os.environ.get("SPLASH_INTERNAL_PORT") or 8096)
        return fetch(Path(argv[1]), argv[2], argv[3], port)
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
