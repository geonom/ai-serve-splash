#!/usr/bin/env bash
# Sets up the Splash plugin. Apple Silicon M3 or newer with macOS 26.4 or later only (what Splash needs).
#
# It does exactly this:
#   1. checks the Mac (chip, macOS)
#   2. makes the plugin's Python environment (.venv: fastapi, uvicorn, httpx, psutil)
#   3. installs the Splash CLI with Homebrew if it is missing (brew install incoai/tap/splash)
#   4. writes models.json with the models Splash suggests for this Mac's memory, if there is none yet
# It downloads no model: Splash fetches one on its first start (tens of GB). To fetch one now instead of on the first
# request:
#   ./setup.sh --fetch splash-qwen4-35b-a3b
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$PATH:/opt/homebrew/bin:/usr/local/bin"
FETCH=""
while [ $# -gt 0 ]; do
  case "$1" in
    --fetch) FETCH="$2"; shift 2 ;;
    --yes) shift ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
done

if [ "$(uname -s)" != "Darwin" ] || [ "$(uname -m)" != "arm64" ]; then
  echo "Splash runs on Apple Silicon Macs only (this is $(uname -s) $(uname -m))." >&2
  exit 1
fi
VERSION="$(sw_vers -productVersion)"
MAJOR="$(echo "$VERSION" | cut -d. -f1)"
MINOR="$(echo "$VERSION" | cut -d. -f2)"
if [ "$MAJOR" -lt 26 ] || { [ "$MAJOR" -eq 26 ] && [ "${MINOR:-0}" -lt 4 ]; }; then
  echo "Splash needs macOS 26.4 or later (this Mac: $VERSION)." >&2
  exit 1
fi
CHIP="$(sysctl -n machdep.cpu.brand_string 2>/dev/null || true)"
set +e
python3 -m splash_plugin.setup_tool chip "$CHIP"
OK=$?
set -e
if [ "$OK" = 1 ]; then
  echo "Splash needs an M3 or newer (this Mac: $CHIP)." >&2
  exit 1
elif [ "$OK" != 0 ]; then
  echo "Couldn't tell the chip from '$CHIP'; going on (Splash needs an M3 or newer)."
fi

if command -v uv >/dev/null; then
  uv venv -q --allow-existing .venv && uv pip install -q --python .venv/bin/python -r requirements.txt
else
  python3 -m venv .venv && .venv/bin/pip install -q -r requirements.txt
fi

if command -v splash >/dev/null; then
  echo "Splash: $(command -v splash)"
elif command -v brew >/dev/null; then
  echo "Installing Splash with Homebrew ..."
  brew install incoai/tap/splash
else
  echo "The Splash CLI is missing and Homebrew isn't installed. Install Splash yourself" >&2
  echo "(brew install incoai/tap/splash, see github.com/incoai/splash) or set SPLASH_BIN." >&2
  exit 1
fi

RAM_GB="$(( $(sysctl -n hw.memsize) / 1073741824 ))"
if [ -f models.json ]; then
  echo "models.json is there already; left as it is."
else
  echo "Models for this Mac ($RAM_GB GB), from Splash's own suggestions:"
  python3 -m splash_plugin.setup_tool models models.json "$RAM_GB"
fi

if [ -n "$FETCH" ]; then
  python3 -m splash_plugin.setup_tool fetch models.json "$FETCH" "${SPLASH_BIN:-$(command -v splash)}"
fi
chmod +x run.sh
echo "ok -- ai-serve starts the plugin when a model of it is asked for."
