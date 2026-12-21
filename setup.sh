#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

# Overridable for tests only.
SYSTEM_PYTHON="${SYSTEM_PYTHON:-/usr/bin/python3}"
HAILO_MODELS_DIR="${HAILO_MODELS_DIR:-/usr/share/hailo-models}"

# Never keep a venv from an earlier module version.
rm -rf .venv

export PATH=$PATH:$HOME/.local/bin

if [ ! "$(command -v uv)" ]; then
  if [ ! "$(command -v curl)" ]; then
    echo "curl is required to install UV. please install curl on this system to continue."
    exit 1
  fi
  echo "Installing uv command"
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi

# The apt-installed Hailo stack must already be present; this script never runs apt.
missing=()
err=$("$SYSTEM_PYTHON" -c "import hailo_platform" 2>&1 >/dev/null) || missing+=("hailo_platform ($(printf '%s\n' "$err" | tail -n1))")
err=$("$SYSTEM_PYTHON" -c "from picamera2.devices import Hailo" 2>&1 >/dev/null) || missing+=("picamera2.devices.Hailo ($(printf '%s\n' "$err" | tail -n1))")
[ -d "$HAILO_MODELS_DIR" ] || missing+=("$HAILO_MODELS_DIR")

if [ "${#missing[@]}" -gt 0 ]; then
  for item in "${missing[@]}"; do
    echo "missing: $item"
  done
  echo "Install the prerequisites, then restart viam-server (sudo systemctl restart viam-agent) or use the machine's restart in the Viam app:"
  echo "  sudo apt install hailo-all hailo-models python3-picamera2"
  echo "  (or hailo-h10-all instead of hailo-all for the AI HAT+ 2)"
  exit 1
fi

uv venv --python "$SYSTEM_PYTHON" --system-site-packages .venv
uv pip install --python .venv/bin/python ./dist/*.whl -q

if ! .venv/bin/python -c "import hailort_vision"; then
  echo "hailort_vision failed to import in the new venv; check the Hailo apt packages."
  exit 1
fi
