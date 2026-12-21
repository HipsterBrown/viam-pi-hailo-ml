#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

# Overridable for tests only.
SYSTEM_PYTHON="${SYSTEM_PYTHON:-/usr/bin/python3}"
APT_GET="${APT_GET:-apt-get}"
HAILO_MODELS_DIR="${HAILO_MODELS_DIR:-/usr/share/hailo-models}"

# Never keep a venv from an earlier module version.
rm -rf .venv

# The apt-installed Hailo stack must already be present; only python3-venv is installed here.
missing=()
err=$("$SYSTEM_PYTHON" -c "import hailo_platform" 2>&1 >/dev/null) || missing+=("hailo_platform ($(printf '%s\n' "$err" | tail -n1))")
err=$("$SYSTEM_PYTHON" -c "from picamera2.devices import Hailo" 2>&1 >/dev/null) || missing+=("picamera2.devices.Hailo ($(printf '%s\n' "$err" | tail -n1))")
if ! "$SYSTEM_PYTHON" -c "import ensurepip" 2>/dev/null; then
  echo "Installing python3-venv"
  err=$(DEBIAN_FRONTEND=noninteractive $APT_GET install -y -qq -o DPkg::Lock::Timeout=60 python3-venv 2>&1 >/dev/null) \
    && err=$("$SYSTEM_PYTHON" -c "import ensurepip" 2>&1 >/dev/null) \
    || missing+=("python3-venv ($(printf '%s\n' "$err" | tail -n1))")
fi
[ -d "$HAILO_MODELS_DIR" ] || missing+=("$HAILO_MODELS_DIR")

if [ "${#missing[@]}" -gt 0 ]; then
  for item in "${missing[@]}"; do
    echo "missing: $item"
  done
  echo "Install the prerequisites, then restart viam-server (sudo systemctl restart viam-agent) or use the machine's restart in the Viam app:"
  echo "  sudo apt install hailo-all hailo-models python3-picamera2 python3-venv"
  echo "  (or hailo-h10-all instead of hailo-all for the AI HAT+ 2)"
  exit 1
fi

if ! "$SYSTEM_PYTHON" -m venv --system-site-packages .venv; then
  echo "missing: python3-venv (venv creation failed)"
  echo "  sudo apt install python3-venv"
  exit 1
fi
.venv/bin/pip install -q --disable-pip-version-check -r dist/requirements.txt ./dist/*.whl

if ! .venv/bin/python -c "import hailort_vision"; then
  echo "hailort_vision failed to import in the new venv; check the Hailo apt packages."
  exit 1
fi
