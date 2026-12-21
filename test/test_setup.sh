#!/usr/bin/env bash
# Runs setup.sh with every prerequisite missing; it must report them all and exit 1.
# Needs uv on PATH (CI installs it first) so setup.sh never reaches its curl block.
set -uo pipefail

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

cp "$(dirname "$0")/../setup.sh" "$tmp/setup.sh"
mkdir "$tmp/.venv"
printf '#!/bin/sh\necho "ModuleNotFoundError: fake-reason" >&2\nexit 1\n' > "$tmp/fake-python"
chmod +x "$tmp/fake-python"
models="$tmp/no-such-models-dir"

out=$(SYSTEM_PYTHON="$tmp/fake-python" HAILO_MODELS_DIR="$models" bash "$tmp/setup.sh" 2>&1)
code=$?

fail() { echo "FAIL: $1"; echo "$out"; exit 1; }

[ "$code" -ne 0 ] || fail "expected non-zero exit"
for line in "missing: hailo_platform" "missing: picamera2.devices.Hailo"; do
  grep -qF "$line" <<<"$out" || fail "output lacks '$line'"
  grep -q "^$line .*fake-reason" <<<"$out" || fail "'$line' lacks the import error"
done
grep -qxF "missing: $models" <<<"$out" || fail "output lacks missing models dir"
grep -qF "sudo apt install" <<<"$out" || fail "output lacks apt hint"
[ ! -e "$tmp/.venv" ] || fail "stale .venv was not removed"
echo PASS
