#!/usr/bin/env bash
# Runs setup.sh with every prerequisite missing; it must report them all and exit 1.
# apt-get is faked so no test ever touches the real one.
set -uo pipefail

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

cp "$(dirname "$0")/../setup.sh" "$tmp/setup.sh"
printf '#!/bin/sh\necho "ModuleNotFoundError: fake-reason" >&2\nexit 1\n' > "$tmp/fake-python"
printf '#!/bin/sh\necho "$@" >> "%s/apt.log"\nexit 0\n' "$tmp" > "$tmp/apt-ok"
printf '#!/bin/sh\necho "$@" >> "%s/apt.log"\necho "E: apt-fake-failure" >&2\nexit 100\n' "$tmp" > "$tmp/apt-fail"
chmod +x "$tmp"/fake-python "$tmp"/apt-ok "$tmp"/apt-fail
models="$tmp/no-such-models-dir"

fail() { echo "FAIL: $1"; echo "$out"; exit 1; }

run() { # $1 = fake apt-get
  rm -f "$tmp/apt.log"
  mkdir -p "$tmp/.venv"
  out=$(SYSTEM_PYTHON="$tmp/fake-python" APT_GET="$1" HAILO_MODELS_DIR="$models" bash "$tmp/setup.sh" 2>&1)
  code=$?
}

run "$tmp/apt-ok"
[ "$code" -ne 0 ] || fail "expected non-zero exit"
for line in "missing: hailo_platform" "missing: python3-venv"; do
  grep -qF "$line" <<<"$out" || fail "output lacks '$line'"
  grep -q "^$line .*fake-reason" <<<"$out" || fail "'$line' lacks the import error"
done
grep -qxF "missing: $models" <<<"$out" || fail "output lacks missing models dir"
grep -qF "sudo apt install" <<<"$out" || fail "output lacks apt hint"
! grep -qi picamera <<<"$out" || fail "output still mentions picamera"
grep -qF "Installing python3-venv" <<<"$out" || fail "setup did not announce the install"
grep -qxF "install -y -qq -o DPkg::Lock::Timeout=60 python3-venv" "$tmp/apt.log" || fail "apt-get was not called as expected"
[ "$(wc -l < "$tmp/apt.log")" -eq 1 ] || fail "apt-get called more than once"
[ ! -e "$tmp/.venv" ] || fail "stale .venv was not removed or a venv was created"

run "$tmp/apt-fail"
[ "$code" -ne 0 ] || fail "expected non-zero exit when apt-get fails"
grep -q "^missing: python3-venv .*apt-fake-failure" <<<"$out" || fail "apt failure not reported"
[ ! -e "$tmp/.venv" ] || fail "a venv was created"
echo PASS
