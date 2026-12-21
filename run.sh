#!/bin/sh
cd "$(dirname "$0")" || exit 1

echo "Starting module..."
# exec so termination signals reach the python process
exec .venv/bin/python -m main "$@"
