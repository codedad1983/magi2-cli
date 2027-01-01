#!/usr/bin/env bash
# Git Bash / WSL wrapper: use the project Python (./python -> project environment) and flat cli_alisson.py.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "$ROOT/python/python.exe" "$ROOT/cli_alisson.py" "$@"
