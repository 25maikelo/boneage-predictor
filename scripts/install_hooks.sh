#!/usr/bin/env bash
# Activa los hooks versionados (T12): el pre-commit de .githooks/ y las herramientas de calidad.
# Los hooks de Claude Code (.claude/settings.json) se activan solos al abrir Claude en este repo.
set -euo pipefail
ROOT="$(git rev-parse --show-toplevel)"
cd "$ROOT"
git config core.hooksPath .githooks
chmod +x .githooks/pre-commit
venv/bin/pip install -q -r requirements-dev.txt
echo "Hooks instalados: core.hooksPath=$(git config core.hooksPath)"
