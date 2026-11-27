#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

echo "==> Backend checks"
cd "${ROOT_DIR}/backend"
if [[ -x ".venv/bin/ruff" && -x ".venv/bin/pytest" ]]; then
  RUFF=".venv/bin/ruff"
  PYTEST=".venv/bin/pytest"
else
  RUFF="ruff"
  PYTEST="pytest"
fi
"${RUFF}" check src tests
"${RUFF}" format --check src tests
"${PYTEST}"

echo "==> Frontend checks"
cd "${ROOT_DIR}/frontend"
npm run lint
npm run typecheck
npm run build

echo "==> Docker Compose config check"
cd "${ROOT_DIR}"
docker compose config --quiet

echo "All checks passed."
