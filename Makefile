.PHONY: backend-venv backend-lint backend-format backend-test frontend-lint frontend-typecheck frontend-build compose-config check

BACKEND_BIN := $(if $(wildcard backend/.venv/bin/pytest),.venv/bin/,)

backend-venv:
	cd backend && python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"

backend-lint:
	cd backend && $(BACKEND_BIN)ruff check src tests

backend-format:
	cd backend && $(BACKEND_BIN)ruff format --check src tests

backend-test:
	cd backend && $(BACKEND_BIN)pytest

frontend-lint:
	cd frontend && npm run lint

frontend-typecheck:
	cd frontend && npm run typecheck

frontend-build:
	cd frontend && npm run build

compose-config:
	docker compose config --quiet

check: backend-lint backend-format backend-test frontend-lint frontend-typecheck frontend-build compose-config
