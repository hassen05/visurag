"""Architecture boundary tests enforcing AGENTS.md §3 rules."""

from __future__ import annotations

import ast
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[1] / "src" / "visurag"
FORBIDDEN_INFRA_MODULES = frozenset(
    {
        "fastapi",
        "starlette",
        "qdrant_client",
        "psycopg",
        "redis",
        "rq",
        "httpx",
        "fitz",
        "pymupdf",
        "PIL",
        "torch",
        "colpali_engine",
        "transformers",
        "mcp",
        "fastmcp",
    }
)


def _imported_roots(py_file: Path) -> set[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"))
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split(".")[0])
    return roots


def test_domain_and_application_layers_do_not_import_infra_or_vendor_sdks() -> None:
    for layer in ("domain", "application"):
        for py_file in sorted((SRC_ROOT / layer).rglob("*.py")):
            imported = _imported_roots(py_file)
            violations = imported & FORBIDDEN_INFRA_MODULES
            assert not violations, (
                f"{py_file.relative_to(SRC_ROOT)} imports forbidden modules: {sorted(violations)}"
            )
