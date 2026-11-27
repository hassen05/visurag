"""End-to-end tests for FastMCP tool registration, schemas, invocation, and resources."""

from __future__ import annotations

import asyncio
import base64
import json
from pathlib import Path
from typing import Any
from uuid import uuid4

import pymupdf
import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError
from qdrant_client import QdrantClient

from visurag.application.calculation import CalculationService
from visurag.application.documents import DocumentService, IngestionService
from visurag.application.search import SearchService
from visurag.config import Settings
from visurag.database.memory import InMemoryMetadataRepository
from visurag.embeddings.mock import MockVisualEmbeddingProvider
from visurag.ingestion.queue import InMemoryJobQueue
from visurag.ingestion.renderer import PyMuPdfRenderer
from visurag.mcp.server import create_mcp_server
from visurag.retrieval.qdrant import QdrantVectorStore
from visurag.storage import LocalFileStorage

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
REQUIRED_TOOLS = {
    "list_documents",
    "search_documents",
    "get_page",
    "get_document_metadata",
    "verify_calculation",
}


def _make_pdf(title: str, page_count: int = 2) -> bytes:
    doc = pymupdf.open()
    try:
        for idx in range(page_count):
            page = doc.new_page(width=320, height=240)
            page.insert_text((30, 60), f"{title} Page {idx + 1}", fontsize=14)
        return doc.tobytes()
    finally:
        doc.close()


def _extract_json(call_result: Any) -> dict[str, Any]:
    """Extract structured dict from FastMCP CallToolResult."""
    if getattr(call_result, "data", None) is not None and isinstance(call_result.data, dict):
        return call_result.data
    content = call_result.content if hasattr(call_result, "content") else call_result
    for block in content:
        if getattr(block, "type", None) == "text":
            return json.loads(block.text)
    raise AssertionError(f"No JSON text block found in MCP response: {call_result!r}")


def _build_mcp_harness(tmp_path: Path):
    storage_dir = tmp_path / "internal_mcp_storage"
    settings = Settings(
        _env_file=None,
        env="test",
        storage_root=storage_dir,
        default_search_limit=5,
        max_search_limit=10,
        pdf_render_dpi=96,
    )
    repo = InMemoryMetadataRepository()
    storage = LocalFileStorage(storage_dir)
    renderer = PyMuPdfRenderer()
    provider = MockVisualEmbeddingProvider()
    vector_store = QdrantVectorStore(
        collection_name="test_mcp_pages",
        client=QdrantClient(":memory:"),
    )
    ingestion = IngestionService(
        repository=repo,
        storage=storage,
        renderer=renderer,
        embedding_provider=provider,
        vector_store=vector_store,
        render_dpi=settings.pdf_render_dpi,
    )
    queue = InMemoryJobQueue(handler=ingestion.process_job, auto_run=True)
    doc_service = DocumentService(
        repository=repo,
        storage=storage,
        renderer=renderer,
        job_queue=queue,
        vector_deleter=vector_store,
    )
    search_service = SearchService(
        repository=repo,
        embedding_provider=provider,
        vector_store=vector_store,
        default_limit=settings.default_search_limit,
        max_limit=settings.max_search_limit,
    )
    mcp = create_mcp_server(
        settings=settings,
        document_service=doc_service,
        search_service=search_service,
        calculation_service=CalculationService(),
    )
    return mcp, doc_service, storage_dir


def test_mcp_tool_registration_and_schemas(tmp_path: Path) -> None:
    mcp, _doc_svc, _storage_dir = _build_mcp_harness(tmp_path)

    async def _run() -> None:
        async with Client(mcp) as client:
            tools = await client.list_tools()
            tool_map = {tool.name: tool for tool in tools}
            assert REQUIRED_TOOLS.issubset(tool_map.keys())

            # Verify required input parameters exist in JSON schemas
            assert "query" in tool_map["search_documents"].inputSchema.get("required", [])
            assert "page_id" in tool_map["get_page"].inputSchema.get("required", [])
            assert "document_id" in tool_map["get_document_metadata"].inputSchema.get(
                "required", []
            )

    asyncio.run(_run())


def test_mcp_end_to_end_tools_and_page_image_resource(tmp_path: Path) -> None:
    mcp, doc_service, storage_dir = _build_mcp_harness(tmp_path)

    upload = doc_service.upload_document(
        filename="annual-energy.pdf",
        content_type="application/pdf",
        data=_make_pdf("Annual Energy", page_count=2),
    )
    doc_id = str(upload.document.id)

    async def _run() -> None:
        async with Client(mcp) as client:
            # 1. list_documents
            list_res = _extract_json(await client.call_tool("list_documents", {"status": "ready"}))
            assert list_res["count"] == 1
            assert list_res["documents"][0]["document_id"] == doc_id
            assert list_res["documents"][0]["filename"] == "annual-energy.pdf"
            assert str(storage_dir) not in json.dumps(list_res)

            # 2. get_document_metadata
            meta_res = _extract_json(
                await client.call_tool("get_document_metadata", {"document_id": doc_id})
            )
            assert meta_res["document_id"] == doc_id
            assert meta_res["status"] == "ready"
            assert [p["page_number"] for p in meta_res["pages"]] == [1, 2]
            assert "image_path" not in json.dumps(meta_res)
            assert str(storage_dir) not in json.dumps(meta_res)

            # 3. search_documents
            search_res = _extract_json(
                await client.call_tool(
                    "search_documents",
                    {"query": "energy production chart", "limit": 2},
                )
            )
            assert search_res["is_mock"] is True
            assert search_res["retrieval_method"] == "visual_mock"
            assert "not calibrated probabilities" in search_res["score_note"]
            assert len(search_res["results"]) == 2
            top = search_res["results"][0]
            page_id = top["page_id"]
            assert top["image_resource_uri"] == f"visurag://pages/{page_id}/image"
            assert top["rest_image_url"] == f"/api/v1/pages/{page_id}/image"

            # 4. get_page (metadata only)
            page_meta = _extract_json(await client.call_tool("get_page", {"page_id": page_id}))
            assert page_meta["page_id"] == page_id
            assert page_meta["filename"] == "annual-energy.pdf"
            assert page_meta["page_number"] in {1, 2}
            assert "image_path" not in page_meta

            # 5. get_page with include_image=True returns MCP ImageContent block with PNG
            page_with_img = await client.call_tool(
                "get_page",
                {"page_id": page_id, "include_image": True},
            )
            blocks = page_with_img.content
            image_blocks = [b for b in blocks if getattr(b, "type", None) == "image"]
            assert len(image_blocks) == 1
            assert image_blocks[0].mimeType == "image/png"
            decoded_png = base64.b64decode(image_blocks[0].data)
            assert decoded_png.startswith(PNG_MAGIC)

            # 6. MCP image resource visurag://pages/{page_id}/image serves raw PNG bytes
            resource_contents = await client.read_resource(top["image_resource_uri"])
            assert len(resource_contents) == 1
            raw_blob = base64.b64decode(resource_contents[0].blob)
            assert raw_blob.startswith(PNG_MAGIC)

            # 7. verify_calculation (expression + structured operation)
            expr_res = _extract_json(
                await client.call_tool(
                    "verify_calculation",
                    {
                        "expression": "(q3 - q1) / q1 * 100",
                        "variables": {"q1": 100.0, "q3": 175.0},
                        "precision": 2,
                    },
                )
            )
            assert expr_res["result"] == 75.0
            assert expr_res["trace"]
            assert "supplied numeric values only" in expr_res["disclaimer"]

            op_res = _extract_json(
                await client.call_tool(
                    "verify_calculation",
                    {"operation": "sum", "values": [12.5, 7.5, 5.0]},
                )
            )
            assert op_res["result"] == 25.0

    asyncio.run(_run())


def test_mcp_error_handling_and_bounds(tmp_path: Path) -> None:
    mcp, _doc_svc, storage_dir = _build_mcp_harness(tmp_path)

    async def _run() -> None:
        async with Client(mcp) as client:
            with pytest.raises(ToolError) as exc_missing:
                await client.call_tool("get_document_metadata", {"document_id": str(uuid4())})
            assert str(storage_dir) not in str(exc_missing.value)

            with pytest.raises(ToolError):
                await client.call_tool("get_page", {"page_id": "not-a-uuid"})

            with pytest.raises(ToolError):
                await client.call_tool("search_documents", {"query": "   ", "limit": 5})

            with pytest.raises(ToolError):
                await client.call_tool("search_documents", {"query": "chart", "limit": 999})

            with pytest.raises(ToolError):
                await client.call_tool(
                    "verify_calculation",
                    {"expression": "__import__('os').system('id')"},
                )

    asyncio.run(_run())
