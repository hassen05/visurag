"""CLI entrypoint for running the VisuRAG MCP server (`python -m visurag.mcp`)."""

from __future__ import annotations

import argparse
import sys

from visurag.config import get_settings
from visurag.logging_config import configure_logging
from visurag.mcp.server import create_mcp_server


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the VisuRAG MCP server.")
    parser.add_argument(
        "--transport",
        choices=["stdio", "streamable-http", "sse"],
        default="stdio",
        help="MCP transport mode (default: stdio for local MCP clients).",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host for HTTP transports.")
    parser.add_argument("--port", type=int, default=8001, help="Bind port for HTTP transports.")
    args = parser.parse_args()

    settings = get_settings()
    if not settings.mcp_enabled:
        print("VISURAG_MCP_ENABLED is false; refusing to start MCP server.", file=sys.stderr)
        sys.exit(1)

    # For stdio transport, keep stdout clean; configure_logging writes to stderr by default.
    configure_logging(settings.log_level)
    mcp = create_mcp_server(settings=settings)

    if args.transport == "stdio":
        mcp.run(transport="stdio")
    else:
        mcp.run(transport=args.transport, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
