"""MCP server: the agent-tool door (optional ``[mcp]`` extra), via fastmcp.

The fifth surface (paired with the ``skills/ann-router`` skill) lets an AI
agent call the router as Model-Context-Protocol tools. Rather than hand
-writing a parallel set of ``@server.tool()`` wrappers (the previous design,
which duplicated every endpoint's parameter list and docstring against
:mod:`ann_router.api`), this module mounts ``fastmcp`` on a copy of that
same FastAPI app: the three REST operations already tagged with an explicit
``operation_id`` there (``route``/``capabilities``/``bench``) become the three
MCP tools here, automatically, with the same request/response schema. Rename
or extend a route in ``api.py`` and this door follows without a second edit.

This is an architectural change from the pre-fastmcp version: MCP is now
served over **Streamable HTTP** (mounted at ``/mcp`` on a running app), not
stdio: a stdio subprocess client (spawn-and-talk-over-stdin/stdout) is not
what ``fastmcp`` offers; an HTTP-based MCP client pointed at the running
server's ``/mcp`` endpoint is. The upside: the exact same three tools are also
just REST endpoints an agent (or a human with curl) can hit directly.

Run it with::

    pip install 'ann-router[mcp]'
    uvicorn ann_router.mcp_server:app --port 8019   # or: python -m ann_router.mcp_server

MCP endpoint: ``http://127.0.0.1:8019/mcp``. Runs on a different port from
:mod:`ann_router.api`'s 8018 by default so both doors can run side by side.

Consumes: ``fastmcp`` (optional, pulls in ``fastapi``/``mcp``),
:mod:`ann_router.api`.
Produces: :data:`app` (the ASGI application), :func:`build_server`.

Author: Warith Harchaoui <warithmetics@deraison.ai>
"""

from __future__ import annotations

import os
import sys
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

try:
    from fastmcp import FastMCP
    from fastmcp.server.providers.openapi import MCPType
except ImportError as exc:  # pragma: no cover - exercised only without the extra
    _msg = "the MCP server needs the [mcp] extra. Run: pip install 'ann-router[mcp]'"
    # Run as the console script, a traceback would bury this one useful line;
    # a library import keeps the ImportError its callers catch.
    if os.path.basename(sys.argv[0]).startswith("ann-router-mcp"):
        raise SystemExit(_msg) from None
    raise ImportError(_msg) from exc

from .api import create_app

if TYPE_CHECKING:  # pragma: no cover - typing only
    from fastapi import FastAPI

# The only REST operations exposed as MCP tools — matches the operation_id set
# on each route in ann_router.api.create_app(). An explicit allowlist (rather
# than excluding FastAPI's auto /docs, /openapi.json) so a future route added
# to the API door doesn't silently become an MCP tool without a deliberate opt-in.
_EXPOSED_OPERATIONS = ["route", "capabilities", "bench"]


def build_server(app: FastAPI) -> FastMCP:
    """Mount the MCP server (allowlisted operations) onto ``app``."""
    allowed = set(_EXPOSED_OPERATIONS)
    mcp = FastMCP.from_fastapi(
        app=app,
        name=app.title,
        route_map_fn=lambda route, _t: (
            MCPType.TOOL if route.operation_id in allowed else MCPType.EXCLUDE
        ),
    )
    mcp_app = mcp.http_app(path="/mcp", json_response=True)
    orig_lifespan = app.router.lifespan_context

    @asynccontextmanager
    async def _combined_lifespan(target_app):
        async with orig_lifespan(target_app), mcp_app.lifespan(target_app):
            yield

    app.router.lifespan_context = _combined_lifespan
    for route in mcp_app.routes:
        app.router.routes.append(route)
    return mcp


# A fresh app (not ann_router.api's module-level one) with the MCP server
# mounted at /mcp, so `uvicorn ann_router.mcp_server:app` works out of the box.
app = create_app()
build_server(app)


def main(argv: list[str] | None = None) -> None:
    """Run the MCP-mounted app over HTTP (the ``python -m ann_router.mcp_server`` path).

    Binds to ``127.0.0.1:8019`` by default (override with ``--host`` /
    ``--port``). A click command, so ``--help`` answers instead of starting
    the server.
    """
    import click

    @click.command(context_settings={"help_option_names": ["-h", "--help"]})
    @click.option("--host", default="127.0.0.1", show_default=True)
    @click.option("--port", default=8019, type=int, show_default=True)
    def serve(host: str, port: int) -> None:
        """Serve the ann-router API and its MCP endpoint (/mcp)."""
        import uvicorn

        uvicorn.run(app, host=host, port=port)

    serve.main(args=argv, prog_name="ann-router-mcp")


if __name__ == "__main__":  # pragma: no cover
    main()
