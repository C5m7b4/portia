"""FastAPI app factory."""

from __future__ import annotations

import logging
import traceback
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from portia.config import Settings, get_settings
from portia.core.pool import PoolManager, make_default_factory
from portia.core.router import Router
from portia.mcp_client import MCPBridge
from portia.registry import Registry

log = logging.getLogger("portia")


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    logging.basicConfig(
        level=settings.log_level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    registry = Registry(settings.registry_path)
    pool = PoolManager(
        registry.data.pool,
        factory=make_default_factory(settings.log_dir),
    )
    mcp = MCPBridge(registry.data.mcp_servers)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        await pool.start()
        await mcp.start()
        try:
            yield
        finally:
            await mcp.stop()
            await pool.stop()

    app = FastAPI(title="Portia", version="0.1.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.settings = settings
    app.state.registry = registry
    app.state.pool = pool
    app.state.mcp = mcp
    app.state.router_ = Router(registry, pool, mcp)

    from portia.api.openai_routes import router as openai_router
    from portia.api.admin_routes import router as admin_router

    app.include_router(openai_router)
    app.include_router(admin_router)

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.exception_handler(Exception)
    async def _unhandled(request: Request, exc: Exception):
        tb = traceback.format_exc()
        log.error("unhandled error on %s %s\n%s", request.method, request.url.path, tb)
        return JSONResponse(
            status_code=500,
            content={
                "error": {
                    "type": exc.__class__.__name__,
                    "message": str(exc),
                }
            },
        )

    return app
