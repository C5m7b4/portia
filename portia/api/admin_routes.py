"""Portia admin endpoints: registry CRUD + hot-pool control."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from portia.schemas import ModelEntry

router = APIRouter(prefix="/admin")


@router.get("/health")
async def health(request: Request) -> dict:
    pool = request.app.state.pool
    return {"status": "ok", "hot": pool.status()}


@router.get("/models")
async def list_models(request: Request) -> list[ModelEntry]:
    return request.app.state.registry.list_models()


@router.post("/models", status_code=201)
async def upsert_model(request: Request, entry: ModelEntry) -> ModelEntry:
    if not entry.gguf_path.exists():
        raise HTTPException(
            status_code=400, detail=f"gguf_path does not exist: {entry.gguf_path}"
        )
    return request.app.state.registry.upsert(entry)


@router.put("/models/{name}")
async def update_model(request: Request, name: str, entry: ModelEntry) -> ModelEntry:
    if entry.name != name:
        raise HTTPException(status_code=400, detail="name mismatch")
    return request.app.state.registry.upsert(entry)


@router.delete("/models/{name}", status_code=204)
async def delete_model(request: Request, name: str) -> None:
    try:
        request.app.state.registry.remove(name)
    except KeyError:
        raise HTTPException(status_code=404, detail=name)
    await request.app.state.pool.unload(name)


@router.get("/pool")
async def pool_status(request: Request) -> dict:
    return request.app.state.pool.status()


@router.post("/pool/load")
async def pool_load(request: Request, body: dict) -> dict:
    name = body.get("name")
    if not isinstance(name, str):
        raise HTTPException(status_code=400, detail="missing 'name'")
    try:
        entry = request.app.state.registry.get(name)
    except KeyError:
        raise HTTPException(status_code=404, detail=name)
    await request.app.state.pool.acquire(entry)
    return {"loaded": name}


@router.post("/pool/unload")
async def pool_unload(request: Request, body: dict) -> dict:
    name = body.get("name")
    if not isinstance(name, str):
        raise HTTPException(status_code=400, detail="missing 'name'")
    ok = await request.app.state.pool.unload(name)
    if not ok:
        raise HTTPException(status_code=404, detail=f"{name} not hot")
    return {"unloaded": name}
