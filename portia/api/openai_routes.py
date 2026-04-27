"""OpenAI-compatible endpoints: /v1/models, /v1/chat/completions."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse

from portia.schemas import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    EmbeddingRequest,
    EmbeddingResponse,
    ModelCard,
    ModelList,
)

router = APIRouter(prefix="/v1")


@router.get("/models", response_model=ModelList)
async def list_models(request: Request) -> ModelList:
    registry = request.app.state.registry
    return ModelList(
        data=[
            ModelCard(
                id=m.name,
                kind=m.kind,
                supports_tools=m.supports_tools,
                tool_format=m.tool_format,
                context_size=m.context_size,
            )
            for m in registry.list_models()
        ]
    )


@router.post("/chat/completions")
async def chat_completions(request: Request, body: ChatCompletionRequest):
    router_: "Router" = request.app.state.router_  # type: ignore[name-defined]  # noqa: F821
    if body.stream:
        gen = router_.chat_stream(body)
        return StreamingResponse(gen, media_type="text/event-stream")
    return await router_.chat(body)


@router.post("/completions")
async def completions_stub():
    raise HTTPException(
        status_code=501,
        detail="text completions are not implemented; use /v1/chat/completions",
    )


@router.post("/embeddings", response_model=EmbeddingResponse)
async def embeddings(request: Request, body: EmbeddingRequest) -> EmbeddingResponse:
    return await request.app.state.router_.embed(body)
