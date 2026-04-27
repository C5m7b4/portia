"""Ties registry + pool + tool formatter + MCP bridge into one request handler."""

from __future__ import annotations

import json
import logging
import time
import uuid
from typing import AsyncIterator

from fastapi import HTTPException

from portia.backend.base import Backend
from portia.core.pool import PoolManager
from portia.core.tools import get_formatter
from portia.core.tools.base import ParsedOutput
from portia.mcp_client import MCPBridge
from portia.registry import Registry
from portia.schemas import (
    ChatChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    EmbeddingData,
    EmbeddingRequest,
    EmbeddingResponse,
    ModelEntry,
    ToolCall,
    ToolDef,
    Usage,
)

log = logging.getLogger(__name__)

MAX_MCP_HOPS = 4


class Router:
    def __init__(self, registry: Registry, pool: PoolManager, mcp: MCPBridge):
        self.registry = registry
        self.pool = pool
        self.mcp = mcp

    # ---- resolve ----

    def _resolve(self, name: str) -> ModelEntry:
        try:
            return self.registry.get(name)
        except KeyError:
            raise HTTPException(status_code=404, detail=f"unknown model '{name}'")

    def _aggregate_tools(
        self, req_tools: list[ToolDef] | None
    ) -> list[ToolDef] | None:
        mcp_tools = self.mcp.tools()
        if not req_tools and not mcp_tools:
            return None
        return list(req_tools or []) + mcp_tools

    # ---- main entrypoints ----

    async def chat(self, req: ChatCompletionRequest) -> ChatCompletionResponse:
        entry = self._resolve(req.model)
        if entry.kind != "chat":
            raise HTTPException(
                status_code=400,
                detail=f"model '{entry.name}' is an embedding model; "
                f"use /v1/embeddings",
            )
        tools = self._aggregate_tools(req.tools)
        if tools and not entry.supports_tools:
            raise HTTPException(
                status_code=400,
                detail=f"model '{entry.name}' is not tool-capable",
            )

        formatter = get_formatter(entry.tool_format or "openai")
        messages = list(req.messages)

        for hop in range(MAX_MCP_HOPS + 1):
            backend = await self.pool.acquire(entry)
            rendered = formatter.render(messages, tools)
            upstream = self._build_upstream_payload(
                entry, req, rendered, tools, formatter.stop_tokens
            )
            parsed, usage = await self._call_upstream(backend, upstream, formatter)

            mcp_calls = [
                tc for tc in parsed.tool_calls if self.mcp.owns(tc.function.name)
            ]
            if not mcp_calls or hop == MAX_MCP_HOPS:
                return self._finalize(entry, parsed, usage)

            messages.append(
                ChatMessage(
                    role="assistant",
                    content=parsed.content,
                    tool_calls=parsed.tool_calls,
                )
            )
            for tc in mcp_calls:
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                try:
                    result = await self.mcp.call(tc.function.name, args)
                except Exception as e:  # noqa: BLE001
                    result = f"[mcp error] {e!r}"
                messages.append(
                    ChatMessage(
                        role="tool",
                        tool_call_id=tc.id,
                        name=tc.function.name,
                        content=result,
                    )
                )
            # Loop — re-prompt with tool results appended.

        # Unreachable — loop always returns.
        raise RuntimeError("router: exceeded MAX_MCP_HOPS without returning")

    async def embed(self, req: EmbeddingRequest) -> EmbeddingResponse:
        entry = self._resolve(req.model)
        if entry.kind != "embed":
            raise HTTPException(
                status_code=400,
                detail=f"model '{entry.name}' is not an embedding model",
            )
        backend = await self.pool.acquire(entry)
        inputs = req.input if isinstance(req.input, list) else [req.input]
        payload = {"model": entry.name, "input": inputs}
        r = await backend.request("POST", "/v1/embeddings", json=payload)
        if r.status_code >= 400:
            raise HTTPException(status_code=502, detail=f"backend error: {r.text}")
        data = r.json()
        out: list[EmbeddingData] = []
        for i, item in enumerate(data.get("data") or []):
            out.append(
                EmbeddingData(index=item.get("index", i), embedding=item["embedding"])
            )
        usage = Usage(**(data.get("usage") or {}))
        return EmbeddingResponse(data=out, model=entry.name, usage=usage)

    async def chat_stream(
        self, req: ChatCompletionRequest
    ) -> AsyncIterator[bytes]:
        """SSE passthrough with no MCP auto-dispatch and no tool parsing.

        If the caller wants Portia's tool-call reshaping or MCP loop, they
        should disable streaming for now.
        """
        entry = self._resolve(req.model)
        if entry.kind != "chat":
            raise HTTPException(
                status_code=400,
                detail=f"model '{entry.name}' is an embedding model",
            )
        tools = self._aggregate_tools(req.tools)
        if tools and not entry.supports_tools:
            raise HTTPException(
                status_code=400,
                detail=f"model '{entry.name}' is not tool-capable",
            )
        formatter = get_formatter(entry.tool_format or "openai")
        backend = await self.pool.acquire(entry)
        rendered = formatter.render(list(req.messages), tools)
        upstream = self._build_upstream_payload(
            entry, req, rendered, tools, formatter.stop_tokens, stream=True
        )
        async for chunk in backend.stream("POST", "/v1/chat/completions", json=upstream):
            yield chunk

    # ---- helpers ----

    def _build_upstream_payload(
        self,
        entry: ModelEntry,
        req: ChatCompletionRequest,
        messages: list[ChatMessage],
        tools: list[ToolDef] | None,
        extra_stops: list[str],
        *,
        stream: bool = False,
    ) -> dict:
        d = entry.defaults.model_dump(exclude_none=True)
        body: dict = {
            "model": entry.name,
            "messages": [m.model_dump(mode="json", exclude_none=True) for m in messages],
            "stream": stream,
        }
        for k in ("temperature", "top_p", "max_tokens", "seed"):
            v = getattr(req, k)
            if v is not None:
                body[k] = v
            elif k in d:
                body[k] = d[k]
        stops: list[str] = []
        if req.stop:
            stops = [req.stop] if isinstance(req.stop, str) else list(req.stop)
        stops += extra_stops
        if stops:
            body["stop"] = stops
        # If we're using the passthrough formatter, include the tools so
        # llama-server can use its own tool templating.
        if tools and entry.tool_format in (None, "openai"):
            body["tools"] = [t.model_dump(mode="json") for t in tools]
        return body

    async def _call_upstream(
        self,
        backend: Backend,
        payload: dict,
        formatter,
    ) -> tuple[ParsedOutput, Usage]:
        r = await backend.request("POST", "/v1/chat/completions", json=payload)
        if r.status_code >= 400:
            raise HTTPException(status_code=502, detail=f"backend error: {r.text}")
        data = r.json()
        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        usage = Usage(**(data.get("usage") or {}))

        upstream_tool_calls = msg.get("tool_calls")
        if upstream_tool_calls:
            parsed = ParsedOutput(
                content=msg.get("content"),
                tool_calls=[ToolCall.model_validate(tc) for tc in upstream_tool_calls],
            )
        else:
            parsed = formatter.parse(msg.get("content") or "")
        return parsed, usage

    def _finalize(
        self, entry: ModelEntry, parsed: ParsedOutput, usage: Usage
    ) -> ChatCompletionResponse:
        msg = ChatMessage(
            role="assistant",
            content=parsed.content,
            tool_calls=parsed.tool_calls or None,
        )
        return ChatCompletionResponse(
            id=f"chatcmpl-{uuid.uuid4().hex[:24]}",
            created=int(time.time()),
            model=entry.name,
            choices=[ChatChoice(message=msg, finish_reason=parsed.finish_reason)],
            usage=usage,
        )
