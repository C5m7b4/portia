"""MCP server entrypoint — exposes Portia models as MCP tools over stdio."""

from __future__ import annotations

import json
import logging

from portia.config import get_settings
from portia.core.pool import HotPool
from portia.core.router import Router
from portia.mcp_client import MCPBridge
from portia.registry import Registry
from portia.schemas import ChatCompletionRequest, ChatMessage

log = logging.getLogger(__name__)


async def run_stdio() -> None:
    from mcp.server import Server
    from mcp.server.stdio import stdio_server
    from mcp.types import TextContent, Tool

    settings = get_settings()
    registry = Registry(settings.registry_path)
    pool = HotPool(registry.data.pool)
    mcp_bridge = MCPBridge([])  # an MCP server does not chain outward by default
    router = Router(registry, pool, mcp_bridge)

    await pool.start()

    server = Server("portia")

    @server.list_tools()
    async def _list_tools() -> list[Tool]:
        tools: list[Tool] = [
            Tool(
                name="portia_chat",
                description=(
                    "Generate a chat completion using any registered Portia model."
                ),
                inputSchema={
                    "type": "object",
                    "required": ["model", "messages"],
                    "properties": {
                        "model": {"type": "string"},
                        "messages": {
                            "type": "array",
                            "items": {"type": "object"},
                        },
                        "temperature": {"type": "number"},
                        "max_tokens": {"type": "integer"},
                    },
                },
            )
        ]
        for m in registry.list_models():
            tools.append(
                Tool(
                    name=f"complete__{m.name}",
                    description=f"Chat completion via {m.name}.",
                    inputSchema={
                        "type": "object",
                        "required": ["messages"],
                        "properties": {
                            "messages": {
                                "type": "array",
                                "items": {"type": "object"},
                            },
                        },
                    },
                )
            )
        return tools

    @server.call_tool()
    async def _call_tool(name: str, arguments: dict) -> list[TextContent]:
        if name == "portia_chat":
            req = ChatCompletionRequest(
                model=arguments["model"],
                messages=[ChatMessage(**m) for m in arguments["messages"]],
                temperature=arguments.get("temperature"),
                max_tokens=arguments.get("max_tokens"),
            )
        elif name.startswith("complete__"):
            req = ChatCompletionRequest(
                model=name.removeprefix("complete__"),
                messages=[ChatMessage(**m) for m in arguments["messages"]],
            )
        else:
            return [TextContent(type="text", text=f"unknown tool: {name}")]

        resp = await router.chat(req)
        return [TextContent(type="text", text=json.dumps(resp.model_dump(mode="json")))]

    try:
        async with stdio_server() as (read, write):
            await server.run(read, write, server.create_initialization_options())
    finally:
        await pool.stop()


def main() -> None:
    import asyncio

    asyncio.run(run_stdio())


if __name__ == "__main__":
    main()
