"""MCP client bridge.

Connects to external MCP servers listed in ``models.yaml`` under
``mcp_servers:`` and exposes their tools to the chat-completions pipeline.

Tool names are namespaced ``mcp__<server>__<tool>`` so that callers can
route tool_calls back through the bridge unambiguously.
"""

from __future__ import annotations

import asyncio
import logging
from contextlib import AsyncExitStack
from typing import Any

from portia.schemas import FunctionDef, MCPServerConfig, ToolDef

log = logging.getLogger(__name__)

NAMESPACE_SEP = "__"
NAMESPACE_PREFIX = "mcp"


def _namespaced(server: str, tool: str) -> str:
    return f"{NAMESPACE_PREFIX}{NAMESPACE_SEP}{server}{NAMESPACE_SEP}{tool}"


def _split_namespaced(name: str) -> tuple[str, str] | None:
    parts = name.split(NAMESPACE_SEP, 2)
    if len(parts) != 3 or parts[0] != NAMESPACE_PREFIX:
        return None
    return parts[1], parts[2]


class MCPBridge:
    """Aggregates tool catalogs from one or more external MCP servers."""

    def __init__(self, servers: list[MCPServerConfig]):
        self._servers = servers
        self._stack = AsyncExitStack()
        self._sessions: dict[str, Any] = {}
        self._tools: dict[str, ToolDef] = {}
        self._started = False
        self._lock = asyncio.Lock()

    async def start(self) -> None:
        if self._started or not self._servers:
            self._started = True
            return
        try:
            from mcp import ClientSession, StdioServerParameters
            from mcp.client.stdio import stdio_client
        except ImportError:
            log.warning("mcp SDK not installed — MCPBridge disabled")
            self._started = True
            return

        for s in self._servers:
            if s.transport != "stdio" or not s.command:
                log.warning("skipping MCP server %s: only stdio is supported", s.name)
                continue
            try:
                params = StdioServerParameters(
                    command=s.command, args=s.args, env=s.env or None
                )
                read, write = await self._stack.enter_async_context(stdio_client(params))
                session = await self._stack.enter_async_context(
                    ClientSession(read, write)
                )
                await session.initialize()
                tools = await session.list_tools()
                self._sessions[s.name] = session
                for t in tools.tools:
                    self._tools[_namespaced(s.name, t.name)] = ToolDef(
                        function=FunctionDef(
                            name=_namespaced(s.name, t.name),
                            description=t.description,
                            parameters=t.inputSchema or {},
                        )
                    )
                log.info("MCP server %s: %d tools loaded", s.name, len(tools.tools))
            except Exception:  # noqa: BLE001
                log.exception("failed to initialise MCP server %s", s.name)
        self._started = True

    async def stop(self) -> None:
        await self._stack.aclose()
        self._sessions.clear()
        self._tools.clear()
        self._started = False

    def tools(self) -> list[ToolDef]:
        return list(self._tools.values())

    def owns(self, tool_name: str) -> bool:
        return _split_namespaced(tool_name) is not None

    async def call(self, tool_name: str, arguments: dict) -> str:
        parsed = _split_namespaced(tool_name)
        if parsed is None:
            raise ValueError(f"not an MCP tool: {tool_name}")
        server, name = parsed
        session = self._sessions.get(server)
        if session is None:
            raise ValueError(f"no MCP session for server '{server}'")
        result = await session.call_tool(name, arguments)
        chunks: list[str] = []
        for c in getattr(result, "content", []) or []:
            text = getattr(c, "text", None)
            if text:
                chunks.append(text)
        return "\n".join(chunks) if chunks else ""
