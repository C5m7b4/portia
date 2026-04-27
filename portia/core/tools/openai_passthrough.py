"""Escape hatch: let llama-server's built-in chat/template handle tools.

We pass messages and tools through unchanged and expect the upstream
response to already contain OpenAI-shaped tool_calls. ``parse`` is only
used as a safety net if the model emits free-form text.
"""

from __future__ import annotations

from portia.core.tools.base import ParsedOutput
from portia.schemas import ChatMessage, ToolDef


class OpenAIPassthroughFormatter:
    stop_tokens: list[str] = []

    def render(
        self, messages: list[ChatMessage], tools: list[ToolDef] | None
    ) -> list[ChatMessage]:
        return list(messages)

    def parse(self, raw_output: str) -> ParsedOutput:
        return ParsedOutput(content=raw_output or None)
