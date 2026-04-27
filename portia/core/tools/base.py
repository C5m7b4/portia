"""ToolFormatter protocol + shared helpers.

Each formatter owns how to render tool defs into the prompt and how to
parse raw model output back into OpenAI-shaped ``tool_calls``.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Protocol

from portia.schemas import ChatMessage, ToolCall, ToolDef


@dataclass
class ParsedOutput:
    content: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)

    @property
    def finish_reason(self) -> str:
        return "tool_calls" if self.tool_calls else "stop"


class ToolFormatter(Protocol):
    stop_tokens: list[str]

    def render(
        self, messages: list[ChatMessage], tools: list[ToolDef] | None
    ) -> list[ChatMessage]:
        """Return messages ready to be passed to llama-server /v1/chat/completions.

        Formatters that need to inject tool descriptions into a system prompt
        should do so here. Formatters return ChatMessages rather than a raw
        string so we can leverage llama-server's own chat template.
        """

    def parse(self, raw_output: str) -> ParsedOutput: ...


def new_tool_call_id() -> str:
    return f"call_{uuid.uuid4().hex[:24]}"
