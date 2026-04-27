"""Qwen-style tool calling.

Qwen models emit tool calls wrapped like::

    <tool_call>
    {"name": "foo", "arguments": {"a": 1}}
    </tool_call>

The system prompt advertises tools by dumping their JSON schemas.
"""

from __future__ import annotations

import json
import re

from portia.core.tools.base import ParsedOutput, new_tool_call_id
from portia.schemas import (
    ChatMessage,
    FunctionCall,
    ToolCall,
    ToolDef,
)

_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)

_SYSTEM_PREAMBLE = """You may call one or more functions to assist the user.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{tool_block}
</tools>

For each function call, return a JSON object with function name and arguments \
within <tool_call></tool_call> XML tags:
<tool_call>
{{"name": "<function-name>", "arguments": <args-json>}}
</tool_call>"""


class QwenFormatter:
    stop_tokens: list[str] = ["</tool_call>"]

    def render(
        self, messages: list[ChatMessage], tools: list[ToolDef] | None
    ) -> list[ChatMessage]:
        if not tools:
            return list(messages)
        tool_block = "\n".join(
            json.dumps(t.model_dump(mode="json"), ensure_ascii=False) for t in tools
        )
        preamble = _SYSTEM_PREAMBLE.format(tool_block=tool_block)

        out = list(messages)
        if out and out[0].role == "system":
            merged = (out[0].content or "") + "\n\n" + preamble
            out[0] = out[0].model_copy(update={"content": merged})
        else:
            out.insert(0, ChatMessage(role="system", content=preamble))
        return out

    def parse(self, raw_output: str) -> ParsedOutput:
        calls: list[ToolCall] = []
        remaining = _TOOL_CALL_RE.sub("", raw_output).strip()
        for m in _TOOL_CALL_RE.finditer(raw_output):
            try:
                obj = json.loads(m.group(1))
            except json.JSONDecodeError:
                continue
            name = obj.get("name")
            if not isinstance(name, str):
                continue
            args = obj.get("arguments", {})
            calls.append(
                ToolCall(
                    id=new_tool_call_id(),
                    function=FunctionCall(
                        name=name,
                        arguments=json.dumps(args, ensure_ascii=False),
                    ),
                )
            )
        return ParsedOutput(content=remaining or None, tool_calls=calls)
