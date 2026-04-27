"""Hermes (NousResearch) tool calling.

Very similar to Qwen's <tool_call> envelope, but the surrounding system
prompt is Hermes-specific.
"""

from __future__ import annotations

import json
import re

from portia.core.tools.base import ParsedOutput, new_tool_call_id
from portia.schemas import ChatMessage, FunctionCall, ToolCall, ToolDef

_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)

_SYSTEM_PREAMBLE = """You are a function-calling AI model. You are provided \
with function signatures within <tools></tools> XML tags. You may call one \
or more functions to assist with the user query. Do not make assumptions \
about what values to plug into functions.

<tools>
{tool_block}
</tools>

Use the following pydantic model JSON schema for each tool call you make:
{{"arguments": <args-dict>, "name": <function-name>}}

For each function call, return a JSON object with function name and \
arguments within <tool_call></tool_call> XML tags as follows:
<tool_call>
{{"arguments": <args-dict>, "name": <function-name>}}
</tool_call>"""


class HermesFormatter:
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
