"""Llama-3.1 Instruct tool calling.

Llama 3.1 emits tool calls with a leading ``<|python_tag|>`` followed by
JSON ``{"name": ..., "parameters": ...}`` (single call per turn).
"""

from __future__ import annotations

import json
import re

from portia.core.tools.base import ParsedOutput, new_tool_call_id
from portia.schemas import ChatMessage, FunctionCall, ToolCall, ToolDef

_PY_TAG_RE = re.compile(r"<\|python_tag\|>\s*(\{.*\})\s*$", re.DOTALL)

_SYSTEM_PREAMBLE = """Environment: ipython
Tools: {names}

You have access to the following functions. To call a function, respond with \
<|python_tag|> followed by a single JSON object \
{{"name": "<function-name>", "parameters": {{...}}}} and nothing else.

{tool_block}"""


class Llama31Formatter:
    stop_tokens: list[str] = ["<|eom_id|>", "<|eot_id|>"]

    def render(
        self, messages: list[ChatMessage], tools: list[ToolDef] | None
    ) -> list[ChatMessage]:
        if not tools:
            return list(messages)
        names = ", ".join(t.function.name for t in tools)
        tool_block = "\n\n".join(
            json.dumps(t.model_dump(mode="json"), ensure_ascii=False, indent=2)
            for t in tools
        )
        preamble = _SYSTEM_PREAMBLE.format(names=names, tool_block=tool_block)
        out = list(messages)
        if out and out[0].role == "system":
            merged = (out[0].content or "") + "\n\n" + preamble
            out[0] = out[0].model_copy(update={"content": merged})
        else:
            out.insert(0, ChatMessage(role="system", content=preamble))
        return out

    def parse(self, raw_output: str) -> ParsedOutput:
        m = _PY_TAG_RE.search(raw_output)
        if not m:
            return ParsedOutput(content=raw_output.strip() or None)
        try:
            obj = json.loads(m.group(1))
        except json.JSONDecodeError:
            return ParsedOutput(content=raw_output.strip() or None)
        name = obj.get("name")
        if not isinstance(name, str):
            return ParsedOutput(content=raw_output.strip() or None)
        args = obj.get("parameters", obj.get("arguments", {}))
        call = ToolCall(
            id=new_tool_call_id(),
            function=FunctionCall(
                name=name, arguments=json.dumps(args, ensure_ascii=False)
            ),
        )
        leading = raw_output[: m.start()].strip()
        return ParsedOutput(content=leading or None, tool_calls=[call])
