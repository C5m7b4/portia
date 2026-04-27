from portia.core.tools.base import ToolFormatter, ParsedOutput
from portia.core.tools.qwen import QwenFormatter
from portia.core.tools.hermes import HermesFormatter
from portia.core.tools.llama31 import Llama31Formatter
from portia.core.tools.openai_passthrough import OpenAIPassthroughFormatter

FORMATTERS: dict[str, type[ToolFormatter]] = {
    "qwen": QwenFormatter,
    "hermes": HermesFormatter,
    "llama31": Llama31Formatter,
    "openai": OpenAIPassthroughFormatter,
}


def get_formatter(name: str) -> ToolFormatter:
    try:
        return FORMATTERS[name]()
    except KeyError as e:
        raise ValueError(
            f"Unknown tool_format '{name}'. Known: {sorted(FORMATTERS)}"
        ) from e


__all__ = ["ToolFormatter", "ParsedOutput", "FORMATTERS", "get_formatter"]
